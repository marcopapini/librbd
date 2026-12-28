/*
 *  Component: fft_aarch64_sve.c
 *  Fast Fourier Transform for RBD management - Optimized using AArch64 SVE instruction set
 *
 *  librbd - Reliability Block Diagrams evaluation library
 *  Copyright (C) 2020-2026 by Marco Papini <papini.m@gmail.com>
 *
 *  This program is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU Affero General Public License as published
 *  by the Free Software Foundation, either version 3 of the License, or
 *  any later version.
 *
 *  This program is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU Affero General Public License for more details.
 *
 *  You should have received a copy of the GNU Affero General Public License
 *  along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */


#include "../../generic/rbd_internal_generic.h"

#if defined(ARCH_AARCH64) && (CPU_ENABLE_SIMD != 0)
#if !defined(COMPILER_VS)
#include "../rbd_internal_aarch64.h"
#include "../fft_aarch64.h"


/**
 * rbdFftSinCosVNdSve
 *
 * Compute sin(x) and cos(x) simultaneously for x in [0, pi/4] with AArch64 SVE
 *
 * Input:
 *      svbool_t pg
 *      svfloat64_t vNdX
 *
 * Output:
 *      svfloat64_t *vNdSinOut
 *      svfloat64_t *vNdCosOut
 *
 * Description:
 *  Evaluates degree-15 Taylor polynomial for sin(x) and degree-16 Taylor polynomial
 *  for cos(x) in FMA-fused Horner form on [0, pi/4] (no range reduction needed, accuracy <= 1 ULP)
 *
 * Parameters:
 *      pg: active lane predicate
 *      vNdX: vector of angles in [0, pi/4]
 *      vNdSinOut: pointer to output vector receiving sin(vNdX)
 *      vNdCosOut: pointer to output vector receiving cos(vNdX)
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("+sve") void rbdFftSinCosVNdSve(
        svbool_t pg,
        svfloat64_t vNdX,
        svfloat64_t *vNdSinOut,
        svfloat64_t *vNdCosOut)
{
    svfloat64_t vNdX2;
    svfloat64_t vNdX3;
    svfloat64_t vNdX4;
    svfloat64_t vNdSinPoly;
    svfloat64_t vNdCosPoly;

    vNdX2 = svmul_f64_x(pg, vNdX, vNdX);
    vNdX3 = svmul_f64_x(pg, vNdX2, vNdX);
    vNdX4 = svmul_f64_x(pg, vNdX2, vNdX2);

    /* $\sin(x) = x + x^3 \cdot P_{sin}(x^2)$ on $[0, \pi / 4]$ */
    vNdSinPoly = svdup_f64(RBD_SIN_C15);
    vNdSinPoly = svmla_f64_x(pg, svdup_f64(RBD_SIN_C13), vNdSinPoly, vNdX2);
    vNdSinPoly = svmla_f64_x(pg, svdup_f64(RBD_SIN_C11), vNdSinPoly, vNdX2);
    vNdSinPoly = svmla_f64_x(pg, svdup_f64(RBD_SIN_C9),  vNdSinPoly, vNdX2);
    vNdSinPoly = svmla_f64_x(pg, svdup_f64(RBD_SIN_C7),  vNdSinPoly, vNdX2);
    vNdSinPoly = svmla_f64_x(pg, svdup_f64(RBD_SIN_C5),  vNdSinPoly, vNdX2);
    vNdSinPoly = svmla_f64_x(pg, svdup_f64(RBD_SIN_C3),  vNdSinPoly, vNdX2);
    *vNdSinOut = svmla_f64_x(pg, vNdX, vNdX3, vNdSinPoly);

    /* $\cos(x) = 1 - 0.5 \cdot x^2 + x^4 \cdot P_{cos}(x^2)$ on $[0, \pi / 4]$ */
    vNdCosPoly = svdup_f64(RBD_COS_C16);
    vNdCosPoly = svmla_f64_x(pg, svdup_f64(RBD_COS_C14), vNdCosPoly, vNdX2);
    vNdCosPoly = svmla_f64_x(pg, svdup_f64(RBD_COS_C12), vNdCosPoly, vNdX2);
    vNdCosPoly = svmla_f64_x(pg, svdup_f64(RBD_COS_C10), vNdCosPoly, vNdX2);
    vNdCosPoly = svmla_f64_x(pg, svdup_f64(RBD_COS_C8),  vNdCosPoly, vNdX2);
    vNdCosPoly = svmla_f64_x(pg, svdup_f64(RBD_COS_C6),  vNdCosPoly, vNdX2);
    vNdCosPoly = svmla_f64_x(pg, svdup_f64(RBD_COS_C4),  vNdCosPoly, vNdX2);
    *vNdCosOut = svmla_f64_x(pg, svmls_f64_x(pg, svdup_f64(1.0), svdup_f64(0.5), vNdX2), vNdX4, vNdCosPoly);
}

/**
 * rbdFftBitRevTileV2dSve
 *
 * Perform 2x2 bit-reversal transpose on a single 2x2 tile with AArch64 SVE
 *
 * Input:
 *      svbool_t pg2
 *      const double *inArr
 *      unsigned int halfN
 *      unsigned int srcOff
 *      unsigned int dstOff
 *
 * Output:
 *      double *outArr
 *
 * Description:
 *  Loads [x[srcOff], x[srcOff+1]] and [x[halfN+srcOff], x[halfN+srcOff+1]] under a
 *  2-lane predicate (SV_VL2) and writes the transposed 2x2 tile via svtrn1/svtrn2
 *  (valid for any SVE vector length >= 128bit).
 *  Safe for in-place palindromic tiles (inArr == outArr and srcOff == dstOff).
 *
 * Parameters:
 *      pg2: 2-lane predicate (svptrue_pat_b64(SV_VL2))
 *      inArr: source array (real or imaginary lane)
 *      outArr: destination array (real or imaginary lane)
 *      halfN: half of FFT length (n / 2)
 *      srcOff: source offset (2 * c)
 *      dstOff: destination offset (2 * rev(c))
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("+sve") void rbdFftBitRevTileV2dSve(
        svbool_t pg2,
        const double *inArr,
        double *outArr,
        unsigned int halfN,
        unsigned int srcOff,
        unsigned int dstOff)
{
    svfloat64_t vNdA0;
    svfloat64_t vNdA1;

    vNdA0 = svld1_f64(pg2, &inArr[srcOff]);
    vNdA1 = svld1_f64(pg2, &inArr[halfN + srcOff]);
    svst1_f64(pg2, &outArr[dstOff],         svtrn1_f64(vNdA0, vNdA1));
    svst1_f64(pg2, &outArr[halfN + dstOff], svtrn2_f64(vNdA0, vNdA1));
}

/**
 * rbdFftBitRevPairV2dSve
 *
 * Perform in-place 2x2 bit-reversal transpose on a symmetric pair of 2x2 tiles
 * (offA <-> offB) with AArch64 SVE
 *
 * Input:
 *      svbool_t pg2
 *      unsigned int halfN
 *      unsigned int offA
 *      unsigned int offB
 *
 * Output:
 *      double *arr
 *
 * Description:
 *  Loads both 2x2 tiles at offA and offB before storing, performing in-place
 *  bit-reversal exchange without aliasing (valid for any SVE vector length >= 128bit).
 *
 * Parameters:
 *      pg2: 2-lane predicate (svptrue_pat_b64(SV_VL2))
 *      arr: in-place array (real or imaginary lane)
 *      halfN: half of FFT length (n / 2)
 *      offA: first tile offset (2 * c)
 *      offB: mirror tile offset (2 * rev(c))
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("+sve") void rbdFftBitRevPairV2dSve(
        svbool_t pg2,
        double *arr,
        unsigned int halfN,
        unsigned int offA,
        unsigned int offB)
{
    svfloat64_t vNdA0;
    svfloat64_t vNdA1;
    svfloat64_t vNdB0;
    svfloat64_t vNdB1;

    vNdA0 = svld1_f64(pg2, &arr[offA]);
    vNdA1 = svld1_f64(pg2, &arr[halfN + offA]);
    vNdB0 = svld1_f64(pg2, &arr[offB]);
    vNdB1 = svld1_f64(pg2, &arr[halfN + offB]);

    svst1_f64(pg2, &arr[offB],         svtrn1_f64(vNdA0, vNdA1));
    svst1_f64(pg2, &arr[halfN + offB], svtrn2_f64(vNdA0, vNdA1));
    svst1_f64(pg2, &arr[offA],         svtrn1_f64(vNdB0, vNdB1));
    svst1_f64(pg2, &arr[halfN + offA], svtrn2_f64(vNdB0, vNdB1));
}

/**
 * rbdFftRadix2StageVNdSve
 *
 * Execute a single Radix-2 butterfly stage of half-length half over [start, end)
 * with AArch64 SVE (vector-length agnostic)
 *
 * Input:
 *      const struct rbdComplexCurve *tw
 *      unsigned int start
 *      unsigned int end
 *      unsigned int half
 *      unsigned char inverse
 *      unsigned int vl
 *
 * Output:
 *      double *re
 *      double *im
 *
 * Description:
 *  Merges pairs of length-half sub-DFTs into length-(2*half) DFTs across [start, end)
 *  using stage-contiguous twiddles tw[half .. 2*half - 1]. Uses svwhilelt_b64 for
 *  arbitrary SVE vector lengths (including non-power-of-2 VL and half < vl) and splits
 *  forward vs inverse so twiddle conjugation is absorbed into svmla/svmls.
 *
 * Parameters:
 *      re: real part array
 *      im: imaginary part array
 *      tw: stage-contiguous forward twiddle LUT
 *      start: start index (multiple of 2 * half)
 *      end: end index (multiple of 2 * half)
 *      half: butterfly half-length
 *      inverse: 0 for forward FFT, non-zero for inverse FFT
 *      vl: SVE vector length in doubles (svcntd())
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("+sve") void rbdFftRadix2StageVNdSve(
        double *re,
        double *im,
        const struct rbdComplexCurve *tw,
        unsigned int start,
        unsigned int end,
        unsigned int half,
        unsigned char inverse,
        unsigned int vl)
{
    unsigned int len;
    unsigned int ii;
    unsigned int jj;
    double *uRe;
    double *uIm;
    double *vRe;
    double *vIm;
    const double *wRe;
    const double *wIm;
    svbool_t pg;
    svfloat64_t vNdWr;
    svfloat64_t vNdWi;
    svfloat64_t vNdVr;
    svfloat64_t vNdVi;
    svfloat64_t vNdUr;
    svfloat64_t vNdUi;
    svfloat64_t vNdTr;
    svfloat64_t vNdTi;

    len = half << 1U;
    wRe = tw->re + half;
    wIm = tw->im + half;

    if (inverse == 0U) {
        /* Forward FFT: $t = (v_r \cdot w_r - v_i \cdot w_i,\; v_i \cdot w_r + v_r \cdot w_i)$ */
        for (ii = start; ii < end; ii += len) {
            uRe = re + ii;
            uIm = im + ii;
            vRe = uRe + half;
            vIm = uIm + half;
            for (jj = 0U; jj < half; jj += vl) {
                pg = svwhilelt_b64(jj, half);
                vNdWr = svld1_f64(pg, &wRe[jj]);
                vNdWi = svld1_f64(pg, &wIm[jj]);
                vNdVr = svld1_f64(pg, &vRe[jj]);
                vNdVi = svld1_f64(pg, &vIm[jj]);

                /* Complex multiply with FMA: $t = w \cdot v$ */
                vNdTr = svmls_f64_x(pg, svmul_f64_x(pg, vNdVr, vNdWr), vNdVi, vNdWi);
                vNdTi = svmla_f64_x(pg, svmul_f64_x(pg, vNdVi, vNdWr), vNdVr, vNdWi);

                vNdUr = svld1_f64(pg, &uRe[jj]);
                vNdUi = svld1_f64(pg, &uIm[jj]);

                svst1_f64(pg, &uRe[jj], svadd_f64_x(pg, vNdUr, vNdTr));
                svst1_f64(pg, &uIm[jj], svadd_f64_x(pg, vNdUi, vNdTi));
                svst1_f64(pg, &vRe[jj], svsub_f64_x(pg, vNdUr, vNdTr));
                svst1_f64(pg, &vIm[jj], svsub_f64_x(pg, vNdUi, vNdTi));
            }
        }
    }
    else {
        /* Inverse FFT: $t = (v_r \cdot w_r + v_i \cdot w_i,\; v_i \cdot w_r - v_r \cdot w_i)$ */
        for (ii = start; ii < end; ii += len) {
            uRe = re + ii;
            uIm = im + ii;
            vRe = uRe + half;
            vIm = uIm + half;
            for (jj = 0U; jj < half; jj += vl) {
                pg = svwhilelt_b64(jj, half);
                vNdWr = svld1_f64(pg, &wRe[jj]);
                vNdWi = svld1_f64(pg, &wIm[jj]);
                vNdVr = svld1_f64(pg, &vRe[jj]);
                vNdVi = svld1_f64(pg, &vIm[jj]);

                /* Complex multiply with FMA: $t = \bar{w} \cdot v$ */
                vNdTr = svmla_f64_x(pg, svmul_f64_x(pg, vNdVr, vNdWr), vNdVi, vNdWi);
                vNdTi = svmls_f64_x(pg, svmul_f64_x(pg, vNdVi, vNdWr), vNdVr, vNdWi);

                vNdUr = svld1_f64(pg, &uRe[jj]);
                vNdUi = svld1_f64(pg, &uIm[jj]);

                svst1_f64(pg, &uRe[jj], svadd_f64_x(pg, vNdUr, vNdTr));
                svst1_f64(pg, &uIm[jj], svadd_f64_x(pg, vNdUi, vNdTi));
                svst1_f64(pg, &vRe[jj], svsub_f64_x(pg, vNdUr, vNdTr));
                svst1_f64(pg, &vIm[jj], svsub_f64_x(pg, vNdUi, vNdTi));
            }
        }
    }
}

/**
 * rbdFftRadix4StageVNdSve
 *
 * Execute two fused Radix-2 butterfly stages (half and 2 * half) as a single
 * Radix-4 pass over [start, end) with AArch64 SVE (vector-length agnostic)
 *
 * Input:
 *      const struct rbdComplexCurve *tw
 *      unsigned int start
 *      unsigned int end
 *      unsigned int half
 *      unsigned char inverse
 *      unsigned int vl
 *
 * Output:
 *      double *re
 *      double *im
 *
 * Description:
 *  Fuses stage half (twiddles tw[half + jj]) and stage 2*half (twiddles tw[2*half + jj],
 *  exploiting W_{4*half}^{jj + half} = -/+ i * W_{4*half}^{jj}) in SVE registers using
 *  FMA instructions to halve memory traffic without modifying the stage-contiguous twiddle LUT.
 *  Uses svwhilelt_b64 so arbitrary SVE vector lengths and half < vl are handled natively.
 *
 * Parameters:
 *      re: real part array
 *      im: imaginary part array
 *      tw: stage-contiguous forward twiddle LUT
 *      start: start index (multiple of 4 * half)
 *      end: end index (multiple of 4 * half)
 *      half: first-stage butterfly half-length
 *      inverse: 0 for forward FFT, non-zero for inverse FFT
 *      vl: SVE vector length in doubles (svcntd())
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("+sve") void rbdFftRadix4StageVNdSve(
        double *re,
        double *im,
        const struct rbdComplexCurve *tw,
        unsigned int start,
        unsigned int end,
        unsigned int half,
        unsigned char inverse,
        unsigned int vl)
{
    unsigned int len4;
    unsigned int ii;
    unsigned int jj;
    double *x0Re;
    double *x1Re;
    double *x2Re;
    double *x3Re;
    double *x0Im;
    double *x1Im;
    double *x2Im;
    double *x3Im;
    const double *w1Re;
    const double *w1Im;
    const double *w2Re;
    const double *w2Im;
    svbool_t pg;
    svfloat64_t vNdW1r;
    svfloat64_t vNdW1i;
    svfloat64_t vNdW2r;
    svfloat64_t vNdW2i;
    svfloat64_t vNdR0;
    svfloat64_t vNdI0;
    svfloat64_t vNdR1;
    svfloat64_t vNdI1;
    svfloat64_t vNdR2;
    svfloat64_t vNdI2;
    svfloat64_t vNdR3;
    svfloat64_t vNdI3;
    svfloat64_t vNdA0r;
    svfloat64_t vNdA0i;
    svfloat64_t vNdA1r;
    svfloat64_t vNdA1i;
    svfloat64_t vNdA2r;
    svfloat64_t vNdA2i;
    svfloat64_t vNdA3r;
    svfloat64_t vNdA3i;
    svfloat64_t vNdT1r;
    svfloat64_t vNdT1i;
    svfloat64_t vNdT2r;
    svfloat64_t vNdT2i;
    svfloat64_t vNdT3r;
    svfloat64_t vNdT3i;
    svfloat64_t vNdP3r;
    svfloat64_t vNdP3i;

    len4 = half << 2U;
    w1Re = tw->re + half;
    w1Im = tw->im + half;
    w2Re = tw->re + (half << 1U);
    w2Im = tw->im + (half << 1U);

    if (inverse == 0U) {
        for (ii = start; ii < end; ii += len4) {
            x0Re = re + ii;
            x1Re = x0Re + half;
            x2Re = x1Re + half;
            x3Re = x2Re + half;
            x0Im = im + ii;
            x1Im = x0Im + half;
            x2Im = x1Im + half;
            x3Im = x2Im + half;

            for (jj = 0U; jj < half; jj += vl) {
                pg = svwhilelt_b64(jj, half);
                vNdW1r = svld1_f64(pg, &w1Re[jj]);
                vNdW1i = svld1_f64(pg, &w1Im[jj]);

                /* Stage half on (x0, x1) */
                vNdR1 = svld1_f64(pg, &x1Re[jj]);
                vNdI1 = svld1_f64(pg, &x1Im[jj]);
                vNdT1r = svmls_f64_x(pg, svmul_f64_x(pg, vNdR1, vNdW1r), vNdI1, vNdW1i);
                vNdT1i = svmla_f64_x(pg, svmul_f64_x(pg, vNdI1, vNdW1r), vNdR1, vNdW1i);
                vNdR0 = svld1_f64(pg, &x0Re[jj]);
                vNdI0 = svld1_f64(pg, &x0Im[jj]);
                vNdA0r = svadd_f64_x(pg, vNdR0, vNdT1r);
                vNdA0i = svadd_f64_x(pg, vNdI0, vNdT1i);
                vNdA1r = svsub_f64_x(pg, vNdR0, vNdT1r);
                vNdA1i = svsub_f64_x(pg, vNdI0, vNdT1i);

                /* Stage half on (x2, x3) */
                vNdR3 = svld1_f64(pg, &x3Re[jj]);
                vNdI3 = svld1_f64(pg, &x3Im[jj]);
                vNdT3r = svmls_f64_x(pg, svmul_f64_x(pg, vNdR3, vNdW1r), vNdI3, vNdW1i);
                vNdT3i = svmla_f64_x(pg, svmul_f64_x(pg, vNdI3, vNdW1r), vNdR3, vNdW1i);
                vNdR2 = svld1_f64(pg, &x2Re[jj]);
                vNdI2 = svld1_f64(pg, &x2Im[jj]);
                vNdA2r = svadd_f64_x(pg, vNdR2, vNdT3r);
                vNdA2i = svadd_f64_x(pg, vNdI2, vNdT3i);
                vNdA3r = svsub_f64_x(pg, vNdR2, vNdT3r);
                vNdA3i = svsub_f64_x(pg, vNdI2, vNdT3i);

                /* Stage 2*half forward: t2 = w2 * a2, t3 = (-i) * (w2 * a3) */
                vNdW2r = svld1_f64(pg, &w2Re[jj]);
                vNdW2i = svld1_f64(pg, &w2Im[jj]);
                vNdT2r = svmls_f64_x(pg, svmul_f64_x(pg, vNdA2r, vNdW2r), vNdA2i, vNdW2i);
                vNdT2i = svmla_f64_x(pg, svmul_f64_x(pg, vNdA2i, vNdW2r), vNdA2r, vNdW2i);
                vNdP3r = svmls_f64_x(pg, svmul_f64_x(pg, vNdA3r, vNdW2r), vNdA3i, vNdW2i);
                vNdP3i = svmla_f64_x(pg, svmul_f64_x(pg, vNdA3i, vNdW2r), vNdA3r, vNdW2i);

                svst1_f64(pg, &x0Re[jj], svadd_f64_x(pg, vNdA0r, vNdT2r));
                svst1_f64(pg, &x0Im[jj], svadd_f64_x(pg, vNdA0i, vNdT2i));
                svst1_f64(pg, &x2Re[jj], svsub_f64_x(pg, vNdA0r, vNdT2r));
                svst1_f64(pg, &x2Im[jj], svsub_f64_x(pg, vNdA0i, vNdT2i));
                svst1_f64(pg, &x1Re[jj], svadd_f64_x(pg, vNdA1r, vNdP3i));
                svst1_f64(pg, &x1Im[jj], svsub_f64_x(pg, vNdA1i, vNdP3r));
                svst1_f64(pg, &x3Re[jj], svsub_f64_x(pg, vNdA1r, vNdP3i));
                svst1_f64(pg, &x3Im[jj], svadd_f64_x(pg, vNdA1i, vNdP3r));
            }
        }
    }
    else {
        for (ii = start; ii < end; ii += len4) {
            x0Re = re + ii;
            x1Re = x0Re + half;
            x2Re = x1Re + half;
            x3Re = x2Re + half;
            x0Im = im + ii;
            x1Im = x0Im + half;
            x2Im = x1Im + half;
            x3Im = x2Im + half;

            for (jj = 0U; jj < half; jj += vl) {
                pg = svwhilelt_b64(jj, half);
                vNdW1r = svld1_f64(pg, &w1Re[jj]);
                vNdW1i = svld1_f64(pg, &w1Im[jj]);

                /* Stage half inverse on (x0, x1): conjugate w1 */
                vNdR1 = svld1_f64(pg, &x1Re[jj]);
                vNdI1 = svld1_f64(pg, &x1Im[jj]);
                vNdT1r = svmla_f64_x(pg, svmul_f64_x(pg, vNdR1, vNdW1r), vNdI1, vNdW1i);
                vNdT1i = svmls_f64_x(pg, svmul_f64_x(pg, vNdI1, vNdW1r), vNdR1, vNdW1i);
                vNdR0 = svld1_f64(pg, &x0Re[jj]);
                vNdI0 = svld1_f64(pg, &x0Im[jj]);
                vNdA0r = svadd_f64_x(pg, vNdR0, vNdT1r);
                vNdA0i = svadd_f64_x(pg, vNdI0, vNdT1i);
                vNdA1r = svsub_f64_x(pg, vNdR0, vNdT1r);
                vNdA1i = svsub_f64_x(pg, vNdI0, vNdT1i);

                /* Stage half inverse on (x2, x3): conjugate w1 */
                vNdR3 = svld1_f64(pg, &x3Re[jj]);
                vNdI3 = svld1_f64(pg, &x3Im[jj]);
                vNdT3r = svmla_f64_x(pg, svmul_f64_x(pg, vNdR3, vNdW1r), vNdI3, vNdW1i);
                vNdT3i = svmls_f64_x(pg, svmul_f64_x(pg, vNdI3, vNdW1r), vNdR3, vNdW1i);
                vNdR2 = svld1_f64(pg, &x2Re[jj]);
                vNdI2 = svld1_f64(pg, &x2Im[jj]);
                vNdA2r = svadd_f64_x(pg, vNdR2, vNdT3r);
                vNdA2i = svadd_f64_x(pg, vNdI2, vNdT3i);
                vNdA3r = svsub_f64_x(pg, vNdR2, vNdT3r);
                vNdA3i = svsub_f64_x(pg, vNdI2, vNdT3i);

                /* Stage 2*half inverse: t2 = conj(w2) * a2, t3 = (+i) * (conj(w2) * a3) */
                vNdW2r = svld1_f64(pg, &w2Re[jj]);
                vNdW2i = svld1_f64(pg, &w2Im[jj]);
                vNdT2r = svmla_f64_x(pg, svmul_f64_x(pg, vNdA2r, vNdW2r), vNdA2i, vNdW2i);
                vNdT2i = svmls_f64_x(pg, svmul_f64_x(pg, vNdA2i, vNdW2r), vNdA2r, vNdW2i);
                vNdP3r = svmla_f64_x(pg, svmul_f64_x(pg, vNdA3r, vNdW2r), vNdA3i, vNdW2i);
                vNdP3i = svmls_f64_x(pg, svmul_f64_x(pg, vNdA3i, vNdW2r), vNdA3r, vNdW2i);

                svst1_f64(pg, &x0Re[jj], svadd_f64_x(pg, vNdA0r, vNdT2r));
                svst1_f64(pg, &x0Im[jj], svadd_f64_x(pg, vNdA0i, vNdT2i));
                svst1_f64(pg, &x2Re[jj], svsub_f64_x(pg, vNdA0r, vNdT2r));
                svst1_f64(pg, &x2Im[jj], svsub_f64_x(pg, vNdA0i, vNdT2i));
                svst1_f64(pg, &x1Re[jj], svsub_f64_x(pg, vNdA1r, vNdP3i));
                svst1_f64(pg, &x1Im[jj], svadd_f64_x(pg, vNdA1i, vNdP3r));
                svst1_f64(pg, &x3Re[jj], svadd_f64_x(pg, vNdA1r, vNdP3i));
                svst1_f64(pg, &x3Im[jj], svsub_f64_x(pg, vNdA1i, vNdP3r));
            }
        }
    }
}


/**
 * rbdFftTwiddlesVNdSve
 *
 * Compute the forward twiddle factor LUT for FFT/IFFT with AArch64 SVE
 *
 * Input:
 *      const unsigned int len
 *
 * Output:
 *      struct rbdComplexCurve *tw
 *
 * Description:
 *  This function computes the forward twiddle factor LUT for the Fast Fourier
 *  Transform (FFT)/Inverse Fast Fourier Transform (IFFT) exploiting AArch64 SVE,
 *  using 8-octant symmetry on $[0, \pi/4]$ and vectorized top-down decimation-by-2.
 *  NOTE: Never invoke this function directly; always call rbdFftTwiddles
 *
 * Parameters:
 *      len: power-of-2 FFT length
 *      tw: output complex curve of length >= len filled with stage-contiguous forward
 *                      twiddle factors: for each stage half = 1, 2, 4, ..., len / 2,
 *                      tw[half + k] holds:
 *                      $re[half + k] = \cos(-2 \cdot \pi \cdot k / (2 \cdot half))$
 *                      $im[half + k] = \sin(-2 \cdot \pi \cdot k / (2 \cdot half))$
 *                      for $0 \leq k < half$
 */
HIDDEN FUNCTION_TARGET("+sve") void rbdFftTwiddlesVNdSve(const unsigned int len, struct rbdComplexCurve *tw)
{
    unsigned int half;
    unsigned int q;
    unsigned int oct;
    unsigned int stage;
    unsigned int ii;
    unsigned int vl;
    double *wRe;
    double *wIm;
    const double *srcRe;
    const double *srcIm;
    double *dstRe;
    double *dstIm;
    svbool_t pg;
    svint64_t vNdNegIdx;
    svfloat64_t vNdDTheta;
    svfloat64_t vNdStep;
    svfloat64_t vNdAngle;
    svfloat64_t vNdCos;
    svfloat64_t vNdSin;
    svfloat64_t vNdNegCos;
    svfloat64_t vNdNegSin;

    /* Set CPU affinity */
    setAArch64ThreadAffinitySve(0U);

    vl = (unsigned int)svcntd();

    /* Index 0 is unused in the 1-based stage-contiguous layout */
    tw->re[0U] = 0.0;
    tw->im[0U] = 0.0;

    /* Compute half of length and point to the finest stage [half .. len - 1] */
    half = len >> 1U;
    wRe = tw->re + half;
    wIm = tw->im + half;

    /* Set trivial values for angle $\theta = 0$ */
    wRe[0U] = 1.0;
    wIm[0U] = 0.0;

    if (half > 1U) {
        q = half >> 1U;
        /* Set trivial values for angle $\theta = -\pi / 2$ */
        wRe[q] = 0.0;
        wIm[q] = -1.0;

        if (half > 2U) {
            oct = q >> 1U;
            /* Set trivial values for angles $\theta = -\pi / 4$ and $\theta = -3 \cdot \pi / 4$ */
            wRe[oct] = RBD_SQRT1_2;
            wIm[oct] = -RBD_SQRT1_2;
            wRe[q + oct] = -RBD_SQRT1_2;
            wIm[q + oct] = -RBD_SQRT1_2;

            if (half > 4U) {
                vNdDTheta = svdup_f64(RBD_TWO_PI * (1.0 / (double)len));
                vNdStep = svdup_f64((double)vl);
                vNdAngle = svcvt_f64_u64_x(svptrue_b64(), svindex_u64(1ULL, 1ULL));
                vNdNegIdx = svindex_s64(0LL, -1LL);

                for (ii = 1U; ii < oct; ii += vl) {
                    pg = svwhilelt_b64(ii, oct);
                    rbdFftSinCosVNdSve(pg, svmul_f64_x(pg, vNdAngle, vNdDTheta), &vNdSin, &vNdCos);
                    vNdNegCos = svneg_f64_x(pg, vNdCos);
                    vNdNegSin = svneg_f64_x(pg, vNdSin);

                    /* Octant 0: $\alpha = -\phi$ */
                    svst1_f64(pg, &wRe[ii], vNdCos);
                    svst1_f64(pg, &wIm[ii], vNdNegSin);

                    /* Octant 1: $\alpha = -(\pi / 2 - \phi)$ (descending indices q - ii - k) */
                    svst1_scatter_s64index_f64(pg, &wRe[q - ii], vNdNegIdx, vNdSin);
                    svst1_scatter_s64index_f64(pg, &wIm[q - ii], vNdNegIdx, vNdNegCos);

                    /* Octant 2: $\alpha = -(\pi / 2 + \phi)$ */
                    svst1_f64(pg, &wRe[q + ii], vNdNegSin);
                    svst1_f64(pg, &wIm[q + ii], vNdNegCos);

                    /* Octant 3: $\alpha = -(\pi - \phi)$ (descending indices half - ii - k) */
                    svst1_scatter_s64index_f64(pg, &wRe[half - ii], vNdNegIdx, vNdNegCos);
                    svst1_scatter_s64index_f64(pg, &wIm[half - ii], vNdNegIdx, vNdNegSin);

                    vNdAngle = svadd_f64_x(pg, vNdAngle, vNdStep);
                }
            }
        }
    }

    /**
     * Populate coarser stages top-down by decimation-by-2:
     * stage $s$ at $[s .. 2 \cdot s - 1]$ takes the even-indexed twiddles of stage $2 \cdot s$
     */
    for (stage = half >> 1U; stage >= 1U; stage >>= 1U) {
        srcRe = tw->re + (stage << 1U);
        srcIm = tw->im + (stage << 1U);
        dstRe = tw->re + stage;
        dstIm = tw->im + stage;
        for (ii = 0U; ii < stage; ii += vl) {
            pg = svwhilelt_b64(ii, stage);
            svst1_f64(pg, &dstRe[ii], svget2_f64(svld2_f64(pg, &srcRe[ii << 1U]), 0));
            svst1_f64(pg, &dstIm[ii], svget2_f64(svld2_f64(pg, &srcIm[ii << 1U]), 0));
        }
    }
}

/**
 * rbdFftVNdSve
 *
 * Compute the FFT/IFFT over a curve with AArch64 SVE (vector-length agnostic)
 *
 * Input:
 *      struct rbdComplexCurve *in
 *      const struct rbdComplexCurve *tw
 *      const unsigned char inverse
 *
 * Output:
 *      struct rbdComplexCurve *out
 *
 * Description:
 *  This function computes the Fast Fourier Transform (FFT) or Inverse Fast Fourier
 *  Transform (IFFT) using a Structure-of-Arrays (SoA) over a curve using the
 *  iterative Radix-4/Radix-2 Cooley-Tukey algorithm exploiting AArch64 SVE.
 *  It uses the Decimation-In-Time (DIT) formulation: Phase 1 performs 2x2 tiled
 *  bit-reversal permutation, followed by L2-blocked fused Stage 1 + Stage 2 via
 *  4-way de-interleaving (svld4/svst4) and FMA-fused Radix-4/Radix-2 butterfly
 *  stages using stage-contiguous twiddles.
 *  NOTE: Never invoke this function directly, but always use the rbdFft function call
 *
 * Parameters:
 *      in: the input complex curve over which the FFT/IFFT is computed
 *      out: the output complex curve filled with the computed FFT/IFFT. If it is
 *                      equal to in, then the FFT/IFFT is computed in-place
 *      tw: the complex curve of length >= len containing the stage-contiguous forward
 *                      twiddle factors: for each stage half = 1, 2, 4, ..., len / 2,
 *                      tw[half + k] holds:
 *                      $re[half + k] = \cos(-2 \cdot \pi \cdot k / (2 \cdot half))$
 *                      $im[half + k] = \sin(-2 \cdot \pi \cdot k / (2 \cdot half))$
 *                      for $0 \leq k < half$
 *      inverse: 0 if the FFT has to be computed, 1 if the IFFT has to be computed
 */
HIDDEN FUNCTION_TARGET("+sve") void rbdFftVNdSve(struct rbdComplexCurve *in, struct rbdComplexCurve *out,
        const struct rbdComplexCurve *tw, const unsigned char inverse)
{
    unsigned int n;
    unsigned int halfN;
    unsigned int q;
    unsigned int c;
    unsigned int revC;
    unsigned int bit;
    unsigned int ii;
    unsigned int qq;
    unsigned int offset;
    unsigned int blk;
    unsigned int blkSize;
    unsigned int blkEnd;
    unsigned int numQuads;
    unsigned int half;
    unsigned int vl;
    double s1dUr;
    double s1dUi;
    double s1dVr;
    double s1dVi;
    svbool_t pg;
    svbool_t pg2;
    svfloat64x4_t vNdRe4;
    svfloat64x4_t vNdIm4;
    svfloat64_t vNdR0;
    svfloat64_t vNdR1;
    svfloat64_t vNdR2;
    svfloat64_t vNdR3;
    svfloat64_t vNdI0;
    svfloat64_t vNdI1;
    svfloat64_t vNdI2;
    svfloat64_t vNdI3;
    svfloat64_t vNdA0r;
    svfloat64_t vNdA1r;
    svfloat64_t vNdA2r;
    svfloat64_t vNdA3r;
    svfloat64_t vNdA0i;
    svfloat64_t vNdA1i;
    svfloat64_t vNdA2i;
    svfloat64_t vNdA3i;
    svfloat64_t vNdInvN;

    /* Set CPU affinity */
    setAArch64ThreadAffinitySve(0U);

    n = in->len;
    vl = (unsigned int)svcntd();

    if (n == 2U) {
        /* Stage 1 (half = 1, len = 2): sole twiddle factor is $W_2^0 = 1$ */
        s1dUr = in->re[0U];
        s1dUi = in->im[0U];
        s1dVr = in->re[1U];
        s1dVi = in->im[1U];
        out->re[0U] = s1dUr + s1dVr;
        out->im[0U] = s1dUi + s1dVi;
        out->re[1U] = s1dUr - s1dVr;
        out->im[1U] = s1dUi - s1dVi;
    }
    else {
        /**
         * Phase 1: 2x2 blocked SIMD bit-reversal permutation
         * Splitting each log2(n)-bit index as (a | c | d) with 1-bit MSB a and 1-bit LSB d,
         * bitrev(a | c | d) = (d | bitrev(c) | a) maps 2x2 tiles cleanly with SV_VL2.
         */
        pg2 = svptrue_pat_b64(SV_VL2);
        halfN = n >> 1U;
        q = n >> 2U;
        if ((in->re == out->re) && (in->im == out->im)) {
            /* In-place: c = 0 is always palindromic (rev(0) = 0) */
            rbdFftBitRevTileV2dSve(pg2, out->re, out->re, halfN, 0U, 0U);
            rbdFftBitRevTileV2dSve(pg2, out->im, out->im, halfN, 0U, 0U);
            for (c = 1U, revC = 0U; c < q; ++c) {
                /* Advance bit-reversed middle index revC over log2(q) bits */
                bit = q >> 1U;
                while (revC & bit) {
                    revC ^= bit;
                    bit >>= 1U;
                }
                revC ^= bit;

                if (c < revC) {
                    rbdFftBitRevPairV2dSve(pg2, out->re, halfN, c << 1U, revC << 1U);
                    rbdFftBitRevPairV2dSve(pg2, out->im, halfN, c << 1U, revC << 1U);
                }
                else if (c == revC) {
                    rbdFftBitRevTileV2dSve(pg2, out->re, out->re, halfN, c << 1U, c << 1U);
                    rbdFftBitRevTileV2dSve(pg2, out->im, out->im, halfN, c << 1U, c << 1U);
                }
            }
        }
        else {
            /* Out-of-place: write every transposed 2x2 tile directly to out */
            rbdFftBitRevTileV2dSve(pg2, in->re, out->re, halfN, 0U, 0U);
            rbdFftBitRevTileV2dSve(pg2, in->im, out->im, halfN, 0U, 0U);
            for (c = 1U, revC = 0U; c < q; ++c) {
                bit = q >> 1U;
                while (revC & bit) {
                    revC ^= bit;
                    bit >>= 1U;
                }
                revC ^= bit;

                rbdFftBitRevTileV2dSve(pg2, in->re, out->re, halfN, c << 1U, revC << 1U);
                rbdFftBitRevTileV2dSve(pg2, in->im, out->im, halfN, c << 1U, revC << 1U);
            }
        }

        /* Phase 2 (L2-blocking): fused Stage 1+2 + Radix-4/Radix-2 stages inside each blkSize window */
        blkSize = (n < RBD_FFT_BLOCK_SIZE) ? n : RBD_FFT_BLOCK_SIZE;
        numQuads = blkSize >> 2U;
        for (blk = 0U; blk < n; blk += blkSize) {
            blkEnd = blk + blkSize;

            /* Fused Stage 1 (half = 1) + Stage 2 (half = 2) at full 4*vl width via svld4/svst4 */
            if (inverse == 0U) {
                for (qq = 0U; qq < numQuads; qq += vl) {
                    pg = svwhilelt_b64(qq, numQuads);
                    offset = blk + (qq << 2U);
                    vNdRe4 = svld4_f64(pg, &out->re[offset]);
                    vNdIm4 = svld4_f64(pg, &out->im[offset]);

                    vNdR0 = svget4_f64(vNdRe4, 0);
                    vNdR1 = svget4_f64(vNdRe4, 1);
                    vNdR2 = svget4_f64(vNdRe4, 2);
                    vNdR3 = svget4_f64(vNdRe4, 3);
                    vNdI0 = svget4_f64(vNdIm4, 0);
                    vNdI1 = svget4_f64(vNdIm4, 1);
                    vNdI2 = svget4_f64(vNdIm4, 2);
                    vNdI3 = svget4_f64(vNdIm4, 3);

                    /* Stage 1 (half = 1, W_2^0 = 1) */
                    vNdA0r = svadd_f64_x(pg, vNdR0, vNdR1);
                    vNdA1r = svsub_f64_x(pg, vNdR0, vNdR1);
                    vNdA2r = svadd_f64_x(pg, vNdR2, vNdR3);
                    vNdA3r = svsub_f64_x(pg, vNdR2, vNdR3);
                    vNdA0i = svadd_f64_x(pg, vNdI0, vNdI1);
                    vNdA1i = svsub_f64_x(pg, vNdI0, vNdI1);
                    vNdA2i = svadd_f64_x(pg, vNdI2, vNdI3);
                    vNdA3i = svsub_f64_x(pg, vNdI2, vNdI3);

                    /* Stage 2 forward (half = 2, W_4^1 = -i -> (-i)*a3 = (+a3i, -a3r)) */
                    vNdRe4 = svcreate4_f64(
                            svadd_f64_x(pg, vNdA0r, vNdA2r),
                            svadd_f64_x(pg, vNdA1r, vNdA3i),
                            svsub_f64_x(pg, vNdA0r, vNdA2r),
                            svsub_f64_x(pg, vNdA1r, vNdA3i));
                    vNdIm4 = svcreate4_f64(
                            svadd_f64_x(pg, vNdA0i, vNdA2i),
                            svsub_f64_x(pg, vNdA1i, vNdA3r),
                            svsub_f64_x(pg, vNdA0i, vNdA2i),
                            svadd_f64_x(pg, vNdA1i, vNdA3r));

                    svst4_f64(pg, &out->re[offset], vNdRe4);
                    svst4_f64(pg, &out->im[offset], vNdIm4);
                }
            }
            else {
                for (qq = 0U; qq < numQuads; qq += vl) {
                    pg = svwhilelt_b64(qq, numQuads);
                    offset = blk + (qq << 2U);
                    vNdRe4 = svld4_f64(pg, &out->re[offset]);
                    vNdIm4 = svld4_f64(pg, &out->im[offset]);

                    vNdR0 = svget4_f64(vNdRe4, 0);
                    vNdR1 = svget4_f64(vNdRe4, 1);
                    vNdR2 = svget4_f64(vNdRe4, 2);
                    vNdR3 = svget4_f64(vNdRe4, 3);
                    vNdI0 = svget4_f64(vNdIm4, 0);
                    vNdI1 = svget4_f64(vNdIm4, 1);
                    vNdI2 = svget4_f64(vNdIm4, 2);
                    vNdI3 = svget4_f64(vNdIm4, 3);

                    /* Stage 1 (half = 1, W_2^0 = 1) */
                    vNdA0r = svadd_f64_x(pg, vNdR0, vNdR1);
                    vNdA1r = svsub_f64_x(pg, vNdR0, vNdR1);
                    vNdA2r = svadd_f64_x(pg, vNdR2, vNdR3);
                    vNdA3r = svsub_f64_x(pg, vNdR2, vNdR3);
                    vNdA0i = svadd_f64_x(pg, vNdI0, vNdI1);
                    vNdA1i = svsub_f64_x(pg, vNdI0, vNdI1);
                    vNdA2i = svadd_f64_x(pg, vNdI2, vNdI3);
                    vNdA3i = svsub_f64_x(pg, vNdI2, vNdI3);

                    /* Stage 2 inverse (half = 2, W_4^1 = +i -> (+i)*a3 = (-a3i, +a3r)) */
                    vNdRe4 = svcreate4_f64(
                            svadd_f64_x(pg, vNdA0r, vNdA2r),
                            svsub_f64_x(pg, vNdA1r, vNdA3i),
                            svsub_f64_x(pg, vNdA0r, vNdA2r),
                            svadd_f64_x(pg, vNdA1r, vNdA3i));
                    vNdIm4 = svcreate4_f64(
                            svadd_f64_x(pg, vNdA0i, vNdA2i),
                            svadd_f64_x(pg, vNdA1i, vNdA3r),
                            svsub_f64_x(pg, vNdA0i, vNdA2i),
                            svsub_f64_x(pg, vNdA1i, vNdA3r));

                    svst4_f64(pg, &out->re[offset], vNdRe4);
                    svst4_f64(pg, &out->im[offset], vNdIm4);
                }
            }

            /* Fused Radix-4 stages inside the L2 block */
            for (half = 4U; half < (blkSize >> 1U); half <<= 2U) {
                rbdFftRadix4StageVNdSve(out->re, out->im, tw, blk, blkEnd, half, inverse, vl);
            }
            /* Remaining single Radix-2 stage inside the L2 block (if odd stage count) */
            if (half < blkSize) {
                rbdFftRadix2StageVNdSve(out->re, out->im, tw, blk, blkEnd, half, inverse, vl);
            }
        }

        /* Outer stages (half >= blkSize): Radix-4 halves L3/RAM passes */
        for (half = blkSize; half < (n >> 1U); half <<= 2U) {
            rbdFftRadix4StageVNdSve(out->re, out->im, tw, 0U, n, half, inverse, vl);
        }
        /* Final Radix-2 stage (if odd number of outer stages) */
        if (half < n) {
            rbdFftRadix2StageVNdSve(out->re, out->im, tw, 0U, n, half, inverse, vl);
        }
    }

    /**
     * Phase 3: Final normalization for the inverse FFT
     * Applying $1/n$ once at the end avoids log2(n) intermediate scalings by 0.5,
     * cutting memory passes and minimizing rounding error accumulation
     */
    if (inverse != 0U) {
        vNdInvN = svdup_f64(1.0 / (double)n);
        for (ii = 0U; ii < n; ii += vl) {
            pg = svwhilelt_b64(ii, n);
            svst1_f64(pg, &out->re[ii], svmul_f64_x(pg, svld1_f64(pg, &out->re[ii]), vNdInvN));
            svst1_f64(pg, &out->im[ii], svmul_f64_x(pg, svld1_f64(pg, &out->im[ii]), vNdInvN));
        }
    }
}

#endif /* !defined(COMPILER_VS) */
#endif /* defined(ARCH_AARCH64) && (CPU_ENABLE_SIMD != 0) */
