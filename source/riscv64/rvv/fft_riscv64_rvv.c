/*
 *  Component: fft_riscv64_rvv.c
 *  Fast Fourier Transform for RBD management - Optimized using RISC-V 64bit RVV instruction set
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

#if defined(ARCH_RISCV64) && (CPU_ENABLE_SIMD != 0)
#include "../rbd_internal_riscv64.h"
#include "../fft_riscv64.h"


/**
 * rbdFftSinCosVNdRvv
 *
 * Compute sin(x) and cos(x) simultaneously for x in [0, pi/4] with RISC-V 64bit RVV
 *
 * Input:
 *      vfloat64m1_t vNdX
 *      size_t vl
 *
 * Output:
 *      vfloat64m1_t *vNdSinOut
 *      vfloat64m1_t *vNdCosOut
 *
 * Description:
 *  Evaluates degree-15 Taylor polynomial for sin(x) and degree-16 Taylor polynomial
 *  for cos(x) in FMA-fused Horner form on [0, pi/4] (no range reduction needed, accuracy <= 1 ULP)
 *
 * Parameters:
 *      vNdX: vector of angles in [0, pi/4]
 *      vNdSinOut: pointer to output vector receiving sin(vNdX)
 *      vNdCosOut: pointer to output vector receiving cos(vNdX)
 *      vl: active vector length
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("arch=+v") void rbdFftSinCosVNdRvv(
        vfloat64m1_t vNdX,
        vfloat64m1_t *vNdSinOut,
        vfloat64m1_t *vNdCosOut,
        size_t vl)
{
    vfloat64m1_t vNdX2;
    vfloat64m1_t vNdX3;
    vfloat64m1_t vNdX4;
    vfloat64m1_t vNdSinPoly;
    vfloat64m1_t vNdCosPoly;

    vNdX2 = __riscv_vfmul_vv_f64m1(vNdX, vNdX, vl);
    vNdX3 = __riscv_vfmul_vv_f64m1(vNdX2, vNdX, vl);
    vNdX4 = __riscv_vfmul_vv_f64m1(vNdX2, vNdX2, vl);

    /* $\sin(x) = x + x^3 \cdot P_{sin}(x^2)$ on $[0, \pi / 4]$ */
    vNdSinPoly = __riscv_vfmv_v_f_f64m1(RBD_SIN_C15, vl);
    vNdSinPoly = __riscv_vfmacc_vv_f64m1(__riscv_vfmv_v_f_f64m1(RBD_SIN_C13, vl), vNdSinPoly, vNdX2, vl);
    vNdSinPoly = __riscv_vfmacc_vv_f64m1(__riscv_vfmv_v_f_f64m1(RBD_SIN_C11, vl), vNdSinPoly, vNdX2, vl);
    vNdSinPoly = __riscv_vfmacc_vv_f64m1(__riscv_vfmv_v_f_f64m1(RBD_SIN_C9,  vl), vNdSinPoly, vNdX2, vl);
    vNdSinPoly = __riscv_vfmacc_vv_f64m1(__riscv_vfmv_v_f_f64m1(RBD_SIN_C7,  vl), vNdSinPoly, vNdX2, vl);
    vNdSinPoly = __riscv_vfmacc_vv_f64m1(__riscv_vfmv_v_f_f64m1(RBD_SIN_C5,  vl), vNdSinPoly, vNdX2, vl);
    vNdSinPoly = __riscv_vfmacc_vv_f64m1(__riscv_vfmv_v_f_f64m1(RBD_SIN_C3,  vl), vNdSinPoly, vNdX2, vl);
    *vNdSinOut = __riscv_vfmacc_vv_f64m1(vNdX, vNdX3, vNdSinPoly, vl);

    /* $\cos(x) = 1 - 0.5 \cdot x^2 + x^4 \cdot P_{cos}(x^2)$ on $[0, \pi / 4]$ */
    vNdCosPoly = __riscv_vfmv_v_f_f64m1(RBD_COS_C16, vl);
    vNdCosPoly = __riscv_vfmacc_vv_f64m1(__riscv_vfmv_v_f_f64m1(RBD_COS_C14, vl), vNdCosPoly, vNdX2, vl);
    vNdCosPoly = __riscv_vfmacc_vv_f64m1(__riscv_vfmv_v_f_f64m1(RBD_COS_C12, vl), vNdCosPoly, vNdX2, vl);
    vNdCosPoly = __riscv_vfmacc_vv_f64m1(__riscv_vfmv_v_f_f64m1(RBD_COS_C10, vl), vNdCosPoly, vNdX2, vl);
    vNdCosPoly = __riscv_vfmacc_vv_f64m1(__riscv_vfmv_v_f_f64m1(RBD_COS_C8,  vl), vNdCosPoly, vNdX2, vl);
    vNdCosPoly = __riscv_vfmacc_vv_f64m1(__riscv_vfmv_v_f_f64m1(RBD_COS_C6,  vl), vNdCosPoly, vNdX2, vl);
    vNdCosPoly = __riscv_vfmacc_vv_f64m1(__riscv_vfmv_v_f_f64m1(RBD_COS_C4,  vl), vNdCosPoly, vNdX2, vl);
    vNdX2 = __riscv_vfnmsac_vf_f64m1(__riscv_vfmv_v_f_f64m1(1.0, vl), 0.5, vNdX2, vl);
    *vNdCosOut = __riscv_vfmacc_vv_f64m1(vNdX2, vNdX4, vNdCosPoly, vl);
}

/**
 * rbdFftBitRevTileV2dRvv
 *
 * Perform 2x2 bit-reversal transpose on a single 2x2 tile with RISC-V 64bit RVV
 *
 * Input:
 *      const double *inArr
 *      unsigned int halfN
 *      unsigned int srcOff
 *      unsigned int dstOff
 *
 * Output:
 *      double *outArr
 *
 * Description:
 *  Uses strided 2-element loads (stride halfN) to gather [x[srcOff], x[halfN+srcOff]]
 *  and [x[srcOff+1], x[halfN+srcOff+1]] directly in transposed order and stores them
 *  contiguously to outArr[dstOff..dstOff+1] and outArr[halfN+dstOff..halfN+dstOff+1].
 *  Safe for in-place palindromic tiles (inArr == outArr and srcOff == dstOff).
 *
 * Parameters:
 *      inArr: source array (real or imaginary lane)
 *      outArr: destination array (real or imaginary lane)
 *      halfN: half of FFT length (n / 2)
 *      srcOff: source offset (2 * c)
 *      dstOff: destination offset (2 * rev(c))
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("arch=+v") void rbdFftBitRevTileV2dRvv(
        const double *inArr,
        double *outArr,
        unsigned int halfN,
        unsigned int srcOff,
        unsigned int dstOff)
{
    ptrdiff_t halfStride;
    vfloat64m1_t vNdA0;
    vfloat64m1_t vNdA1;

    halfStride = (ptrdiff_t)((size_t)halfN * sizeof(double));
    vNdA0 = __riscv_vlse64_v_f64m1(&inArr[srcOff],      halfStride, 2UL);
    vNdA1 = __riscv_vlse64_v_f64m1(&inArr[srcOff + 1U], halfStride, 2UL);
    __riscv_vse64_v_f64m1(&outArr[dstOff],         vNdA0, 2UL);
    __riscv_vse64_v_f64m1(&outArr[halfN + dstOff], vNdA1, 2UL);
}

/**
 * rbdFftBitRevPairV2dRvv
 *
 * Perform in-place 2x2 bit-reversal transpose on a symmetric pair of 2x2 tiles
 * (offA <-> offB) with RISC-V 64bit RVV
 *
 * Input:
 *      unsigned int halfN
 *      unsigned int offA
 *      unsigned int offB
 *
 * Output:
 *      double *arr
 *
 * Description:
 *  Loads both 2x2 tiles at offA and offB in transposed order via strided loads before
 *  storing, performing in-place bit-reversal exchange without aliasing.
 *
 * Parameters:
 *      arr: in-place array (real or imaginary lane)
 *      halfN: half of FFT length (n / 2)
 *      offA: first tile offset (2 * c)
 *      offB: mirror tile offset (2 * rev(c))
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("arch=+v") void rbdFftBitRevPairV2dRvv(
        double *arr,
        unsigned int halfN,
        unsigned int offA,
        unsigned int offB)
{
    ptrdiff_t halfStride;
    vfloat64m1_t vNdA0;
    vfloat64m1_t vNdA1;
    vfloat64m1_t vNdB0;
    vfloat64m1_t vNdB1;

    halfStride = (ptrdiff_t)((size_t)halfN * sizeof(double));
    vNdA0 = __riscv_vlse64_v_f64m1(&arr[offA],      halfStride, 2UL);
    vNdA1 = __riscv_vlse64_v_f64m1(&arr[offA + 1U], halfStride, 2UL);
    vNdB0 = __riscv_vlse64_v_f64m1(&arr[offB],      halfStride, 2UL);
    vNdB1 = __riscv_vlse64_v_f64m1(&arr[offB + 1U], halfStride, 2UL);

    __riscv_vse64_v_f64m1(&arr[offB],         vNdA0, 2UL);
    __riscv_vse64_v_f64m1(&arr[halfN + offB], vNdA1, 2UL);
    __riscv_vse64_v_f64m1(&arr[offA],         vNdB0, 2UL);
    __riscv_vse64_v_f64m1(&arr[halfN + offA], vNdB1, 2UL);
}

/**
 * rbdFftRadix2StageVNdRvv
 *
 * Execute a single Radix-2 butterfly stage of half-length half over [start, end)
 * with RISC-V 64bit RVV (vector-length agnostic)
 *
 * Input:
 *      const struct rbdComplexCurve *tw
 *      unsigned int start
 *      unsigned int end
 *      unsigned int half
 *      unsigned char inverse
 *
 * Output:
 *      double *re
 *      double *im
 *
 * Description:
 *  Merges pairs of length-half sub-DFTs into length-(2*half) DFTs across [start, end)
 *  using stage-contiguous twiddles tw[half .. 2*half - 1]. Uses dynamic vsetvl for
 *  arbitrary RVV vector lengths (including half < VLEN/64) and splits forward vs inverse
 *  so twiddle conjugation is absorbed into vfmacc/vfnmsac.
 *
 * Parameters:
 *      re: real part array
 *      im: imaginary part array
 *      tw: stage-contiguous forward twiddle LUT
 *      start: start index (multiple of 2 * half)
 *      end: end index (multiple of 2 * half)
 *      half: butterfly half-length
 *      inverse: 0 for forward FFT, non-zero for inverse FFT
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("arch=+v") void rbdFftRadix2StageVNdRvv(
        double *re,
        double *im,
        const struct rbdComplexCurve *tw,
        unsigned int start,
        unsigned int end,
        unsigned int half,
        unsigned char inverse)
{
    unsigned int len;
    unsigned int ii;
    unsigned int jj;
    size_t vl;
    double *uRe;
    double *uIm;
    double *vRe;
    double *vIm;
    const double *wRe;
    const double *wIm;
    vfloat64m1_t vNdWr;
    vfloat64m1_t vNdWi;
    vfloat64m1_t vNdVr;
    vfloat64m1_t vNdVi;
    vfloat64m1_t vNdUr;
    vfloat64m1_t vNdUi;
    vfloat64m1_t vNdTr;
    vfloat64m1_t vNdTi;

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
            for (jj = 0U; jj < half; jj += (unsigned int)vl) {
                vl = __riscv_vsetvl_e64m1(half - jj);
                vNdWr = __riscv_vle64_v_f64m1(&wRe[jj], vl);
                vNdWi = __riscv_vle64_v_f64m1(&wIm[jj], vl);
                vNdVr = __riscv_vle64_v_f64m1(&vRe[jj], vl);
                vNdVi = __riscv_vle64_v_f64m1(&vIm[jj], vl);

                /* Complex multiply with FMA: $t = w \cdot v$ */
                vNdTr = __riscv_vfnmsac_vv_f64m1(__riscv_vfmul_vv_f64m1(vNdVr, vNdWr, vl), vNdVi, vNdWi, vl);
                vNdTi = __riscv_vfmacc_vv_f64m1(__riscv_vfmul_vv_f64m1(vNdVi, vNdWr, vl), vNdVr, vNdWi, vl);

                vNdUr = __riscv_vle64_v_f64m1(&uRe[jj], vl);
                vNdUi = __riscv_vle64_v_f64m1(&uIm[jj], vl);

                __riscv_vse64_v_f64m1(&uRe[jj], __riscv_vfadd_vv_f64m1(vNdUr, vNdTr, vl), vl);
                __riscv_vse64_v_f64m1(&uIm[jj], __riscv_vfadd_vv_f64m1(vNdUi, vNdTi, vl), vl);
                __riscv_vse64_v_f64m1(&vRe[jj], __riscv_vfsub_vv_f64m1(vNdUr, vNdTr, vl), vl);
                __riscv_vse64_v_f64m1(&vIm[jj], __riscv_vfsub_vv_f64m1(vNdUi, vNdTi, vl), vl);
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
            for (jj = 0U; jj < half; jj += (unsigned int)vl) {
                vl = __riscv_vsetvl_e64m1(half - jj);
                vNdWr = __riscv_vle64_v_f64m1(&wRe[jj], vl);
                vNdWi = __riscv_vle64_v_f64m1(&wIm[jj], vl);
                vNdVr = __riscv_vle64_v_f64m1(&vRe[jj], vl);
                vNdVi = __riscv_vle64_v_f64m1(&vIm[jj], vl);

                /* Complex multiply with FMA: $t = \bar{w} \cdot v$ */
                vNdTr = __riscv_vfmacc_vv_f64m1(__riscv_vfmul_vv_f64m1(vNdVr, vNdWr, vl), vNdVi, vNdWi, vl);
                vNdTi = __riscv_vfnmsac_vv_f64m1(__riscv_vfmul_vv_f64m1(vNdVi, vNdWr, vl), vNdVr, vNdWi, vl);

                vNdUr = __riscv_vle64_v_f64m1(&uRe[jj], vl);
                vNdUi = __riscv_vle64_v_f64m1(&uIm[jj], vl);

                __riscv_vse64_v_f64m1(&uRe[jj], __riscv_vfadd_vv_f64m1(vNdUr, vNdTr, vl), vl);
                __riscv_vse64_v_f64m1(&uIm[jj], __riscv_vfadd_vv_f64m1(vNdUi, vNdTi, vl), vl);
                __riscv_vse64_v_f64m1(&vRe[jj], __riscv_vfsub_vv_f64m1(vNdUr, vNdTr, vl), vl);
                __riscv_vse64_v_f64m1(&vIm[jj], __riscv_vfsub_vv_f64m1(vNdUi, vNdTi, vl), vl);
            }
        }
    }
}

/**
 * rbdFftRadix4StageVNdRvv
 *
 * Execute two fused Radix-2 butterfly stages (half and 2 * half) as a single
 * Radix-4 pass over [start, end) with RISC-V 64bit RVV (vector-length agnostic)
 *
 * Input:
 *      const struct rbdComplexCurve *tw
 *      unsigned int start
 *      unsigned int end
 *      unsigned int half
 *      unsigned char inverse
 *
 * Output:
 *      double *re
 *      double *im
 *
 * Description:
 *  Fuses stage half (twiddles tw[half + jj]) and stage 2*half (twiddles tw[2*half + jj],
 *  exploiting W_{4*half}^{jj + half} = -/+ i * W_{4*half}^{jj}) in RVV registers using
 *  FMA instructions to halve memory traffic without modifying the stage-contiguous twiddle LUT.
 *  Uses dynamic vsetvl so arbitrary RVV vector lengths and half < VLEN/64 are handled natively.
 *
 * Parameters:
 *      re: real part array
 *      im: imaginary part array
 *      tw: stage-contiguous forward twiddle LUT
 *      start: start index (multiple of 4 * half)
 *      end: end index (multiple of 4 * half)
 *      half: first-stage butterfly half-length
 *      inverse: 0 for forward FFT, non-zero for inverse FFT
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("arch=+v") void rbdFftRadix4StageVNdRvv(
        double *re,
        double *im,
        const struct rbdComplexCurve *tw,
        unsigned int start,
        unsigned int end,
        unsigned int half,
        unsigned char inverse)
{
    unsigned int len4;
    unsigned int ii;
    unsigned int jj;
    size_t vl;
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
    vfloat64m1_t vNdW1r;
    vfloat64m1_t vNdW1i;
    vfloat64m1_t vNdW2r;
    vfloat64m1_t vNdW2i;
    vfloat64m1_t vNdR0;
    vfloat64m1_t vNdI0;
    vfloat64m1_t vNdR1;
    vfloat64m1_t vNdI1;
    vfloat64m1_t vNdR2;
    vfloat64m1_t vNdI2;
    vfloat64m1_t vNdR3;
    vfloat64m1_t vNdI3;
    vfloat64m1_t vNdA0r;
    vfloat64m1_t vNdA0i;
    vfloat64m1_t vNdA1r;
    vfloat64m1_t vNdA1i;
    vfloat64m1_t vNdA2r;
    vfloat64m1_t vNdA2i;
    vfloat64m1_t vNdA3r;
    vfloat64m1_t vNdA3i;
    vfloat64m1_t vNdT1r;
    vfloat64m1_t vNdT1i;
    vfloat64m1_t vNdT2r;
    vfloat64m1_t vNdT2i;
    vfloat64m1_t vNdT3r;
    vfloat64m1_t vNdT3i;
    vfloat64m1_t vNdP3r;
    vfloat64m1_t vNdP3i;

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

            for (jj = 0U; jj < half; jj += (unsigned int)vl) {
                vl = __riscv_vsetvl_e64m1(half - jj);
                vNdW1r = __riscv_vle64_v_f64m1(&w1Re[jj], vl);
                vNdW1i = __riscv_vle64_v_f64m1(&w1Im[jj], vl);

                /* Stage half on (x0, x1) */
                vNdR1 = __riscv_vle64_v_f64m1(&x1Re[jj], vl);
                vNdI1 = __riscv_vle64_v_f64m1(&x1Im[jj], vl);
                vNdT1r = __riscv_vfnmsac_vv_f64m1(__riscv_vfmul_vv_f64m1(vNdR1, vNdW1r, vl), vNdI1, vNdW1i, vl);
                vNdT1i = __riscv_vfmacc_vv_f64m1(__riscv_vfmul_vv_f64m1(vNdI1, vNdW1r, vl), vNdR1, vNdW1i, vl);
                vNdR0 = __riscv_vle64_v_f64m1(&x0Re[jj], vl);
                vNdI0 = __riscv_vle64_v_f64m1(&x0Im[jj], vl);
                vNdA0r = __riscv_vfadd_vv_f64m1(vNdR0, vNdT1r, vl);
                vNdA0i = __riscv_vfadd_vv_f64m1(vNdI0, vNdT1i, vl);
                vNdA1r = __riscv_vfsub_vv_f64m1(vNdR0, vNdT1r, vl);
                vNdA1i = __riscv_vfsub_vv_f64m1(vNdI0, vNdT1i, vl);

                /* Stage half on (x2, x3) */
                vNdR3 = __riscv_vle64_v_f64m1(&x3Re[jj], vl);
                vNdI3 = __riscv_vle64_v_f64m1(&x3Im[jj], vl);
                vNdT3r = __riscv_vfnmsac_vv_f64m1(__riscv_vfmul_vv_f64m1(vNdR3, vNdW1r, vl), vNdI3, vNdW1i, vl);
                vNdT3i = __riscv_vfmacc_vv_f64m1(__riscv_vfmul_vv_f64m1(vNdI3, vNdW1r, vl), vNdR3, vNdW1i, vl);
                vNdR2 = __riscv_vle64_v_f64m1(&x2Re[jj], vl);
                vNdI2 = __riscv_vle64_v_f64m1(&x2Im[jj], vl);
                vNdA2r = __riscv_vfadd_vv_f64m1(vNdR2, vNdT3r, vl);
                vNdA2i = __riscv_vfadd_vv_f64m1(vNdI2, vNdT3i, vl);
                vNdA3r = __riscv_vfsub_vv_f64m1(vNdR2, vNdT3r, vl);
                vNdA3i = __riscv_vfsub_vv_f64m1(vNdI2, vNdT3i, vl);

                /* Stage 2*half forward: t2 = w2 * a2, t3 = (-i) * (w2 * a3) */
                vNdW2r = __riscv_vle64_v_f64m1(&w2Re[jj], vl);
                vNdW2i = __riscv_vle64_v_f64m1(&w2Im[jj], vl);
                vNdT2r = __riscv_vfnmsac_vv_f64m1(__riscv_vfmul_vv_f64m1(vNdA2r, vNdW2r, vl), vNdA2i, vNdW2i, vl);
                vNdT2i = __riscv_vfmacc_vv_f64m1(__riscv_vfmul_vv_f64m1(vNdA2i, vNdW2r, vl), vNdA2r, vNdW2i, vl);
                vNdP3r = __riscv_vfnmsac_vv_f64m1(__riscv_vfmul_vv_f64m1(vNdA3r, vNdW2r, vl), vNdA3i, vNdW2i, vl);
                vNdP3i = __riscv_vfmacc_vv_f64m1(__riscv_vfmul_vv_f64m1(vNdA3i, vNdW2r, vl), vNdA3r, vNdW2i, vl);

                __riscv_vse64_v_f64m1(&x0Re[jj], __riscv_vfadd_vv_f64m1(vNdA0r, vNdT2r, vl), vl);
                __riscv_vse64_v_f64m1(&x0Im[jj], __riscv_vfadd_vv_f64m1(vNdA0i, vNdT2i, vl), vl);
                __riscv_vse64_v_f64m1(&x2Re[jj], __riscv_vfsub_vv_f64m1(vNdA0r, vNdT2r, vl), vl);
                __riscv_vse64_v_f64m1(&x2Im[jj], __riscv_vfsub_vv_f64m1(vNdA0i, vNdT2i, vl), vl);
                __riscv_vse64_v_f64m1(&x1Re[jj], __riscv_vfadd_vv_f64m1(vNdA1r, vNdP3i, vl), vl);
                __riscv_vse64_v_f64m1(&x1Im[jj], __riscv_vfsub_vv_f64m1(vNdA1i, vNdP3r, vl), vl);
                __riscv_vse64_v_f64m1(&x3Re[jj], __riscv_vfsub_vv_f64m1(vNdA1r, vNdP3i, vl), vl);
                __riscv_vse64_v_f64m1(&x3Im[jj], __riscv_vfadd_vv_f64m1(vNdA1i, vNdP3r, vl), vl);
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

            for (jj = 0U; jj < half; jj += (unsigned int)vl) {
                vl = __riscv_vsetvl_e64m1(half - jj);
                vNdW1r = __riscv_vle64_v_f64m1(&w1Re[jj], vl);
                vNdW1i = __riscv_vle64_v_f64m1(&w1Im[jj], vl);

                /* Stage half inverse on (x0, x1): conjugate w1 */
                vNdR1 = __riscv_vle64_v_f64m1(&x1Re[jj], vl);
                vNdI1 = __riscv_vle64_v_f64m1(&x1Im[jj], vl);
                vNdT1r = __riscv_vfmacc_vv_f64m1(__riscv_vfmul_vv_f64m1(vNdR1, vNdW1r, vl), vNdI1, vNdW1i, vl);
                vNdT1i = __riscv_vfnmsac_vv_f64m1(__riscv_vfmul_vv_f64m1(vNdI1, vNdW1r, vl), vNdR1, vNdW1i, vl);
                vNdR0 = __riscv_vle64_v_f64m1(&x0Re[jj], vl);
                vNdI0 = __riscv_vle64_v_f64m1(&x0Im[jj], vl);
                vNdA0r = __riscv_vfadd_vv_f64m1(vNdR0, vNdT1r, vl);
                vNdA0i = __riscv_vfadd_vv_f64m1(vNdI0, vNdT1i, vl);
                vNdA1r = __riscv_vfsub_vv_f64m1(vNdR0, vNdT1r, vl);
                vNdA1i = __riscv_vfsub_vv_f64m1(vNdI0, vNdT1i, vl);

                /* Stage half inverse on (x2, x3): conjugate w1 */
                vNdR3 = __riscv_vle64_v_f64m1(&x3Re[jj], vl);
                vNdI3 = __riscv_vle64_v_f64m1(&x3Im[jj], vl);
                vNdT3r = __riscv_vfmacc_vv_f64m1(__riscv_vfmul_vv_f64m1(vNdR3, vNdW1r, vl), vNdI3, vNdW1i, vl);
                vNdT3i = __riscv_vfnmsac_vv_f64m1(__riscv_vfmul_vv_f64m1(vNdI3, vNdW1r, vl), vNdR3, vNdW1i, vl);
                vNdR2 = __riscv_vle64_v_f64m1(&x2Re[jj], vl);
                vNdI2 = __riscv_vle64_v_f64m1(&x2Im[jj], vl);
                vNdA2r = __riscv_vfadd_vv_f64m1(vNdR2, vNdT3r, vl);
                vNdA2i = __riscv_vfadd_vv_f64m1(vNdI2, vNdT3i, vl);
                vNdA3r = __riscv_vfsub_vv_f64m1(vNdR2, vNdT3r, vl);
                vNdA3i = __riscv_vfsub_vv_f64m1(vNdI2, vNdT3i, vl);

                /* Stage 2*half inverse: t2 = conj(w2) * a2, t3 = (+i) * (conj(w2) * a3) */
                vNdW2r = __riscv_vle64_v_f64m1(&w2Re[jj], vl);
                vNdW2i = __riscv_vle64_v_f64m1(&w2Im[jj], vl);
                vNdT2r = __riscv_vfmacc_vv_f64m1(__riscv_vfmul_vv_f64m1(vNdA2r, vNdW2r, vl), vNdA2i, vNdW2i, vl);
                vNdT2i = __riscv_vfnmsac_vv_f64m1(__riscv_vfmul_vv_f64m1(vNdA2i, vNdW2r, vl), vNdA2r, vNdW2i, vl);
                vNdP3r = __riscv_vfmacc_vv_f64m1(__riscv_vfmul_vv_f64m1(vNdA3r, vNdW2r, vl), vNdA3i, vNdW2i, vl);
                vNdP3i = __riscv_vfnmsac_vv_f64m1(__riscv_vfmul_vv_f64m1(vNdA3i, vNdW2r, vl), vNdA3r, vNdW2i, vl);

                __riscv_vse64_v_f64m1(&x0Re[jj], __riscv_vfadd_vv_f64m1(vNdA0r, vNdT2r, vl), vl);
                __riscv_vse64_v_f64m1(&x0Im[jj], __riscv_vfadd_vv_f64m1(vNdA0i, vNdT2i, vl), vl);
                __riscv_vse64_v_f64m1(&x2Re[jj], __riscv_vfsub_vv_f64m1(vNdA0r, vNdT2r, vl), vl);
                __riscv_vse64_v_f64m1(&x2Im[jj], __riscv_vfsub_vv_f64m1(vNdA0i, vNdT2i, vl), vl);
                __riscv_vse64_v_f64m1(&x1Re[jj], __riscv_vfsub_vv_f64m1(vNdA1r, vNdP3i, vl), vl);
                __riscv_vse64_v_f64m1(&x1Im[jj], __riscv_vfadd_vv_f64m1(vNdA1i, vNdP3r, vl), vl);
                __riscv_vse64_v_f64m1(&x3Re[jj], __riscv_vfadd_vv_f64m1(vNdA1r, vNdP3i, vl), vl);
                __riscv_vse64_v_f64m1(&x3Im[jj], __riscv_vfsub_vv_f64m1(vNdA1i, vNdP3r, vl), vl);
            }
        }
    }
}


/**
 * rbdFftTwiddlesVNdRvv
 *
 * Compute the forward twiddle factor LUT for FFT/IFFT with RISC-V 64bit RVV
 *
 * Input:
 *      const unsigned int len
 *
 * Output:
 *      struct rbdComplexCurve *tw
 *
 * Description:
 *  This function computes the forward twiddle factor LUT for the Fast Fourier
 *  Transform (FFT)/Inverse Fast Fourier Transform (IFFT) exploiting RISC-V 64bit RVV,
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
HIDDEN FUNCTION_TARGET("arch=+v") void rbdFftTwiddlesVNdRvv(const unsigned int len, struct rbdComplexCurve *tw)
{
    unsigned int half;
    unsigned int q;
    unsigned int oct;
    unsigned int stage;
    unsigned int ii;
    size_t vl;
    double s1dDTheta;
    double *wRe;
    double *wIm;
    const double *srcRe;
    const double *srcIm;
    double *dstRe;
    double *dstIm;
    vfloat64m1_t vNdAngle;
    vfloat64m1_t vNdCos;
    vfloat64m1_t vNdSin;
    vfloat64m1_t vNdNegCos;
    vfloat64m1_t vNdNegSin;

    /* Set CPU affinity */
    setRiscv64ThreadAffinityRvv(0U);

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
                s1dDTheta = RBD_TWO_PI * (1.0 / (double)len);

                for (ii = 1U; ii < oct; ii += (unsigned int)vl) {
                    vl = __riscv_vsetvl_e64m1(oct - ii);
                    vNdAngle = __riscv_vfcvt_f_xu_v_f64m1(
                            __riscv_vadd_vx_u64m1(__riscv_vid_v_u64m1(vl), (uint64_t)ii, vl), vl);
                    rbdFftSinCosVNdRvv(__riscv_vfmul_vf_f64m1(vNdAngle, s1dDTheta, vl), &vNdSin, &vNdCos, vl);
                    vNdNegCos = __riscv_vfneg_v_f64m1(vNdCos, vl);
                    vNdNegSin = __riscv_vfneg_v_f64m1(vNdSin, vl);

                    /* Octant 0: $\alpha = -\phi$ */
                    __riscv_vse64_v_f64m1(&wRe[ii], vNdCos, vl);
                    __riscv_vse64_v_f64m1(&wIm[ii], vNdNegSin, vl);

                    /* Octant 1: $\alpha = -(\pi / 2 - \phi)$ (negative stride -sizeof(double)) */
                    __riscv_vsse64_v_f64m1(&wRe[q - ii], -(ptrdiff_t)sizeof(double), vNdSin, vl);
                    __riscv_vsse64_v_f64m1(&wIm[q - ii], -(ptrdiff_t)sizeof(double), vNdNegCos, vl);

                    /* Octant 2: $\alpha = -(\pi / 2 + \phi)$ */
                    __riscv_vse64_v_f64m1(&wRe[q + ii], vNdNegSin, vl);
                    __riscv_vse64_v_f64m1(&wIm[q + ii], vNdNegCos, vl);

                    /* Octant 3: $\alpha = -(\pi - \phi)$ (negative stride -sizeof(double)) */
                    __riscv_vsse64_v_f64m1(&wRe[half - ii], -(ptrdiff_t)sizeof(double), vNdNegCos, vl);
                    __riscv_vsse64_v_f64m1(&wIm[half - ii], -(ptrdiff_t)sizeof(double), vNdNegSin, vl);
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
        for (ii = 0U; ii < stage; ii += (unsigned int)vl) {
            vl = __riscv_vsetvl_e64m1(stage - ii);
            __riscv_vse64_v_f64m1(&dstRe[ii], __riscv_vlse64_v_f64m1(&srcRe[ii << 1U], (ptrdiff_t)(2U * sizeof(double)), vl), vl);
            __riscv_vse64_v_f64m1(&dstIm[ii], __riscv_vlse64_v_f64m1(&srcIm[ii << 1U], (ptrdiff_t)(2U * sizeof(double)), vl), vl);
        }
    }
}

/**
 * rbdFftVNdRvv
 *
 * Compute the FFT/IFFT over a curve with RISC-V 64bit RVV (vector-length agnostic)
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
 *  iterative Radix-4/Radix-2 Cooley-Tukey algorithm exploiting RISC-V 64bit RVV.
 *  It uses the Decimation-In-Time (DIT) formulation: Phase 1 performs 2x2 tiled
 *  bit-reversal permutation via strided loads, followed by L2-blocked fused
 *  Stage 1 + Stage 2 via 4-way segmented loads/stores (vlseg4/vsseg4) and FMA-fused
 *  Radix-4/Radix-2 butterfly stages using stage-contiguous twiddles.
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
HIDDEN FUNCTION_TARGET("arch=+v") void rbdFftVNdRvv(struct rbdComplexCurve *in, struct rbdComplexCurve *out,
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
    size_t vl;
    double s1dUr;
    double s1dUi;
    double s1dVr;
    double s1dVi;
    double s1dInvN;
    vfloat64m1x4_t vNdRe4;
    vfloat64m1x4_t vNdIm4;
    vfloat64m1_t vNdR0;
    vfloat64m1_t vNdR1;
    vfloat64m1_t vNdR2;
    vfloat64m1_t vNdR3;
    vfloat64m1_t vNdI0;
    vfloat64m1_t vNdI1;
    vfloat64m1_t vNdI2;
    vfloat64m1_t vNdI3;
    vfloat64m1_t vNdA0r;
    vfloat64m1_t vNdA1r;
    vfloat64m1_t vNdA2r;
    vfloat64m1_t vNdA3r;
    vfloat64m1_t vNdA0i;
    vfloat64m1_t vNdA1i;
    vfloat64m1_t vNdA2i;
    vfloat64m1_t vNdA3i;

    /* Set CPU affinity */
    setRiscv64ThreadAffinityRvv(0U);

    n = in->len;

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
         * bitrev(a | c | d) = (d | bitrev(c) | a) maps 2x2 tiles cleanly via strided loads.
         */
        halfN = n >> 1U;
        q = n >> 2U;
        if ((in->re == out->re) && (in->im == out->im)) {
            /* In-place: c = 0 is always palindromic (rev(0) = 0) */
            rbdFftBitRevTileV2dRvv(out->re, out->re, halfN, 0U, 0U);
            rbdFftBitRevTileV2dRvv(out->im, out->im, halfN, 0U, 0U);
            for (c = 1U, revC = 0U; c < q; ++c) {
                /* Advance bit-reversed middle index revC over log2(q) bits */
                bit = q >> 1U;
                while (revC & bit) {
                    revC ^= bit;
                    bit >>= 1U;
                }
                revC ^= bit;

                if (c < revC) {
                    rbdFftBitRevPairV2dRvv(out->re, halfN, c << 1U, revC << 1U);
                    rbdFftBitRevPairV2dRvv(out->im, halfN, c << 1U, revC << 1U);
                }
                else if (c == revC) {
                    rbdFftBitRevTileV2dRvv(out->re, out->re, halfN, c << 1U, c << 1U);
                    rbdFftBitRevTileV2dRvv(out->im, out->im, halfN, c << 1U, c << 1U);
                }
            }
        }
        else {
            /* Out-of-place: write every transposed 2x2 tile directly to out */
            rbdFftBitRevTileV2dRvv(in->re, out->re, halfN, 0U, 0U);
            rbdFftBitRevTileV2dRvv(in->im, out->im, halfN, 0U, 0U);
            for (c = 1U, revC = 0U; c < q; ++c) {
                bit = q >> 1U;
                while (revC & bit) {
                    revC ^= bit;
                    bit >>= 1U;
                }
                revC ^= bit;

                rbdFftBitRevTileV2dRvv(in->re, out->re, halfN, c << 1U, revC << 1U);
                rbdFftBitRevTileV2dRvv(in->im, out->im, halfN, c << 1U, revC << 1U);
            }
        }

        /* Phase 2 (L2-blocking): fused Stage 1+2 + Radix-4/Radix-2 stages inside each blkSize window */
        blkSize = (n < RBD_FFT_BLOCK_SIZE) ? n : RBD_FFT_BLOCK_SIZE;
        numQuads = blkSize >> 2U;
        for (blk = 0U; blk < n; blk += blkSize) {
            blkEnd = blk + blkSize;

            /* Fused Stage 1 (half = 1) + Stage 2 (half = 2) at full 4*vl width via vlseg4/vsseg4 */
            if (inverse == 0U) {
                for (qq = 0U; qq < numQuads; qq += (unsigned int)vl) {
                    vl = __riscv_vsetvl_e64m1(numQuads - qq);
                    offset = blk + (qq << 2U);
                    vNdRe4 = __riscv_vlseg4e64_v_f64m1x4(&out->re[offset], vl);
                    vNdIm4 = __riscv_vlseg4e64_v_f64m1x4(&out->im[offset], vl);

                    vNdR0 = __riscv_vget_v_f64m1x4_f64m1(vNdRe4, 0);
                    vNdR1 = __riscv_vget_v_f64m1x4_f64m1(vNdRe4, 1);
                    vNdR2 = __riscv_vget_v_f64m1x4_f64m1(vNdRe4, 2);
                    vNdR3 = __riscv_vget_v_f64m1x4_f64m1(vNdRe4, 3);
                    vNdI0 = __riscv_vget_v_f64m1x4_f64m1(vNdIm4, 0);
                    vNdI1 = __riscv_vget_v_f64m1x4_f64m1(vNdIm4, 1);
                    vNdI2 = __riscv_vget_v_f64m1x4_f64m1(vNdIm4, 2);
                    vNdI3 = __riscv_vget_v_f64m1x4_f64m1(vNdIm4, 3);

                    /* Stage 1 (half = 1, W_2^0 = 1) */
                    vNdA0r = __riscv_vfadd_vv_f64m1(vNdR0, vNdR1, vl);
                    vNdA1r = __riscv_vfsub_vv_f64m1(vNdR0, vNdR1, vl);
                    vNdA2r = __riscv_vfadd_vv_f64m1(vNdR2, vNdR3, vl);
                    vNdA3r = __riscv_vfsub_vv_f64m1(vNdR2, vNdR3, vl);
                    vNdA0i = __riscv_vfadd_vv_f64m1(vNdI0, vNdI1, vl);
                    vNdA1i = __riscv_vfsub_vv_f64m1(vNdI0, vNdI1, vl);
                    vNdA2i = __riscv_vfadd_vv_f64m1(vNdI2, vNdI3, vl);
                    vNdA3i = __riscv_vfsub_vv_f64m1(vNdI2, vNdI3, vl);

                    /* Stage 2 forward (half = 2, W_4^1 = -i -> (-i)*a3 = (+a3i, -a3r)) */
                    vNdRe4 = __riscv_vcreate_v_f64m1x4(
                            __riscv_vfadd_vv_f64m1(vNdA0r, vNdA2r, vl),
                            __riscv_vfadd_vv_f64m1(vNdA1r, vNdA3i, vl),
                            __riscv_vfsub_vv_f64m1(vNdA0r, vNdA2r, vl),
                            __riscv_vfsub_vv_f64m1(vNdA1r, vNdA3i, vl));
                    vNdIm4 = __riscv_vcreate_v_f64m1x4(
                            __riscv_vfadd_vv_f64m1(vNdA0i, vNdA2i, vl),
                            __riscv_vfsub_vv_f64m1(vNdA1i, vNdA3r, vl),
                            __riscv_vfsub_vv_f64m1(vNdA0i, vNdA2i, vl),
                            __riscv_vfadd_vv_f64m1(vNdA1i, vNdA3r, vl));

                    __riscv_vsseg4e64_v_f64m1x4(&out->re[offset], vNdRe4, vl);
                    __riscv_vsseg4e64_v_f64m1x4(&out->im[offset], vNdIm4, vl);
                }
            }
            else {
                for (qq = 0U; qq < numQuads; qq += (unsigned int)vl) {
                    vl = __riscv_vsetvl_e64m1(numQuads - qq);
                    offset = blk + (qq << 2U);
                    vNdRe4 = __riscv_vlseg4e64_v_f64m1x4(&out->re[offset], vl);
                    vNdIm4 = __riscv_vlseg4e64_v_f64m1x4(&out->im[offset], vl);

                    vNdR0 = __riscv_vget_v_f64m1x4_f64m1(vNdRe4, 0);
                    vNdR1 = __riscv_vget_v_f64m1x4_f64m1(vNdRe4, 1);
                    vNdR2 = __riscv_vget_v_f64m1x4_f64m1(vNdRe4, 2);
                    vNdR3 = __riscv_vget_v_f64m1x4_f64m1(vNdRe4, 3);
                    vNdI0 = __riscv_vget_v_f64m1x4_f64m1(vNdIm4, 0);
                    vNdI1 = __riscv_vget_v_f64m1x4_f64m1(vNdIm4, 1);
                    vNdI2 = __riscv_vget_v_f64m1x4_f64m1(vNdIm4, 2);
                    vNdI3 = __riscv_vget_v_f64m1x4_f64m1(vNdIm4, 3);

                    /* Stage 1 (half = 1, W_2^0 = 1) */
                    vNdA0r = __riscv_vfadd_vv_f64m1(vNdR0, vNdR1, vl);
                    vNdA1r = __riscv_vfsub_vv_f64m1(vNdR0, vNdR1, vl);
                    vNdA2r = __riscv_vfadd_vv_f64m1(vNdR2, vNdR3, vl);
                    vNdA3r = __riscv_vfsub_vv_f64m1(vNdR2, vNdR3, vl);
                    vNdA0i = __riscv_vfadd_vv_f64m1(vNdI0, vNdI1, vl);
                    vNdA1i = __riscv_vfsub_vv_f64m1(vNdI0, vNdI1, vl);
                    vNdA2i = __riscv_vfadd_vv_f64m1(vNdI2, vNdI3, vl);
                    vNdA3i = __riscv_vfsub_vv_f64m1(vNdI2, vNdI3, vl);

                    /* Stage 2 inverse (half = 2, W_4^1 = +i -> (+i)*a3 = (-a3i, +a3r)) */
                    vNdRe4 = __riscv_vcreate_v_f64m1x4(
                            __riscv_vfadd_vv_f64m1(vNdA0r, vNdA2r, vl),
                            __riscv_vfsub_vv_f64m1(vNdA1r, vNdA3i, vl),
                            __riscv_vfsub_vv_f64m1(vNdA0r, vNdA2r, vl),
                            __riscv_vfadd_vv_f64m1(vNdA1r, vNdA3i, vl));
                    vNdIm4 = __riscv_vcreate_v_f64m1x4(
                            __riscv_vfadd_vv_f64m1(vNdA0i, vNdA2i, vl),
                            __riscv_vfadd_vv_f64m1(vNdA1i, vNdA3r, vl),
                            __riscv_vfsub_vv_f64m1(vNdA0i, vNdA2i, vl),
                            __riscv_vfsub_vv_f64m1(vNdA1i, vNdA3r, vl));

                    __riscv_vsseg4e64_v_f64m1x4(&out->re[offset], vNdRe4, vl);
                    __riscv_vsseg4e64_v_f64m1x4(&out->im[offset], vNdIm4, vl);
                }
            }

            /* Fused Radix-4 stages inside the L2 block */
            for (half = 4U; half < (blkSize >> 1U); half <<= 2U) {
                rbdFftRadix4StageVNdRvv(out->re, out->im, tw, blk, blkEnd, half, inverse);
            }
            /* Remaining single Radix-2 stage inside the L2 block (if odd stage count) */
            if (half < blkSize) {
                rbdFftRadix2StageVNdRvv(out->re, out->im, tw, blk, blkEnd, half, inverse);
            }
        }

        /* Outer stages (half >= blkSize): Radix-4 halves L3/RAM passes */
        for (half = blkSize; half < (n >> 1U); half <<= 2U) {
            rbdFftRadix4StageVNdRvv(out->re, out->im, tw, 0U, n, half, inverse);
        }
        /* Final Radix-2 stage (if odd number of outer stages) */
        if (half < n) {
            rbdFftRadix2StageVNdRvv(out->re, out->im, tw, 0U, n, half, inverse);
        }
    }

    /**
     * Phase 3: Final normalization for the inverse FFT
     * Applying $1/n$ once at the end avoids log2(n) intermediate scalings by 0.5,
     * cutting memory passes and minimizing rounding error accumulation
     */
    if (inverse != 0U) {
        s1dInvN = 1.0 / (double)n;
        for (ii = 0U; ii < n; ii += (unsigned int)vl) {
            vl = __riscv_vsetvl_e64m1(n - ii);
            __riscv_vse64_v_f64m1(&out->re[ii], __riscv_vfmul_vf_f64m1(__riscv_vle64_v_f64m1(&out->re[ii], vl), s1dInvN, vl), vl);
            __riscv_vse64_v_f64m1(&out->im[ii], __riscv_vfmul_vf_f64m1(__riscv_vle64_v_f64m1(&out->im[ii], vl), s1dInvN, vl), vl);
        }
    }
}

#endif /* defined(ARCH_RISCV64) && (CPU_ENABLE_SIMD != 0) */
