/*
 *  Component: fft_power8_vsx.c
 *  Fast Fourier Transform for RBD management - Optimized using POWER8 VSX instruction set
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

#if defined(ARCH_POWER8) && (CPU_ENABLE_SIMD != 0)
#include "../rbd_internal_power8.h"
#include "../fft_power8.h"


/**
 * rbdFftSinCosV2dVsx
 *
 * Compute sin(x) and cos(x) simultaneously for x in [0, pi/4] with POWER8 VSX 128bit
 *
 * Input:
 *      double64x2 v2dX
 *
 * Output:
 *      double64x2 *v2dSinOut
 *      double64x2 *v2dCosOut
 *
 * Description:
 *  Evaluates degree-15 Taylor polynomial for sin(x) and degree-16 Taylor polynomial
 *  for cos(x) in FMA-fused Horner form on [0, pi/4] (no range reduction needed, accuracy <= 1 ULP)
 *
 * Parameters:
 *      v2dX: vector of 2 angles in [0, pi/4]
 *      v2dSinOut: pointer to output vector receiving sin(v2dX)
 *      v2dCosOut: pointer to output vector receiving cos(v2dX)
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("vsx") void rbdFftSinCosV2dVsx(
        double64x2 v2dX,
        double64x2 *v2dSinOut,
        double64x2 *v2dCosOut)
{
    double64x2 v2dX2;
    double64x2 v2dX3;
    double64x2 v2dX4;
    double64x2 v2dSinPoly;
    double64x2 v2dCosPoly;

    v2dX2 = vec_mul(v2dX, v2dX);
    v2dX3 = vec_mul(v2dX2, v2dX);
    v2dX4 = vec_mul(v2dX2, v2dX2);

    /* $\sin(x) = x + x^3 \cdot P_{sin}(x^2)$ on $[0, \pi / 4]$ */
    v2dSinPoly = vec_splats(RBD_SIN_C15);
    v2dSinPoly = vec_madd(v2dSinPoly, v2dX2, vec_splats(RBD_SIN_C13));
    v2dSinPoly = vec_madd(v2dSinPoly, v2dX2, vec_splats(RBD_SIN_C11));
    v2dSinPoly = vec_madd(v2dSinPoly, v2dX2, vec_splats(RBD_SIN_C9));
    v2dSinPoly = vec_madd(v2dSinPoly, v2dX2, vec_splats(RBD_SIN_C7));
    v2dSinPoly = vec_madd(v2dSinPoly, v2dX2, vec_splats(RBD_SIN_C5));
    v2dSinPoly = vec_madd(v2dSinPoly, v2dX2, vec_splats(RBD_SIN_C3));
    *v2dSinOut = vec_madd(v2dX3, v2dSinPoly, v2dX);

    /* $\cos(x) = 1 - 0.5 \cdot x^2 + x^4 \cdot P_{cos}(x^2)$ on $[0, \pi / 4]$ */
    v2dCosPoly = vec_splats(RBD_COS_C16);
    v2dCosPoly = vec_madd(v2dCosPoly, v2dX2, vec_splats(RBD_COS_C14));
    v2dCosPoly = vec_madd(v2dCosPoly, v2dX2, vec_splats(RBD_COS_C12));
    v2dCosPoly = vec_madd(v2dCosPoly, v2dX2, vec_splats(RBD_COS_C10));
    v2dCosPoly = vec_madd(v2dCosPoly, v2dX2, vec_splats(RBD_COS_C8));
    v2dCosPoly = vec_madd(v2dCosPoly, v2dX2, vec_splats(RBD_COS_C6));
    v2dCosPoly = vec_madd(v2dCosPoly, v2dX2, vec_splats(RBD_COS_C4));
    *v2dCosOut = vec_madd(v2dX4, v2dCosPoly, vec_madd(v2dX2, vec_splats(-0.5), v2dOnes));
}

/**
 * rbdFftBitRevStage1TileV2dVsx
 *
 * Perform fused 2x2 bit-reversal transpose and Stage 1 butterfly (half = 1, W_2^0 = 1)
 * on a single 2x2 tile with POWER8 VSX 128bit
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
 *  Loads [x[srcOff], x[srcOff+1]] and [x[halfN+srcOff], x[halfN+srcOff+1]], computes
 *  their Stage 1 sum/difference and writes the transposed 2x2 tile contiguously to
 *  outArr[dstOff..dstOff+1] and outArr[halfN+dstOff..halfN+dstOff+1].
 *  Safe for in-place palindromic tiles (inArr == outArr and srcOff == dstOff).
 *
 * Parameters:
 *      inArr: source array (real or imaginary lane)
 *      outArr: destination array (real or imaginary lane)
 *      halfN: half of FFT length (n / 2)
 *      srcOff: source offset (2 * c)
 *      dstOff: destination offset (2 * rev(c))
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("vsx") void rbdFftBitRevStage1TileV2dVsx(
        const double *inArr,
        double *outArr,
        unsigned int halfN,
        unsigned int srcOff,
        unsigned int dstOff)
{
    double64x2 v2dA0;
    double64x2 v2dA1;
    double64x2 v2dSum;
    double64x2 v2dDif;

    v2dA0 = vectorLoad(&inArr[srcOff]);
    v2dA1 = vectorLoad(&inArr[halfN + srcOff]);
    v2dSum = vec_add(v2dA0, v2dA1);
    v2dDif = vec_sub(v2dA0, v2dA1);
    vectorStore(&outArr[dstOff],         vec_mergeh(v2dSum, v2dDif));
    vectorStore(&outArr[halfN + dstOff], vec_mergel(v2dSum, v2dDif));
}

/**
 * rbdFftBitRevStage1PairV2dVsx
 *
 * Perform fused in-place 2x2 bit-reversal transpose and Stage 1 butterfly (half = 1, W_2^0 = 1)
 * on a symmetric pair of 2x2 tiles (offA <-> offB) with POWER8 VSX 128bit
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
 *  Loads both 2x2 tiles at offA and offB before storing, performing in-place bit-reversal
 *  exchange fused with Stage 1 (W_2^0 = 1) without aliasing.
 *
 * Parameters:
 *      arr: in-place array (real or imaginary lane)
 *      halfN: half of FFT length (n / 2)
 *      offA: first tile offset (2 * c)
 *      offB: mirror tile offset (2 * rev(c))
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("vsx") void rbdFftBitRevStage1PairV2dVsx(
        double *arr,
        unsigned int halfN,
        unsigned int offA,
        unsigned int offB)
{
    double64x2 v2dA0;
    double64x2 v2dA1;
    double64x2 v2dB0;
    double64x2 v2dB1;
    double64x2 v2dSumA;
    double64x2 v2dDifA;
    double64x2 v2dSumB;
    double64x2 v2dDifB;

    v2dA0 = vectorLoad(&arr[offA]);
    v2dA1 = vectorLoad(&arr[halfN + offA]);
    v2dB0 = vectorLoad(&arr[offB]);
    v2dB1 = vectorLoad(&arr[halfN + offB]);

    v2dSumA = vec_add(v2dA0, v2dA1);
    v2dDifA = vec_sub(v2dA0, v2dA1);
    v2dSumB = vec_add(v2dB0, v2dB1);
    v2dDifB = vec_sub(v2dB0, v2dB1);

    vectorStore(&arr[offB],         vec_mergeh(v2dSumA, v2dDifA));
    vectorStore(&arr[halfN + offB], vec_mergel(v2dSumA, v2dDifA));
    vectorStore(&arr[offA],         vec_mergeh(v2dSumB, v2dDifB));
    vectorStore(&arr[halfN + offA], vec_mergel(v2dSumB, v2dDifB));
}

/**
 * rbdFftRadix2StageV2dVsx
 *
 * Execute a single Radix-2 butterfly stage of half-length half over [start, end)
 * with POWER8 VSX 128bit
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
 *  using stage-contiguous twiddles tw[half .. 2*half - 1]. Splits forward vs inverse
 *  so twiddle conjugation is absorbed into vec_madd/vec_msub with zero sign-flip overhead
 *
 * Parameters:
 *      re: real part array
 *      im: imaginary part array
 *      tw: stage-contiguous forward twiddle LUT
 *      start: start index (multiple of 2 * half)
 *      end: end index (multiple of 2 * half)
 *      half: butterfly half-length (multiple of V2D)
 *      inverse: 0 for forward FFT, non-zero for inverse FFT
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("vsx") void rbdFftRadix2StageV2dVsx(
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
    double *uRe;
    double *uIm;
    double *vRe;
    double *vIm;
    const double *wRe;
    const double *wIm;
    double64x2 v2dWr;
    double64x2 v2dWi;
    double64x2 v2dVr;
    double64x2 v2dVi;
    double64x2 v2dUr;
    double64x2 v2dUi;
    double64x2 v2dTr;
    double64x2 v2dTi;

    len = half << 1U;
    wRe = tw->re + half;
    wIm = tw->im + half;

    if (inverse == 0U) {
        /* Forward FFT: $t = (v_r \cdot w_r - v_i \cdot w_i,\; v_r \cdot w_i + v_i \cdot w_r)$ */
        for (ii = start; ii < end; ii += len) {
            uRe = re + ii;
            uIm = im + ii;
            vRe = uRe + half;
            vIm = uIm + half;
            for (jj = 0U; jj < half; jj += V2D) {
                v2dWr = vectorLoad(&wRe[jj]);
                v2dWi = vectorLoad(&wIm[jj]);
                v2dVr = vectorLoad(&vRe[jj]);
                v2dVi = vectorLoad(&vIm[jj]);

                /* Complex multiply with FMA: $t = w \cdot v$ */
                v2dTr = vec_msub(v2dVr, v2dWr, vec_mul(v2dVi, v2dWi));
                v2dTi = vec_madd(v2dVr, v2dWi, vec_mul(v2dVi, v2dWr));

                v2dUr = vectorLoad(&uRe[jj]);
                v2dUi = vectorLoad(&uIm[jj]);

                vectorStore(&uRe[jj], vec_add(v2dUr, v2dTr));
                vectorStore(&uIm[jj], vec_add(v2dUi, v2dTi));
                vectorStore(&vRe[jj], vec_sub(v2dUr, v2dTr));
                vectorStore(&vIm[jj], vec_sub(v2dUi, v2dTi));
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
            for (jj = 0U; jj < half; jj += V2D) {
                v2dWr = vectorLoad(&wRe[jj]);
                v2dWi = vectorLoad(&wIm[jj]);
                v2dVr = vectorLoad(&vRe[jj]);
                v2dVi = vectorLoad(&vIm[jj]);

                /* Complex multiply with FMA: $t = \bar{w} \cdot v$ */
                v2dTr = vec_madd(v2dVr, v2dWr, vec_mul(v2dVi, v2dWi));
                v2dTi = vec_msub(v2dVi, v2dWr, vec_mul(v2dVr, v2dWi));

                v2dUr = vectorLoad(&uRe[jj]);
                v2dUi = vectorLoad(&uIm[jj]);

                vectorStore(&uRe[jj], vec_add(v2dUr, v2dTr));
                vectorStore(&uIm[jj], vec_add(v2dUi, v2dTi));
                vectorStore(&vRe[jj], vec_sub(v2dUr, v2dTr));
                vectorStore(&vIm[jj], vec_sub(v2dUi, v2dTi));
            }
        }
    }
}

/**
 * rbdFftRadix4StageV2dVsx
 *
 * Execute two fused Radix-2 butterfly stages (half and 2 * half) as a single
 * Radix-4 pass over [start, end) with POWER8 VSX 128bit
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
 *  exploiting W_{4*half}^{jj + half} = -/+ i * W_{4*half}^{jj}) in registers using VSX
 *  FMA instructions to halve memory traffic without modifying the stage-contiguous twiddle LUT
 *
 * Parameters:
 *      re: real part array
 *      im: imaginary part array
 *      tw: stage-contiguous forward twiddle LUT
 *      start: start index (multiple of 4 * half)
 *      end: end index (multiple of 4 * half)
 *      half: first-stage butterfly half-length (multiple of V2D)
 *      inverse: 0 for forward FFT, non-zero for inverse FFT
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("vsx") void rbdFftRadix4StageV2dVsx(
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
    double64x2 v2dW1r;
    double64x2 v2dW1i;
    double64x2 v2dW2r;
    double64x2 v2dW2i;
    double64x2 v2dR0;
    double64x2 v2dI0;
    double64x2 v2dR1;
    double64x2 v2dI1;
    double64x2 v2dR2;
    double64x2 v2dI2;
    double64x2 v2dR3;
    double64x2 v2dI3;
    double64x2 v2dA0r;
    double64x2 v2dA0i;
    double64x2 v2dA1r;
    double64x2 v2dA1i;
    double64x2 v2dA2r;
    double64x2 v2dA2i;
    double64x2 v2dA3r;
    double64x2 v2dA3i;
    double64x2 v2dT1r;
    double64x2 v2dT1i;
    double64x2 v2dT2r;
    double64x2 v2dT2i;
    double64x2 v2dT3r;
    double64x2 v2dT3i;
    double64x2 v2dP3r;
    double64x2 v2dP3i;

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

            for (jj = 0U; jj < half; jj += V2D) {
                v2dW1r = vectorLoad(&w1Re[jj]);
                v2dW1i = vectorLoad(&w1Im[jj]);

                /* Stage half on (x0, x1) */
                v2dR1 = vectorLoad(&x1Re[jj]);
                v2dI1 = vectorLoad(&x1Im[jj]);
                v2dT1r = vec_msub(v2dR1, v2dW1r, vec_mul(v2dI1, v2dW1i));
                v2dT1i = vec_madd(v2dR1, v2dW1i, vec_mul(v2dI1, v2dW1r));
                v2dR0 = vectorLoad(&x0Re[jj]);
                v2dI0 = vectorLoad(&x0Im[jj]);
                v2dA0r = vec_add(v2dR0, v2dT1r);
                v2dA0i = vec_add(v2dI0, v2dT1i);
                v2dA1r = vec_sub(v2dR0, v2dT1r);
                v2dA1i = vec_sub(v2dI0, v2dT1i);

                /* Stage half on (x2, x3) */
                v2dR3 = vectorLoad(&x3Re[jj]);
                v2dI3 = vectorLoad(&x3Im[jj]);
                v2dT3r = vec_msub(v2dR3, v2dW1r, vec_mul(v2dI3, v2dW1i));
                v2dT3i = vec_madd(v2dR3, v2dW1i, vec_mul(v2dI3, v2dW1r));
                v2dR2 = vectorLoad(&x2Re[jj]);
                v2dI2 = vectorLoad(&x2Im[jj]);
                v2dA2r = vec_add(v2dR2, v2dT3r);
                v2dA2i = vec_add(v2dI2, v2dT3i);
                v2dA3r = vec_sub(v2dR2, v2dT3r);
                v2dA3i = vec_sub(v2dI2, v2dT3i);

                /* Stage 2*half forward: t2 = w2 * a2, t3 = (-i) * (w2 * a3) */
                v2dW2r = vectorLoad(&w2Re[jj]);
                v2dW2i = vectorLoad(&w2Im[jj]);
                v2dT2r = vec_msub(v2dA2r, v2dW2r, vec_mul(v2dA2i, v2dW2i));
                v2dT2i = vec_madd(v2dA2r, v2dW2i, vec_mul(v2dA2i, v2dW2r));
                v2dP3r = vec_msub(v2dA3r, v2dW2r, vec_mul(v2dA3i, v2dW2i));
                v2dP3i = vec_madd(v2dA3r, v2dW2i, vec_mul(v2dA3i, v2dW2r));

                vectorStore(&x0Re[jj], vec_add(v2dA0r, v2dT2r));
                vectorStore(&x0Im[jj], vec_add(v2dA0i, v2dT2i));
                vectorStore(&x2Re[jj], vec_sub(v2dA0r, v2dT2r));
                vectorStore(&x2Im[jj], vec_sub(v2dA0i, v2dT2i));
                vectorStore(&x1Re[jj], vec_add(v2dA1r, v2dP3i));
                vectorStore(&x1Im[jj], vec_sub(v2dA1i, v2dP3r));
                vectorStore(&x3Re[jj], vec_sub(v2dA1r, v2dP3i));
                vectorStore(&x3Im[jj], vec_add(v2dA1i, v2dP3r));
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

            for (jj = 0U; jj < half; jj += V2D) {
                v2dW1r = vectorLoad(&w1Re[jj]);
                v2dW1i = vectorLoad(&w1Im[jj]);

                /* Stage half inverse on (x0, x1): conjugate w1 */
                v2dR1 = vectorLoad(&x1Re[jj]);
                v2dI1 = vectorLoad(&x1Im[jj]);
                v2dT1r = vec_madd(v2dR1, v2dW1r, vec_mul(v2dI1, v2dW1i));
                v2dT1i = vec_msub(v2dI1, v2dW1r, vec_mul(v2dR1, v2dW1i));
                v2dR0 = vectorLoad(&x0Re[jj]);
                v2dI0 = vectorLoad(&x0Im[jj]);
                v2dA0r = vec_add(v2dR0, v2dT1r);
                v2dA0i = vec_add(v2dI0, v2dT1i);
                v2dA1r = vec_sub(v2dR0, v2dT1r);
                v2dA1i = vec_sub(v2dI0, v2dT1i);

                /* Stage half inverse on (x2, x3): conjugate w1 */
                v2dR3 = vectorLoad(&x3Re[jj]);
                v2dI3 = vectorLoad(&x3Im[jj]);
                v2dT3r = vec_madd(v2dR3, v2dW1r, vec_mul(v2dI3, v2dW1i));
                v2dT3i = vec_msub(v2dI3, v2dW1r, vec_mul(v2dR3, v2dW1i));
                v2dR2 = vectorLoad(&x2Re[jj]);
                v2dI2 = vectorLoad(&x2Im[jj]);
                v2dA2r = vec_add(v2dR2, v2dT3r);
                v2dA2i = vec_add(v2dI2, v2dT3i);
                v2dA3r = vec_sub(v2dR2, v2dT3r);
                v2dA3i = vec_sub(v2dI2, v2dT3i);

                /* Stage 2*half inverse: t2 = conj(w2) * a2, t3 = (+i) * (conj(w2) * a3) */
                v2dW2r = vectorLoad(&w2Re[jj]);
                v2dW2i = vectorLoad(&w2Im[jj]);
                v2dT2r = vec_madd(v2dA2r, v2dW2r, vec_mul(v2dA2i, v2dW2i));
                v2dT2i = vec_msub(v2dA2i, v2dW2r, vec_mul(v2dA2r, v2dW2i));
                v2dP3r = vec_madd(v2dA3r, v2dW2r, vec_mul(v2dA3i, v2dW2i));
                v2dP3i = vec_msub(v2dA3i, v2dW2r, vec_mul(v2dA3r, v2dW2i));

                vectorStore(&x0Re[jj], vec_add(v2dA0r, v2dT2r));
                vectorStore(&x0Im[jj], vec_add(v2dA0i, v2dT2i));
                vectorStore(&x2Re[jj], vec_sub(v2dA0r, v2dT2r));
                vectorStore(&x2Im[jj], vec_sub(v2dA0i, v2dT2i));
                vectorStore(&x1Re[jj], vec_sub(v2dA1r, v2dP3i));
                vectorStore(&x1Im[jj], vec_add(v2dA1i, v2dP3r));
                vectorStore(&x3Re[jj], vec_add(v2dA1r, v2dP3i));
                vectorStore(&x3Im[jj], vec_sub(v2dA1i, v2dP3r));
            }
        }
    }
}


/**
 * rbdFftTwiddlesV2dVsx
 *
 * Compute the forward twiddle factor LUT for FFT/IFFT with POWER8 VSX 128bit
 *
 * Input:
 *      const unsigned int len
 *
 * Output:
 *      struct rbdComplexCurve *tw
 *
 * Description:
 *  This function computes the forward twiddle factor LUT for the Fast Fourier
 *  Transform (FFT)/Inverse Fast Fourier Transform (IFFT) exploiting POWER8 VSX 128bit,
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
HIDDEN FUNCTION_TARGET("vsx") void rbdFftTwiddlesV2dVsx(const unsigned int len, struct rbdComplexCurve *tw)
{
    unsigned int half;
    unsigned int q;
    unsigned int oct;
    unsigned int stage;
    unsigned int ii;
    double *wRe;
    double *wIm;
    const double *srcRe;
    const double *srcIm;
    double *dstRe;
    double *dstIm;
    double64x2 v2dDTheta;
    double64x2 v2dAngle;
    double64x2 v2dCos;
    double64x2 v2dSin;
    double64x2 v2dNegCos;
    double64x2 v2dNegSin;
    double64x2 v2dRev;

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
                v2dDTheta = vec_splats(RBD_TWO_PI * (1.0 / (double)len));
                v2dAngle = (double64x2){1.0, 2.0};

                for (ii = 1U; (ii + V2D) <= oct; ii += V2D) {
                    rbdFftSinCosV2dVsx(vec_mul(v2dAngle, v2dDTheta), &v2dSin, &v2dCos);
                    v2dNegCos = vec_xor(v2dCos, v2dMinusZeros);
                    v2dNegSin = vec_xor(v2dSin, v2dMinusZeros);

                    /* Octant 0: $\alpha = -\phi$ at [ii, ii + 1] */
                    vectorStore(&wRe[ii], v2dCos);
                    vectorStore(&wIm[ii], v2dNegSin);

                    /* Octant 1: $\alpha = -(\pi / 2 - \phi)$ at [q - ii - 1, q - ii] */
                    vectorStore(&wRe[q - ii - 1U], vec_mergeh(vec_mergel(v2dSin, v2dSin), v2dSin));
                    v2dRev = vec_mergeh(vec_mergel(v2dNegCos, v2dNegCos), v2dNegCos);
                    vectorStore(&wIm[q - ii - 1U], v2dRev);

                    /* Octant 2: $\alpha = -(\pi / 2 + \phi)$ at [q + ii, q + ii + 1] */
                    vectorStore(&wRe[q + ii], v2dNegSin);
                    vectorStore(&wIm[q + ii], v2dNegCos);

                    /* Octant 3: $\alpha = -(\pi - \phi)$ at [half - ii - 1, half - ii] */
                    vectorStore(&wRe[half - ii - 1U], v2dRev);
                    vectorStore(&wIm[half - ii - 1U], vec_mergeh(vec_mergel(v2dNegSin, v2dNegSin), v2dNegSin));

                    v2dAngle = vec_add(v2dAngle, v2dTwos);
                }

                /* Final 1-element SIMD tail (ii == oct - 1, Lane 0 holds oct - 1) */
                if (ii < oct) {
                    rbdFftSinCosV2dVsx(vec_mul(v2dAngle, v2dDTheta), &v2dSin, &v2dCos);
                    v2dNegCos = vec_xor(v2dCos, v2dMinusZeros);
                    v2dNegSin = vec_xor(v2dSin, v2dMinusZeros);

                    wRe[ii]        = vec_extract(v2dCos, 0);
                    wIm[ii]        = vec_extract(v2dNegSin, 0);
                    wRe[q - ii]    = vec_extract(v2dSin, 0);
                    wIm[q - ii]    = vec_extract(v2dNegCos, 0);
                    wRe[q + ii]    = vec_extract(v2dNegSin, 0);
                    wIm[q + ii]    = vec_extract(v2dNegCos, 0);
                    wRe[half - ii] = vec_extract(v2dNegCos, 0);
                    wIm[half - ii] = vec_extract(v2dNegSin, 0);
                }
            }
        }
    }

    /**
     * Populate coarser stages top-down by decimation-by-2:
     * stage $s$ at $[s .. 2 \cdot s - 1]$ takes the even-indexed twiddles of stage $2 \cdot s$
     */
    for (stage = half >> 1U; stage >= V2D; stage >>= 1U) {
        srcRe = tw->re + (stage << 1U);
        srcIm = tw->im + (stage << 1U);
        dstRe = tw->re + stage;
        dstIm = tw->im + stage;
        for (ii = 0U; ii < stage; ii += V2D) {
            vectorStore(&dstRe[ii], vec_mergeh(
                    vectorLoad(&srcRe[ii << 1U]),
                    vectorLoad(&srcRe[(ii << 1U) + 2U])));
            vectorStore(&dstIm[ii], vec_mergeh(
                    vectorLoad(&srcIm[ii << 1U]),
                    vectorLoad(&srcIm[(ii << 1U) + 2U])));
        }
    }
    if (half > 1U) {
        tw->re[1U] = 1.0;
        tw->im[1U] = 0.0;
    }
}

/**
 * rbdFftV2dVsx
 *
 * Compute the FFT/IFFT over a curve with POWER8 VSX 128bit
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
 *  iterative Radix-4/Radix-2 Cooley-Tukey algorithm exploiting POWER8 VSX 128bit.
 *  It uses the Decimation-In-Time (DIT) formulation: Phase 1 fuses 2x2 blocked SIMD
 *  bit-reversal permutation with Stage 1 (half = 1), followed by L2-blocked Stage 2
 *  (half = 2) and FMA-fused Radix-4/Radix-2 butterfly stages using stage-contiguous twiddles.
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
HIDDEN FUNCTION_TARGET("vsx") void rbdFftV2dVsx(struct rbdComplexCurve *in, struct rbdComplexCurve *out,
        const struct rbdComplexCurve *tw, const unsigned char inverse)
{
    unsigned int n;
    unsigned int halfN;
    unsigned int q;
    unsigned int c;
    unsigned int revC;
    unsigned int bit;
    unsigned int ii;
    unsigned int blk;
    unsigned int blkSize;
    unsigned int blkEnd;
    unsigned int half;
    double s1dUr;
    double s1dUi;
    double s1dVr;
    double s1dVi;
    uint64x2 v2uMaskHi;
    double64x2 v2dSignHi;
    double64x2 v2dSignTr;
    double64x2 v2dSignTi;
    double64x2 v2dInvN;
    double64x2 v2dVr;
    double64x2 v2dVi;
    double64x2 v2dUr;
    double64x2 v2dUi;
    double64x2 v2dTr;
    double64x2 v2dTi;

    n = in->len;

    /**
     * Phase 1 + Stage 1 (half = 1, len = 2):
     * Fused 2x2 blocked SIMD bit-reversal permutation and Stage 1 butterfly (W_2^0 = 1).
     * Splitting each log2(n)-bit index as (a | c | d) with 1-bit MSB a and 1-bit LSB d,
     * bitrev(a | c | d) = (d | bitrev(c) | a) maps 2x2 contiguous tiles cleanly in VSX.
     */
    if (n == 2U) {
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
        halfN = n >> 1U;
        q = n >> 2U;
        if ((in->re == out->re) && (in->im == out->im)) {
            /* In-place: c = 0 is always palindromic (rev(0) = 0) */
            rbdFftBitRevStage1TileV2dVsx(out->re, out->re, halfN, 0U, 0U);
            rbdFftBitRevStage1TileV2dVsx(out->im, out->im, halfN, 0U, 0U);
            for (c = 1U, revC = 0U; c < q; ++c) {
                /* Advance bit-reversed middle index revC over log2(q) bits */
                bit = q >> 1U;
                while (revC & bit) {
                    revC ^= bit;
                    bit >>= 1U;
                }
                revC ^= bit;

                if (c < revC) {
                    rbdFftBitRevStage1PairV2dVsx(out->re, halfN, c << 1U, revC << 1U);
                    rbdFftBitRevStage1PairV2dVsx(out->im, halfN, c << 1U, revC << 1U);
                }
                else if (c == revC) {
                    rbdFftBitRevStage1TileV2dVsx(out->re, out->re, halfN, c << 1U, c << 1U);
                    rbdFftBitRevStage1TileV2dVsx(out->im, out->im, halfN, c << 1U, c << 1U);
                }
            }
        }
        else {
            /* Out-of-place: write every transposed + Stage 1 tile directly to out */
            rbdFftBitRevStage1TileV2dVsx(in->re, out->re, halfN, 0U, 0U);
            rbdFftBitRevStage1TileV2dVsx(in->im, out->im, halfN, 0U, 0U);
            for (c = 1U, revC = 0U; c < q; ++c) {
                bit = q >> 1U;
                while (revC & bit) {
                    revC ^= bit;
                    bit >>= 1U;
                }
                revC ^= bit;

                rbdFftBitRevStage1TileV2dVsx(in->re, out->re, halfN, c << 1U, revC << 1U);
                rbdFftBitRevStage1TileV2dVsx(in->im, out->im, halfN, c << 1U, revC << 1U);
            }
        }

        /**
         * Phase 2 (L2-blocking + Radix-4/Radix-2 stages):
         * - Stage 2 (half = 2, len = 4): twiddle factors are $W_4^0 = 1$ and $W_4^1 = \mp i$
         *   Forward (inverse == 0): t_re = [v_r0, +v_i1], t_im = [v_i0, -v_r1]
         *   Inverse (inverse != 0): t_re = [v_r0, -v_i1], t_im = [v_i0, +v_r1]
         */
        v2uMaskHi = (uint64x2){0ULL, 0xFFFFFFFFFFFFFFFFULL};
        v2dSignHi = vec_mergeh(v2dZeros, v2dMinusZeros);
        v2dSignTr = (inverse != 0U) ? v2dSignHi : v2dZeros;
        v2dSignTi = (inverse != 0U) ? v2dZeros : v2dSignHi;

        /* L2-blocking: complete Stage 2 + Radix-4/Radix-2 stages inside each blkSize window */
        blkSize = (n < RBD_FFT_BLOCK_SIZE) ? n : RBD_FFT_BLOCK_SIZE;
        for (blk = 0U; blk < n; blk += blkSize) {
            blkEnd = blk + blkSize;

            /* Stage 2 (half = 2, len = 4) */
            for (ii = blk; ii < blkEnd; ii += 4U) {
                v2dUr = vectorLoad(&out->re[ii]);
                v2dUi = vectorLoad(&out->im[ii]);
                v2dVr = vectorLoad(&out->re[ii + 2U]);
                v2dVi = vectorLoad(&out->im[ii + 2U]);

                /* Mix [v_r0, v_i1] and [v_i0, v_r1] via endian-independent vec_sel and flip Lane 1 */
                v2dTr = vec_xor(vec_sel(v2dVr, v2dVi, v2uMaskHi), v2dSignTr);
                v2dTi = vec_xor(vec_sel(v2dVi, v2dVr, v2uMaskHi), v2dSignTi);

                vectorStore(&out->re[ii],      vec_add(v2dUr, v2dTr));
                vectorStore(&out->im[ii],      vec_add(v2dUi, v2dTi));
                vectorStore(&out->re[ii + 2U], vec_sub(v2dUr, v2dTr));
                vectorStore(&out->im[ii + 2U], vec_sub(v2dUi, v2dTi));
            }

            /* Fused Radix-4 stages inside the L2 block */
            for (half = 4U; half < (blkSize >> 1U); half <<= 2U) {
                rbdFftRadix4StageV2dVsx(out->re, out->im, tw, blk, blkEnd, half, inverse);
            }
            /* Remaining single Radix-2 stage inside the L2 block (if odd stage count) */
            if (half < blkSize) {
                rbdFftRadix2StageV2dVsx(out->re, out->im, tw, blk, blkEnd, half, inverse);
            }
        }

        /* Outer stages (half >= blkSize): Radix-4 halves L3/RAM passes */
        for (half = blkSize; half < (n >> 1U); half <<= 2U) {
            rbdFftRadix4StageV2dVsx(out->re, out->im, tw, 0U, n, half, inverse);
        }
        /* Final Radix-2 stage (if odd number of outer stages) */
        if (half < n) {
            rbdFftRadix2StageV2dVsx(out->re, out->im, tw, 0U, n, half, inverse);
        }
    }

    /**
     * Phase 3: Final normalization for the inverse FFT
     * Applying $1/n$ once at the end avoids log2(n) intermediate scalings by 0.5,
     * cutting memory passes and minimizing rounding error accumulation
     */
    if (inverse != 0U) {
        v2dInvN = vec_splats(1.0 / (double)n);
        for (ii = 0U; ii < n; ii += V2D) {
            vectorStore(&out->re[ii], vec_mul(vectorLoad(&out->re[ii]), v2dInvN));
            vectorStore(&out->im[ii], vec_mul(vectorLoad(&out->im[ii]), v2dInvN));
        }
    }
}

#endif /* defined(ARCH_POWER8) && (CPU_ENABLE_SIMD != 0) */
