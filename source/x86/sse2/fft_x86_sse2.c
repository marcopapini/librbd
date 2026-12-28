/*
 *  Component: fft_x86_sse2.c
 *  Fast Fourier Transform for RBD management - Optimized using x86 SSE2 instruction set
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

#if (defined(ARCH_X86) || defined(ARCH_AMD64)) && (CPU_ENABLE_SIMD != 0)
#include "../rbd_internal_x86.h"
#include "../fft_x86.h"


/**
 * rbdFftSinCosV2dSse2
 *
 * Compute sin(x) and cos(x) simultaneously for x in [0, pi/4] with x86 SSE2 128bit
 *
 * Input:
 *      __m128d v2dX
 *
 * Output:
 *      __m128d *v2dSinOut
 *      __m128d *v2dCosOut
 *
 * Description:
 *  Evaluates degree-15 Taylor polynomial for sin(x) and degree-16 Taylor polynomial
 *  for cos(x) in Horner form on [0, pi/4] (no range reduction needed, accuracy <= 1 ULP)
 *
 * Parameters:
 *      v2dX: vector of 2 angles in [0, pi/4]
 *      v2dSinOut: pointer to output vector receiving sin(v2dX)
 *      v2dCosOut: pointer to output vector receiving cos(v2dX)
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("sse2") void rbdFftSinCosV2dSse2(
        __m128d v2dX,
        __m128d *v2dSinOut,
        __m128d *v2dCosOut)
{
    __m128d v2dX2;
    __m128d v2dX3;
    __m128d v2dX4;
    __m128d v2dSinPoly;
    __m128d v2dCosPoly;

    v2dX2 = _mm_mul_pd(v2dX, v2dX);
    v2dX3 = _mm_mul_pd(v2dX2, v2dX);
    v2dX4 = _mm_mul_pd(v2dX2, v2dX2);

    /* $\sin(x) = x + x^3 \cdot P_{sin}(x^2)$ on $[0, \pi / 4]$ */
    v2dSinPoly = _mm_set1_pd(RBD_SIN_C15);
    v2dSinPoly = _mm_add_pd(_mm_mul_pd(v2dSinPoly, v2dX2), _mm_set1_pd(RBD_SIN_C13));
    v2dSinPoly = _mm_add_pd(_mm_mul_pd(v2dSinPoly, v2dX2), _mm_set1_pd(RBD_SIN_C11));
    v2dSinPoly = _mm_add_pd(_mm_mul_pd(v2dSinPoly, v2dX2), _mm_set1_pd(RBD_SIN_C9));
    v2dSinPoly = _mm_add_pd(_mm_mul_pd(v2dSinPoly, v2dX2), _mm_set1_pd(RBD_SIN_C7));
    v2dSinPoly = _mm_add_pd(_mm_mul_pd(v2dSinPoly, v2dX2), _mm_set1_pd(RBD_SIN_C5));
    v2dSinPoly = _mm_add_pd(_mm_mul_pd(v2dSinPoly, v2dX2), _mm_set1_pd(RBD_SIN_C3));
    *v2dSinOut = _mm_add_pd(v2dX, _mm_mul_pd(v2dX3, v2dSinPoly));

    /* $\cos(x) = 1 - 0.5 \cdot x^2 + x^4 \cdot P_{cos}(x^2)$ on $[0, \pi / 4]$ */
    v2dCosPoly = _mm_set1_pd(RBD_COS_C16);
    v2dCosPoly = _mm_add_pd(_mm_mul_pd(v2dCosPoly, v2dX2), _mm_set1_pd(RBD_COS_C14));
    v2dCosPoly = _mm_add_pd(_mm_mul_pd(v2dCosPoly, v2dX2), _mm_set1_pd(RBD_COS_C12));
    v2dCosPoly = _mm_add_pd(_mm_mul_pd(v2dCosPoly, v2dX2), _mm_set1_pd(RBD_COS_C10));
    v2dCosPoly = _mm_add_pd(_mm_mul_pd(v2dCosPoly, v2dX2), _mm_set1_pd(RBD_COS_C8));
    v2dCosPoly = _mm_add_pd(_mm_mul_pd(v2dCosPoly, v2dX2), _mm_set1_pd(RBD_COS_C6));
    v2dCosPoly = _mm_add_pd(_mm_mul_pd(v2dCosPoly, v2dX2), _mm_set1_pd(RBD_COS_C4));
    *v2dCosOut = _mm_add_pd(_mm_sub_pd(v2dOnes, _mm_mul_pd(v2dHalfs, v2dX2)), _mm_mul_pd(v2dX4, v2dCosPoly));
}

/**
 * rbdFftBitRevStage1TileV2dSse2
 *
 * Perform fused 2x2 bit-reversal transpose and Stage 1 butterfly (half = 1, W_2^0 = 1)
 * on a single 2x2 tile with x86 SSE2 128bit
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
static inline ALWAYS_INLINE FUNCTION_TARGET("sse2") void rbdFftBitRevStage1TileV2dSse2(
        const double *inArr,
        double *outArr,
        unsigned int halfN,
        unsigned int srcOff,
        unsigned int dstOff)
{
    __m128d v2dA0;
    __m128d v2dA1;
    __m128d v2dSum;
    __m128d v2dDif;

    v2dA0 = _mm_loadu_pd(&inArr[srcOff]);
    v2dA1 = _mm_loadu_pd(&inArr[halfN + srcOff]);
    v2dSum = _mm_add_pd(v2dA0, v2dA1);
    v2dDif = _mm_sub_pd(v2dA0, v2dA1);
    _mm_storeu_pd(&outArr[dstOff],         _mm_unpacklo_pd(v2dSum, v2dDif));
    _mm_storeu_pd(&outArr[halfN + dstOff], _mm_unpackhi_pd(v2dSum, v2dDif));
}

/**
 * rbdFftBitRevStage1PairV2dSse2
 *
 * Perform fused in-place 2x2 bit-reversal transpose and Stage 1 butterfly (half = 1, W_2^0 = 1)
 * on a symmetric pair of 2x2 tiles (offA <-> offB) with x86 SSE2 128bit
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
static inline ALWAYS_INLINE FUNCTION_TARGET("sse2") void rbdFftBitRevStage1PairV2dSse2(
        double *arr,
        unsigned int halfN,
        unsigned int offA,
        unsigned int offB)
{
    __m128d v2dA0;
    __m128d v2dA1;
    __m128d v2dB0;
    __m128d v2dB1;
    __m128d v2dSumA;
    __m128d v2dDifA;
    __m128d v2dSumB;
    __m128d v2dDifB;

    v2dA0 = _mm_loadu_pd(&arr[offA]);
    v2dA1 = _mm_loadu_pd(&arr[halfN + offA]);
    v2dB0 = _mm_loadu_pd(&arr[offB]);
    v2dB1 = _mm_loadu_pd(&arr[halfN + offB]);

    v2dSumA = _mm_add_pd(v2dA0, v2dA1);
    v2dDifA = _mm_sub_pd(v2dA0, v2dA1);
    v2dSumB = _mm_add_pd(v2dB0, v2dB1);
    v2dDifB = _mm_sub_pd(v2dB0, v2dB1);

    _mm_storeu_pd(&arr[offB],         _mm_unpacklo_pd(v2dSumA, v2dDifA));
    _mm_storeu_pd(&arr[halfN + offB], _mm_unpackhi_pd(v2dSumA, v2dDifA));
    _mm_storeu_pd(&arr[offA],         _mm_unpacklo_pd(v2dSumB, v2dDifB));
    _mm_storeu_pd(&arr[halfN + offA], _mm_unpackhi_pd(v2dSumB, v2dDifB));
}

/**
 * rbdFftRadix2StageV2dSse2
 *
 * Execute a single Radix-2 butterfly stage of half-length half over [start, end)
 * with x86 SSE2 128bit
 *
 * Input:
 *      const struct rbdComplexCurve *tw
 *      unsigned int start
 *      unsigned int end
 *      unsigned int half
 *      __m128d v2dSign
 *
 * Output:
 *      double *re
 *      double *im
 *
 * Description:
 *  Merges pairs of length-half sub-DFTs into length-(2*half) DFTs across [start, end)
 *  using stage-contiguous twiddles tw[half .. 2*half - 1]
 *
 * Parameters:
 *      re: real part array
 *      im: imaginary part array
 *      tw: stage-contiguous forward twiddle LUT
 *      start: start index (multiple of 2 * half)
 *      end: end index (multiple of 2 * half)
 *      half: butterfly half-length (multiple of V2D)
 *      v2dSign: v2dZeros for forward FFT, v2dMinusZeros for inverse FFT
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("sse2") void rbdFftRadix2StageV2dSse2(
        double *re,
        double *im,
        const struct rbdComplexCurve *tw,
        unsigned int start,
        unsigned int end,
        unsigned int half,
        __m128d v2dSign)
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
    __m128d v2dWr;
    __m128d v2dWi;
    __m128d v2dVr;
    __m128d v2dVi;
    __m128d v2dUr;
    __m128d v2dUi;
    __m128d v2dTr;
    __m128d v2dTi;

    len = half << 1U;
    wRe = tw->re + half;
    wIm = tw->im + half;

    for (ii = start; ii < end; ii += len) {
        uRe = re + ii;
        uIm = im + ii;
        vRe = uRe + half;
        vIm = uIm + half;
        for (jj = 0U; jj < half; jj += V2D) {
            v2dWr = _mm_loadu_pd(&wRe[jj]);
            v2dWi = _mm_xor_pd(_mm_loadu_pd(&wIm[jj]), v2dSign);
            v2dVr = _mm_loadu_pd(&vRe[jj]);
            v2dVi = _mm_loadu_pd(&vIm[jj]);
            /* Complex multiply: $t = w \cdot v$ */
            v2dTr = _mm_sub_pd(_mm_mul_pd(v2dVr, v2dWr), _mm_mul_pd(v2dVi, v2dWi));
            v2dTi = _mm_add_pd(_mm_mul_pd(v2dVr, v2dWi), _mm_mul_pd(v2dVi, v2dWr));
            v2dUr = _mm_loadu_pd(&uRe[jj]);
            v2dUi = _mm_loadu_pd(&uIm[jj]);
            /* Combine even and odd sub-DFTs in-place */
            _mm_storeu_pd(&uRe[jj], _mm_add_pd(v2dUr, v2dTr));
            _mm_storeu_pd(&uIm[jj], _mm_add_pd(v2dUi, v2dTi));
            _mm_storeu_pd(&vRe[jj], _mm_sub_pd(v2dUr, v2dTr));
            _mm_storeu_pd(&vIm[jj], _mm_sub_pd(v2dUi, v2dTi));
        }
    }
}

/**
 * rbdFftRadix4StageV2dSse2
 *
 * Execute two fused Radix-2 butterfly stages (half and 2 * half) as a single
 * Radix-4 pass over [start, end) with x86 SSE2 128bit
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
 *  exploiting W_{4*half}^{jj + half} = -/+ i * W_{4*half}^{jj}) in registers to halve
 *  memory traffic without modifying the stage-contiguous twiddle LUT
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
static inline ALWAYS_INLINE FUNCTION_TARGET("sse2") void rbdFftRadix4StageV2dSse2(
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
    __m128d v2dW1r;
    __m128d v2dW1i;
    __m128d v2dW2r;
    __m128d v2dW2i;
    __m128d v2dR0;
    __m128d v2dI0;
    __m128d v2dR1;
    __m128d v2dI1;
    __m128d v2dR2;
    __m128d v2dI2;
    __m128d v2dR3;
    __m128d v2dI3;
    __m128d v2dA0r;
    __m128d v2dA0i;
    __m128d v2dA1r;
    __m128d v2dA1i;
    __m128d v2dA2r;
    __m128d v2dA2i;
    __m128d v2dA3r;
    __m128d v2dA3i;
    __m128d v2dT1r;
    __m128d v2dT1i;
    __m128d v2dT2r;
    __m128d v2dT2i;
    __m128d v2dT3r;
    __m128d v2dT3i;
    __m128d v2dP3r;
    __m128d v2dP3i;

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
                v2dW1r = _mm_loadu_pd(&w1Re[jj]);
                v2dW1i = _mm_loadu_pd(&w1Im[jj]);

                /* Stage half on (x0, x1) */
                v2dR1 = _mm_loadu_pd(&x1Re[jj]);
                v2dI1 = _mm_loadu_pd(&x1Im[jj]);
                v2dT1r = _mm_sub_pd(_mm_mul_pd(v2dR1, v2dW1r), _mm_mul_pd(v2dI1, v2dW1i));
                v2dT1i = _mm_add_pd(_mm_mul_pd(v2dR1, v2dW1i), _mm_mul_pd(v2dI1, v2dW1r));
                v2dR0 = _mm_loadu_pd(&x0Re[jj]);
                v2dI0 = _mm_loadu_pd(&x0Im[jj]);
                v2dA0r = _mm_add_pd(v2dR0, v2dT1r);
                v2dA0i = _mm_add_pd(v2dI0, v2dT1i);
                v2dA1r = _mm_sub_pd(v2dR0, v2dT1r);
                v2dA1i = _mm_sub_pd(v2dI0, v2dT1i);

                /* Stage half on (x2, x3) */
                v2dR3 = _mm_loadu_pd(&x3Re[jj]);
                v2dI3 = _mm_loadu_pd(&x3Im[jj]);
                v2dT3r = _mm_sub_pd(_mm_mul_pd(v2dR3, v2dW1r), _mm_mul_pd(v2dI3, v2dW1i));
                v2dT3i = _mm_add_pd(_mm_mul_pd(v2dR3, v2dW1i), _mm_mul_pd(v2dI3, v2dW1r));
                v2dR2 = _mm_loadu_pd(&x2Re[jj]);
                v2dI2 = _mm_loadu_pd(&x2Im[jj]);
                v2dA2r = _mm_add_pd(v2dR2, v2dT3r);
                v2dA2i = _mm_add_pd(v2dI2, v2dT3i);
                v2dA3r = _mm_sub_pd(v2dR2, v2dT3r);
                v2dA3i = _mm_sub_pd(v2dI2, v2dT3i);

                /* Stage 2*half forward: t2 = w2 * a2, t3 = (-i) * (w2 * a3) */
                v2dW2r = _mm_loadu_pd(&w2Re[jj]);
                v2dW2i = _mm_loadu_pd(&w2Im[jj]);
                v2dT2r = _mm_sub_pd(_mm_mul_pd(v2dA2r, v2dW2r), _mm_mul_pd(v2dA2i, v2dW2i));
                v2dT2i = _mm_add_pd(_mm_mul_pd(v2dA2r, v2dW2i), _mm_mul_pd(v2dA2i, v2dW2r));
                v2dP3r = _mm_sub_pd(_mm_mul_pd(v2dA3r, v2dW2r), _mm_mul_pd(v2dA3i, v2dW2i));
                v2dP3i = _mm_add_pd(_mm_mul_pd(v2dA3r, v2dW2i), _mm_mul_pd(v2dA3i, v2dW2r));

                _mm_storeu_pd(&x0Re[jj], _mm_add_pd(v2dA0r, v2dT2r));
                _mm_storeu_pd(&x0Im[jj], _mm_add_pd(v2dA0i, v2dT2i));
                _mm_storeu_pd(&x2Re[jj], _mm_sub_pd(v2dA0r, v2dT2r));
                _mm_storeu_pd(&x2Im[jj], _mm_sub_pd(v2dA0i, v2dT2i));
                _mm_storeu_pd(&x1Re[jj], _mm_add_pd(v2dA1r, v2dP3i));
                _mm_storeu_pd(&x1Im[jj], _mm_sub_pd(v2dA1i, v2dP3r));
                _mm_storeu_pd(&x3Re[jj], _mm_sub_pd(v2dA1r, v2dP3i));
                _mm_storeu_pd(&x3Im[jj], _mm_add_pd(v2dA1i, v2dP3r));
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
                v2dW1r = _mm_loadu_pd(&w1Re[jj]);
                v2dW1i = _mm_loadu_pd(&w1Im[jj]);

                /* Stage half inverse on (x0, x1): conjugate w1 */
                v2dR1 = _mm_loadu_pd(&x1Re[jj]);
                v2dI1 = _mm_loadu_pd(&x1Im[jj]);
                v2dT1r = _mm_add_pd(_mm_mul_pd(v2dR1, v2dW1r), _mm_mul_pd(v2dI1, v2dW1i));
                v2dT1i = _mm_sub_pd(_mm_mul_pd(v2dI1, v2dW1r), _mm_mul_pd(v2dR1, v2dW1i));
                v2dR0 = _mm_loadu_pd(&x0Re[jj]);
                v2dI0 = _mm_loadu_pd(&x0Im[jj]);
                v2dA0r = _mm_add_pd(v2dR0, v2dT1r);
                v2dA0i = _mm_add_pd(v2dI0, v2dT1i);
                v2dA1r = _mm_sub_pd(v2dR0, v2dT1r);
                v2dA1i = _mm_sub_pd(v2dI0, v2dT1i);

                /* Stage half inverse on (x2, x3): conjugate w1 */
                v2dR3 = _mm_loadu_pd(&x3Re[jj]);
                v2dI3 = _mm_loadu_pd(&x3Im[jj]);
                v2dT3r = _mm_add_pd(_mm_mul_pd(v2dR3, v2dW1r), _mm_mul_pd(v2dI3, v2dW1i));
                v2dT3i = _mm_sub_pd(_mm_mul_pd(v2dI3, v2dW1r), _mm_mul_pd(v2dR3, v2dW1i));
                v2dR2 = _mm_loadu_pd(&x2Re[jj]);
                v2dI2 = _mm_loadu_pd(&x2Im[jj]);
                v2dA2r = _mm_add_pd(v2dR2, v2dT3r);
                v2dA2i = _mm_add_pd(v2dI2, v2dT3i);
                v2dA3r = _mm_sub_pd(v2dR2, v2dT3r);
                v2dA3i = _mm_sub_pd(v2dI2, v2dT3i);

                /* Stage 2*half inverse: t2 = conj(w2) * a2, t3 = (+i) * (conj(w2) * a3) */
                v2dW2r = _mm_loadu_pd(&w2Re[jj]);
                v2dW2i = _mm_loadu_pd(&w2Im[jj]);
                v2dT2r = _mm_add_pd(_mm_mul_pd(v2dA2r, v2dW2r), _mm_mul_pd(v2dA2i, v2dW2i));
                v2dT2i = _mm_sub_pd(_mm_mul_pd(v2dA2i, v2dW2r), _mm_mul_pd(v2dA2r, v2dW2i));
                v2dP3r = _mm_add_pd(_mm_mul_pd(v2dA3r, v2dW2r), _mm_mul_pd(v2dA3i, v2dW2i));
                v2dP3i = _mm_sub_pd(_mm_mul_pd(v2dA3i, v2dW2r), _mm_mul_pd(v2dA3r, v2dW2i));

                _mm_storeu_pd(&x0Re[jj], _mm_add_pd(v2dA0r, v2dT2r));
                _mm_storeu_pd(&x0Im[jj], _mm_add_pd(v2dA0i, v2dT2i));
                _mm_storeu_pd(&x2Re[jj], _mm_sub_pd(v2dA0r, v2dT2r));
                _mm_storeu_pd(&x2Im[jj], _mm_sub_pd(v2dA0i, v2dT2i));
                _mm_storeu_pd(&x1Re[jj], _mm_sub_pd(v2dA1r, v2dP3i));
                _mm_storeu_pd(&x1Im[jj], _mm_add_pd(v2dA1i, v2dP3r));
                _mm_storeu_pd(&x3Re[jj], _mm_add_pd(v2dA1r, v2dP3i));
                _mm_storeu_pd(&x3Im[jj], _mm_sub_pd(v2dA1i, v2dP3r));
            }
        }
    }
}


/**
 * rbdFftTwiddlesV2dSse2
 *
 * Compute the forward twiddle factor LUT for FFT/IFFT with x86 SSE2 128bit
 *
 * Input:
 *      const unsigned int len
 *
 * Output:
 *      struct rbdComplexCurve *tw
 *
 * Description:
 *  This function computes the forward twiddle factor LUT for the Fast Fourier
 *  Transform (FFT)/Inverse Fast Fourier Transform (IFFT) exploiting x86 SSE2 128bit,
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
HIDDEN FUNCTION_TARGET("sse2") void rbdFftTwiddlesV2dSse2(const unsigned int len, struct rbdComplexCurve *tw)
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
    __m128d v2dDTheta;
    __m128d v2dAngle;
    __m128d v2dCos;
    __m128d v2dSin;
    __m128d v2dNegCos;
    __m128d v2dNegSin;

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
                v2dDTheta = _mm_set1_pd(RBD_TWO_PI * (1.0 / (double)len));
                v2dAngle = _mm_set_pd(2.0, 1.0);

                for (ii = 1U; (ii + V2D) <= oct; ii += V2D) {
                    rbdFftSinCosV2dSse2(_mm_mul_pd(v2dAngle, v2dDTheta), &v2dSin, &v2dCos);
                    v2dNegCos = _mm_xor_pd(v2dCos, v2dMinusZeros);
                    v2dNegSin = _mm_xor_pd(v2dSin, v2dMinusZeros);

                    /* Octant 0: $\alpha = -\phi$ at [ii, ii + 1] */
                    _mm_storeu_pd(&wRe[ii], v2dCos);
                    _mm_storeu_pd(&wIm[ii], v2dNegSin);
                    /* Octant 1: $\alpha = -(\pi / 2 - \phi)$ at [q - ii - 1, q - ii] */
                    _mm_storeu_pd(&wRe[q - ii - 1U], _mm_shuffle_pd(v2dSin, v2dSin, 0x1));
                    _mm_storeu_pd(&wIm[q - ii - 1U], _mm_shuffle_pd(v2dNegCos, v2dNegCos, 0x1));
                    /* Octant 2: $\alpha = -(\pi / 2 + \phi)$ at [q + ii, q + ii + 1] */
                    _mm_storeu_pd(&wRe[q + ii], v2dNegSin);
                    _mm_storeu_pd(&wIm[q + ii], v2dNegCos);
                    /* Octant 3: $\alpha = -(\pi - \phi)$ at [half - ii - 1, half - ii] */
                    _mm_storeu_pd(&wRe[half - ii - 1U], _mm_shuffle_pd(v2dNegCos, v2dNegCos, 0x1));
                    _mm_storeu_pd(&wIm[half - ii - 1U], _mm_shuffle_pd(v2dNegSin, v2dNegSin, 0x1));

                    v2dAngle = _mm_add_pd(v2dAngle, v2dTwos);
                }

                /* Final 1-element SIMD tail (ii == oct - 1, Lane 0 holds oct - 1) */
                if (ii < oct) {
                    rbdFftSinCosV2dSse2(_mm_mul_pd(v2dAngle, v2dDTheta), &v2dSin, &v2dCos);
                    v2dNegCos = _mm_xor_pd(v2dCos, v2dMinusZeros);
                    v2dNegSin = _mm_xor_pd(v2dSin, v2dMinusZeros);

                    _mm_store_sd(&wRe[ii], v2dCos);
                    _mm_store_sd(&wIm[ii], v2dNegSin);
                    _mm_store_sd(&wRe[q - ii], v2dSin);
                    _mm_store_sd(&wIm[q - ii], v2dNegCos);
                    _mm_store_sd(&wRe[q + ii], v2dNegSin);
                    _mm_store_sd(&wIm[q + ii], v2dNegCos);
                    _mm_store_sd(&wRe[half - ii], v2dNegCos);
                    _mm_store_sd(&wIm[half - ii], v2dNegSin);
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
            _mm_storeu_pd(&dstRe[ii], _mm_unpacklo_pd(
                    _mm_loadu_pd(&srcRe[ii << 1U]),
                    _mm_loadu_pd(&srcRe[(ii << 1U) + 2U])));
            _mm_storeu_pd(&dstIm[ii], _mm_unpacklo_pd(
                    _mm_loadu_pd(&srcIm[ii << 1U]),
                    _mm_loadu_pd(&srcIm[(ii << 1U) + 2U])));
        }
    }
    if (half > 1U) {
        tw->re[1U] = 1.0;
        tw->im[1U] = 0.0;
    }
}

/**
 * rbdFftV2dSse2
 *
 * Compute the FFT/IFFT over a curve with x86 SSE2 128bit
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
 *  iterative Radix-4/Radix-2 Cooley-Tukey algorithm exploiting x86 SSE2 128bit.
 *  It uses the Decimation-In-Time (DIT) formulation: Phase 1 fuses 2x2 blocked SIMD
 *  bit-reversal permutation with Stage 1 (half = 1), followed by L2-blocked Stage 2
 *  (half = 2) and fused Radix-4/Radix-2 butterfly stages using stage-contiguous twiddles.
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
HIDDEN FUNCTION_TARGET("sse2") void rbdFftV2dSse2(struct rbdComplexCurve *in, struct rbdComplexCurve *out,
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
    __m128d v2dSign;
    __m128d v2dSignTr;
    __m128d v2dSignTi;
    __m128d v2dInvN;
    __m128d v2dVr;
    __m128d v2dVi;
    __m128d v2dUr;
    __m128d v2dUi;
    __m128d v2dTr;
    __m128d v2dTi;

    n = in->len;

    /**
     * Phase 1 + Stage 1 (half = 1, len = 2):
     * Fused 2x2 blocked SIMD bit-reversal permutation and Stage 1 butterfly (W_2^0 = 1).
     * Splitting each log2(n)-bit index as (a | c | d) with 1-bit MSB a and 1-bit LSB d,
     * bitrev(a | c | d) = (d | bitrev(c) | a) maps 2x2 contiguous tiles cleanly in SSE2.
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
            rbdFftBitRevStage1TileV2dSse2(out->re, out->re, halfN, 0U, 0U);
            rbdFftBitRevStage1TileV2dSse2(out->im, out->im, halfN, 0U, 0U);
            for (c = 1U, revC = 0U; c < q; ++c) {
                /* Advance bit-reversed middle index revC over log2(q) bits */
                bit = q >> 1U;
                while (revC & bit) {
                    revC ^= bit;
                    bit >>= 1U;
                }
                revC ^= bit;

                if (c < revC) {
                    rbdFftBitRevStage1PairV2dSse2(out->re, halfN, c << 1U, revC << 1U);
                    rbdFftBitRevStage1PairV2dSse2(out->im, halfN, c << 1U, revC << 1U);
                }
                else if (c == revC) {
                    rbdFftBitRevStage1TileV2dSse2(out->re, out->re, halfN, c << 1U, c << 1U);
                    rbdFftBitRevStage1TileV2dSse2(out->im, out->im, halfN, c << 1U, c << 1U);
                }
            }
        }
        else {
            /* Out-of-place: write every transposed + Stage 1 tile directly to out */
            rbdFftBitRevStage1TileV2dSse2(in->re, out->re, halfN, 0U, 0U);
            rbdFftBitRevStage1TileV2dSse2(in->im, out->im, halfN, 0U, 0U);
            for (c = 1U, revC = 0U; c < q; ++c) {
                bit = q >> 1U;
                while (revC & bit) {
                    revC ^= bit;
                    bit >>= 1U;
                }
                revC ^= bit;

                rbdFftBitRevStage1TileV2dSse2(in->re, out->re, halfN, c << 1U, revC << 1U);
                rbdFftBitRevStage1TileV2dSse2(in->im, out->im, halfN, c << 1U, revC << 1U);
            }
        }

        /**
         * Phase 2 (L2-blocking + Radix-4/Radix-2 stages):
         * - Stage 2 (half = 2, len = 4): twiddle factors are $W_4^0 = 1$ and $W_4^1 = \mp i$
         *   Forward (inverse == 0): t_re = [v_r0, +v_i1], t_im = [v_i0, -v_r1]
         *   Inverse (inverse != 0): t_re = [v_r0, -v_i1], t_im = [v_i0, +v_r1]
         */
        v2dSignTr = (inverse != 0U) ? _mm_unpacklo_pd(v2dZeros, v2dMinusZeros) : v2dZeros;
        v2dSignTi = (inverse != 0U) ? v2dZeros : _mm_unpacklo_pd(v2dZeros, v2dMinusZeros);
        v2dSign   = (inverse != 0U) ? v2dMinusZeros : v2dZeros;

        /* L2-blocking: complete Stage 2 + Radix-4/Radix-2 stages inside each blkSize window */
        blkSize = (n < RBD_FFT_BLOCK_SIZE) ? n : RBD_FFT_BLOCK_SIZE;
        for (blk = 0U; blk < n; blk += blkSize) {
            blkEnd = blk + blkSize;

            /* Stage 2 (half = 2, len = 4) */
            for (ii = blk; ii < blkEnd; ii += 4U) {
                v2dUr = _mm_loadu_pd(&out->re[ii]);
                v2dUi = _mm_loadu_pd(&out->im[ii]);
                v2dVr = _mm_loadu_pd(&out->re[ii + 2U]);
                v2dVi = _mm_loadu_pd(&out->im[ii + 2U]);

                /* Mix [v_r0, v_i1] and [v_i0, v_r1] and apply sign flips on Lane 1 */
                v2dTr = _mm_xor_pd(_mm_shuffle_pd(v2dVr, v2dVi, 0x2), v2dSignTr);
                v2dTi = _mm_xor_pd(_mm_shuffle_pd(v2dVi, v2dVr, 0x2), v2dSignTi);

                _mm_storeu_pd(&out->re[ii],      _mm_add_pd(v2dUr, v2dTr));
                _mm_storeu_pd(&out->im[ii],      _mm_add_pd(v2dUi, v2dTi));
                _mm_storeu_pd(&out->re[ii + 2U], _mm_sub_pd(v2dUr, v2dTr));
                _mm_storeu_pd(&out->im[ii + 2U], _mm_sub_pd(v2dUi, v2dTi));
            }

            /* Fused Radix-4 stages inside the L2 block */
            for (half = 4U; half < (blkSize >> 1U); half <<= 2U) {
                rbdFftRadix4StageV2dSse2(out->re, out->im, tw, blk, blkEnd, half, inverse);
            }
            /* Remaining single Radix-2 stage inside the L2 block (if odd stage count) */
            if (half < blkSize) {
                rbdFftRadix2StageV2dSse2(out->re, out->im, tw, blk, blkEnd, half, v2dSign);
            }
        }

        /* Outer stages (half >= blkSize): Radix-4 halves L3/RAM passes */
        for (half = blkSize; half < (n >> 1U); half <<= 2U) {
            rbdFftRadix4StageV2dSse2(out->re, out->im, tw, 0U, n, half, inverse);
        }
        /* Final Radix-2 stage (if odd number of outer stages) */
        if (half < n) {
            rbdFftRadix2StageV2dSse2(out->re, out->im, tw, 0U, n, half, v2dSign);
        }
    }

    /**
     * Phase 3: Final normalization for the inverse FFT
     * Applying $1/n$ once at the end avoids log2(n) intermediate scalings by 0.5,
     * cutting memory passes and minimizing rounding error accumulation
     */
    if (inverse != 0U) {
        v2dInvN = _mm_set1_pd(1.0 / (double)n);
        for (ii = 0U; ii < n; ii += V2D) {
            _mm_storeu_pd(&out->re[ii], _mm_mul_pd(_mm_loadu_pd(&out->re[ii]), v2dInvN));
            _mm_storeu_pd(&out->im[ii], _mm_mul_pd(_mm_loadu_pd(&out->im[ii]), v2dInvN));
        }
    }
}

#endif /* (defined(ARCH_X86) || defined(ARCH_AMD64)) && (CPU_ENABLE_SIMD != 0) */
