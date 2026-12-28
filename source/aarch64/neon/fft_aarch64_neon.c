/*
 *  Component: fft_aarch64_neon.c
 *  Fast Fourier Transform for RBD management - Optimized using AArch64 NEON instruction set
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
#include "../rbd_internal_aarch64.h"
#include "../fft_aarch64.h"


/**
 * rbdFftSinCosV2dNeon
 *
 * Compute sin(x) and cos(x) simultaneously for x in [0, pi/4] with AArch64 NEON 128bit
 *
 * Input:
 *      float64x2_t v2dX
 *
 * Output:
 *      float64x2_t *v2dSinOut
 *      float64x2_t *v2dCosOut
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
static inline ALWAYS_INLINE FUNCTION_TARGET("+simd") void rbdFftSinCosV2dNeon(
        float64x2_t v2dX,
        float64x2_t *v2dSinOut,
        float64x2_t *v2dCosOut)
{
    float64x2_t v2dX2;
    float64x2_t v2dX3;
    float64x2_t v2dX4;
    float64x2_t v2dSinPoly;
    float64x2_t v2dCosPoly;

    v2dX2 = vmulq_f64(v2dX, v2dX);
    v2dX3 = vmulq_f64(v2dX2, v2dX);
    v2dX4 = vmulq_f64(v2dX2, v2dX2);

    /* $\sin(x) = x + x^3 \cdot P_{sin}(x^2)$ on $[0, \pi / 4]$ */
    v2dSinPoly = vdupq_n_f64(RBD_SIN_C15);
    v2dSinPoly = vfmaq_f64(vdupq_n_f64(RBD_SIN_C13), v2dSinPoly, v2dX2);
    v2dSinPoly = vfmaq_f64(vdupq_n_f64(RBD_SIN_C11), v2dSinPoly, v2dX2);
    v2dSinPoly = vfmaq_f64(vdupq_n_f64(RBD_SIN_C9),  v2dSinPoly, v2dX2);
    v2dSinPoly = vfmaq_f64(vdupq_n_f64(RBD_SIN_C7),  v2dSinPoly, v2dX2);
    v2dSinPoly = vfmaq_f64(vdupq_n_f64(RBD_SIN_C5),  v2dSinPoly, v2dX2);
    v2dSinPoly = vfmaq_f64(vdupq_n_f64(RBD_SIN_C3),  v2dSinPoly, v2dX2);
    *v2dSinOut = vfmaq_f64(v2dX, v2dX3, v2dSinPoly);

    /* $\cos(x) = 1 - 0.5 \cdot x^2 + x^4 \cdot P_{cos}(x^2)$ on $[0, \pi / 4]$ */
    v2dCosPoly = vdupq_n_f64(RBD_COS_C16);
    v2dCosPoly = vfmaq_f64(vdupq_n_f64(RBD_COS_C14), v2dCosPoly, v2dX2);
    v2dCosPoly = vfmaq_f64(vdupq_n_f64(RBD_COS_C12), v2dCosPoly, v2dX2);
    v2dCosPoly = vfmaq_f64(vdupq_n_f64(RBD_COS_C10), v2dCosPoly, v2dX2);
    v2dCosPoly = vfmaq_f64(vdupq_n_f64(RBD_COS_C8),  v2dCosPoly, v2dX2);
    v2dCosPoly = vfmaq_f64(vdupq_n_f64(RBD_COS_C6),  v2dCosPoly, v2dX2);
    v2dCosPoly = vfmaq_f64(vdupq_n_f64(RBD_COS_C4),  v2dCosPoly, v2dX2);
    *v2dCosOut = vfmaq_f64(vfmsq_f64(v2dOnes, v2dHalfs, v2dX2), v2dX4, v2dCosPoly);
}

/**
 * rbdFftBitRevStage1TileV2dNeon
 *
 * Perform fused 2x2 bit-reversal transpose and Stage 1 butterfly (half = 1, W_2^0 = 1)
 * on a single 2x2 tile with AArch64 NEON 128bit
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
static inline ALWAYS_INLINE FUNCTION_TARGET("+simd") void rbdFftBitRevStage1TileV2dNeon(
        const double *inArr,
        double *outArr,
        unsigned int halfN,
        unsigned int srcOff,
        unsigned int dstOff)
{
    float64x2_t v2dA0;
    float64x2_t v2dA1;
    float64x2_t v2dSum;
    float64x2_t v2dDif;

    v2dA0 = vld1q_f64(&inArr[srcOff]);
    v2dA1 = vld1q_f64(&inArr[halfN + srcOff]);
    v2dSum = vaddq_f64(v2dA0, v2dA1);
    v2dDif = vsubq_f64(v2dA0, v2dA1);
    vst1q_f64(&outArr[dstOff],         vzip1q_f64(v2dSum, v2dDif));
    vst1q_f64(&outArr[halfN + dstOff], vzip2q_f64(v2dSum, v2dDif));
}

/**
 * rbdFftBitRevStage1PairV2dNeon
 *
 * Perform fused in-place 2x2 bit-reversal transpose and Stage 1 butterfly (half = 1, W_2^0 = 1)
 * on a symmetric pair of 2x2 tiles (offA <-> offB) with AArch64 NEON 128bit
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
static inline ALWAYS_INLINE FUNCTION_TARGET("+simd") void rbdFftBitRevStage1PairV2dNeon(
        double *arr,
        unsigned int halfN,
        unsigned int offA,
        unsigned int offB)
{
    float64x2_t v2dA0;
    float64x2_t v2dA1;
    float64x2_t v2dB0;
    float64x2_t v2dB1;
    float64x2_t v2dSumA;
    float64x2_t v2dDifA;
    float64x2_t v2dSumB;
    float64x2_t v2dDifB;

    v2dA0 = vld1q_f64(&arr[offA]);
    v2dA1 = vld1q_f64(&arr[halfN + offA]);
    v2dB0 = vld1q_f64(&arr[offB]);
    v2dB1 = vld1q_f64(&arr[halfN + offB]);

    v2dSumA = vaddq_f64(v2dA0, v2dA1);
    v2dDifA = vsubq_f64(v2dA0, v2dA1);
    v2dSumB = vaddq_f64(v2dB0, v2dB1);
    v2dDifB = vsubq_f64(v2dB0, v2dB1);

    vst1q_f64(&arr[offB],         vzip1q_f64(v2dSumA, v2dDifA));
    vst1q_f64(&arr[halfN + offB], vzip2q_f64(v2dSumA, v2dDifA));
    vst1q_f64(&arr[offA],         vzip1q_f64(v2dSumB, v2dDifB));
    vst1q_f64(&arr[halfN + offA], vzip2q_f64(v2dSumB, v2dDifB));
}

/**
 * rbdFftRadix2StageV2dNeon
 *
 * Execute a single Radix-2 butterfly stage of half-length half over [start, end)
 * with AArch64 NEON 128bit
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
 *  so twiddle conjugation is absorbed into vfmaq/vfmsq with zero sign-flip overhead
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
static inline ALWAYS_INLINE FUNCTION_TARGET("+simd") void rbdFftRadix2StageV2dNeon(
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
    float64x2_t v2dWr;
    float64x2_t v2dWi;
    float64x2_t v2dVr;
    float64x2_t v2dVi;
    float64x2_t v2dUr;
    float64x2_t v2dUi;
    float64x2_t v2dTr;
    float64x2_t v2dTi;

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
            for (jj = 0U; jj < half; jj += V2D) {
                v2dWr = vld1q_f64(&wRe[jj]);
                v2dWi = vld1q_f64(&wIm[jj]);
                v2dVr = vld1q_f64(&vRe[jj]);
                v2dVi = vld1q_f64(&vIm[jj]);

                /* Complex multiply with FMA: $t = w \cdot v$ */
                v2dTr = vfmsq_f64(vmulq_f64(v2dVr, v2dWr), v2dVi, v2dWi);
                v2dTi = vfmaq_f64(vmulq_f64(v2dVi, v2dWr), v2dVr, v2dWi);

                v2dUr = vld1q_f64(&uRe[jj]);
                v2dUi = vld1q_f64(&uIm[jj]);

                vst1q_f64(&uRe[jj], vaddq_f64(v2dUr, v2dTr));
                vst1q_f64(&uIm[jj], vaddq_f64(v2dUi, v2dTi));
                vst1q_f64(&vRe[jj], vsubq_f64(v2dUr, v2dTr));
                vst1q_f64(&vIm[jj], vsubq_f64(v2dUi, v2dTi));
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
                v2dWr = vld1q_f64(&wRe[jj]);
                v2dWi = vld1q_f64(&wIm[jj]);
                v2dVr = vld1q_f64(&vRe[jj]);
                v2dVi = vld1q_f64(&vIm[jj]);

                /* Complex multiply with FMA: $t = \bar{w} \cdot v$ */
                v2dTr = vfmaq_f64(vmulq_f64(v2dVr, v2dWr), v2dVi, v2dWi);
                v2dTi = vfmsq_f64(vmulq_f64(v2dVi, v2dWr), v2dVr, v2dWi);

                v2dUr = vld1q_f64(&uRe[jj]);
                v2dUi = vld1q_f64(&uIm[jj]);

                vst1q_f64(&uRe[jj], vaddq_f64(v2dUr, v2dTr));
                vst1q_f64(&uIm[jj], vaddq_f64(v2dUi, v2dTi));
                vst1q_f64(&vRe[jj], vsubq_f64(v2dUr, v2dTr));
                vst1q_f64(&vIm[jj], vsubq_f64(v2dUi, v2dTi));
            }
        }
    }
}

/**
 * rbdFftRadix4StageV2dNeon
 *
 * Execute two fused Radix-2 butterfly stages (half and 2 * half) as a single
 * Radix-4 pass over [start, end) with AArch64 NEON 128bit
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
 *  exploiting W_{4*half}^{jj + half} = -/+ i * W_{4*half}^{jj}) in registers using NEON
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
static inline ALWAYS_INLINE FUNCTION_TARGET("+simd") void rbdFftRadix4StageV2dNeon(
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
    float64x2_t v2dW1r;
    float64x2_t v2dW1i;
    float64x2_t v2dW2r;
    float64x2_t v2dW2i;
    float64x2_t v2dR0;
    float64x2_t v2dI0;
    float64x2_t v2dR1;
    float64x2_t v2dI1;
    float64x2_t v2dR2;
    float64x2_t v2dI2;
    float64x2_t v2dR3;
    float64x2_t v2dI3;
    float64x2_t v2dA0r;
    float64x2_t v2dA0i;
    float64x2_t v2dA1r;
    float64x2_t v2dA1i;
    float64x2_t v2dA2r;
    float64x2_t v2dA2i;
    float64x2_t v2dA3r;
    float64x2_t v2dA3i;
    float64x2_t v2dT1r;
    float64x2_t v2dT1i;
    float64x2_t v2dT2r;
    float64x2_t v2dT2i;
    float64x2_t v2dT3r;
    float64x2_t v2dT3i;
    float64x2_t v2dP3r;
    float64x2_t v2dP3i;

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
                v2dW1r = vld1q_f64(&w1Re[jj]);
                v2dW1i = vld1q_f64(&w1Im[jj]);

                /* Stage half on (x0, x1) */
                v2dR1 = vld1q_f64(&x1Re[jj]);
                v2dI1 = vld1q_f64(&x1Im[jj]);
                v2dT1r = vfmsq_f64(vmulq_f64(v2dR1, v2dW1r), v2dI1, v2dW1i);
                v2dT1i = vfmaq_f64(vmulq_f64(v2dI1, v2dW1r), v2dR1, v2dW1i);
                v2dR0 = vld1q_f64(&x0Re[jj]);
                v2dI0 = vld1q_f64(&x0Im[jj]);
                v2dA0r = vaddq_f64(v2dR0, v2dT1r);
                v2dA0i = vaddq_f64(v2dI0, v2dT1i);
                v2dA1r = vsubq_f64(v2dR0, v2dT1r);
                v2dA1i = vsubq_f64(v2dI0, v2dT1i);

                /* Stage half on (x2, x3) */
                v2dR3 = vld1q_f64(&x3Re[jj]);
                v2dI3 = vld1q_f64(&x3Im[jj]);
                v2dT3r = vfmsq_f64(vmulq_f64(v2dR3, v2dW1r), v2dI3, v2dW1i);
                v2dT3i = vfmaq_f64(vmulq_f64(v2dI3, v2dW1r), v2dR3, v2dW1i);
                v2dR2 = vld1q_f64(&x2Re[jj]);
                v2dI2 = vld1q_f64(&x2Im[jj]);
                v2dA2r = vaddq_f64(v2dR2, v2dT3r);
                v2dA2i = vaddq_f64(v2dI2, v2dT3i);
                v2dA3r = vsubq_f64(v2dR2, v2dT3r);
                v2dA3i = vsubq_f64(v2dI2, v2dT3i);

                /* Stage 2*half forward: t2 = w2 * a2, t3 = (-i) * (w2 * a3) */
                v2dW2r = vld1q_f64(&w2Re[jj]);
                v2dW2i = vld1q_f64(&w2Im[jj]);
                v2dT2r = vfmsq_f64(vmulq_f64(v2dA2r, v2dW2r), v2dA2i, v2dW2i);
                v2dT2i = vfmaq_f64(vmulq_f64(v2dA2i, v2dW2r), v2dA2r, v2dW2i);
                v2dP3r = vfmsq_f64(vmulq_f64(v2dA3r, v2dW2r), v2dA3i, v2dW2i);
                v2dP3i = vfmaq_f64(vmulq_f64(v2dA3i, v2dW2r), v2dA3r, v2dW2i);

                vst1q_f64(&x0Re[jj], vaddq_f64(v2dA0r, v2dT2r));
                vst1q_f64(&x0Im[jj], vaddq_f64(v2dA0i, v2dT2i));
                vst1q_f64(&x2Re[jj], vsubq_f64(v2dA0r, v2dT2r));
                vst1q_f64(&x2Im[jj], vsubq_f64(v2dA0i, v2dT2i));
                vst1q_f64(&x1Re[jj], vaddq_f64(v2dA1r, v2dP3i));
                vst1q_f64(&x1Im[jj], vsubq_f64(v2dA1i, v2dP3r));
                vst1q_f64(&x3Re[jj], vsubq_f64(v2dA1r, v2dP3i));
                vst1q_f64(&x3Im[jj], vaddq_f64(v2dA1i, v2dP3r));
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
                v2dW1r = vld1q_f64(&w1Re[jj]);
                v2dW1i = vld1q_f64(&w1Im[jj]);

                /* Stage half inverse on (x0, x1): conjugate w1 */
                v2dR1 = vld1q_f64(&x1Re[jj]);
                v2dI1 = vld1q_f64(&x1Im[jj]);
                v2dT1r = vfmaq_f64(vmulq_f64(v2dR1, v2dW1r), v2dI1, v2dW1i);
                v2dT1i = vfmsq_f64(vmulq_f64(v2dI1, v2dW1r), v2dR1, v2dW1i);
                v2dR0 = vld1q_f64(&x0Re[jj]);
                v2dI0 = vld1q_f64(&x0Im[jj]);
                v2dA0r = vaddq_f64(v2dR0, v2dT1r);
                v2dA0i = vaddq_f64(v2dI0, v2dT1i);
                v2dA1r = vsubq_f64(v2dR0, v2dT1r);
                v2dA1i = vsubq_f64(v2dI0, v2dT1i);

                /* Stage half inverse on (x2, x3): conjugate w1 */
                v2dR3 = vld1q_f64(&x3Re[jj]);
                v2dI3 = vld1q_f64(&x3Im[jj]);
                v2dT3r = vfmaq_f64(vmulq_f64(v2dR3, v2dW1r), v2dI3, v2dW1i);
                v2dT3i = vfmsq_f64(vmulq_f64(v2dI3, v2dW1r), v2dR3, v2dW1i);
                v2dR2 = vld1q_f64(&x2Re[jj]);
                v2dI2 = vld1q_f64(&x2Im[jj]);
                v2dA2r = vaddq_f64(v2dR2, v2dT3r);
                v2dA2i = vaddq_f64(v2dI2, v2dT3i);
                v2dA3r = vsubq_f64(v2dR2, v2dT3r);
                v2dA3i = vsubq_f64(v2dI2, v2dT3i);

                /* Stage 2*half inverse: t2 = conj(w2) * a2, t3 = (+i) * (conj(w2) * a3) */
                v2dW2r = vld1q_f64(&w2Re[jj]);
                v2dW2i = vld1q_f64(&w2Im[jj]);
                v2dT2r = vfmaq_f64(vmulq_f64(v2dA2r, v2dW2r), v2dA2i, v2dW2i);
                v2dT2i = vfmsq_f64(vmulq_f64(v2dA2i, v2dW2r), v2dA2r, v2dW2i);
                v2dP3r = vfmaq_f64(vmulq_f64(v2dA3r, v2dW2r), v2dA3i, v2dW2i);
                v2dP3i = vfmsq_f64(vmulq_f64(v2dA3i, v2dW2r), v2dA3r, v2dW2i);

                vst1q_f64(&x0Re[jj], vaddq_f64(v2dA0r, v2dT2r));
                vst1q_f64(&x0Im[jj], vaddq_f64(v2dA0i, v2dT2i));
                vst1q_f64(&x2Re[jj], vsubq_f64(v2dA0r, v2dT2r));
                vst1q_f64(&x2Im[jj], vsubq_f64(v2dA0i, v2dT2i));
                vst1q_f64(&x1Re[jj], vsubq_f64(v2dA1r, v2dP3i));
                vst1q_f64(&x1Im[jj], vaddq_f64(v2dA1i, v2dP3r));
                vst1q_f64(&x3Re[jj], vaddq_f64(v2dA1r, v2dP3i));
                vst1q_f64(&x3Im[jj], vsubq_f64(v2dA1i, v2dP3r));
            }
        }
    }
}


/**
 * rbdFftTwiddlesV2dNeon
 *
 * Compute the forward twiddle factor LUT for FFT/IFFT with AArch64 NEON 128bit
 *
 * Input:
 *      const unsigned int len
 *
 * Output:
 *      struct rbdComplexCurve *tw
 *
 * Description:
 *  This function computes the forward twiddle factor LUT for the Fast Fourier
 *  Transform (FFT)/Inverse Fast Fourier Transform (IFFT) exploiting AArch64 NEON 128bit,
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
HIDDEN FUNCTION_TARGET("+simd") void rbdFftTwiddlesV2dNeon(const unsigned int len, struct rbdComplexCurve *tw)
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
    float64x2_t v2dDTheta;
    float64x2_t v2dAngle;
    float64x2_t v2dCos;
    float64x2_t v2dSin;
    float64x2_t v2dNegCos;
    float64x2_t v2dNegSin;
    float64x2_t v2dRev;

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
                v2dDTheta = vdupq_n_f64(RBD_TWO_PI * (1.0 / (double)len));
                v2dAngle = vcombine_f64(vdup_n_f64(1.0), vdup_n_f64(2.0));

                for (ii = 1U; (ii + V2D) <= oct; ii += V2D) {
                    rbdFftSinCosV2dNeon(vmulq_f64(v2dAngle, v2dDTheta), &v2dSin, &v2dCos);
                    v2dNegCos = vnegq_f64(v2dCos);
                    v2dNegSin = vnegq_f64(v2dSin);

                    /* Octant 0: $\alpha = -\phi$ at [ii, ii + 1] */
                    vst1q_f64(&wRe[ii], v2dCos);
                    vst1q_f64(&wIm[ii], v2dNegSin);

                    /* Octant 1: $\alpha = -(\pi / 2 - \phi)$ at [q - ii - 1, q - ii] */
                    vst1q_f64(&wRe[q - ii - 1U], vextq_f64(v2dSin, v2dSin, 1));
                    v2dRev = vextq_f64(v2dNegCos, v2dNegCos, 1);
                    vst1q_f64(&wIm[q - ii - 1U], v2dRev);

                    /* Octant 2: $\alpha = -(\pi / 2 + \phi)$ at [q + ii, q + ii + 1] */
                    vst1q_f64(&wRe[q + ii], v2dNegSin);
                    vst1q_f64(&wIm[q + ii], v2dNegCos);

                    /* Octant 3: $\alpha = -(\pi - \phi)$ at [half - ii - 1, half - ii] */
                    vst1q_f64(&wRe[half - ii - 1U], v2dRev);
                    vst1q_f64(&wIm[half - ii - 1U], vextq_f64(v2dNegSin, v2dNegSin, 1));

                    v2dAngle = vaddq_f64(v2dAngle, v2dTwos);
                }

                /* Final 1-element SIMD tail (ii == oct - 1, Lane 0 holds oct - 1) */
                if (ii < oct) {
                    rbdFftSinCosV2dNeon(vmulq_f64(v2dAngle, v2dDTheta), &v2dSin, &v2dCos);
                    v2dNegCos = vnegq_f64(v2dCos);
                    v2dNegSin = vnegq_f64(v2dSin);

                    vst1_f64(&wRe[ii], vget_low_f64(v2dCos));
                    vst1_f64(&wIm[ii], vget_low_f64(v2dNegSin));
                    vst1_f64(&wRe[q - ii], vget_low_f64(v2dSin));
                    vst1_f64(&wIm[q - ii], vget_low_f64(v2dNegCos));
                    vst1_f64(&wRe[q + ii], vget_low_f64(v2dNegSin));
                    vst1_f64(&wIm[q + ii], vget_low_f64(v2dNegCos));
                    vst1_f64(&wRe[half - ii], vget_low_f64(v2dNegCos));
                    vst1_f64(&wIm[half - ii], vget_low_f64(v2dNegSin));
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
            vst1q_f64(&dstRe[ii], vuzp1q_f64(
                    vld1q_f64(&srcRe[ii << 1U]),
                    vld1q_f64(&srcRe[(ii << 1U) + 2U])));
            vst1q_f64(&dstIm[ii], vuzp1q_f64(
                    vld1q_f64(&srcIm[ii << 1U]),
                    vld1q_f64(&srcIm[(ii << 1U) + 2U])));
        }
    }
    if (half > 1U) {
        tw->re[1U] = 1.0;
        tw->im[1U] = 0.0;
    }
}

/**
 * rbdFftV2dNeon
 *
 * Compute the FFT/IFFT over a curve with AArch64 NEON 128bit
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
 *  iterative Radix-4/Radix-2 Cooley-Tukey algorithm exploiting AArch64 NEON 128bit.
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
HIDDEN FUNCTION_TARGET("+simd") void rbdFftV2dNeon(struct rbdComplexCurve *in, struct rbdComplexCurve *out,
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
    float64x2_t v2dInvN;
    float64x2_t v2dVr;
    float64x2_t v2dVi;
    float64x2_t v2dUr;
    float64x2_t v2dUi;
    float64x2_t v2dTr;
    float64x2_t v2dTi;

    n = in->len;

    /**
     * Phase 1 + Stage 1 (half = 1, len = 2):
     * Fused 2x2 blocked SIMD bit-reversal permutation and Stage 1 butterfly (W_2^0 = 1).
     * Splitting each log2(n)-bit index as (a | c | d) with 1-bit MSB a and 1-bit LSB d,
     * bitrev(a | c | d) = (d | bitrev(c) | a) maps 2x2 contiguous tiles cleanly in NEON.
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
            rbdFftBitRevStage1TileV2dNeon(out->re, out->re, halfN, 0U, 0U);
            rbdFftBitRevStage1TileV2dNeon(out->im, out->im, halfN, 0U, 0U);
            for (c = 1U, revC = 0U; c < q; ++c) {
                /* Advance bit-reversed middle index revC over log2(q) bits */
                bit = q >> 1U;
                while (revC & bit) {
                    revC ^= bit;
                    bit >>= 1U;
                }
                revC ^= bit;

                if (c < revC) {
                    rbdFftBitRevStage1PairV2dNeon(out->re, halfN, c << 1U, revC << 1U);
                    rbdFftBitRevStage1PairV2dNeon(out->im, halfN, c << 1U, revC << 1U);
                }
                else if (c == revC) {
                    rbdFftBitRevStage1TileV2dNeon(out->re, out->re, halfN, c << 1U, c << 1U);
                    rbdFftBitRevStage1TileV2dNeon(out->im, out->im, halfN, c << 1U, c << 1U);
                }
            }
        }
        else {
            /* Out-of-place: write every transposed + Stage 1 tile directly to out */
            rbdFftBitRevStage1TileV2dNeon(in->re, out->re, halfN, 0U, 0U);
            rbdFftBitRevStage1TileV2dNeon(in->im, out->im, halfN, 0U, 0U);
            for (c = 1U, revC = 0U; c < q; ++c) {
                bit = q >> 1U;
                while (revC & bit) {
                    revC ^= bit;
                    bit >>= 1U;
                }
                revC ^= bit;

                rbdFftBitRevStage1TileV2dNeon(in->re, out->re, halfN, c << 1U, revC << 1U);
                rbdFftBitRevStage1TileV2dNeon(in->im, out->im, halfN, c << 1U, revC << 1U);
            }
        }

        /* Phase 2 (L2-blocking): complete Stage 2 + Radix-4/Radix-2 stages inside each blkSize window */
        blkSize = (n < RBD_FFT_BLOCK_SIZE) ? n : RBD_FFT_BLOCK_SIZE;
        for (blk = 0U; blk < n; blk += blkSize) {
            blkEnd = blk + blkSize;

            /* Stage 2 (half = 2, len = 4): twiddle factors are $W_4^0 = 1$ and $W_4^1 = \mp i$ */
            if (inverse == 0U) {
                for (ii = blk; ii < blkEnd; ii += 4U) {
                    v2dUr = vld1q_f64(&out->re[ii]);
                    v2dUi = vld1q_f64(&out->im[ii]);
                    v2dVr = vld1q_f64(&out->re[ii + 2U]);
                    v2dVi = vld1q_f64(&out->im[ii + 2U]);

                    /* Forward: t_re = [v_r0, +v_i1], t_im = [v_i0, -v_r1] */
                    v2dTr = vcombine_f64(vget_low_f64(v2dVr), vget_high_f64(v2dVi));
                    v2dTi = vcombine_f64(vget_low_f64(v2dVi), vneg_f64(vget_high_f64(v2dVr)));

                    vst1q_f64(&out->re[ii],      vaddq_f64(v2dUr, v2dTr));
                    vst1q_f64(&out->im[ii],      vaddq_f64(v2dUi, v2dTi));
                    vst1q_f64(&out->re[ii + 2U], vsubq_f64(v2dUr, v2dTr));
                    vst1q_f64(&out->im[ii + 2U], vsubq_f64(v2dUi, v2dTi));
                }
            }
            else {
                for (ii = blk; ii < blkEnd; ii += 4U) {
                    v2dUr = vld1q_f64(&out->re[ii]);
                    v2dUi = vld1q_f64(&out->im[ii]);
                    v2dVr = vld1q_f64(&out->re[ii + 2U]);
                    v2dVi = vld1q_f64(&out->im[ii + 2U]);

                    /* Inverse: t_re = [v_r0, -v_i1], t_im = [v_i0, +v_r1] */
                    v2dTr = vcombine_f64(vget_low_f64(v2dVr), vneg_f64(vget_high_f64(v2dVi)));
                    v2dTi = vcombine_f64(vget_low_f64(v2dVi), vget_high_f64(v2dVr));

                    vst1q_f64(&out->re[ii],      vaddq_f64(v2dUr, v2dTr));
                    vst1q_f64(&out->im[ii],      vaddq_f64(v2dUi, v2dTi));
                    vst1q_f64(&out->re[ii + 2U], vsubq_f64(v2dUr, v2dTr));
                    vst1q_f64(&out->im[ii + 2U], vsubq_f64(v2dUi, v2dTi));
                }
            }

            /* Fused Radix-4 stages inside the L2 block */
            for (half = 4U; half < (blkSize >> 1U); half <<= 2U) {
                rbdFftRadix4StageV2dNeon(out->re, out->im, tw, blk, blkEnd, half, inverse);
            }
            /* Remaining single Radix-2 stage inside the L2 block (if odd stage count) */
            if (half < blkSize) {
                rbdFftRadix2StageV2dNeon(out->re, out->im, tw, blk, blkEnd, half, inverse);
            }
        }

        /* Outer stages (half >= blkSize): Radix-4 halves L3/RAM passes */
        for (half = blkSize; half < (n >> 1U); half <<= 2U) {
            rbdFftRadix4StageV2dNeon(out->re, out->im, tw, 0U, n, half, inverse);
        }
        /* Final Radix-2 stage (if odd number of outer stages) */
        if (half < n) {
            rbdFftRadix2StageV2dNeon(out->re, out->im, tw, 0U, n, half, inverse);
        }
    }

    /**
     * Phase 3: Final normalization for the inverse FFT
     * Applying $1/n$ once at the end avoids log2(n) intermediate scalings by 0.5,
     * cutting memory passes and minimizing rounding error accumulation
     */
    if (inverse != 0U) {
        v2dInvN = vdupq_n_f64(1.0 / (double)n);
        for (ii = 0U; ii < n; ii += V2D) {
            vst1q_f64(&out->re[ii], vmulq_f64(vld1q_f64(&out->re[ii]), v2dInvN));
            vst1q_f64(&out->im[ii], vmulq_f64(vld1q_f64(&out->im[ii]), v2dInvN));
        }
    }
}

#endif /* defined(ARCH_AARCH64) && (CPU_ENABLE_SIMD != 0) */
