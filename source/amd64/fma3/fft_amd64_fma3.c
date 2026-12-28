/*
 *  Component: fft_amd64_fma3.c
 *  Fast Fourier Transform for RBD management - Optimized using amd64 FMA3 instruction set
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

#if defined(ARCH_AMD64) && (CPU_ENABLE_SIMD != 0)
#include "../rbd_internal_amd64.h"
#include "../fft_amd64.h"


/**
 * rbdFftSinCosV4dFma3
 *
 * Compute sin(x) and cos(x) simultaneously for x in [0, pi/4] with amd64 FMA3 256bit
 *
 * Input:
 *      __m256d v4dX
 *
 * Output:
 *      __m256d *v4dSinOut
 *      __m256d *v4dCosOut
 *
 * Description:
 *  Evaluates degree-15 Taylor polynomial for sin(x) and degree-16 Taylor polynomial
 *  for cos(x) in FMA-fused Horner form on [0, pi/4] (no range reduction needed, accuracy <= 1 ULP)
 *
 * Parameters:
 *      v4dX: vector of 4 angles in [0, pi/4]
 *      v4dSinOut: pointer to output vector receiving sin(v4dX)
 *      v4dCosOut: pointer to output vector receiving cos(v4dX)
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("fma") void rbdFftSinCosV4dFma3(
        __m256d v4dX,
        __m256d *v4dSinOut,
        __m256d *v4dCosOut)
{
    __m256d v4dX2;
    __m256d v4dX3;
    __m256d v4dX4;
    __m256d v4dSinPoly;
    __m256d v4dCosPoly;

    v4dX2 = _mm256_mul_pd(v4dX, v4dX);
    v4dX3 = _mm256_mul_pd(v4dX2, v4dX);
    v4dX4 = _mm256_mul_pd(v4dX2, v4dX2);

    /* $\sin(x) = x + x^3 \cdot P_{sin}(x^2)$ on $[0, \pi / 4]$ */
    v4dSinPoly = _mm256_set1_pd(RBD_SIN_C15);
    v4dSinPoly = _mm256_fmadd_pd(v4dSinPoly, v4dX2, _mm256_set1_pd(RBD_SIN_C13));
    v4dSinPoly = _mm256_fmadd_pd(v4dSinPoly, v4dX2, _mm256_set1_pd(RBD_SIN_C11));
    v4dSinPoly = _mm256_fmadd_pd(v4dSinPoly, v4dX2, _mm256_set1_pd(RBD_SIN_C9));
    v4dSinPoly = _mm256_fmadd_pd(v4dSinPoly, v4dX2, _mm256_set1_pd(RBD_SIN_C7));
    v4dSinPoly = _mm256_fmadd_pd(v4dSinPoly, v4dX2, _mm256_set1_pd(RBD_SIN_C5));
    v4dSinPoly = _mm256_fmadd_pd(v4dSinPoly, v4dX2, _mm256_set1_pd(RBD_SIN_C3));
    *v4dSinOut = _mm256_fmadd_pd(v4dX3, v4dSinPoly, v4dX);

    /* $\cos(x) = 1 - 0.5 \cdot x^2 + x^4 \cdot P_{cos}(x^2)$ on $[0, \pi / 4]$ */
    v4dCosPoly = _mm256_set1_pd(RBD_COS_C16);
    v4dCosPoly = _mm256_fmadd_pd(v4dCosPoly, v4dX2, _mm256_set1_pd(RBD_COS_C14));
    v4dCosPoly = _mm256_fmadd_pd(v4dCosPoly, v4dX2, _mm256_set1_pd(RBD_COS_C12));
    v4dCosPoly = _mm256_fmadd_pd(v4dCosPoly, v4dX2, _mm256_set1_pd(RBD_COS_C10));
    v4dCosPoly = _mm256_fmadd_pd(v4dCosPoly, v4dX2, _mm256_set1_pd(RBD_COS_C8));
    v4dCosPoly = _mm256_fmadd_pd(v4dCosPoly, v4dX2, _mm256_set1_pd(RBD_COS_C6));
    v4dCosPoly = _mm256_fmadd_pd(v4dCosPoly, v4dX2, _mm256_set1_pd(RBD_COS_C4));
    *v4dCosOut = _mm256_fmadd_pd(v4dX4, v4dCosPoly, _mm256_fnmadd_pd(v4dHalfs, v4dX2, v4dOnes));
}

/**
 * rbdFftBitRevStage1TileV4dFma3
 *
 * Perform fused 4x4 bit-reversal transpose and Stage 1 butterfly (half = 1, W_2^0 = 1)
 * on a single 4x4 tile with amd64 FMA3 256bit
 *
 * Input:
 *      const double *inArr
 *      unsigned int quarterN
 *      unsigned int srcOff
 *      unsigned int dstOff
 *
 * Output:
 *      double *outArr
 *
 * Description:
 *  Loads four 4-double rows at stride quarterN (R0..R3), computes Stage 1 pairs
 *  (R0 +/- R2, R1 +/- R3) in parallel, and writes the bit-reversed 4x4 transpose
 *  (rows d = 0, 2, 1, 3) contiguously to outArr at dstOff + r * quarterN.
 *  Safe for in-place palindromic tiles (inArr == outArr and srcOff == dstOff).
 *
 * Parameters:
 *      inArr: source array (real or imaginary lane)
 *      outArr: destination array (real or imaginary lane)
 *      quarterN: quarter of FFT length (n / 4)
 *      srcOff: source offset (4 * c)
 *      dstOff: destination offset (4 * rev(c))
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("fma") void rbdFftBitRevStage1TileV4dFma3(
        const double *inArr,
        double *outArr,
        unsigned int quarterN,
        unsigned int srcOff,
        unsigned int dstOff)
{
    unsigned int halfN;
    unsigned int threeQ;
    __m256d v4dR0;
    __m256d v4dR1;
    __m256d v4dR2;
    __m256d v4dR3;
    __m256d v4dS0;
    __m256d v4dD0;
    __m256d v4dS1;
    __m256d v4dD1;
    __m256d v4dT0;
    __m256d v4dT1;
    __m256d v4dT2;
    __m256d v4dT3;

    halfN = quarterN << 1U;
    threeQ = halfN + quarterN;

    v4dR0 = _mm256_loadu_pd(&inArr[srcOff]);
    v4dR1 = _mm256_loadu_pd(&inArr[quarterN + srcOff]);
    v4dR2 = _mm256_loadu_pd(&inArr[halfN + srcOff]);
    v4dR3 = _mm256_loadu_pd(&inArr[threeQ + srcOff]);

    /* Stage 1 (W_2^0 = 1) across all 4 columns d = 0..3 in parallel */
    v4dS0 = _mm256_add_pd(v4dR0, v4dR2);
    v4dD0 = _mm256_sub_pd(v4dR0, v4dR2);
    v4dS1 = _mm256_add_pd(v4dR1, v4dR3);
    v4dD1 = _mm256_sub_pd(v4dR1, v4dR3);

    /* Bit-reversed 4x4 transpose: naturally orders output rows as d = 0, 2, 1, 3 */
    v4dT0 = _mm256_unpacklo_pd(v4dS0, v4dD0);
    v4dT1 = _mm256_unpackhi_pd(v4dS0, v4dD0);
    v4dT2 = _mm256_unpacklo_pd(v4dS1, v4dD1);
    v4dT3 = _mm256_unpackhi_pd(v4dS1, v4dD1);

    _mm256_storeu_pd(&outArr[dstOff],            _mm256_permute2f128_pd(v4dT0, v4dT2, 0x20));
    _mm256_storeu_pd(&outArr[quarterN + dstOff], _mm256_permute2f128_pd(v4dT0, v4dT2, 0x31));
    _mm256_storeu_pd(&outArr[halfN + dstOff],    _mm256_permute2f128_pd(v4dT1, v4dT3, 0x20));
    _mm256_storeu_pd(&outArr[threeQ + dstOff],   _mm256_permute2f128_pd(v4dT1, v4dT3, 0x31));
}

/**
 * rbdFftBitRevStage1PairV4dFma3
 *
 * Perform fused in-place 4x4 bit-reversal transpose and Stage 1 butterfly (half = 1, W_2^0 = 1)
 * on a symmetric pair of 4x4 tiles (offA <-> offB) with amd64 FMA3 256bit
 *
 * Input:
 *      unsigned int quarterN
 *      unsigned int offA
 *      unsigned int offB
 *
 * Output:
 *      double *arr
 *
 * Description:
 *  Loads both 4x4 tiles at offA and offB into AVX registers before storing, performing
 *  in-place bit-reversal exchange fused with Stage 1 (W_2^0 = 1) without aliasing.
 *
 * Parameters:
 *      arr: in-place array (real or imaginary lane)
 *      quarterN: quarter of FFT length (n / 4)
 *      offA: first tile offset (4 * c)
 *      offB: mirror tile offset (4 * rev(c))
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("fma") void rbdFftBitRevStage1PairV4dFma3(
        double *arr,
        unsigned int quarterN,
        unsigned int offA,
        unsigned int offB)
{
    unsigned int halfN;
    unsigned int threeQ;
    __m256d v4dA0;
    __m256d v4dA1;
    __m256d v4dA2;
    __m256d v4dA3;
    __m256d v4dB0;
    __m256d v4dB1;
    __m256d v4dB2;
    __m256d v4dB3;
    __m256d v4dS0;
    __m256d v4dD0;
    __m256d v4dS1;
    __m256d v4dD1;
    __m256d v4dT0;
    __m256d v4dT1;
    __m256d v4dT2;
    __m256d v4dT3;

    halfN = quarterN << 1U;
    threeQ = halfN + quarterN;

    /* Load both tiles before overwriting either destination */
    v4dA0 = _mm256_loadu_pd(&arr[offA]);
    v4dA1 = _mm256_loadu_pd(&arr[quarterN + offA]);
    v4dA2 = _mm256_loadu_pd(&arr[halfN + offA]);
    v4dA3 = _mm256_loadu_pd(&arr[threeQ + offA]);

    v4dB0 = _mm256_loadu_pd(&arr[offB]);
    v4dB1 = _mm256_loadu_pd(&arr[quarterN + offB]);
    v4dB2 = _mm256_loadu_pd(&arr[halfN + offB]);
    v4dB3 = _mm256_loadu_pd(&arr[threeQ + offB]);

    /* Transform tile A -> write to offB */
    v4dS0 = _mm256_add_pd(v4dA0, v4dA2);
    v4dD0 = _mm256_sub_pd(v4dA0, v4dA2);
    v4dS1 = _mm256_add_pd(v4dA1, v4dA3);
    v4dD1 = _mm256_sub_pd(v4dA1, v4dA3);

    v4dT0 = _mm256_unpacklo_pd(v4dS0, v4dD0);
    v4dT1 = _mm256_unpackhi_pd(v4dS0, v4dD0);
    v4dT2 = _mm256_unpacklo_pd(v4dS1, v4dD1);
    v4dT3 = _mm256_unpackhi_pd(v4dS1, v4dD1);

    _mm256_storeu_pd(&arr[offB],            _mm256_permute2f128_pd(v4dT0, v4dT2, 0x20));
    _mm256_storeu_pd(&arr[quarterN + offB], _mm256_permute2f128_pd(v4dT0, v4dT2, 0x31));
    _mm256_storeu_pd(&arr[halfN + offB],    _mm256_permute2f128_pd(v4dT1, v4dT3, 0x20));
    _mm256_storeu_pd(&arr[threeQ + offB],   _mm256_permute2f128_pd(v4dT1, v4dT3, 0x31));

    /* Transform tile B -> write to offA */
    v4dS0 = _mm256_add_pd(v4dB0, v4dB2);
    v4dD0 = _mm256_sub_pd(v4dB0, v4dB2);
    v4dS1 = _mm256_add_pd(v4dB1, v4dB3);
    v4dD1 = _mm256_sub_pd(v4dB1, v4dB3);

    v4dT0 = _mm256_unpacklo_pd(v4dS0, v4dD0);
    v4dT1 = _mm256_unpackhi_pd(v4dS0, v4dD0);
    v4dT2 = _mm256_unpacklo_pd(v4dS1, v4dD1);
    v4dT3 = _mm256_unpackhi_pd(v4dS1, v4dD1);

    _mm256_storeu_pd(&arr[offA],            _mm256_permute2f128_pd(v4dT0, v4dT2, 0x20));
    _mm256_storeu_pd(&arr[quarterN + offA], _mm256_permute2f128_pd(v4dT0, v4dT2, 0x31));
    _mm256_storeu_pd(&arr[halfN + offA],    _mm256_permute2f128_pd(v4dT1, v4dT3, 0x20));
    _mm256_storeu_pd(&arr[threeQ + offA],   _mm256_permute2f128_pd(v4dT1, v4dT3, 0x31));
}

/**
 * rbdFftBitRevStage1TileV2dFma3
 *
 * Perform fused 2x2 bit-reversal transpose and Stage 1 butterfly (half = 1, W_2^0 = 1)
 * on a single 2x2 tile with amd64 FMA3 128bit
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
static inline ALWAYS_INLINE FUNCTION_TARGET("fma") void rbdFftBitRevStage1TileV2dFma3(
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
 * rbdFftBitRevStage1PairV2dFma3
 *
 * Perform fused in-place 2x2 bit-reversal transpose and Stage 1 butterfly (half = 1, W_2^0 = 1)
 * on a symmetric pair of 2x2 tiles (offA <-> offB) with amd64 FMA3 128bit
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
static inline ALWAYS_INLINE FUNCTION_TARGET("fma") void rbdFftBitRevStage1PairV2dFma3(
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
 * rbdFftRadix2StageV4dFma3
 *
 * Execute a single Radix-2 butterfly stage of half-length half over [start, end)
 * with amd64 FMA3 256bit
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
 *  so twiddle conjugation is absorbed into fmadd/fmsub with zero sign-flip overhead
 *
 * Parameters:
 *      re: real part array
 *      im: imaginary part array
 *      tw: stage-contiguous forward twiddle LUT
 *      start: start index (multiple of 2 * half)
 *      end: end index (multiple of 2 * half)
 *      half: butterfly half-length (multiple of V4D)
 *      inverse: 0 for forward FFT, non-zero for inverse FFT
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("fma") void rbdFftRadix2StageV4dFma3(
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
    __m256d v4dWr;
    __m256d v4dWi;
    __m256d v4dVr;
    __m256d v4dVi;
    __m256d v4dUr;
    __m256d v4dUi;
    __m256d v4dTr;
    __m256d v4dTi;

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
            for (jj = 0U; jj < half; jj += V4D) {
                v4dWr = _mm256_loadu_pd(&wRe[jj]);
                v4dWi = _mm256_loadu_pd(&wIm[jj]);
                v4dVr = _mm256_loadu_pd(&vRe[jj]);
                v4dVi = _mm256_loadu_pd(&vIm[jj]);

                /* Complex multiply with FMA3: $t = w \cdot v$ */
                v4dTr = _mm256_fmsub_pd(v4dVr, v4dWr, _mm256_mul_pd(v4dVi, v4dWi));
                v4dTi = _mm256_fmadd_pd(v4dVr, v4dWi, _mm256_mul_pd(v4dVi, v4dWr));

                v4dUr = _mm256_loadu_pd(&uRe[jj]);
                v4dUi = _mm256_loadu_pd(&uIm[jj]);

                _mm256_storeu_pd(&uRe[jj], _mm256_add_pd(v4dUr, v4dTr));
                _mm256_storeu_pd(&uIm[jj], _mm256_add_pd(v4dUi, v4dTi));
                _mm256_storeu_pd(&vRe[jj], _mm256_sub_pd(v4dUr, v4dTr));
                _mm256_storeu_pd(&vIm[jj], _mm256_sub_pd(v4dUi, v4dTi));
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
            for (jj = 0U; jj < half; jj += V4D) {
                v4dWr = _mm256_loadu_pd(&wRe[jj]);
                v4dWi = _mm256_loadu_pd(&wIm[jj]);
                v4dVr = _mm256_loadu_pd(&vRe[jj]);
                v4dVi = _mm256_loadu_pd(&vIm[jj]);

                /* Complex multiply with FMA3: $t = \bar{w} \cdot v$ */
                v4dTr = _mm256_fmadd_pd(v4dVr, v4dWr, _mm256_mul_pd(v4dVi, v4dWi));
                v4dTi = _mm256_fmsub_pd(v4dVi, v4dWr, _mm256_mul_pd(v4dVr, v4dWi));

                v4dUr = _mm256_loadu_pd(&uRe[jj]);
                v4dUi = _mm256_loadu_pd(&uIm[jj]);

                _mm256_storeu_pd(&uRe[jj], _mm256_add_pd(v4dUr, v4dTr));
                _mm256_storeu_pd(&uIm[jj], _mm256_add_pd(v4dUi, v4dTi));
                _mm256_storeu_pd(&vRe[jj], _mm256_sub_pd(v4dUr, v4dTr));
                _mm256_storeu_pd(&vIm[jj], _mm256_sub_pd(v4dUi, v4dTi));
            }
        }
    }
}

/**
 * rbdFftRadix4StageV4dFma3
 *
 * Execute two fused Radix-2 butterfly stages (half and 2 * half) as a single
 * Radix-4 pass over [start, end) with amd64 FMA3 256bit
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
 *  exploiting W_{4*half}^{jj + half} = -/+ i * W_{4*half}^{jj}) in registers using FMA3
 *  instructions to halve memory traffic without modifying the stage-contiguous twiddle LUT
 *
 * Parameters:
 *      re: real part array
 *      im: imaginary part array
 *      tw: stage-contiguous forward twiddle LUT
 *      start: start index (multiple of 4 * half)
 *      end: end index (multiple of 4 * half)
 *      half: first-stage butterfly half-length (multiple of V4D)
 *      inverse: 0 for forward FFT, non-zero for inverse FFT
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("fma") void rbdFftRadix4StageV4dFma3(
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
    __m256d v4dW1r;
    __m256d v4dW1i;
    __m256d v4dW2r;
    __m256d v4dW2i;
    __m256d v4dR0;
    __m256d v4dI0;
    __m256d v4dR1;
    __m256d v4dI1;
    __m256d v4dR2;
    __m256d v4dI2;
    __m256d v4dR3;
    __m256d v4dI3;
    __m256d v4dA0r;
    __m256d v4dA0i;
    __m256d v4dA1r;
    __m256d v4dA1i;
    __m256d v4dA2r;
    __m256d v4dA2i;
    __m256d v4dA3r;
    __m256d v4dA3i;
    __m256d v4dT1r;
    __m256d v4dT1i;
    __m256d v4dT2r;
    __m256d v4dT2i;
    __m256d v4dT3r;
    __m256d v4dT3i;
    __m256d v4dP3r;
    __m256d v4dP3i;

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

            for (jj = 0U; jj < half; jj += V4D) {
                v4dW1r = _mm256_loadu_pd(&w1Re[jj]);
                v4dW1i = _mm256_loadu_pd(&w1Im[jj]);

                /* Stage half on (x0, x1) */
                v4dR1 = _mm256_loadu_pd(&x1Re[jj]);
                v4dI1 = _mm256_loadu_pd(&x1Im[jj]);
                v4dT1r = _mm256_fmsub_pd(v4dR1, v4dW1r, _mm256_mul_pd(v4dI1, v4dW1i));
                v4dT1i = _mm256_fmadd_pd(v4dR1, v4dW1i, _mm256_mul_pd(v4dI1, v4dW1r));
                v4dR0 = _mm256_loadu_pd(&x0Re[jj]);
                v4dI0 = _mm256_loadu_pd(&x0Im[jj]);
                v4dA0r = _mm256_add_pd(v4dR0, v4dT1r);
                v4dA0i = _mm256_add_pd(v4dI0, v4dT1i);
                v4dA1r = _mm256_sub_pd(v4dR0, v4dT1r);
                v4dA1i = _mm256_sub_pd(v4dI0, v4dT1i);

                /* Stage half on (x2, x3) */
                v4dR3 = _mm256_loadu_pd(&x3Re[jj]);
                v4dI3 = _mm256_loadu_pd(&x3Im[jj]);
                v4dT3r = _mm256_fmsub_pd(v4dR3, v4dW1r, _mm256_mul_pd(v4dI3, v4dW1i));
                v4dT3i = _mm256_fmadd_pd(v4dR3, v4dW1i, _mm256_mul_pd(v4dI3, v4dW1r));
                v4dR2 = _mm256_loadu_pd(&x2Re[jj]);
                v4dI2 = _mm256_loadu_pd(&x2Im[jj]);
                v4dA2r = _mm256_add_pd(v4dR2, v4dT3r);
                v4dA2i = _mm256_add_pd(v4dI2, v4dT3i);
                v4dA3r = _mm256_sub_pd(v4dR2, v4dT3r);
                v4dA3i = _mm256_sub_pd(v4dI2, v4dT3i);

                /* Stage 2*half forward: t2 = w2 * a2, t3 = (-i) * (w2 * a3) */
                v4dW2r = _mm256_loadu_pd(&w2Re[jj]);
                v4dW2i = _mm256_loadu_pd(&w2Im[jj]);
                v4dT2r = _mm256_fmsub_pd(v4dA2r, v4dW2r, _mm256_mul_pd(v4dA2i, v4dW2i));
                v4dT2i = _mm256_fmadd_pd(v4dA2r, v4dW2i, _mm256_mul_pd(v4dA2i, v4dW2r));
                v4dP3r = _mm256_fmsub_pd(v4dA3r, v4dW2r, _mm256_mul_pd(v4dA3i, v4dW2i));
                v4dP3i = _mm256_fmadd_pd(v4dA3r, v4dW2i, _mm256_mul_pd(v4dA3i, v4dW2r));

                _mm256_storeu_pd(&x0Re[jj], _mm256_add_pd(v4dA0r, v4dT2r));
                _mm256_storeu_pd(&x0Im[jj], _mm256_add_pd(v4dA0i, v4dT2i));
                _mm256_storeu_pd(&x2Re[jj], _mm256_sub_pd(v4dA0r, v4dT2r));
                _mm256_storeu_pd(&x2Im[jj], _mm256_sub_pd(v4dA0i, v4dT2i));
                _mm256_storeu_pd(&x1Re[jj], _mm256_add_pd(v4dA1r, v4dP3i));
                _mm256_storeu_pd(&x1Im[jj], _mm256_sub_pd(v4dA1i, v4dP3r));
                _mm256_storeu_pd(&x3Re[jj], _mm256_sub_pd(v4dA1r, v4dP3i));
                _mm256_storeu_pd(&x3Im[jj], _mm256_add_pd(v4dA1i, v4dP3r));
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

            for (jj = 0U; jj < half; jj += V4D) {
                v4dW1r = _mm256_loadu_pd(&w1Re[jj]);
                v4dW1i = _mm256_loadu_pd(&w1Im[jj]);

                /* Stage half inverse on (x0, x1): conjugate w1 */
                v4dR1 = _mm256_loadu_pd(&x1Re[jj]);
                v4dI1 = _mm256_loadu_pd(&x1Im[jj]);
                v4dT1r = _mm256_fmadd_pd(v4dR1, v4dW1r, _mm256_mul_pd(v4dI1, v4dW1i));
                v4dT1i = _mm256_fmsub_pd(v4dI1, v4dW1r, _mm256_mul_pd(v4dR1, v4dW1i));
                v4dR0 = _mm256_loadu_pd(&x0Re[jj]);
                v4dI0 = _mm256_loadu_pd(&x0Im[jj]);
                v4dA0r = _mm256_add_pd(v4dR0, v4dT1r);
                v4dA0i = _mm256_add_pd(v4dI0, v4dT1i);
                v4dA1r = _mm256_sub_pd(v4dR0, v4dT1r);
                v4dA1i = _mm256_sub_pd(v4dI0, v4dT1i);

                /* Stage half inverse on (x2, x3): conjugate w1 */
                v4dR3 = _mm256_loadu_pd(&x3Re[jj]);
                v4dI3 = _mm256_loadu_pd(&x3Im[jj]);
                v4dT3r = _mm256_fmadd_pd(v4dR3, v4dW1r, _mm256_mul_pd(v4dI3, v4dW1i));
                v4dT3i = _mm256_fmsub_pd(v4dI3, v4dW1r, _mm256_mul_pd(v4dR3, v4dW1i));
                v4dR2 = _mm256_loadu_pd(&x2Re[jj]);
                v4dI2 = _mm256_loadu_pd(&x2Im[jj]);
                v4dA2r = _mm256_add_pd(v4dR2, v4dT3r);
                v4dA2i = _mm256_add_pd(v4dI2, v4dT3i);
                v4dA3r = _mm256_sub_pd(v4dR2, v4dT3r);
                v4dA3i = _mm256_sub_pd(v4dI2, v4dT3i);

                /* Stage 2*half inverse: t2 = conj(w2) * a2, t3 = (+i) * (conj(w2) * a3) */
                v4dW2r = _mm256_loadu_pd(&w2Re[jj]);
                v4dW2i = _mm256_loadu_pd(&w2Im[jj]);
                v4dT2r = _mm256_fmadd_pd(v4dA2r, v4dW2r, _mm256_mul_pd(v4dA2i, v4dW2i));
                v4dT2i = _mm256_fmsub_pd(v4dA2i, v4dW2r, _mm256_mul_pd(v4dA2r, v4dW2i));
                v4dP3r = _mm256_fmadd_pd(v4dA3r, v4dW2r, _mm256_mul_pd(v4dA3i, v4dW2i));
                v4dP3i = _mm256_fmsub_pd(v4dA3i, v4dW2r, _mm256_mul_pd(v4dA3r, v4dW2i));

                _mm256_storeu_pd(&x0Re[jj], _mm256_add_pd(v4dA0r, v4dT2r));
                _mm256_storeu_pd(&x0Im[jj], _mm256_add_pd(v4dA0i, v4dT2i));
                _mm256_storeu_pd(&x2Re[jj], _mm256_sub_pd(v4dA0r, v4dT2r));
                _mm256_storeu_pd(&x2Im[jj], _mm256_sub_pd(v4dA0i, v4dT2i));
                _mm256_storeu_pd(&x1Re[jj], _mm256_sub_pd(v4dA1r, v4dP3i));
                _mm256_storeu_pd(&x1Im[jj], _mm256_add_pd(v4dA1i, v4dP3r));
                _mm256_storeu_pd(&x3Re[jj], _mm256_add_pd(v4dA1r, v4dP3i));
                _mm256_storeu_pd(&x3Im[jj], _mm256_sub_pd(v4dA1i, v4dP3r));
            }
        }
    }
}

/**
 * rbdFftRadix2StageV2dFma3
 *
 * Execute a single Radix-2 butterfly stage of half-length half over [start, end)
 * with amd64 FMA3 128bit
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
 *  so twiddle conjugation is absorbed into fmadd/fmsub with zero sign-flip overhead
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
static inline ALWAYS_INLINE FUNCTION_TARGET("fma") void rbdFftRadix2StageV2dFma3(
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

    if (inverse == 0U) {
        for (ii = start; ii < end; ii += len) {
            uRe = re + ii;
            uIm = im + ii;
            vRe = uRe + half;
            vIm = uIm + half;
            for (jj = 0U; jj < half; jj += V2D) {
                v2dWr = _mm_loadu_pd(&wRe[jj]);
                v2dWi = _mm_loadu_pd(&wIm[jj]);
                v2dVr = _mm_loadu_pd(&vRe[jj]);
                v2dVi = _mm_loadu_pd(&vIm[jj]);

                v2dTr = _mm_fmsub_pd(v2dVr, v2dWr, _mm_mul_pd(v2dVi, v2dWi));
                v2dTi = _mm_fmadd_pd(v2dVr, v2dWi, _mm_mul_pd(v2dVi, v2dWr));

                v2dUr = _mm_loadu_pd(&uRe[jj]);
                v2dUi = _mm_loadu_pd(&uIm[jj]);

                _mm_storeu_pd(&uRe[jj], _mm_add_pd(v2dUr, v2dTr));
                _mm_storeu_pd(&uIm[jj], _mm_add_pd(v2dUi, v2dTi));
                _mm_storeu_pd(&vRe[jj], _mm_sub_pd(v2dUr, v2dTr));
                _mm_storeu_pd(&vIm[jj], _mm_sub_pd(v2dUi, v2dTi));
            }
        }
    }
    else {
        for (ii = start; ii < end; ii += len) {
            uRe = re + ii;
            uIm = im + ii;
            vRe = uRe + half;
            vIm = uIm + half;
            for (jj = 0U; jj < half; jj += V2D) {
                v2dWr = _mm_loadu_pd(&wRe[jj]);
                v2dWi = _mm_loadu_pd(&wIm[jj]);
                v2dVr = _mm_loadu_pd(&vRe[jj]);
                v2dVi = _mm_loadu_pd(&vIm[jj]);

                v2dTr = _mm_fmadd_pd(v2dVr, v2dWr, _mm_mul_pd(v2dVi, v2dWi));
                v2dTi = _mm_fmsub_pd(v2dVi, v2dWr, _mm_mul_pd(v2dVr, v2dWi));

                v2dUr = _mm_loadu_pd(&uRe[jj]);
                v2dUi = _mm_loadu_pd(&uIm[jj]);

                _mm_storeu_pd(&uRe[jj], _mm_add_pd(v2dUr, v2dTr));
                _mm_storeu_pd(&uIm[jj], _mm_add_pd(v2dUi, v2dTi));
                _mm_storeu_pd(&vRe[jj], _mm_sub_pd(v2dUr, v2dTr));
                _mm_storeu_pd(&vIm[jj], _mm_sub_pd(v2dUi, v2dTi));
            }
        }
    }
}


/**
 * rbdFftTwiddlesV4dFma3
 *
 * Compute the forward twiddle factor LUT for FFT/IFFT with amd64 FMA3 256bit
 *
 * Input:
 *      const unsigned int len
 *
 * Output:
 *      struct rbdComplexCurve *tw
 *
 * Description:
 *  This function computes the forward twiddle factor LUT for the Fast Fourier
 *  Transform (FFT)/Inverse Fast Fourier Transform (IFFT) exploiting amd64 FMA3 256bit,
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
HIDDEN FUNCTION_TARGET("fma") void rbdFftTwiddlesV4dFma3(const unsigned int len, struct rbdComplexCurve *tw)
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
    __m256d v4dDTheta;
    __m256d v4dStep;
    __m256d v4dAngle;
    __m256d v4dCos;
    __m256d v4dSin;
    __m256d v4dNegCos;
    __m256d v4dNegSin;
    __m256d v4dRev;
    __m256d v4dS0;
    __m256d v4dS1;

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
                v4dDTheta = _mm256_set1_pd(RBD_TWO_PI * (1.0 / (double)len));
                v4dStep = _mm256_set1_pd(4.0);
                v4dAngle = _mm256_set_pd(4.0, 3.0, 2.0, 1.0);

                for (ii = 1U; (ii + V4D) <= oct; ii += V4D) {
                    rbdFftSinCosV4dFma3(_mm256_mul_pd(v4dAngle, v4dDTheta), &v4dSin, &v4dCos);
                    v4dNegCos = _mm256_xor_pd(v4dCos, v4dMinusZeros);
                    v4dNegSin = _mm256_xor_pd(v4dSin, v4dMinusZeros);

                    /* Octant 0: $\alpha = -\phi$ at [ii .. ii + 3] */
                    _mm256_storeu_pd(&wRe[ii], v4dCos);
                    _mm256_storeu_pd(&wIm[ii], v4dNegSin);

                    /* Octant 1: $\alpha = -(\pi / 2 - \phi)$ at [q - ii - 3 .. q - ii] */
                    v4dRev = _mm256_permute_pd(_mm256_permute2f128_pd(v4dSin, v4dSin, 0x01), 0x5);
                    _mm256_storeu_pd(&wRe[q - ii - 3U], v4dRev);
                    v4dRev = _mm256_permute_pd(_mm256_permute2f128_pd(v4dNegCos, v4dNegCos, 0x01), 0x5);
                    _mm256_storeu_pd(&wIm[q - ii - 3U], v4dRev);

                    /* Octant 2: $\alpha = -(\pi / 2 + \phi)$ at [q + ii .. q + ii + 3] */
                    _mm256_storeu_pd(&wRe[q + ii], v4dNegSin);
                    _mm256_storeu_pd(&wIm[q + ii], v4dNegCos);

                    /* Octant 3: $\alpha = -(\pi - \phi)$ at [half - ii - 3 .. half - ii] */
                    _mm256_storeu_pd(&wRe[half - ii - 3U], v4dRev);
                    v4dRev = _mm256_permute_pd(_mm256_permute2f128_pd(v4dNegSin, v4dNegSin, 0x01), 0x5);
                    _mm256_storeu_pd(&wIm[half - ii - 3U], v4dRev);

                    v4dAngle = _mm256_add_pd(v4dAngle, v4dStep);
                }

                /* Remaining SIMD tail (3 elements for oct >= 4, or 1 element for oct == 2) */
                if (ii < oct) {
                    rbdFftSinCosV4dFma3(_mm256_mul_pd(v4dAngle, v4dDTheta), &v4dSin, &v4dCos);
                    v4dNegCos = _mm256_xor_pd(v4dCos, v4dMinusZeros);
                    v4dNegSin = _mm256_xor_pd(v4dSin, v4dMinusZeros);

                    if ((ii + V2D) <= oct) {
                        _mm_storeu_pd(&wRe[ii], _mm256_castpd256_pd128(v4dCos));
                        _mm_storeu_pd(&wIm[ii], _mm256_castpd256_pd128(v4dNegSin));
                        _mm_storeu_pd(&wRe[q - ii - 1U], _mm_shuffle_pd(_mm256_castpd256_pd128(v4dSin), _mm256_castpd256_pd128(v4dSin), 0x1));
                        _mm_storeu_pd(&wIm[q - ii - 1U], _mm_shuffle_pd(_mm256_castpd256_pd128(v4dNegCos), _mm256_castpd256_pd128(v4dNegCos), 0x1));
                        _mm_storeu_pd(&wRe[q + ii], _mm256_castpd256_pd128(v4dNegSin));
                        _mm_storeu_pd(&wIm[q + ii], _mm256_castpd256_pd128(v4dNegCos));
                        _mm_storeu_pd(&wRe[half - ii - 1U], _mm_shuffle_pd(_mm256_castpd256_pd128(v4dNegCos), _mm256_castpd256_pd128(v4dNegCos), 0x1));
                        _mm_storeu_pd(&wIm[half - ii - 1U], _mm_shuffle_pd(_mm256_castpd256_pd128(v4dNegSin), _mm256_castpd256_pd128(v4dNegSin), 0x1));

                        v4dCos = _mm256_permute2f128_pd(v4dCos, v4dCos, 0x01);
                        v4dSin = _mm256_permute2f128_pd(v4dSin, v4dSin, 0x01);
                        v4dNegCos = _mm256_permute2f128_pd(v4dNegCos, v4dNegCos, 0x01);
                        v4dNegSin = _mm256_permute2f128_pd(v4dNegSin, v4dNegSin, 0x01);
                        ii += V2D;
                    }
                    if (ii < oct) {
                        _mm_store_sd(&wRe[ii], _mm256_castpd256_pd128(v4dCos));
                        _mm_store_sd(&wIm[ii], _mm256_castpd256_pd128(v4dNegSin));
                        _mm_store_sd(&wRe[q - ii], _mm256_castpd256_pd128(v4dSin));
                        _mm_store_sd(&wIm[q - ii], _mm256_castpd256_pd128(v4dNegCos));
                        _mm_store_sd(&wRe[q + ii], _mm256_castpd256_pd128(v4dNegSin));
                        _mm_store_sd(&wIm[q + ii], _mm256_castpd256_pd128(v4dNegCos));
                        _mm_store_sd(&wRe[half - ii], _mm256_castpd256_pd128(v4dNegCos));
                        _mm_store_sd(&wIm[half - ii], _mm256_castpd256_pd128(v4dNegSin));
                    }
                }
            }
        }
    }

    /**
     * Populate coarser stages top-down by decimation-by-2:
     * stage $s$ at $[s .. 2 \cdot s - 1]$ takes the even-indexed twiddles of stage $2 \cdot s$
     */
    for (stage = half >> 1U; stage >= V4D; stage >>= 1U) {
        srcRe = tw->re + (stage << 1U);
        srcIm = tw->im + (stage << 1U);
        dstRe = tw->re + stage;
        dstIm = tw->im + stage;
        for (ii = 0U; ii < stage; ii += V4D) {
            v4dS0 = _mm256_loadu_pd(&srcRe[ii << 1U]);
            v4dS1 = _mm256_loadu_pd(&srcRe[(ii << 1U) + 4U]);
            _mm256_storeu_pd(&dstRe[ii], _mm256_unpacklo_pd(
                    _mm256_permute2f128_pd(v4dS0, v4dS1, 0x20),
                    _mm256_permute2f128_pd(v4dS0, v4dS1, 0x31)));

            v4dS0 = _mm256_loadu_pd(&srcIm[ii << 1U]);
            v4dS1 = _mm256_loadu_pd(&srcIm[(ii << 1U) + 4U]);
            _mm256_storeu_pd(&dstIm[ii], _mm256_unpacklo_pd(
                    _mm256_permute2f128_pd(v4dS0, v4dS1, 0x20),
                    _mm256_permute2f128_pd(v4dS0, v4dS1, 0x31)));
        }
    }
    /* Coarsest stages (half = 2 and half = 1) */
    if (half >= 4U) {
        tw->re[2U] = 1.0;
        tw->im[2U] = 0.0;
        tw->re[3U] = 0.0;
        tw->im[3U] = -1.0;
    }
    if (half > 1U) {
        tw->re[1U] = 1.0;
        tw->im[1U] = 0.0;
    }
}

/**
 * rbdFftV4dFma3
 *
 * Compute the FFT/IFFT over a curve with amd64 FMA3 256bit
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
 *  iterative Radix-4/Radix-2 Cooley-Tukey algorithm exploiting amd64 FMA3 256bit.
 *  It uses the Decimation-In-Time (DIT) formulation: Phase 1 fuses 4x4 blocked SIMD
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
HIDDEN FUNCTION_TARGET("fma") void rbdFftV4dFma3(struct rbdComplexCurve *in, struct rbdComplexCurve *out,
        const struct rbdComplexCurve *tw, const unsigned char inverse)
{
    unsigned int n;
    unsigned int quarterN;
    unsigned int numTiles;
    unsigned int c;
    unsigned int revC;
    unsigned int bit;
    unsigned int ii;
    unsigned int blk;
    unsigned int blkSize;
    unsigned int blkEnd;
    unsigned int half;
    __m256d v4dSignHi;
    __m256d v4dSignTr;
    __m256d v4dSignTi;
    __m256d v4dInvN;
    __m256d v4dA;
    __m256d v4dB;
    __m256d v4dP;
    __m256d v4dM;
    __m256d v4dVr;
    __m256d v4dVi;
    __m256d v4dUr;
    __m256d v4dUi;
    __m256d v4dTr;
    __m256d v4dTi;

    n = in->len;

    /**
     * Phase 1 + Stage 1 (half = 1, len = 2):
     * Fused 4x4 blocked SIMD bit-reversal permutation and Stage 1 butterfly (W_2^0 = 1).
     * Splitting each log2(n)-bit index as (a | c | d) with 2-bit MSB a and 2-bit LSB d,
     * bitrev(a | c | d) = (bitrev2(d) | bitrev(c) | bitrev2(a)) maps 4x4 tiles in FMA3.
     */
    quarterN = n >> 2U;
    numTiles = n >> 4U;
    if ((in->re == out->re) && (in->im == out->im)) {
        /* In-place: c = 0 is always palindromic (rev(0) = 0) */
        rbdFftBitRevStage1TileV4dFma3(out->re, out->re, quarterN, 0U, 0U);
        rbdFftBitRevStage1TileV4dFma3(out->im, out->im, quarterN, 0U, 0U);
        for (c = 1U, revC = 0U; c < numTiles; ++c) {
            /* Advance bit-reversed middle index revC over log2(numTiles) bits */
            bit = numTiles >> 1U;
            while (revC & bit) {
                revC ^= bit;
                bit >>= 1U;
            }
            revC ^= bit;

            if (c < revC) {
                rbdFftBitRevStage1PairV4dFma3(out->re, quarterN, c << 2U, revC << 2U);
                rbdFftBitRevStage1PairV4dFma3(out->im, quarterN, c << 2U, revC << 2U);
            }
            else if (c == revC) {
                rbdFftBitRevStage1TileV4dFma3(out->re, out->re, quarterN, c << 2U, c << 2U);
                rbdFftBitRevStage1TileV4dFma3(out->im, out->im, quarterN, c << 2U, c << 2U);
            }
        }
    }
    else {
        /* Out-of-place: write every transposed + Stage 1 tile directly to out */
        rbdFftBitRevStage1TileV4dFma3(in->re, out->re, quarterN, 0U, 0U);
        rbdFftBitRevStage1TileV4dFma3(in->im, out->im, quarterN, 0U, 0U);
        for (c = 1U, revC = 0U; c < numTiles; ++c) {
            bit = numTiles >> 1U;
            while (revC & bit) {
                revC ^= bit;
                bit >>= 1U;
            }
            revC ^= bit;

            rbdFftBitRevStage1TileV4dFma3(in->re, out->re, quarterN, c << 2U, revC << 2U);
            rbdFftBitRevStage1TileV4dFma3(in->im, out->im, quarterN, c << 2U, revC << 2U);
        }
    }

    /**
     * Phase 2 (L2-blocking + Radix-4/Radix-2 stages):
     * - Stage 2 (half = 2, len = 4): twiddle factors are $W_4^0 = 1$ and $W_4^1 = \mp i$
     *   Forward (inverse == 0): t_re = [v_r0a, +v_i1a, v_r0b, +v_i1b], t_im = [v_i0a, -v_r1a, v_i0b, -v_r1b]
     *   Inverse (inverse != 0): t_re = [v_r0a, -v_i1a, v_r0b, -v_i1b], t_im = [v_i0a, +v_r1a, v_i0b, +v_r1b]
     */
    v4dSignHi = _mm256_unpacklo_pd(v4dZeros, v4dMinusZeros);
    v4dSignTr = (inverse != 0U) ? v4dSignHi : v4dZeros;
    v4dSignTi = (inverse != 0U) ? v4dZeros : v4dSignHi;

    /* L2-blocking: complete Stage 2 + Radix-4/Radix-2 stages inside each blkSize window */
    blkSize = (n < RBD_FFT_BLOCK_SIZE) ? n : RBD_FFT_BLOCK_SIZE;
    for (blk = 0U; blk < n; blk += blkSize) {
        blkEnd = blk + blkSize;

        /* Stage 2 (half = 2, len = 4): two length-4 blocks (8 complex samples) per iteration */
        for (ii = blk; ii < blkEnd; ii += 8U) {
            v4dA = _mm256_loadu_pd(&out->re[ii]);
            v4dB = _mm256_loadu_pd(&out->re[ii + 4U]);
            v4dUr = _mm256_permute2f128_pd(v4dA, v4dB, 0x20);
            v4dVr = _mm256_permute2f128_pd(v4dA, v4dB, 0x31);

            v4dA = _mm256_loadu_pd(&out->im[ii]);
            v4dB = _mm256_loadu_pd(&out->im[ii + 4U]);
            v4dUi = _mm256_permute2f128_pd(v4dA, v4dB, 0x20);
            v4dVi = _mm256_permute2f128_pd(v4dA, v4dB, 0x31);

            /* Mix [v_r0, v_i1] and [v_i0, v_r1] in both 128-bit lanes and flip odd lanes */
            v4dTr = _mm256_xor_pd(_mm256_shuffle_pd(v4dVr, v4dVi, 0xA), v4dSignTr);
            v4dTi = _mm256_xor_pd(_mm256_shuffle_pd(v4dVi, v4dVr, 0xA), v4dSignTi);

            v4dP = _mm256_add_pd(v4dUr, v4dTr);
            v4dM = _mm256_sub_pd(v4dUr, v4dTr);
            _mm256_storeu_pd(&out->re[ii],      _mm256_permute2f128_pd(v4dP, v4dM, 0x20));
            _mm256_storeu_pd(&out->re[ii + 4U], _mm256_permute2f128_pd(v4dP, v4dM, 0x31));

            v4dP = _mm256_add_pd(v4dUi, v4dTi);
            v4dM = _mm256_sub_pd(v4dUi, v4dTi);
            _mm256_storeu_pd(&out->im[ii],      _mm256_permute2f128_pd(v4dP, v4dM, 0x20));
            _mm256_storeu_pd(&out->im[ii + 4U], _mm256_permute2f128_pd(v4dP, v4dM, 0x31));
        }

        /* Fused Radix-4 stages inside the L2 block */
        for (half = 4U; half < (blkSize >> 1U); half <<= 2U) {
            rbdFftRadix4StageV4dFma3(out->re, out->im, tw, blk, blkEnd, half, inverse);
        }
        /* Remaining single Radix-2 stage inside the L2 block (if odd stage count) */
        if (half < blkSize) {
            rbdFftRadix2StageV4dFma3(out->re, out->im, tw, blk, blkEnd, half, inverse);
        }
    }

    /* Outer stages (half >= blkSize): Radix-4 halves L3/RAM passes */
    for (half = blkSize; half < (n >> 1U); half <<= 2U) {
        rbdFftRadix4StageV4dFma3(out->re, out->im, tw, 0U, n, half, inverse);
    }
    /* Final Radix-2 stage (if odd number of outer stages) */
    if (half < n) {
        rbdFftRadix2StageV4dFma3(out->re, out->im, tw, 0U, n, half, inverse);
    }

    /**
     * Phase 3: Final normalization for the inverse FFT
     * Applying $1/n$ once at the end avoids log2(n) intermediate scalings by 0.5,
     * cutting memory passes and minimizing rounding error accumulation
     */
    if (inverse != 0U) {
        v4dInvN = _mm256_set1_pd(1.0 / (double)n);
        for (ii = 0U; ii < n; ii += V4D) {
            _mm256_storeu_pd(&out->re[ii], _mm256_mul_pd(_mm256_loadu_pd(&out->re[ii]), v4dInvN));
            _mm256_storeu_pd(&out->im[ii], _mm256_mul_pd(_mm256_loadu_pd(&out->im[ii]), v4dInvN));
        }
    }
}

/**
 * rbdFftV2dFma3
 *
 * Compute the FFT/IFFT over a small curve with amd64 FMA3 128bit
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
 *  iterative Radix-2 Cooley-Tukey algorithm exploiting amd64 FMA3 128bit.
 *  It uses the Decimation-In-Time (DIT) formulation: Phase 1 fuses 2x2 blocked SIMD
 *  bit-reversal permutation with Stage 1 (half = 1), followed by Stage 2 (half = 2)
 *  and general Radix-2 butterfly stages using stage-contiguous twiddles.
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
HIDDEN FUNCTION_TARGET("fma") void rbdFftV2dFma3(struct rbdComplexCurve *in, struct rbdComplexCurve *out,
        const struct rbdComplexCurve *tw, const unsigned char inverse)
{
    unsigned int n;
    unsigned int halfN;
    unsigned int q;
    unsigned int c;
    unsigned int revC;
    unsigned int bit;
    unsigned int ii;
    unsigned int half;
    double s1dUr;
    double s1dUi;
    double s1dVr;
    double s1dVi;
    __m128d v2dSignHi;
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
            rbdFftBitRevStage1TileV2dFma3(out->re, out->re, halfN, 0U, 0U);
            rbdFftBitRevStage1TileV2dFma3(out->im, out->im, halfN, 0U, 0U);
            for (c = 1U, revC = 0U; c < q; ++c) {
                bit = q >> 1U;
                while (revC & bit) {
                    revC ^= bit;
                    bit >>= 1U;
                }
                revC ^= bit;

                if (c < revC) {
                    rbdFftBitRevStage1PairV2dFma3(out->re, halfN, c << 1U, revC << 1U);
                    rbdFftBitRevStage1PairV2dFma3(out->im, halfN, c << 1U, revC << 1U);
                }
                else if (c == revC) {
                    rbdFftBitRevStage1TileV2dFma3(out->re, out->re, halfN, c << 1U, c << 1U);
                    rbdFftBitRevStage1TileV2dFma3(out->im, out->im, halfN, c << 1U, c << 1U);
                }
            }
        }
        else {
            rbdFftBitRevStage1TileV2dFma3(in->re, out->re, halfN, 0U, 0U);
            rbdFftBitRevStage1TileV2dFma3(in->im, out->im, halfN, 0U, 0U);
            for (c = 1U, revC = 0U; c < q; ++c) {
                bit = q >> 1U;
                while (revC & bit) {
                    revC ^= bit;
                    bit >>= 1U;
                }
                revC ^= bit;

                rbdFftBitRevStage1TileV2dFma3(in->re, out->re, halfN, c << 1U, revC << 1U);
                rbdFftBitRevStage1TileV2dFma3(in->im, out->im, halfN, c << 1U, revC << 1U);
            }
        }

        /* Stage 2 (half = 2, len = 4): twiddle factors are $W_4^0 = 1$ and $W_4^1 = \mp i$ */
        v2dSignHi = _mm_unpacklo_pd(v2dZeros, v2dMinusZeros);
        v2dSignTr = (inverse != 0U) ? v2dSignHi : v2dZeros;
        v2dSignTi = (inverse != 0U) ? v2dZeros : v2dSignHi;
        for (ii = 0U; ii < n; ii += 4U) {
            v2dUr = _mm_loadu_pd(&out->re[ii]);
            v2dUi = _mm_loadu_pd(&out->im[ii]);
            v2dVr = _mm_loadu_pd(&out->re[ii + 2U]);
            v2dVi = _mm_loadu_pd(&out->im[ii + 2U]);

            v2dTr = _mm_xor_pd(_mm_shuffle_pd(v2dVr, v2dVi, 0x2), v2dSignTr);
            v2dTi = _mm_xor_pd(_mm_shuffle_pd(v2dVi, v2dVr, 0x2), v2dSignTi);

            _mm_storeu_pd(&out->re[ii],      _mm_add_pd(v2dUr, v2dTr));
            _mm_storeu_pd(&out->im[ii],      _mm_add_pd(v2dUi, v2dTi));
            _mm_storeu_pd(&out->re[ii + 2U], _mm_sub_pd(v2dUr, v2dTr));
            _mm_storeu_pd(&out->im[ii + 2U], _mm_sub_pd(v2dUi, v2dTi));
        }

        /* Phase 2 (general Radix-2 stages, half >= 4) */
        for (half = 4U; half < n; half <<= 1U) {
            rbdFftRadix2StageV2dFma3(out->re, out->im, tw, 0U, n, half, inverse);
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

#endif /* defined(ARCH_AMD64) && (CPU_ENABLE_SIMD != 0) */
