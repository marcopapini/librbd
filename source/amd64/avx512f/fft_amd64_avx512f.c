/*
 *  Component: fft_amd64_avx512f.c
 *  Fast Fourier Transform for RBD management - Optimized using amd64 AVX512F instruction set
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
 * rbdFftSinCosV8dAvx512f
 *
 * Compute sin(x) and cos(x) simultaneously for x in [0, pi/4] with amd64 AVX512F 512bit
 *
 * Input:
 *      __m512d v8dX
 *
 * Output:
 *      __m512d *v8dSinOut
 *      __m512d *v8dCosOut
 *
 * Description:
 *  Evaluates degree-15 Taylor polynomial for sin(x) and degree-16 Taylor polynomial
 *  for cos(x) in FMA-fused Horner form on [0, pi/4] (no range reduction needed, accuracy <= 1 ULP)
 *
 * Parameters:
 *      v8dX: vector of 8 angles in [0, pi/4]
 *      v8dSinOut: pointer to output vector receiving sin(v8dX)
 *      v8dCosOut: pointer to output vector receiving cos(v8dX)
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("avx512f") void rbdFftSinCosV8dAvx512f(
        __m512d v8dX,
        __m512d *v8dSinOut,
        __m512d *v8dCosOut)
{
    __m512d v8dX2;
    __m512d v8dX3;
    __m512d v8dX4;
    __m512d v8dSinPoly;
    __m512d v8dCosPoly;

    v8dX2 = _mm512_mul_pd(v8dX, v8dX);
    v8dX3 = _mm512_mul_pd(v8dX2, v8dX);
    v8dX4 = _mm512_mul_pd(v8dX2, v8dX2);

    /* $\sin(x) = x + x^3 \cdot P_{sin}(x^2)$ on $[0, \pi / 4]$ */
    v8dSinPoly = _mm512_set1_pd(RBD_SIN_C15);
    v8dSinPoly = _mm512_fmadd_pd(v8dSinPoly, v8dX2, _mm512_set1_pd(RBD_SIN_C13));
    v8dSinPoly = _mm512_fmadd_pd(v8dSinPoly, v8dX2, _mm512_set1_pd(RBD_SIN_C11));
    v8dSinPoly = _mm512_fmadd_pd(v8dSinPoly, v8dX2, _mm512_set1_pd(RBD_SIN_C9));
    v8dSinPoly = _mm512_fmadd_pd(v8dSinPoly, v8dX2, _mm512_set1_pd(RBD_SIN_C7));
    v8dSinPoly = _mm512_fmadd_pd(v8dSinPoly, v8dX2, _mm512_set1_pd(RBD_SIN_C5));
    v8dSinPoly = _mm512_fmadd_pd(v8dSinPoly, v8dX2, _mm512_set1_pd(RBD_SIN_C3));
    *v8dSinOut = _mm512_fmadd_pd(v8dX3, v8dSinPoly, v8dX);

    /* $\cos(x) = 1 - 0.5 \cdot x^2 + x^4 \cdot P_{cos}(x^2)$ on $[0, \pi / 4]$ */
    v8dCosPoly = _mm512_set1_pd(RBD_COS_C16);
    v8dCosPoly = _mm512_fmadd_pd(v8dCosPoly, v8dX2, _mm512_set1_pd(RBD_COS_C14));
    v8dCosPoly = _mm512_fmadd_pd(v8dCosPoly, v8dX2, _mm512_set1_pd(RBD_COS_C12));
    v8dCosPoly = _mm512_fmadd_pd(v8dCosPoly, v8dX2, _mm512_set1_pd(RBD_COS_C10));
    v8dCosPoly = _mm512_fmadd_pd(v8dCosPoly, v8dX2, _mm512_set1_pd(RBD_COS_C8));
    v8dCosPoly = _mm512_fmadd_pd(v8dCosPoly, v8dX2, _mm512_set1_pd(RBD_COS_C6));
    v8dCosPoly = _mm512_fmadd_pd(v8dCosPoly, v8dX2, _mm512_set1_pd(RBD_COS_C4));
    *v8dCosOut = _mm512_fmadd_pd(v8dX4, v8dCosPoly, _mm512_fnmadd_pd(v8dHalfs, v8dX2, v8dOnes));
}

/**
 * rbdFftBitRevStage1TileV8dAvx512f
 *
 * Perform fused 8x8 bit-reversal transpose and Stage 1 butterfly (half = 1, W_2^0 = 1)
 * on a single 8x8 tile with amd64 AVX512F 512bit
 *
 * Input:
 *      const double *inArr
 *      unsigned int eighthN
 *      unsigned int srcOff
 *      unsigned int dstOff
 *
 * Output:
 *      double *outArr
 *
 * Description:
 *  Loads eight 8-double rows at stride eighthN (R0..R7), computes Stage 1 pairs
 *  (R0 +/- R4, R2 +/- R6, R1 +/- R5, R3 +/- R7) in parallel, and writes the bit-reversed
 *  8x8 transpose (rows d = 0, 4, 2, 6, 1, 5, 3, 7) contiguously to outArr at dstOff + r * eighthN.
 *  Safe for in-place palindromic tiles (inArr == outArr and srcOff == dstOff).
 *
 * Parameters:
 *      inArr: source array (real or imaginary lane)
 *      outArr: destination array (real or imaginary lane)
 *      eighthN: eighth of FFT length (n / 8)
 *      srcOff: source offset (8 * c)
 *      dstOff: destination offset (8 * rev(c))
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("avx512f") void rbdFftBitRevStage1TileV8dAvx512f(
        const double *inArr,
        double *outArr,
        unsigned int eighthN,
        unsigned int srcOff,
        unsigned int dstOff)
{
    unsigned int e2;
    unsigned int e3;
    unsigned int e4;
    unsigned int e5;
    unsigned int e6;
    unsigned int e7;
    __m512d v8dR0;
    __m512d v8dR1;
    __m512d v8dR2;
    __m512d v8dR3;
    __m512d v8dR4;
    __m512d v8dR5;
    __m512d v8dR6;
    __m512d v8dR7;
    __m512d v8dS0;
    __m512d v8dD0;
    __m512d v8dS2;
    __m512d v8dD2;
    __m512d v8dS1;
    __m512d v8dD1;
    __m512d v8dS3;
    __m512d v8dD3;
    __m512d v8dT0;
    __m512d v8dT1;
    __m512d v8dT2;
    __m512d v8dT3;
    __m512d v8dT4;
    __m512d v8dT5;
    __m512d v8dT6;
    __m512d v8dT7;
    __m512d v8dU0;
    __m512d v8dU1;
    __m512d v8dU2;
    __m512d v8dU3;
    __m512d v8dU4;
    __m512d v8dU5;
    __m512d v8dU6;
    __m512d v8dU7;

    e2 = eighthN << 1U;
    e3 = e2 + eighthN;
    e4 = eighthN << 2U;
    e5 = e4 + eighthN;
    e6 = e4 + e2;
    e7 = e4 + e3;

    v8dR0 = _mm512_loadu_pd(&inArr[srcOff]);
    v8dR1 = _mm512_loadu_pd(&inArr[eighthN + srcOff]);
    v8dR2 = _mm512_loadu_pd(&inArr[e2 + srcOff]);
    v8dR3 = _mm512_loadu_pd(&inArr[e3 + srcOff]);
    v8dR4 = _mm512_loadu_pd(&inArr[e4 + srcOff]);
    v8dR5 = _mm512_loadu_pd(&inArr[e5 + srcOff]);
    v8dR6 = _mm512_loadu_pd(&inArr[e6 + srcOff]);
    v8dR7 = _mm512_loadu_pd(&inArr[e7 + srcOff]);

    /* Stage 1 (W_2^0 = 1) across all 8 columns d = 0..7 in parallel */
    v8dS0 = _mm512_add_pd(v8dR0, v8dR4);
    v8dD0 = _mm512_sub_pd(v8dR0, v8dR4);
    v8dS2 = _mm512_add_pd(v8dR2, v8dR6);
    v8dD2 = _mm512_sub_pd(v8dR2, v8dR6);
    v8dS1 = _mm512_add_pd(v8dR1, v8dR5);
    v8dD1 = _mm512_sub_pd(v8dR1, v8dR5);
    v8dS3 = _mm512_add_pd(v8dR3, v8dR7);
    v8dD3 = _mm512_sub_pd(v8dR3, v8dR7);

    /* Layer 1: interleave adjacent pairs within 128bit lanes */
    v8dT0 = _mm512_unpacklo_pd(v8dS0, v8dD0);
    v8dT1 = _mm512_unpackhi_pd(v8dS0, v8dD0);
    v8dT2 = _mm512_unpacklo_pd(v8dS2, v8dD2);
    v8dT3 = _mm512_unpackhi_pd(v8dS2, v8dD2);
    v8dT4 = _mm512_unpacklo_pd(v8dS1, v8dD1);
    v8dT5 = _mm512_unpackhi_pd(v8dS1, v8dD1);
    v8dT6 = _mm512_unpacklo_pd(v8dS3, v8dD3);
    v8dT7 = _mm512_unpackhi_pd(v8dS3, v8dD3);

    /* Layer 2: group 128bit chunks across (S0/D0, S2/D2) and (S1/D1, S3/D3) */
    v8dU0 = _mm512_shuffle_f64x2(v8dT0, v8dT2, 0x44);
    v8dU1 = _mm512_shuffle_f64x2(v8dT0, v8dT2, 0xEE);
    v8dU2 = _mm512_shuffle_f64x2(v8dT1, v8dT3, 0x44);
    v8dU3 = _mm512_shuffle_f64x2(v8dT1, v8dT3, 0xEE);
    v8dU4 = _mm512_shuffle_f64x2(v8dT4, v8dT6, 0x44);
    v8dU5 = _mm512_shuffle_f64x2(v8dT4, v8dT6, 0xEE);
    v8dU6 = _mm512_shuffle_f64x2(v8dT5, v8dT7, 0x44);
    v8dU7 = _mm512_shuffle_f64x2(v8dT5, v8dT7, 0xEE);

    /* Layer 3: emit bit-reversed rows d = 0, 4, 2, 6, 1, 5, 3, 7 */
    _mm512_storeu_pd(&outArr[dstOff],           _mm512_shuffle_f64x2(v8dU0, v8dU4, 0x88));
    _mm512_storeu_pd(&outArr[eighthN + dstOff], _mm512_shuffle_f64x2(v8dU1, v8dU5, 0x88));
    _mm512_storeu_pd(&outArr[e2 + dstOff],      _mm512_shuffle_f64x2(v8dU0, v8dU4, 0xDD));
    _mm512_storeu_pd(&outArr[e3 + dstOff],      _mm512_shuffle_f64x2(v8dU1, v8dU5, 0xDD));
    _mm512_storeu_pd(&outArr[e4 + dstOff],      _mm512_shuffle_f64x2(v8dU2, v8dU6, 0x88));
    _mm512_storeu_pd(&outArr[e5 + dstOff],      _mm512_shuffle_f64x2(v8dU3, v8dU7, 0x88));
    _mm512_storeu_pd(&outArr[e6 + dstOff],      _mm512_shuffle_f64x2(v8dU2, v8dU6, 0xDD));
    _mm512_storeu_pd(&outArr[e7 + dstOff],      _mm512_shuffle_f64x2(v8dU3, v8dU7, 0xDD));
}

/**
 * rbdFftBitRevStage1PairV8dAvx512f
 *
 * Perform fused in-place 8x8 bit-reversal transpose and Stage 1 butterfly (half = 1, W_2^0 = 1)
 * on a symmetric pair of 8x8 tiles (offA <-> offB) with amd64 AVX512F 512bit
 *
 * Input:
 *      unsigned int eighthN
 *      unsigned int offA
 *      unsigned int offB
 *
 * Output:
 *      double *arr
 *
 * Description:
 *  Loads both 8x8 tiles at offA and offB into ZMM registers before storing, performing
 *  in-place bit-reversal exchange fused with Stage 1 (W_2^0 = 1) without aliasing.
 *
 * Parameters:
 *      arr: in-place array (real or imaginary lane)
 *      eighthN: eighth of FFT length (n / 8)
 *      offA: first tile offset (8 * c)
 *      offB: mirror tile offset (8 * rev(c))
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("avx512f") void rbdFftBitRevStage1PairV8dAvx512f(
        double *arr,
        unsigned int eighthN,
        unsigned int offA,
        unsigned int offB)
{
    unsigned int e2;
    unsigned int e3;
    unsigned int e4;
    unsigned int e5;
    unsigned int e6;
    unsigned int e7;
    __m512d v8dA0;
    __m512d v8dA1;
    __m512d v8dA2;
    __m512d v8dA3;
    __m512d v8dA4;
    __m512d v8dA5;
    __m512d v8dA6;
    __m512d v8dA7;
    __m512d v8dB0;
    __m512d v8dB1;
    __m512d v8dB2;
    __m512d v8dB3;
    __m512d v8dB4;
    __m512d v8dB5;
    __m512d v8dB6;
    __m512d v8dB7;
    __m512d v8dS0;
    __m512d v8dD0;
    __m512d v8dS2;
    __m512d v8dD2;
    __m512d v8dS1;
    __m512d v8dD1;
    __m512d v8dS3;
    __m512d v8dD3;
    __m512d v8dT0;
    __m512d v8dT1;
    __m512d v8dT2;
    __m512d v8dT3;
    __m512d v8dT4;
    __m512d v8dT5;
    __m512d v8dT6;
    __m512d v8dT7;
    __m512d v8dU0;
    __m512d v8dU1;
    __m512d v8dU2;
    __m512d v8dU3;
    __m512d v8dU4;
    __m512d v8dU5;
    __m512d v8dU6;
    __m512d v8dU7;

    e2 = eighthN << 1U;
    e3 = e2 + eighthN;
    e4 = eighthN << 2U;
    e5 = e4 + eighthN;
    e6 = e4 + e2;
    e7 = e4 + e3;

    /* Load both 8x8 tiles before overwriting either destination */
    v8dA0 = _mm512_loadu_pd(&arr[offA]);
    v8dA1 = _mm512_loadu_pd(&arr[eighthN + offA]);
    v8dA2 = _mm512_loadu_pd(&arr[e2 + offA]);
    v8dA3 = _mm512_loadu_pd(&arr[e3 + offA]);
    v8dA4 = _mm512_loadu_pd(&arr[e4 + offA]);
    v8dA5 = _mm512_loadu_pd(&arr[e5 + offA]);
    v8dA6 = _mm512_loadu_pd(&arr[e6 + offA]);
    v8dA7 = _mm512_loadu_pd(&arr[e7 + offA]);

    v8dB0 = _mm512_loadu_pd(&arr[offB]);
    v8dB1 = _mm512_loadu_pd(&arr[eighthN + offB]);
    v8dB2 = _mm512_loadu_pd(&arr[e2 + offB]);
    v8dB3 = _mm512_loadu_pd(&arr[e3 + offB]);
    v8dB4 = _mm512_loadu_pd(&arr[e4 + offB]);
    v8dB5 = _mm512_loadu_pd(&arr[e5 + offB]);
    v8dB6 = _mm512_loadu_pd(&arr[e6 + offB]);
    v8dB7 = _mm512_loadu_pd(&arr[e7 + offB]);

    /* Transform tile A -> write to offB */
    v8dS0 = _mm512_add_pd(v8dA0, v8dA4);
    v8dD0 = _mm512_sub_pd(v8dA0, v8dA4);
    v8dS2 = _mm512_add_pd(v8dA2, v8dA6);
    v8dD2 = _mm512_sub_pd(v8dA2, v8dA6);
    v8dS1 = _mm512_add_pd(v8dA1, v8dA5);
    v8dD1 = _mm512_sub_pd(v8dA1, v8dA5);
    v8dS3 = _mm512_add_pd(v8dA3, v8dA7);
    v8dD3 = _mm512_sub_pd(v8dA3, v8dA7);

    v8dT0 = _mm512_unpacklo_pd(v8dS0, v8dD0);
    v8dT1 = _mm512_unpackhi_pd(v8dS0, v8dD0);
    v8dT2 = _mm512_unpacklo_pd(v8dS2, v8dD2);
    v8dT3 = _mm512_unpackhi_pd(v8dS2, v8dD2);
    v8dT4 = _mm512_unpacklo_pd(v8dS1, v8dD1);
    v8dT5 = _mm512_unpackhi_pd(v8dS1, v8dD1);
    v8dT6 = _mm512_unpacklo_pd(v8dS3, v8dD3);
    v8dT7 = _mm512_unpackhi_pd(v8dS3, v8dD3);

    v8dU0 = _mm512_shuffle_f64x2(v8dT0, v8dT2, 0x44);
    v8dU1 = _mm512_shuffle_f64x2(v8dT0, v8dT2, 0xEE);
    v8dU2 = _mm512_shuffle_f64x2(v8dT1, v8dT3, 0x44);
    v8dU3 = _mm512_shuffle_f64x2(v8dT1, v8dT3, 0xEE);
    v8dU4 = _mm512_shuffle_f64x2(v8dT4, v8dT6, 0x44);
    v8dU5 = _mm512_shuffle_f64x2(v8dT4, v8dT6, 0xEE);
    v8dU6 = _mm512_shuffle_f64x2(v8dT5, v8dT7, 0x44);
    v8dU7 = _mm512_shuffle_f64x2(v8dT5, v8dT7, 0xEE);

    _mm512_storeu_pd(&arr[offB],           _mm512_shuffle_f64x2(v8dU0, v8dU4, 0x88));
    _mm512_storeu_pd(&arr[eighthN + offB], _mm512_shuffle_f64x2(v8dU1, v8dU5, 0x88));
    _mm512_storeu_pd(&arr[e2 + offB],      _mm512_shuffle_f64x2(v8dU0, v8dU4, 0xDD));
    _mm512_storeu_pd(&arr[e3 + offB],      _mm512_shuffle_f64x2(v8dU1, v8dU5, 0xDD));
    _mm512_storeu_pd(&arr[e4 + offB],      _mm512_shuffle_f64x2(v8dU2, v8dU6, 0x88));
    _mm512_storeu_pd(&arr[e5 + offB],      _mm512_shuffle_f64x2(v8dU3, v8dU7, 0x88));
    _mm512_storeu_pd(&arr[e6 + offB],      _mm512_shuffle_f64x2(v8dU2, v8dU6, 0xDD));
    _mm512_storeu_pd(&arr[e7 + offB],      _mm512_shuffle_f64x2(v8dU3, v8dU7, 0xDD));

    /* Transform tile B -> write to offA */
    v8dS0 = _mm512_add_pd(v8dB0, v8dB4);
    v8dD0 = _mm512_sub_pd(v8dB0, v8dB4);
    v8dS2 = _mm512_add_pd(v8dB2, v8dB6);
    v8dD2 = _mm512_sub_pd(v8dB2, v8dB6);
    v8dS1 = _mm512_add_pd(v8dB1, v8dB5);
    v8dD1 = _mm512_sub_pd(v8dB1, v8dB5);
    v8dS3 = _mm512_add_pd(v8dB3, v8dB7);
    v8dD3 = _mm512_sub_pd(v8dB3, v8dB7);

    v8dT0 = _mm512_unpacklo_pd(v8dS0, v8dD0);
    v8dT1 = _mm512_unpackhi_pd(v8dS0, v8dD0);
    v8dT2 = _mm512_unpacklo_pd(v8dS2, v8dD2);
    v8dT3 = _mm512_unpackhi_pd(v8dS2, v8dD2);
    v8dT4 = _mm512_unpacklo_pd(v8dS1, v8dD1);
    v8dT5 = _mm512_unpackhi_pd(v8dS1, v8dD1);
    v8dT6 = _mm512_unpacklo_pd(v8dS3, v8dD3);
    v8dT7 = _mm512_unpackhi_pd(v8dS3, v8dD3);

    v8dU0 = _mm512_shuffle_f64x2(v8dT0, v8dT2, 0x44);
    v8dU1 = _mm512_shuffle_f64x2(v8dT0, v8dT2, 0xEE);
    v8dU2 = _mm512_shuffle_f64x2(v8dT1, v8dT3, 0x44);
    v8dU3 = _mm512_shuffle_f64x2(v8dT1, v8dT3, 0xEE);
    v8dU4 = _mm512_shuffle_f64x2(v8dT4, v8dT6, 0x44);
    v8dU5 = _mm512_shuffle_f64x2(v8dT4, v8dT6, 0xEE);
    v8dU6 = _mm512_shuffle_f64x2(v8dT5, v8dT7, 0x44);
    v8dU7 = _mm512_shuffle_f64x2(v8dT5, v8dT7, 0xEE);

    _mm512_storeu_pd(&arr[offA],           _mm512_shuffle_f64x2(v8dU0, v8dU4, 0x88));
    _mm512_storeu_pd(&arr[eighthN + offA], _mm512_shuffle_f64x2(v8dU1, v8dU5, 0x88));
    _mm512_storeu_pd(&arr[e2 + offA],      _mm512_shuffle_f64x2(v8dU0, v8dU4, 0xDD));
    _mm512_storeu_pd(&arr[e3 + offA],      _mm512_shuffle_f64x2(v8dU1, v8dU5, 0xDD));
    _mm512_storeu_pd(&arr[e4 + offA],      _mm512_shuffle_f64x2(v8dU2, v8dU6, 0x88));
    _mm512_storeu_pd(&arr[e5 + offA],      _mm512_shuffle_f64x2(v8dU3, v8dU7, 0x88));
    _mm512_storeu_pd(&arr[e6 + offA],      _mm512_shuffle_f64x2(v8dU2, v8dU6, 0xDD));
    _mm512_storeu_pd(&arr[e7 + offA],      _mm512_shuffle_f64x2(v8dU3, v8dU7, 0xDD));
}

/**
 * rbdFftRadix2StageV8dAvx512f
 *
 * Execute a single Radix-2 butterfly stage of half-length half over [start, end)
 * with amd64 AVX512F 512bit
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
 *      half: butterfly half-length (multiple of V8D)
 *      inverse: 0 for forward FFT, non-zero for inverse FFT
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("avx512f") void rbdFftRadix2StageV8dAvx512f(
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
    __m512d v8dWr;
    __m512d v8dWi;
    __m512d v8dVr;
    __m512d v8dVi;
    __m512d v8dUr;
    __m512d v8dUi;
    __m512d v8dTr;
    __m512d v8dTi;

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
            for (jj = 0U; jj < half; jj += V8D) {
                v8dWr = _mm512_loadu_pd(&wRe[jj]);
                v8dWi = _mm512_loadu_pd(&wIm[jj]);
                v8dVr = _mm512_loadu_pd(&vRe[jj]);
                v8dVi = _mm512_loadu_pd(&vIm[jj]);

                /* Complex multiply with FMA: $t = w \cdot v$ */
                v8dTr = _mm512_fmsub_pd(v8dVr, v8dWr, _mm512_mul_pd(v8dVi, v8dWi));
                v8dTi = _mm512_fmadd_pd(v8dVr, v8dWi, _mm512_mul_pd(v8dVi, v8dWr));

                v8dUr = _mm512_loadu_pd(&uRe[jj]);
                v8dUi = _mm512_loadu_pd(&uIm[jj]);

                _mm512_storeu_pd(&uRe[jj], _mm512_add_pd(v8dUr, v8dTr));
                _mm512_storeu_pd(&uIm[jj], _mm512_add_pd(v8dUi, v8dTi));
                _mm512_storeu_pd(&vRe[jj], _mm512_sub_pd(v8dUr, v8dTr));
                _mm512_storeu_pd(&vIm[jj], _mm512_sub_pd(v8dUi, v8dTi));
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
            for (jj = 0U; jj < half; jj += V8D) {
                v8dWr = _mm512_loadu_pd(&wRe[jj]);
                v8dWi = _mm512_loadu_pd(&wIm[jj]);
                v8dVr = _mm512_loadu_pd(&vRe[jj]);
                v8dVi = _mm512_loadu_pd(&vIm[jj]);

                /* Complex multiply with FMA: $t = \bar{w} \cdot v$ */
                v8dTr = _mm512_fmadd_pd(v8dVr, v8dWr, _mm512_mul_pd(v8dVi, v8dWi));
                v8dTi = _mm512_fmsub_pd(v8dVi, v8dWr, _mm512_mul_pd(v8dVr, v8dWi));

                v8dUr = _mm512_loadu_pd(&uRe[jj]);
                v8dUi = _mm512_loadu_pd(&uIm[jj]);

                _mm512_storeu_pd(&uRe[jj], _mm512_add_pd(v8dUr, v8dTr));
                _mm512_storeu_pd(&uIm[jj], _mm512_add_pd(v8dUi, v8dTi));
                _mm512_storeu_pd(&vRe[jj], _mm512_sub_pd(v8dUr, v8dTr));
                _mm512_storeu_pd(&vIm[jj], _mm512_sub_pd(v8dUi, v8dTi));
            }
        }
    }
}

/**
 * rbdFftRadix4StageV8dAvx512f
 *
 * Execute two fused Radix-2 butterfly stages (half and 2 * half) as a single
 * Radix-4 pass over [start, end) with amd64 AVX512F 512bit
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
 *  exploiting W_{4*half}^{jj + half} = -/+ i * W_{4*half}^{jj}) in ZMM registers using
 *  FMA instructions to halve memory traffic without modifying the stage-contiguous twiddle LUT
 *
 * Parameters:
 *      re: real part array
 *      im: imaginary part array
 *      tw: stage-contiguous forward twiddle LUT
 *      start: start index (multiple of 4 * half)
 *      end: end index (multiple of 4 * half)
 *      half: first-stage butterfly half-length (multiple of V8D)
 *      inverse: 0 for forward FFT, non-zero for inverse FFT
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("avx512f") void rbdFftRadix4StageV8dAvx512f(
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
    __m512d v8dW1r;
    __m512d v8dW1i;
    __m512d v8dW2r;
    __m512d v8dW2i;
    __m512d v8dR0;
    __m512d v8dI0;
    __m512d v8dR1;
    __m512d v8dI1;
    __m512d v8dR2;
    __m512d v8dI2;
    __m512d v8dR3;
    __m512d v8dI3;
    __m512d v8dA0r;
    __m512d v8dA0i;
    __m512d v8dA1r;
    __m512d v8dA1i;
    __m512d v8dA2r;
    __m512d v8dA2i;
    __m512d v8dA3r;
    __m512d v8dA3i;
    __m512d v8dT1r;
    __m512d v8dT1i;
    __m512d v8dT2r;
    __m512d v8dT2i;
    __m512d v8dT3r;
    __m512d v8dT3i;
    __m512d v8dP3r;
    __m512d v8dP3i;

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

            for (jj = 0U; jj < half; jj += V8D) {
                v8dW1r = _mm512_loadu_pd(&w1Re[jj]);
                v8dW1i = _mm512_loadu_pd(&w1Im[jj]);

                /* Stage half on (x0, x1) */
                v8dR1 = _mm512_loadu_pd(&x1Re[jj]);
                v8dI1 = _mm512_loadu_pd(&x1Im[jj]);
                v8dT1r = _mm512_fmsub_pd(v8dR1, v8dW1r, _mm512_mul_pd(v8dI1, v8dW1i));
                v8dT1i = _mm512_fmadd_pd(v8dR1, v8dW1i, _mm512_mul_pd(v8dI1, v8dW1r));
                v8dR0 = _mm512_loadu_pd(&x0Re[jj]);
                v8dI0 = _mm512_loadu_pd(&x0Im[jj]);
                v8dA0r = _mm512_add_pd(v8dR0, v8dT1r);
                v8dA0i = _mm512_add_pd(v8dI0, v8dT1i);
                v8dA1r = _mm512_sub_pd(v8dR0, v8dT1r);
                v8dA1i = _mm512_sub_pd(v8dI0, v8dT1i);

                /* Stage half on (x2, x3) */
                v8dR3 = _mm512_loadu_pd(&x3Re[jj]);
                v8dI3 = _mm512_loadu_pd(&x3Im[jj]);
                v8dT3r = _mm512_fmsub_pd(v8dR3, v8dW1r, _mm512_mul_pd(v8dI3, v8dW1i));
                v8dT3i = _mm512_fmadd_pd(v8dR3, v8dW1i, _mm512_mul_pd(v8dI3, v8dW1r));
                v8dR2 = _mm512_loadu_pd(&x2Re[jj]);
                v8dI2 = _mm512_loadu_pd(&x2Im[jj]);
                v8dA2r = _mm512_add_pd(v8dR2, v8dT3r);
                v8dA2i = _mm512_add_pd(v8dI2, v8dT3i);
                v8dA3r = _mm512_sub_pd(v8dR2, v8dT3r);
                v8dA3i = _mm512_sub_pd(v8dI2, v8dT3i);

                /* Stage 2*half forward: t2 = w2 * a2, t3 = (-i) * (w2 * a3) */
                v8dW2r = _mm512_loadu_pd(&w2Re[jj]);
                v8dW2i = _mm512_loadu_pd(&w2Im[jj]);
                v8dT2r = _mm512_fmsub_pd(v8dA2r, v8dW2r, _mm512_mul_pd(v8dA2i, v8dW2i));
                v8dT2i = _mm512_fmadd_pd(v8dA2r, v8dW2i, _mm512_mul_pd(v8dA2i, v8dW2r));
                v8dP3r = _mm512_fmsub_pd(v8dA3r, v8dW2r, _mm512_mul_pd(v8dA3i, v8dW2i));
                v8dP3i = _mm512_fmadd_pd(v8dA3r, v8dW2i, _mm512_mul_pd(v8dA3i, v8dW2r));

                _mm512_storeu_pd(&x0Re[jj], _mm512_add_pd(v8dA0r, v8dT2r));
                _mm512_storeu_pd(&x0Im[jj], _mm512_add_pd(v8dA0i, v8dT2i));
                _mm512_storeu_pd(&x2Re[jj], _mm512_sub_pd(v8dA0r, v8dT2r));
                _mm512_storeu_pd(&x2Im[jj], _mm512_sub_pd(v8dA0i, v8dT2i));
                _mm512_storeu_pd(&x1Re[jj], _mm512_add_pd(v8dA1r, v8dP3i));
                _mm512_storeu_pd(&x1Im[jj], _mm512_sub_pd(v8dA1i, v8dP3r));
                _mm512_storeu_pd(&x3Re[jj], _mm512_sub_pd(v8dA1r, v8dP3i));
                _mm512_storeu_pd(&x3Im[jj], _mm512_add_pd(v8dA1i, v8dP3r));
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

            for (jj = 0U; jj < half; jj += V8D) {
                v8dW1r = _mm512_loadu_pd(&w1Re[jj]);
                v8dW1i = _mm512_loadu_pd(&w1Im[jj]);

                /* Stage half inverse on (x0, x1): conjugate w1 */
                v8dR1 = _mm512_loadu_pd(&x1Re[jj]);
                v8dI1 = _mm512_loadu_pd(&x1Im[jj]);
                v8dT1r = _mm512_fmadd_pd(v8dR1, v8dW1r, _mm512_mul_pd(v8dI1, v8dW1i));
                v8dT1i = _mm512_fmsub_pd(v8dI1, v8dW1r, _mm512_mul_pd(v8dR1, v8dW1i));
                v8dR0 = _mm512_loadu_pd(&x0Re[jj]);
                v8dI0 = _mm512_loadu_pd(&x0Im[jj]);
                v8dA0r = _mm512_add_pd(v8dR0, v8dT1r);
                v8dA0i = _mm512_add_pd(v8dI0, v8dT1i);
                v8dA1r = _mm512_sub_pd(v8dR0, v8dT1r);
                v8dA1i = _mm512_sub_pd(v8dI0, v8dT1i);

                /* Stage half inverse on (x2, x3): conjugate w1 */
                v8dR3 = _mm512_loadu_pd(&x3Re[jj]);
                v8dI3 = _mm512_loadu_pd(&x3Im[jj]);
                v8dT3r = _mm512_fmadd_pd(v8dR3, v8dW1r, _mm512_mul_pd(v8dI3, v8dW1i));
                v8dT3i = _mm512_fmsub_pd(v8dI3, v8dW1r, _mm512_mul_pd(v8dR3, v8dW1i));
                v8dR2 = _mm512_loadu_pd(&x2Re[jj]);
                v8dI2 = _mm512_loadu_pd(&x2Im[jj]);
                v8dA2r = _mm512_add_pd(v8dR2, v8dT3r);
                v8dA2i = _mm512_add_pd(v8dI2, v8dT3i);
                v8dA3r = _mm512_sub_pd(v8dR2, v8dT3r);
                v8dA3i = _mm512_sub_pd(v8dI2, v8dT3i);

                /* Stage 2*half inverse: t2 = conj(w2) * a2, t3 = (+i) * (conj(w2) * a3) */
                v8dW2r = _mm512_loadu_pd(&w2Re[jj]);
                v8dW2i = _mm512_loadu_pd(&w2Im[jj]);
                v8dT2r = _mm512_fmadd_pd(v8dA2r, v8dW2r, _mm512_mul_pd(v8dA2i, v8dW2i));
                v8dT2i = _mm512_fmsub_pd(v8dA2i, v8dW2r, _mm512_mul_pd(v8dA2r, v8dW2i));
                v8dP3r = _mm512_fmadd_pd(v8dA3r, v8dW2r, _mm512_mul_pd(v8dA3i, v8dW2i));
                v8dP3i = _mm512_fmsub_pd(v8dA3i, v8dW2r, _mm512_mul_pd(v8dA3r, v8dW2i));

                _mm512_storeu_pd(&x0Re[jj], _mm512_add_pd(v8dA0r, v8dT2r));
                _mm512_storeu_pd(&x0Im[jj], _mm512_add_pd(v8dA0i, v8dT2i));
                _mm512_storeu_pd(&x2Re[jj], _mm512_sub_pd(v8dA0r, v8dT2r));
                _mm512_storeu_pd(&x2Im[jj], _mm512_sub_pd(v8dA0i, v8dT2i));
                _mm512_storeu_pd(&x1Re[jj], _mm512_sub_pd(v8dA1r, v8dP3i));
                _mm512_storeu_pd(&x1Im[jj], _mm512_add_pd(v8dA1i, v8dP3r));
                _mm512_storeu_pd(&x3Re[jj], _mm512_add_pd(v8dA1r, v8dP3i));
                _mm512_storeu_pd(&x3Im[jj], _mm512_sub_pd(v8dA1i, v8dP3r));
            }
        }
    }
}


/**
 * rbdFftTwiddlesV8dAvx512f
 *
 * Compute the forward twiddle factor LUT for FFT/IFFT with amd64 AVX512F 512bit
 *
 * Input:
 *      const unsigned int len
 *
 * Output:
 *      struct rbdComplexCurve *tw
 *
 * Description:
 *  This function computes the forward twiddle factor LUT for the Fast Fourier
 *  Transform (FFT)/Inverse Fast Fourier Transform (IFFT) exploiting amd64 AVX512F 512bit,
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
HIDDEN FUNCTION_TARGET("avx512f") void rbdFftTwiddlesV8dAvx512f(const unsigned int len, struct rbdComplexCurve *tw)
{
    unsigned int half;
    unsigned int q;
    unsigned int oct;
    unsigned int rem;
    unsigned int stage;
    unsigned int ii;
    double *wRe;
    double *wIm;
    const double *srcRe;
    const double *srcIm;
    double *dstRe;
    double *dstIm;
    __mmask8 kMask;
    __m512i v8iRevIdx;
    __m512i v8iTailRevIdx;
    __m512i v8iEvenIdx;
    __m512d v8dDTheta;
    __m512d v8dStep;
    __m512d v8dAngle;
    __m512d v8dCos;
    __m512d v8dSin;
    __m512d v8dNegCos;
    __m512d v8dNegSin;
    __m512d v8dRev;
    __m512d v8dS0;
    __m512d v8dS1;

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
                v8dDTheta = _mm512_set1_pd(RBD_TWO_PI * (1.0 / (double)len));
                v8dStep = _mm512_set1_pd(8.0);
                v8dAngle = _mm512_set_pd(8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0);
                v8iRevIdx = _mm512_set_epi64(0LL, 1LL, 2LL, 3LL, 4LL, 5LL, 6LL, 7LL);

                for (ii = 1U; (ii + V8D) <= oct; ii += V8D) {
                    rbdFftSinCosV8dAvx512f(_mm512_mul_pd(v8dAngle, v8dDTheta), &v8dSin, &v8dCos);
                    v8dNegCos = _mm512_sub_pd(v8dZeros, v8dCos);
                    v8dNegSin = _mm512_sub_pd(v8dZeros, v8dSin);

                    /* Octant 0: $\alpha = -\phi$ at [ii .. ii + 7] */
                    _mm512_storeu_pd(&wRe[ii], v8dCos);
                    _mm512_storeu_pd(&wIm[ii], v8dNegSin);

                    /* Octant 1: $\alpha = -(\pi / 2 - \phi)$ at [q - ii - 7 .. q - ii] */
                    _mm512_storeu_pd(&wRe[q - ii - 7U], _mm512_permutexvar_pd(v8iRevIdx, v8dSin));
                    v8dRev = _mm512_permutexvar_pd(v8iRevIdx, v8dNegCos);
                    _mm512_storeu_pd(&wIm[q - ii - 7U], v8dRev);

                    /* Octant 2: $\alpha = -(\pi / 2 + \phi)$ at [q + ii .. q + ii + 7] */
                    _mm512_storeu_pd(&wRe[q + ii], v8dNegSin);
                    _mm512_storeu_pd(&wIm[q + ii], v8dNegCos);

                    /* Octant 3: $\alpha = -(\pi - \phi)$ at [half - ii - 7 .. half - ii] */
                    _mm512_storeu_pd(&wRe[half - ii - 7U], v8dRev);
                    _mm512_storeu_pd(&wIm[half - ii - 7U], _mm512_permutexvar_pd(v8iRevIdx, v8dNegSin));

                    v8dAngle = _mm512_add_pd(v8dAngle, v8dStep);
                }

                /* Masked SIMD tail (rem = 1, 3, or 7 elements) */
                if (ii < oct) {
                    rem = oct - ii;
                    kMask = (__mmask8)((1U << rem) - 1U);
                    v8iTailRevIdx = _mm512_sub_epi64(
                            _mm512_set1_epi64((long long)rem - 1LL),
                            _mm512_set_epi64(7LL, 6LL, 5LL, 4LL, 3LL, 2LL, 1LL, 0LL));

                    rbdFftSinCosV8dAvx512f(_mm512_mul_pd(v8dAngle, v8dDTheta), &v8dSin, &v8dCos);
                    v8dNegCos = _mm512_sub_pd(v8dZeros, v8dCos);
                    v8dNegSin = _mm512_sub_pd(v8dZeros, v8dSin);

                    _mm512_mask_storeu_pd(&wRe[ii], kMask, v8dCos);
                    _mm512_mask_storeu_pd(&wIm[ii], kMask, v8dNegSin);

                    _mm512_mask_storeu_pd(&wRe[q - ii - (rem - 1U)], kMask, _mm512_permutexvar_pd(v8iTailRevIdx, v8dSin));
                    v8dRev = _mm512_permutexvar_pd(v8iTailRevIdx, v8dNegCos);
                    _mm512_mask_storeu_pd(&wIm[q - ii - (rem - 1U)], kMask, v8dRev);

                    _mm512_mask_storeu_pd(&wRe[q + ii], kMask, v8dNegSin);
                    _mm512_mask_storeu_pd(&wIm[q + ii], kMask, v8dNegCos);

                    _mm512_mask_storeu_pd(&wRe[half - ii - (rem - 1U)], kMask, v8dRev);
                    _mm512_mask_storeu_pd(&wIm[half - ii - (rem - 1U)], kMask, _mm512_permutexvar_pd(v8iTailRevIdx, v8dNegSin));
                }
            }
        }
    }

    /**
     * Populate coarser stages top-down by decimation-by-2:
     * stage $s$ at $[s .. 2 \cdot s - 1]$ takes the even-indexed twiddles of stage $2 \cdot s$
     */
    v8iEvenIdx = _mm512_set_epi64(14LL, 12LL, 10LL, 8LL, 6LL, 4LL, 2LL, 0LL);
    for (stage = half >> 1U; stage >= V8D; stage >>= 1U) {
        srcRe = tw->re + (stage << 1U);
        srcIm = tw->im + (stage << 1U);
        dstRe = tw->re + stage;
        dstIm = tw->im + stage;
        for (ii = 0U; ii < stage; ii += V8D) {
            v8dS0 = _mm512_loadu_pd(&srcRe[ii << 1U]);
            v8dS1 = _mm512_loadu_pd(&srcRe[(ii << 1U) + 8U]);
            _mm512_storeu_pd(&dstRe[ii], _mm512_permutex2var_pd(v8dS0, v8iEvenIdx, v8dS1));

            v8dS0 = _mm512_loadu_pd(&srcIm[ii << 1U]);
            v8dS1 = _mm512_loadu_pd(&srcIm[(ii << 1U) + 8U]);
            _mm512_storeu_pd(&dstIm[ii], _mm512_permutex2var_pd(v8dS0, v8iEvenIdx, v8dS1));
        }
    }
    /* Coarsest stages (half = 4, half = 2, and half = 1) */
    if (half >= 8U) {
        _mm512_mask_storeu_pd(&tw->re[4U], 0x0FU, _mm512_permutexvar_pd(v8iEvenIdx, _mm512_loadu_pd(&tw->re[8U])));
        _mm512_mask_storeu_pd(&tw->im[4U], 0x0FU, _mm512_permutexvar_pd(v8iEvenIdx, _mm512_loadu_pd(&tw->im[8U])));
    }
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
 * rbdFftV8dAvx512f
 *
 * Compute the FFT/IFFT over a curve (len >= 64) with amd64 AVX512F 512bit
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
 *  Transform (IFFT) using a Structure-of-Arrays (SoA) over a curve of length >= 64
 *  using the iterative Radix-4/Radix-2 Cooley-Tukey algorithm exploiting amd64 AVX512F 512bit.
 *  It uses the Decimation-In-Time (DIT) formulation: Phase 1 fuses 8x8 blocked SIMD
 *  bit-reversal permutation with Stage 1 (half = 1), followed by L2-blocked Stage 2
 *  (half = 2), Stage 3 (half = 4), and FMA-fused Radix-4/Radix-2 butterfly stages using
 *  stage-contiguous twiddles.
 *  NOTE: Never invoke this function directly, but always use the rbdFft function call
 *
 * Parameters:
 *      in: the input complex curve over which the FFT/IFFT is computed (len >= 64)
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
HIDDEN FUNCTION_TARGET("avx512f") void rbdFftV8dAvx512f(struct rbdComplexCurve *in, struct rbdComplexCurve *out,
        const struct rbdComplexCurve *tw, const unsigned char inverse)
{
    unsigned int n;
    unsigned int eighthN;
    unsigned int numTiles;
    unsigned int c;
    unsigned int revC;
    unsigned int bit;
    unsigned int ii;
    unsigned int blk;
    unsigned int blkSize;
    unsigned int blkEnd;
    unsigned int half;
    __m512i v8iZeros;
    __m512i v8iSignHi;
    __m512i v8iSignTr;
    __m512i v8iSignTi;
    __m512i v8iIdx0;
    __m512i v8iIdx1;
    __m512d v8dInvN;
    __m512d v8dA;
    __m512d v8dB;
    __m512d v8dP;
    __m512d v8dM;
    __m512d v8dWr;
    __m512d v8dWi;
    __m512d v8dVr;
    __m512d v8dVi;
    __m512d v8dUr;
    __m512d v8dUi;
    __m512d v8dTr;
    __m512d v8dTi;

    n = in->len;

    /**
     * Phase 1 + Stage 1 (half = 1, len = 2):
     * Fused 8x8 blocked SIMD bit-reversal permutation and Stage 1 butterfly (W_2^0 = 1).
     * Splitting each log2(n)-bit index as (a | c | d) with 3-bit MSB a and 3-bit LSB d,
     * bitrev(a | c | d) = (bitrev3(d) | bitrev(c) | bitrev3(a)) maps 8x8 tiles in AVX512F.
     */
    eighthN = n >> 3U;
    numTiles = n >> 6U;
    if ((in->re == out->re) && (in->im == out->im)) {
        /* In-place: c = 0 is always palindromic (rev(0) = 0) */
        rbdFftBitRevStage1TileV8dAvx512f(out->re, out->re, eighthN, 0U, 0U);
        rbdFftBitRevStage1TileV8dAvx512f(out->im, out->im, eighthN, 0U, 0U);
        for (c = 1U, revC = 0U; c < numTiles; ++c) {
            /* Advance bit-reversed middle index revC over log2(numTiles) bits */
            bit = numTiles >> 1U;
            while (revC & bit) {
                revC ^= bit;
                bit >>= 1U;
            }
            revC ^= bit;

            if (c < revC) {
                rbdFftBitRevStage1PairV8dAvx512f(out->re, eighthN, c << 3U, revC << 3U);
                rbdFftBitRevStage1PairV8dAvx512f(out->im, eighthN, c << 3U, revC << 3U);
            }
            else if (c == revC) {
                rbdFftBitRevStage1TileV8dAvx512f(out->re, out->re, eighthN, c << 3U, c << 3U);
                rbdFftBitRevStage1TileV8dAvx512f(out->im, out->im, eighthN, c << 3U, c << 3U);
            }
        }
    }
    else {
        /* Out-of-place: write every transposed + Stage 1 tile directly to out */
        rbdFftBitRevStage1TileV8dAvx512f(in->re, out->re, eighthN, 0U, 0U);
        rbdFftBitRevStage1TileV8dAvx512f(in->im, out->im, eighthN, 0U, 0U);
        for (c = 1U, revC = 0U; c < numTiles; ++c) {
            bit = numTiles >> 1U;
            while (revC & bit) {
                revC ^= bit;
                bit >>= 1U;
            }
            revC ^= bit;

            rbdFftBitRevStage1TileV8dAvx512f(in->re, out->re, eighthN, c << 3U, revC << 3U);
            rbdFftBitRevStage1TileV8dAvx512f(in->im, out->im, eighthN, c << 3U, revC << 3U);
        }
    }

    /**
     * Phase 2 (L2-blocking + Stage 2 + Stage 3 + Radix-4/Radix-2 stages):
     * Preload Stage 2 sign masks/indices and Stage 3 twiddles once before blocking
     */
    v8iZeros = _mm512_castpd_si512(v8dZeros);
    v8iSignHi = _mm512_castpd_si512(_mm512_unpacklo_pd(v8dZeros, v8dMinusZeros));
    v8iSignTr = (inverse != 0U) ? v8iSignHi : v8iZeros;
    v8iSignTi = (inverse != 0U) ? v8iZeros : v8iSignHi;
    v8iIdx0 = _mm512_set_epi64(11LL, 10LL, 3LL, 2LL, 9LL, 8LL, 1LL, 0LL);
    v8iIdx1 = _mm512_set_epi64(15LL, 14LL, 7LL, 6LL, 13LL, 12LL, 5LL, 4LL);
    v8dWr = _mm512_broadcast_f64x4(_mm256_loadu_pd(&tw->re[4U]));
    v8dWi = _mm512_broadcast_f64x4(_mm256_loadu_pd(&tw->im[4U]));

    /* L2-blocking: complete Stage 2 + Stage 3 + Radix-4/Radix-2 stages inside each blkSize window */
    blkSize = (n < RBD_FFT_BLOCK_SIZE) ? n : RBD_FFT_BLOCK_SIZE;
    for (blk = 0U; blk < n; blk += blkSize) {
        blkEnd = blk + blkSize;

        /* Stage 2 (half = 2, len = 4): four length-4 blocks (16 complex samples) per iteration */
        for (ii = blk; ii < blkEnd; ii += 16U) {
            v8dA = _mm512_loadu_pd(&out->re[ii]);
            v8dB = _mm512_loadu_pd(&out->re[ii + 8U]);
            v8dUr = _mm512_shuffle_f64x2(v8dA, v8dB, 0x88);
            v8dVr = _mm512_shuffle_f64x2(v8dA, v8dB, 0xDD);

            v8dA = _mm512_loadu_pd(&out->im[ii]);
            v8dB = _mm512_loadu_pd(&out->im[ii + 8U]);
            v8dUi = _mm512_shuffle_f64x2(v8dA, v8dB, 0x88);
            v8dVi = _mm512_shuffle_f64x2(v8dA, v8dB, 0xDD);

            /* Mix [v_r0, v_i1] and [v_i0, v_r1] in all four 128bit lanes and flip odd lanes */
            v8dTr = _mm512_castsi512_pd(_mm512_xor_epi64(_mm512_castpd_si512(_mm512_shuffle_pd(v8dVr, v8dVi, 0xAA)), v8iSignTr));
            v8dTi = _mm512_castsi512_pd(_mm512_xor_epi64(_mm512_castpd_si512(_mm512_shuffle_pd(v8dVi, v8dVr, 0xAA)), v8iSignTi));

            v8dP = _mm512_add_pd(v8dUr, v8dTr);
            v8dM = _mm512_sub_pd(v8dUr, v8dTr);
            _mm512_storeu_pd(&out->re[ii],      _mm512_permutex2var_pd(v8dP, v8iIdx0, v8dM));
            _mm512_storeu_pd(&out->re[ii + 8U], _mm512_permutex2var_pd(v8dP, v8iIdx1, v8dM));

            v8dP = _mm512_add_pd(v8dUi, v8dTi);
            v8dM = _mm512_sub_pd(v8dUi, v8dTi);
            _mm512_storeu_pd(&out->im[ii],      _mm512_permutex2var_pd(v8dP, v8iIdx0, v8dM));
            _mm512_storeu_pd(&out->im[ii + 8U], _mm512_permutex2var_pd(v8dP, v8iIdx1, v8dM));
        }

        /* Stage 3 (half = 4, len = 8): two length-8 blocks (16 complex samples) per iteration */
        if (inverse == 0U) {
            for (ii = blk; ii < blkEnd; ii += 16U) {
                v8dA = _mm512_loadu_pd(&out->re[ii]);
                v8dB = _mm512_loadu_pd(&out->re[ii + 8U]);
                v8dUr = _mm512_shuffle_f64x2(v8dA, v8dB, 0x44);
                v8dVr = _mm512_shuffle_f64x2(v8dA, v8dB, 0xEE);

                v8dA = _mm512_loadu_pd(&out->im[ii]);
                v8dB = _mm512_loadu_pd(&out->im[ii + 8U]);
                v8dUi = _mm512_shuffle_f64x2(v8dA, v8dB, 0x44);
                v8dVi = _mm512_shuffle_f64x2(v8dA, v8dB, 0xEE);

                v8dTr = _mm512_fmsub_pd(v8dVr, v8dWr, _mm512_mul_pd(v8dVi, v8dWi));
                v8dTi = _mm512_fmadd_pd(v8dVr, v8dWi, _mm512_mul_pd(v8dVi, v8dWr));

                v8dP = _mm512_add_pd(v8dUr, v8dTr);
                v8dM = _mm512_sub_pd(v8dUr, v8dTr);
                _mm512_storeu_pd(&out->re[ii],      _mm512_shuffle_f64x2(v8dP, v8dM, 0x44));
                _mm512_storeu_pd(&out->re[ii + 8U], _mm512_shuffle_f64x2(v8dP, v8dM, 0xEE));

                v8dP = _mm512_add_pd(v8dUi, v8dTi);
                v8dM = _mm512_sub_pd(v8dUi, v8dTi);
                _mm512_storeu_pd(&out->im[ii],      _mm512_shuffle_f64x2(v8dP, v8dM, 0x44));
                _mm512_storeu_pd(&out->im[ii + 8U], _mm512_shuffle_f64x2(v8dP, v8dM, 0xEE));
            }
        }
        else {
            for (ii = blk; ii < blkEnd; ii += 16U) {
                v8dA = _mm512_loadu_pd(&out->re[ii]);
                v8dB = _mm512_loadu_pd(&out->re[ii + 8U]);
                v8dUr = _mm512_shuffle_f64x2(v8dA, v8dB, 0x44);
                v8dVr = _mm512_shuffle_f64x2(v8dA, v8dB, 0xEE);

                v8dA = _mm512_loadu_pd(&out->im[ii]);
                v8dB = _mm512_loadu_pd(&out->im[ii + 8U]);
                v8dUi = _mm512_shuffle_f64x2(v8dA, v8dB, 0x44);
                v8dVi = _mm512_shuffle_f64x2(v8dA, v8dB, 0xEE);

                v8dTr = _mm512_fmadd_pd(v8dVr, v8dWr, _mm512_mul_pd(v8dVi, v8dWi));
                v8dTi = _mm512_fmsub_pd(v8dVi, v8dWr, _mm512_mul_pd(v8dVr, v8dWi));

                v8dP = _mm512_add_pd(v8dUr, v8dTr);
                v8dM = _mm512_sub_pd(v8dUr, v8dTr);
                _mm512_storeu_pd(&out->re[ii],      _mm512_shuffle_f64x2(v8dP, v8dM, 0x44));
                _mm512_storeu_pd(&out->re[ii + 8U], _mm512_shuffle_f64x2(v8dP, v8dM, 0xEE));

                v8dP = _mm512_add_pd(v8dUi, v8dTi);
                v8dM = _mm512_sub_pd(v8dUi, v8dTi);
                _mm512_storeu_pd(&out->im[ii],      _mm512_shuffle_f64x2(v8dP, v8dM, 0x44));
                _mm512_storeu_pd(&out->im[ii + 8U], _mm512_shuffle_f64x2(v8dP, v8dM, 0xEE));
            }
        }

        /* Fused Radix-4 stages inside the L2 block (half >= 8) */
        for (half = 8U; half < (blkSize >> 1U); half <<= 2U) {
            rbdFftRadix4StageV8dAvx512f(out->re, out->im, tw, blk, blkEnd, half, inverse);
        }
        /* Remaining single Radix-2 stage inside the L2 block (if odd stage count) */
        if (half < blkSize) {
            rbdFftRadix2StageV8dAvx512f(out->re, out->im, tw, blk, blkEnd, half, inverse);
        }
    }

    /* Outer stages (half >= blkSize): Radix-4 halves L3/RAM passes */
    for (half = blkSize; half < (n >> 1U); half <<= 2U) {
        rbdFftRadix4StageV8dAvx512f(out->re, out->im, tw, 0U, n, half, inverse);
    }
    /* Final Radix-2 stage (if odd number of outer stages) */
    if (half < n) {
        rbdFftRadix2StageV8dAvx512f(out->re, out->im, tw, 0U, n, half, inverse);
    }

    /**
     * Phase 3: Final normalization for the inverse FFT
     * Applying $1/n$ once at the end avoids log2(n) intermediate scalings by 0.5,
     * cutting memory passes and minimizing rounding error accumulation
     */
    if (inverse != 0U) {
        v8dInvN = _mm512_set1_pd(1.0 / (double)n);
        for (ii = 0U; ii < n; ii += V8D) {
            _mm512_storeu_pd(&out->re[ii], _mm512_mul_pd(_mm512_loadu_pd(&out->re[ii]), v8dInvN));
            _mm512_storeu_pd(&out->im[ii], _mm512_mul_pd(_mm512_loadu_pd(&out->im[ii]), v8dInvN));
        }
    }
}

#endif /* defined(ARCH_AMD64) && (CPU_ENABLE_SIMD != 0) */
