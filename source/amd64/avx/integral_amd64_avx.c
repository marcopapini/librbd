/*
 *  Component: integral_amd64_avx.c
 *  Compute integral for RBD management - Optimized using amd64 AVX instruction set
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
#include "../integral_amd64.h"
#include "../../fft.h"


/**
 * Vector of Kahan compensated accumulator for amd64 AVX 256bit
 */
struct rbdIntegralKahanAccV4dAvx
{
    __m256d sum;                            /* Accumulated compensated sum */
    __m256d c;                              /* Kahan compensation error term */
};

/**
 * Vector of Kahan compensated accumulator for amd64 AVX 128bit
 */
struct rbdIntegralKahanAccV2dAvx
{
    __m128d sum;                            /* Accumulated compensated sum */
    __m128d c;                              /* Kahan compensation error term */
};


static int rbdIntegralReduceForwardV4dAvx(const double * const *factors, unsigned int numFactors, unsigned int numTimes, double *output);
static int rbdIntegralPrepareReversedV4dAvx(const double * const *factors, unsigned int numFactors, unsigned int numTimes, unsigned char alreadyReversed, double *output);
static __m256d rbdIntegralStepV4dAvx(const struct rbdIntegralConfig *config, unsigned int time);
static __m128d rbdIntegralStepV2dAvx(const struct rbdIntegralConfig *config, unsigned int time);
static __m128d rbdIntegralStepV1dAvx(const struct rbdIntegralConfig *config, unsigned int time);
static __m256d rbdIntegralStepAgeV4dAvx(const struct rbdIntegralConfig *config, unsigned int time);
static __m128d rbdIntegralStepAgeV2dAvx(const struct rbdIntegralConfig *config, unsigned int time);
static __m128d rbdIntegralStepAgeV1dAvx(const struct rbdIntegralConfig *config, unsigned int time);


/**
 * rbdIntegralReverseV4dAvx
 *
 * Reverse lane order with amd64 AVX 256bit
 *
 * Input:
 *      __m256d v4dVal
 *
 * Output:
 *      None
 *
 * Description:
 *  This function reverses the lane order of the given value [a, b, c, d] -> [d, c, b, a]
 *  exploiting amd64 AVX 256bit
 *
 * Parameters:
 *      v4dVal: value to be reversed
 *
 * Return (__m256d):
 *  The reversed value
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("avx") __m256d rbdIntegralReverseV4dAvx(__m256d v4dVal)
{
    __m256d v4dTmp;

    v4dTmp = _mm256_permute2f128_pd(v4dVal, v4dVal, 0x01);
    return _mm256_shuffle_pd(v4dTmp, v4dTmp, 0x05);
}

/**
 * rbdIntegralKahanInitV4dAvx
 *
 * Initialize internal Kahan summation accumulator with amd64 AVX 256bit
 *
 * Input:
 *      None
 *
 * Output:
 *      struct rbdIntegralKahanAccV4dAvx *acc
 *
 * Description:
 *  This function initializes the internal Kahan summation accumulator
 *  exploiting amd64 AVX 256bit
 *
 * Parameters:
 *      acc: Kahan summation accumulator to be initialized
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("avx") void rbdIntegralKahanInitV4dAvx(
        struct rbdIntegralKahanAccV4dAvx *acc)
{
    /* Initialize the Kahan summation accumulator */
    acc->sum = v4dZeros;
    acc->c = v4dZeros;
}

/**
 * rbdIntegralKahanInitV2dAvx
 *
 * Initialize internal Kahan summation accumulator with amd64 AVX 128bit
 *
 * Input:
 *      None
 *
 * Output:
 *      struct rbdIntegralKahanAccV2dAvx *acc
 *
 * Description:
 *  This function initializes the internal Kahan summation accumulator
 *  exploiting amd64 AVX 128bit
 *
 * Parameters:
 *      acc: Kahan summation accumulator to be initialized
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("avx") void rbdIntegralKahanInitV2dAvx(
        struct rbdIntegralKahanAccV2dAvx *acc)
{
    /* Initialize the Kahan summation accumulator */
    acc->sum = v2dZeros;
    acc->c = v2dZeros;
}

/**
 * rbdIntegralKahanAddV4dAvx
 *
 * Accumulate a value using Kahan's method with amd64 AVX 256bit
 *
 * Input:
 *      struct rbdIntegralKahanAccV4dAvx *acc
 *      __m256d val
 *
 * Output:
 *      struct rbdIntegralKahanAccV4dAvx *acc
 *
 * Description:
 *  This function accumulates a value using Kahan's method
 *  exploiting amd64 AVX 256bit
 *
 * Parameters:
 *      acc: Kahan summation accumulator
 *      val: value to be added
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("avx") void rbdIntegralKahanAddV4dAvx(
        struct rbdIntegralKahanAccV4dAvx *acc,
        __m256d val)
{
    __m256d v4dY;
    __m256d v4dTSum;

    /* Accumulate the value using Kahan's method */
    v4dY = _mm256_sub_pd(val, acc->c);
    v4dTSum = _mm256_add_pd(acc->sum, v4dY);
    acc->c = _mm256_sub_pd(_mm256_sub_pd(v4dTSum, acc->sum), v4dY);
    acc->sum = v4dTSum;
}

/**
 * rbdIntegralKahanAddV2dAvx
 *
 * Accumulate a value using Kahan's method with amd64 AVX 128bit
 *
 * Input:
 *      struct rbdIntegralKahanAccV2dAvx *acc
 *      __m128d val
 *
 * Output:
 *      struct rbdIntegralKahanAccV2dAvx *acc
 *
 * Description:
 *  This function accumulates a value using Kahan's method
 *  exploiting amd64 AVX 128bit
 *
 * Parameters:
 *      acc: Kahan summation accumulator
 *      val: value to be added
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("avx") void rbdIntegralKahanAddV2dAvx(
        struct rbdIntegralKahanAccV2dAvx *acc,
        __m128d val)
{
    __m128d v2dY;
    __m128d v2dTSum;

    /* Accumulate the value using Kahan's method */
    v2dY = _mm_sub_pd(val, acc->c);
    v2dTSum = _mm_add_pd(acc->sum, v2dY);
    acc->c = _mm_sub_pd(_mm_sub_pd(v2dTSum, acc->sum), v2dY);
    acc->sum = v2dTSum;
}

/**
 * rbdIntegralKahanAddV1dAvx
 *
 * Accumulate a value using Kahan's method with amd64 AVX 64bit
 *
 * Input:
 *      struct rbdIntegralKahanAccV2dAvx *acc
 *      __m128d val
 *
 * Output:
 *      struct rbdIntegralKahanAccV2dAvx *acc
 *
 * Description:
 *  This function accumulates a value using Kahan's method
 *  exploiting amd64 AVX 64bit
 *
 * Parameters:
 *      acc: Kahan summation accumulator
 *      val: value to be added
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("avx") void rbdIntegralKahanAddV1dAvx(
        struct rbdIntegralKahanAccV2dAvx *acc,
        __m128d val)
{
    __m128d v1dY;
    __m128d v1dTSum;

    /* Accumulate the value using Kahan's method */
    v1dY = _mm_sub_sd(val, acc->c);
    v1dTSum = _mm_add_sd(acc->sum, v1dY);
    acc->c = _mm_move_sd(acc->c, _mm_sub_sd(_mm_sub_sd(v1dTSum, acc->sum), v1dY));
    acc->sum = v1dTSum;
}

/**
 * rbdIntegralKahanFinalizeV4dAvx
 *
 * Finalize the compensated accumulated sum using Kahan's method with amd64 AVX 256bit
 *
 * Input:
 *      const struct rbdIntegralKahanAccV4dAvx *acc
 *
 * Output:
 *      None
 *
 * Description:
 *  This function finalizes the computation of the compensated accumulated sum
 *  exploiting amd64 AVX 256bit
 *
 * Parameters:
 *      acc: Kahan summation accumulator
 *
 * Return (__m256d):
 *  The compensated accumulated sum
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("avx") __m256d rbdIntegralKahanFinalizeV4dAvx(
        const struct rbdIntegralKahanAccV4dAvx *acc)
{
    /* Return the accumulated sum compensated using Kahan's method */
    return _mm256_sub_pd(acc->sum, acc->c);
}

/**
 * rbdIntegralKahanFinalizeV2dAvx
 *
 * Finalize the compensated accumulated sum using Kahan's method with amd64 AVX 128bit
 *
 * Input:
 *      const struct rbdIntegralKahanAccV2dAvx *acc
 *
 * Output:
 *      None
 *
 * Description:
 *  This function finalizes the computation of the compensated accumulated sum
 *  exploiting amd64 AVX 128bit
 *
 * Parameters:
 *      acc: Kahan summation accumulator
 *
 * Return (__m128d):
 *  The compensated accumulated sum
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("avx") __m128d rbdIntegralKahanFinalizeV2dAvx(
        const struct rbdIntegralKahanAccV2dAvx *acc)
{
    /* Return the accumulated sum compensated using Kahan's method */
    return _mm_sub_pd(acc->sum, acc->c);
}

/**
 * rbdIntegralKahanFinalizeV1dAvx
 *
 * Finalize the compensated accumulated sum using Kahan's method with amd64 AVX 64bit
 *
 * Input:
 *      const struct rbdIntegralKahanAccV2dAvx *acc
 *
 * Output:
 *      None
 *
 * Description:
 *  This function finalizes the computation of the compensated accumulated sum
 *  exploiting amd64 AVX 64bit
 *
 * Parameters:
 *      acc: Kahan summation accumulator
 *
 * Return (__m128d):
 *  The compensated accumulated sum
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("avx") __m128d rbdIntegralKahanFinalizeV1dAvx(
        const struct rbdIntegralKahanAccV2dAvx *acc)
{
    /* Return the accumulated sum compensated using Kahan's method */
    return _mm_sub_sd(acc->sum, acc->c);
}

/**
 * rbdIntegralKahanPeekAddV4dAvx
 *
 * Add a value to a Kahan accumulator without mutating it with amd64 AVX 256bit
 *
 * Input:
 *      const struct rbdIntegralKahanAccV4dAvx *acc
 *      __m256d val
 *
 * Output:
 *      None
 *
 * Description:
 *  This function adds a value to a Kahan accumulator using Kahan's method
 *  without updating the accumulator exploiting amd64 AVX 256bit
 *
 * Parameters:
 *      acc: Kahan summation accumulator
 *      val: value to be added
 *
 * Return (__m256d):
 *  The compensated accumulated sum
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("avx") __m256d rbdIntegralKahanPeekAddV4dAvx(
        const struct rbdIntegralKahanAccV4dAvx *acc,
        __m256d val)
{
    struct rbdIntegralKahanAccV4dAvx tmp;

    /* Create a copy of the Kahan summation accumulator */
    tmp = *acc;
    /* Add the value to the temporary Kahan accumulator and finalize the result */
    rbdIntegralKahanAddV4dAvx(&tmp, val);
    return rbdIntegralKahanFinalizeV4dAvx(&tmp);
}

/**
 * rbdIntegralKahanPeekAddV2dAvx
 *
 * Add a value to a Kahan accumulator without mutating it with amd64 AVX 128bit
 *
 * Input:
 *      const struct rbdIntegralKahanAccV2dAvx *acc
 *      __m128d val
 *
 * Output:
 *      None
 *
 * Description:
 *  This function adds a value to a Kahan accumulator using Kahan's method
 *  without updating the accumulator exploiting amd64 AVX 128bit
 *
 * Parameters:
 *      acc: Kahan summation accumulator
 *      val: value to be added
 *
 * Return (__m128d):
 *  The compensated accumulated sum
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("avx") __m128d rbdIntegralKahanPeekAddV2dAvx(
        const struct rbdIntegralKahanAccV2dAvx *acc,
        __m128d val)
{
    struct rbdIntegralKahanAccV2dAvx tmp;

    /* Create a copy of the Kahan summation accumulator */
    tmp = *acc;
    /* Add the value to the temporary Kahan accumulator and finalize the result */
    rbdIntegralKahanAddV2dAvx(&tmp, val);
    return rbdIntegralKahanFinalizeV2dAvx(&tmp);
}

/**
 * rbdIntegralKahanPeekAddV1dAvx
 *
 * Add a value to a Kahan accumulator without mutating it with amd64 AVX 64bit
 *
 * Input:
 *      const struct rbdIntegralKahanAccV2dAvx *acc
 *      __m128d val
 *
 * Output:
 *      None
 *
 * Description:
 *  This function adds a value to a Kahan accumulator using Kahan's method
 *  without updating the accumulator exploiting amd64 AVX 64bit
 *
 * Parameters:
 *      acc: Kahan summation accumulator
 *      val: value to be added
 *
 * Return (__m128d):
 *  The compensated accumulated sum
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("avx") __m128d rbdIntegralKahanPeekAddV1dAvx(
        const struct rbdIntegralKahanAccV2dAvx *acc,
        __m128d val)
{
    struct rbdIntegralKahanAccV2dAvx tmp;

    /* Create a copy of the Kahan summation accumulator */
    tmp = *acc;
    /* Add the value to the temporary Kahan accumulator and finalize the result */
    rbdIntegralKahanAddV1dAvx(&tmp, val);
    return rbdIntegralKahanFinalizeV1dAvx(&tmp);
}

/**
 * rbdIntegralKahanFoldV4dToV2dAvx
 *
 * Fold a 256bit Kahan accumulator into a 128bit Kahan accumulator with amd64 AVX 256bit
 *
 * Input:
 *      const struct rbdIntegralKahanAccV4dAvx *src
 *      struct rbdIntegralKahanAccV2dAvx *dst
 *
 * Output:
 *      struct rbdIntegralKahanAccV2dAvx *dst
 *
 * Description:
 *  This function folds the two 128bit parts of the source Kahan accumulator
 *  into the 128bit destination Kahan accumulator exploiting amd64 AVX 256bit
 *
 * Parameters:
 *      src: source Kahan summation accumulator
 *      dst: destination Kahan summation accumulator
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("avx") void rbdIntegralKahanFoldV4dToV2dAvx(
        const struct rbdIntegralKahanAccV4dAvx *src,
        struct rbdIntegralKahanAccV2dAvx *dst)
{
    __m128d v2dHiSum;
    __m128d v2dHiC;

    /* Set the destination Kahan summation accumulator to the lower part of the source */
    dst->sum = _mm256_castpd256_pd128(src->sum);
    dst->c = _mm256_castpd256_pd128(src->c);

    /* Extract the higher part from the source Kahan summation accumulator */
    v2dHiSum = _mm256_extractf128_pd(src->sum, 1);
    v2dHiC = _mm256_extractf128_pd(src->c, 1);

    /* Fold the lower and higher parts using Kahan summation */
    rbdIntegralKahanAddV2dAvx(dst, v2dHiSum);
    rbdIntegralKahanAddV2dAvx(dst, _mm_sub_pd(v2dZeros, v2dHiC));
}

/**
 * rbdIntegralKahanHsumV2dAvx
 *
 * Horizontally merge lanes of a Kahan accumulator with amd64 AVX 128bit
 *
 * Input:
 *      const struct rbdIntegralKahanAccV2dAvx *acc
 *
 * Output:
 *      None
 *
 * Description:
 *  This function performs the horizontal merge of all lanes of a vector Kahan accumulator
 *  exploiting amd64 AVX 128bit
 *
 * Parameters:
 *      acc: Kahan summation accumulator
 *
 * Return (__m128d):
 *  The horizontally merged accumulated sum
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("avx") __m128d rbdIntegralKahanHsumV2dAvx(
        const struct rbdIntegralKahanAccV2dAvx *acc)
{
    __m128d v1dSum;
    __m128d v1dC;
    __m128d v1dSwapSum;
    __m128d v1dSwapC;
    __m128d v1dY;
    __m128d v1dTSum;

    v1dSum = acc->sum;
    v1dC = acc->c;
    v1dSwapSum = _mm_unpackhi_pd(v1dSum, v1dSum);
    v1dSwapC = _mm_unpackhi_pd(v1dC, v1dC);

    /* Merge Lane 1 sum into Lane 0 */
    v1dY = _mm_sub_sd(v1dSwapSum, v1dC);
    v1dTSum = _mm_add_sd(v1dSum, v1dY);
    v1dC = _mm_sub_sd(_mm_sub_sd(v1dTSum, v1dSum), v1dY);
    v1dSum = v1dTSum;

    /* Merge Lane 1 negated compensation term into Lane 0 */
    v1dY = _mm_sub_sd(_mm_sub_sd(v2dZeros, v1dSwapC), v1dC);
    v1dTSum = _mm_add_sd(v1dSum, v1dY);
    v1dC = _mm_sub_sd(_mm_sub_sd(v1dTSum, v1dSum), v1dY);

    return _mm_sub_sd(v1dTSum, v1dC);
}

/**
 * rbdIntegralEvalForwardV1dAvx
 *
 * Evaluate product of forward factors at the current time instant with amd64 AVX 64bit
 *
 * Input:
 *      const struct rbdIntegralConfig *config
 *      unsigned int time
 *
 * Output:
 *      None
 *
 * Description:
 *  This function evaluates the product of M forward factors included in the provided
 *  RBD integral configuration at the provided current time instant
 *  exploiting amd64 AVX 64bit
 *
 * Parameters:
 *      config: RBD integral configuration
 *      time: current time instant
 *
 * Return (__m128d):
 *  The product of forward factors at the current time instant
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("avx") __m128d rbdIntegralEvalForwardV1dAvx(
        const struct rbdIntegralConfig *config,
        unsigned int time)
{
    __m128d v1dProd;
    unsigned int idx;

    /* The product of M forward factors is 1 when M is 0 */
    if (config->numForward == 0U) {
        return _mm_unpacklo_pd(v2dOnes, v2dZeros);
    }

    /* Perform the product of the M forward factors */
    v1dProd = _mm_load_sd(&config->forwardFactors[0][time]);
    for (idx = 1U; idx < config->numForward; ++idx) {
        v1dProd = _mm_mul_sd(v1dProd, _mm_load_sd(&config->forwardFactors[idx][time]));
    }

    return v1dProd;
}

/**
 * rbdIntegralEvalForwardBroadcastV2dAvx
 *
 * Evaluate product of forward factors at the current time instant with amd64 AVX 128bit
 *
 * Input:
 *      const struct rbdIntegralConfig *config
 *      unsigned int time
 *
 * Output:
 *      None
 *
 * Description:
 *  This function evaluates the product of M forward factors included in the provided
 *  RBD integral configuration at the provided current time instant
 *  exploiting amd64 AVX 128bit
 *
 * Parameters:
 *      config: RBD integral configuration
 *      time: current time instant
 *
 * Return (__m128d):
 *  The product of forward factors at the current time instant
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("avx") __m128d rbdIntegralEvalForwardBroadcastV2dAvx(
        const struct rbdIntegralConfig *config,
        unsigned int time)
{
    __m128d v2dProd;
    unsigned int idx;

    /* The product of M forward factors is 1 when M is 0 */
    if (config->numForward == 0U) {
        return v2dOnes;
    }

    /* Perform the product of the M forward factors */
    v2dProd = _mm_load1_pd(&config->forwardFactors[0][time]);
    for (idx = 1U; idx < config->numForward; ++idx) {
        v2dProd = _mm_mul_pd(v2dProd, _mm_load1_pd(&config->forwardFactors[idx][time]));
    }

    return v2dProd;
}

/**
 * rbdIntegralEvalForwardBroadcastV4dAvx
 *
 * Evaluate product of forward factors at the current time instant with amd64 AVX 256bit
 *
 * Input:
 *      const struct rbdIntegralConfig *config
 *      unsigned int time
 *
 * Output:
 *      None
 *
 * Description:
 *  This function evaluates the product of M forward factors included in the provided
 *  RBD integral configuration at the provided current time instant
 *  exploiting amd64 AVX 256bit
 *
 * Parameters:
 *      config: RBD integral configuration
 *      time: current time instant
 *
 * Return (__m256d):
 *  The product of forward factors at the current time instant
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("avx") __m256d rbdIntegralEvalForwardBroadcastV4dAvx(
        const struct rbdIntegralConfig *config,
        unsigned int time)
{
    __m256d v4dProd;
    unsigned int idx;

    /* The product of M forward factors is 1 when M is 0 */
    if (config->numForward == 0U) {
        return v4dOnes;
    }

    /* Perform the product of the M forward factors */
    v4dProd = _mm256_broadcast_sd(&config->forwardFactors[0][time]);
    for (idx = 1U; idx < config->numForward; ++idx) {
        v4dProd = _mm256_mul_pd(v4dProd, _mm256_broadcast_sd(&config->forwardFactors[idx][time]));
    }

    return v4dProd;
}

/**
 * rbdIntegralEvalForwardV2dAvx
 *
 * Evaluate product of forward factors at the time instants [time, time + 1] with amd64 AVX 128bit
 *
 * Input:
 *      const struct rbdIntegralConfig *config
 *      unsigned int time
 *
 * Output:
 *      None
 *
 * Description:
 *  This function evaluates the product of M forward factors included in the provided
 *  RBD integral configuration at the provided time instants [time, time + 1]
 *  exploiting amd64 AVX 128bit
 *
 * Parameters:
 *      config: RBD integral configuration
 *      time: current time instants
 *
 * Return (__m128d):
 *  The product of forward factors at the current time instants
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("avx") __m128d rbdIntegralEvalForwardV2dAvx(
        const struct rbdIntegralConfig *config,
        unsigned int time)
{
    __m128d v2dProd;
    unsigned int idx;

    /* The product of M forward factors is 1 when M is 0 */
    if (config->numForward == 0U) {
        return v2dOnes;
    }

    /* Perform the product of the M forward factors */
    v2dProd = _mm_loadu_pd(&config->forwardFactors[0][time]);
    for (idx = 1U; idx < config->numForward; ++idx) {
        v2dProd = _mm_mul_pd(v2dProd, _mm_loadu_pd(&config->forwardFactors[idx][time]));
    }

    return v2dProd;
}

/**
 * rbdIntegralEvalForwardV4dAvx
 *
 * Evaluate product of forward factors at the time instants [time, time + 1, time + 2, time + 3]
 * with amd64 AVX 256bit
 *
 * Input:
 *      const struct rbdIntegralConfig *config
 *      unsigned int time
 *
 * Output:
 *      None
 *
 * Description:
 *  This function evaluates the product of M forward factors included in the
 *  provided RBD integral configuration at the provided time instants
 *  [time, time + 1, time + 2, time + 3] exploiting amd64 AVX 256bit
 *
 * Parameters:
 *      config: RBD integral configuration
 *      time: current time instants
 *
 * Return (__m256d):
 *  The product of forward factors at the current time instants
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("avx") __m256d rbdIntegralEvalForwardV4dAvx(
        const struct rbdIntegralConfig *config,
        unsigned int time)
{
    __m256d v4dProd;
    unsigned int idx;

    /* The product of M forward factors is 1 when M is 0 */
    if (config->numForward == 0U) {
        return v4dOnes;
    }

    /* Perform the product of the M forward factors */
    v4dProd = _mm256_loadu_pd(&config->forwardFactors[0][time]);
    for (idx = 1U; idx < config->numForward; ++idx) {
        v4dProd = _mm256_mul_pd(v4dProd, _mm256_loadu_pd(&config->forwardFactors[idx][time]));
    }

    return v4dProd;
}

/**
 * rbdIntegralEvalConvolvedV1dAvx
 *
 * Evaluate product of convolved factors at the current shifted time instant (time - tau)
 * with amd64 AVX 64bit
 *
 * Input:
 *      const struct rbdIntegralConfig *config
 *      unsigned int time
 *      unsigned int tau
 *
 * Output:
 *      None
 *
 * Description:
 *  This function evaluates the product of K convolved factors included in the provided
 *  RBD integral configuration at the provided current shifted time instant (time - tau)
 *  exploiting amd64 AVX 64bit
 *
 * Parameters:
 *      config: RBD integral configuration
 *      time: current time instant
 *      tau: current shift time instant
 *
 * Return (__m128d):
 *  The product of convolved factors at the current shifted time instant
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("avx") __m128d rbdIntegralEvalConvolvedV1dAvx(
        const struct rbdIntegralConfig *config,
        unsigned int time,
        unsigned int tau)
{
    __m128d v1dProd;
    unsigned int idx;
    unsigned int cIdx;

    /* The product of K convolved factors is 1 when K is 0 */
    if (config->numConvolved == 0U) {
        return _mm_unpacklo_pd(v2dOnes, v2dZeros);
    }

    /* Compute the index of the shifted time instant */
    cIdx = ((config->flags & RBD_INTEGRAL_FLAG_CONVOLVED_REVERSED) != 0U)
         ? ((config->numTimes - 1U - time) + tau)
         : (time - tau);

    /* Perform the product of the K convolved factors */
    v1dProd = _mm_load_sd(&config->convolvedFactors[0][cIdx]);
    for (idx = 1U; idx < config->numConvolved; ++idx) {
        v1dProd = _mm_mul_sd(v1dProd, _mm_load_sd(&config->convolvedFactors[idx][cIdx]));
    }

    return v1dProd;
}

/**
 * rbdIntegralEvalConvolvedBroadcastV4dAvx
 *
 * Evaluate product of convolved factors at the current shifted time instant (time - tau)
 * with amd64 AVX 256bit
 *
 * Input:
 *      const struct rbdIntegralConfig *config
 *      unsigned int time
 *      unsigned int tau
 *
 * Output:
 *      None
 *
 * Description:
 *  This function evaluates the product of K convolved factors included in the provided
 *  RBD integral configuration at the provided current shifted time instant (time - tau)
 *  exploiting amd64 AVX 256bit
 *
 * Parameters:
 *      config: RBD integral configuration
 *      time: current time instant
 *      tau: current shift time instant
 *
 * Return (__m256d):
 *  The product of convolved factors at the current shifted time instant
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("avx") __m256d rbdIntegralEvalConvolvedBroadcastV4dAvx(
        const struct rbdIntegralConfig *config,
        unsigned int time,
        unsigned int tau)
{
    __m256d v4dProd;
    unsigned int idx;
    unsigned int cIdx;

    /* The product of K convolved factors is 1 when K is 0 */
    if (config->numConvolved == 0U) {
        return v4dOnes;
    }

    /* Compute the index of the shifted time instant */
    cIdx = ((config->flags & RBD_INTEGRAL_FLAG_CONVOLVED_REVERSED) != 0U)
         ? ((config->numTimes - 1U - time) + tau)
         : (time - tau);

    /* Perform the product of the K convolved factors */
    v4dProd = _mm256_broadcast_sd(&config->convolvedFactors[0][cIdx]);
    for (idx = 1U; idx < config->numConvolved; ++idx) {
        v4dProd = _mm256_mul_pd(v4dProd, _mm256_broadcast_sd(&config->convolvedFactors[idx][cIdx]));
    }

    return v4dProd;
}

/**
 * rbdIntegralEvalConvolvedPairV2dAvx
 *
 * Evaluate product of convolved factors for two consecutive target instants [time + 1, time] at shift tau
 * with amd64 AVX 128bit
 *
 * Input:
 *      const struct rbdIntegralConfig *config
 *      unsigned int time
 *      unsigned int tau
 *
 * Output:
 *      None
 *
 * Description:
 *  This function evaluates the product of K convolved factors included in the provided
 *  RBD integral configuration for two consecutive target instants [time + 1, time] at shift tau
 *  exploiting amd64 AVX 128bit.
 *  It is responsible to compute:
 * - G(time + 1 - tau)
 * - G(time - tau)
 *
 * Parameters:
 *      config: RBD integral configuration
 *      time: current time instant
 *      tau: current shift time instant
 *
 * Return (__m128d):
 *  The product of convolved factors at the current shifted time instants
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("avx") __m128d rbdIntegralEvalConvolvedPairV2dAvx(
        const struct rbdIntegralConfig *config,
        unsigned int time,
        unsigned int tau)
{
    __m128d v2dProd;
    unsigned int idx;
    unsigned int baseIdx;

    /* The product of K convolved factors is 1 when K is 0 */
    if (config->numConvolved == 0U) {
        return v2dOnes;
    }

    /* Are the convolved factors already reversed? */
    if ((config->flags & RBD_INTEGRAL_FLAG_CONVOLVED_REVERSED) != 0U) {
        /* Base time (time + 1 - \tau) corresponds to index (numTimes - 2 - time + \tau) */
        baseIdx = (config->numTimes - 2U - time) + tau;
        /* Perform the product of the K convolved factors */
        v2dProd = _mm_loadu_pd(&config->convolvedFactors[0][baseIdx]);
        for (idx = 1U; idx < config->numConvolved; ++idx) {
            v2dProd = _mm_mul_pd(v2dProd, _mm_loadu_pd(&config->convolvedFactors[idx][baseIdx]));
        }
        return v2dProd;
    }

    /* Base time (time + 1 - \tau) corresponds to index (time - \tau) */
    baseIdx = time - tau;
    /* Perform the product of the K convolved factors */
    v2dProd = _mm_loadu_pd(&config->convolvedFactors[0][baseIdx]);
    for (idx = 1U; idx < config->numConvolved; ++idx) {
        v2dProd = _mm_mul_pd(v2dProd, _mm_loadu_pd(&config->convolvedFactors[idx][baseIdx]));
    }
    /* Swap lanes to get K convolved factors at times [time + 1 - \tau, time - \tau] */
    return _mm_shuffle_pd(v2dProd, v2dProd, 1);
}

/**
 * rbdIntegralEvalConvolvedQuadV4dAvx
 *
 * Evaluate product of convolved factors for four consecutive target instants
 * [time + 3, time + 2, time + 1, time] at shift tau with amd64 AVX 256bit
 *
 * Input:
 *      const struct rbdIntegralConfig *config
 *      unsigned int time
 *      unsigned int tau
 *
 * Output:
 *      None
 *
 * Description:
 *  This function evaluates the product of K convolved factors included in the
 *  provided RBD integral configuration for four consecutive target instants
 *  [time + 3, time + 2, time + 1, time] at shift tau exploiting amd64 AVX 256bit.
 *  It is responsible to compute:
 * - G(time + 3 - tau)
 * - G(time + 2 - tau)
 * - G(time + 1 - tau)
 * - G(time - tau)
 *
 * Parameters:
 *      config: RBD integral configuration
 *      time: current time instant
 *      tau: current shift time instant
 *
 * Return (__m256d):
 *  The product of convolved factors at the current shifted time instants
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("avx") __m256d rbdIntegralEvalConvolvedQuadV4dAvx(
        const struct rbdIntegralConfig *config,
        unsigned int time,
        unsigned int tau)
{
    __m256d v4dProd;
    unsigned int idx;
    unsigned int baseIdx;

    /* The product of K convolved factors is 1 when K is 0 */
    if (config->numConvolved == 0U) {
        return v4dOnes;
    }

    /* Are the convolved factors already reversed? */
    if ((config->flags & RBD_INTEGRAL_FLAG_CONVOLVED_REVERSED) != 0U) {
        /* Base time (time + 3 - \tau) corresponds to index (numTimes - 4 - time + \tau) */
        baseIdx = (config->numTimes - 4U - time) + tau;
        /* Perform the product of the K convolved factors */
        v4dProd = _mm256_loadu_pd(&config->convolvedFactors[0][baseIdx]);
        for (idx = 1U; idx < config->numConvolved; ++idx) {
            v4dProd = _mm256_mul_pd(v4dProd, _mm256_loadu_pd(&config->convolvedFactors[idx][baseIdx]));
        }
        return v4dProd;
    }

    /* Base time (time + 3 - \tau) corresponds to index (time - \tau) */
    baseIdx = time - tau;
    /* Perform the product of the K convolved factors */
    v4dProd = _mm256_loadu_pd(&config->convolvedFactors[0][baseIdx]);
    for (idx = 1U; idx < config->numConvolved; ++idx) {
        v4dProd = _mm256_mul_pd(v4dProd, _mm256_loadu_pd(&config->convolvedFactors[idx][baseIdx]));
    }
    /**
     * Swap lanes to get K convolved factors at times
     * [time + 3 - \tau, time + 2 - \tau, time + 1 - \tau, time - \tau]
     */
    return rbdIntegralReverseV4dAvx(v4dProd);
}

/**
 * rbdIntegralEvalConvolvedTauV2dAvx
 *
 * Evaluate product of convolved factors for a single target instant time at [tau, tau + 1]
 * with amd64 AVX 128bit
 *
 * Input:
 *      const struct rbdIntegralConfig *config
 *      unsigned int time
 *      unsigned int tau
 *
 * Output:
 *      None
 *
 * Description:
 *  This function evaluates the product of K convolved factors included in the provided
 *  RBD integral configuration for a single target instant time at [tau, tau + 1]
 *  exploiting amd64 AVX 128bit.
 *  It is responsible to compute:
 * - G(time - tau)
 * - G(time - tau - 1)
 *
 * Parameters:
 *      config: RBD integral configuration
 *      time: current time instant
 *      tau: current shift time instant
 *
 * Return (__m128d):
 *  The product of convolved factors at the current shifted time instants
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("avx") __m128d rbdIntegralEvalConvolvedTauV2dAvx(
        const struct rbdIntegralConfig *config,
        unsigned int time,
        unsigned int tau)
{
    __m128d v2dProd;
    unsigned int idx;
    unsigned int baseIdx;

    /* The product of K convolved factors is 1 when K is 0 */
    if (config->numConvolved == 0U) {
        return v2dOnes;
    }

    /* Are the convolved factors already reversed? */
    if ((config->flags & RBD_INTEGRAL_FLAG_CONVOLVED_REVERSED) != 0U) {
        /* Base time (time - \tau) corresponds to index (numTimes - 1 - time + \tau) */
        baseIdx = (config->numTimes - 1U - time) + tau;
        /* Perform the product of the K convolved factors */
        v2dProd = _mm_loadu_pd(&config->convolvedFactors[0][baseIdx]);
        for (idx = 1U; idx < config->numConvolved; ++idx) {
            v2dProd = _mm_mul_pd(v2dProd, _mm_loadu_pd(&config->convolvedFactors[idx][baseIdx]));
        }
        return v2dProd;
    }

    /* Base time (time - \tau) corresponds to index (time - \tau - 1) */
    baseIdx = time - tau - 1U;
    /* Perform the product of the K convolved factors */
    v2dProd = _mm_loadu_pd(&config->convolvedFactors[0][baseIdx]);
    for (idx = 1U; idx < config->numConvolved; ++idx) {
        v2dProd = _mm_mul_pd(v2dProd, _mm_loadu_pd(&config->convolvedFactors[idx][baseIdx]));
    }
    /* Swap lanes to get K convolved factors at times [time - \tau, time - \tau - 1] */
    return _mm_shuffle_pd(v2dProd, v2dProd, 1);
}

/**
 * rbdIntegralEvalConvolvedTauV4dAvx
 *
 * Evaluate product of convolved factors for a single target instant time at
 * [tau, tau + 1, tau + 2, tau + 3] with amd64 AVX 256bit
 *
 * Input:
 *      const struct rbdIntegralConfig *config
 *      unsigned int time
 *      unsigned int tau
 *
 * Output:
 *      None
 *
 * Description:
 *  This function evaluates the product of K convolved factors included in the
 *  provided RBD integral configuration for a single target instant time at
 *  [tau, tau + 1, tau + 2, tau + 3] exploiting amd64 AVX 256bit.
 *  It is responsible to compute:
 * - G(time - tau)
 * - G(time - tau - 1)
 * - G(time - tau - 2)
 * - G(time - tau - 3)
 *
 * Parameters:
 *      config: RBD integral configuration
 *      time: current time instant
 *      tau: current shift time instant
 *
 * Return (__m256d):
 *  The product of convolved factors at the current shifted time instants
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("avx") __m256d rbdIntegralEvalConvolvedTauV4dAvx(
        const struct rbdIntegralConfig *config,
        unsigned int time,
        unsigned int tau)
{
    __m256d v4dProd;
    unsigned int idx;
    unsigned int baseIdx;

    /* The product of K convolved factors is 1 when K is 0 */
    if (config->numConvolved == 0U) {
        return v4dOnes;
    }

    /* Are the convolved factors already reversed? */
    if ((config->flags & RBD_INTEGRAL_FLAG_CONVOLVED_REVERSED) != 0U) {
        /* Base time (time - \tau) corresponds to index (numTimes - 1 - time + \tau) */
        baseIdx = (config->numTimes - 1U - time) + tau;
        /* Perform the product of the K convolved factors */
        v4dProd = _mm256_loadu_pd(&config->convolvedFactors[0][baseIdx]);
        for (idx = 1U; idx < config->numConvolved; ++idx) {
            v4dProd = _mm256_mul_pd(v4dProd, _mm256_loadu_pd(&config->convolvedFactors[idx][baseIdx]));
        }
        return v4dProd;
    }

    /* Base time (time - \tau) corresponds to index (time - \tau - 3) */
    baseIdx = time - tau - 3U;
    /* Perform the product of the K convolved factors */
    v4dProd = _mm256_loadu_pd(&config->convolvedFactors[0][baseIdx]);
    for (idx = 1U; idx < config->numConvolved; ++idx) {
        v4dProd = _mm256_mul_pd(v4dProd, _mm256_loadu_pd(&config->convolvedFactors[idx][baseIdx]));
    }
    /**
     * Swap lanes to get K convolved factors at times
     * [time - \tau, time - \tau - 1, time - \tau - 2, time - \tau - 3]
     */
    return rbdIntegralReverseV4dAvx(v4dProd);
}


/**
 * rbdIntegralPrepareV4dAvx
 *
 * Prepare a thread-safe read-only integral configuration before SMP execution with amd64 AVX 256bit
 *
 * Input:
 *      const struct rbdIntegralConfig *srcConfig
 *      struct rbdIntegralWorkspace *ws
 *
 * Output:
 *      struct rbdIntegralPrepared *prepared
 *
 * Description:
 *  For convolved integrals (K > 0) when a workspace with capacity >= numTimes is supplied,
 *  pre-reduces M forward factors (if M > 1) and K convolved factors (if K > 1 or not yet
 *  reversed) into ws once in O(T) exploiting amd64 AVX 256bit.
 *
 * Parameters:
 *      srcConfig: source RBD integral configuration
 *      ws: optional reusable scratch workspace
 *      prepared: prepared thread-safe RBD integral data structure
 *
 * Return (int):
 *  0 if the thread-safe integral configuration has been successfully created, -1 otherwise
 */
HIDDEN FUNCTION_TARGET("avx") int rbdIntegralPrepareV4dAvx(
        const struct rbdIntegralConfig *srcConfig,
        struct rbdIntegralWorkspace *ws,
        struct rbdIntegralPrepared *prepared)
{
    unsigned char alreadyRev;

    /* Validate input parameters */
    if ((rbdIntegralValidateConfig(srcConfig) != 0) || (prepared == NULL)) {
        return -1;
    }

    /* Initialize the thread-safe integral configuration */
    prepared->config = *srcConfig;
    prepared->forwardPtr = NULL;
    prepared->convolvedPtr = NULL;

    /* If K == 0, single-pass O(T) scan is faster without extra scratch round-trips */
    if (srcConfig->numConvolved == 0U) {
        return 0;
    }

    /* Pre-reduce multi-factor or unreversed integrands if a suitable workspace is supplied */
    if ((ws != NULL) && (ws->capacity >= srcConfig->numTimes)) {
        /* Reduce forward multi-factors */
        if ((srcConfig->numForward > 1U) && (ws->forwardScratch != NULL)) {
            if (rbdIntegralReduceForwardV4dAvx(
                    srcConfig->forwardFactors, srcConfig->numForward,
                    srcConfig->numTimes, ws->forwardScratch) == 0) {
                prepared->forwardPtr = ws->forwardScratch;
                prepared->config.forwardFactors = &prepared->forwardPtr;
                prepared->config.numForward = 1U;
            }
        }

        /* Reduce convolved multi-factors or convolved unreversed single-factor */
        if (((srcConfig->flags & RBD_INTEGRAL_FLAG_EQUIVALENT_AGE) == 0U) &&
            ((srcConfig->numConvolved > 1U) ||
             ((srcConfig->flags & RBD_INTEGRAL_FLAG_CONVOLVED_REVERSED) == 0U)) &&
            (ws->reversedScratch != NULL)) {
            alreadyRev = !!(srcConfig->flags & RBD_INTEGRAL_FLAG_CONVOLVED_REVERSED);
            if (rbdIntegralPrepareReversedV4dAvx(
                    srcConfig->convolvedFactors, srcConfig->numConvolved,
                    srcConfig->numTimes, alreadyRev, ws->reversedScratch) == 0) {
                prepared->convolvedPtr = ws->reversedScratch;
                prepared->config.convolvedFactors = &prepared->convolvedPtr;
                prepared->config.numConvolved = 1U;
                prepared->config.flags |= RBD_INTEGRAL_FLAG_CONVOLVED_REVERSED;
            }
        }
    }

    return 0;
}

/**
 * rbdIntegralRangeV4dAvx
 *
 * Compute trapezoidal integral over the half-open time range
 * [data->rangeStart, data->rangeEnd) with amd64 AVX 256bit
 *
 * Input:
 *      struct rbdIntegralData *data
 *
 * Output:
 *      struct rbdIntegralData *data
 *
 * Description:
 *  This function computes the trapezoidal integral over the half-open
 *  time range [data->rangeStart, data->rangeEnd) exploiting amd64 AVX 256bit
 *
 * Parameters:
 *      data: RBD integral batch data structure
 *
 * Return (int):
 *  0 if the RBD Integral has been successfully computed, -1 otherwise
 */
HIDDEN FUNCTION_TARGET("avx") int rbdIntegralRangeV4dAvx(struct rbdIntegralData *data)
{
    const struct rbdIntegralConfig *config;
    double *output;
    unsigned int rangeStart;
    unsigned int rangeEnd;
    struct rbdIntegralKahanAccV4dAvx acc;
    struct rbdIntegralKahanAccV2dAvx accV2d;
    unsigned char isLocal;
    unsigned int idxStart;
    unsigned int idxEnd;
    unsigned int idx;
    __m256d v4dDeltaT;
    __m256d v4dCurr;
    __m256d v4dS1;
    __m256d v4dP1;
    __m256d v4dPairs;
    __m256d v4dCarryHi;
    __m256d v4dExc;
    __m256d v4dDelta;
    __m256d v4dQuadSum;
    __m256d v4dOut;
    __m128d v2dDeltaT;
    __m128d v2dCurr;
    __m128d v2dHalf;
    __m128d v2dShift;
    __m128d v2dDelta;
    __m128d v2dPairSum;
    __m128d v2dOut;

    /* Validate input parameters */
    if ((data == NULL) || (rbdIntegralValidateConfig(data->config) != 0) ||
        (data->output == NULL) || (data->rangeEnd > data->config->numTimes)) {
        return -1;
    }

    /* Extract data from RBD Integral data */
    config = data->config;
    output = data->output;
    rangeStart = data->rangeStart;
    rangeEnd = data->rangeEnd;

    if (rangeStart >= rangeEnd) {
        return 0;
    }

    isLocal = !!(config->flags & RBD_INTEGRAL_FLAG_SLICE_LOCAL);

    /* Forward-only path (K == 0): O(rangeEnd - rangeStart) scan */
    if (config->numConvolved == 0U) {
        /* Set the accumulator with the carry register */
        acc.sum = _mm256_broadcast_sd(&data->carry.sum);
        acc.c = _mm256_broadcast_sd(&data->carry.c);

        /* Compute left-most and right-most bounds */
        if (isLocal != 0U) {
            idxStart = 0U;
            idxEnd = rangeEnd - rangeStart;
        }
        else {
            idxStart = rangeStart;
            idxEnd = rangeEnd;
        }

        /* Is the left-most bound to be evaluated equal to 0? */
        if (rangeStart == 0U) {
            output[0] = 0.0;
            /* Seed accumulator with left boundary at 0 (trapezoidal weight 0.5) */
            v4dCurr = _mm256_mul_pd(rbdIntegralEvalForwardBroadcastV4dAvx(config, 0U), v4dHalfs);
            rbdIntegralKahanAddV4dAvx(&acc, v4dCurr);
            idx = 1U;
        }
        else {
            /* Resume directly from the accumulator */
            idx = idxStart;
        }

        v4dDeltaT = _mm256_broadcast_sd(&config->deltaT);

        /* For each time instant to be processed (blocks of 4 time instants)... */
        while ((idx + V4D) <= idxEnd) {
            /* Load [f0, f1, f2, f3] */
            v4dCurr = rbdIntegralEvalForwardV4dAvx(config, idx);
            /* Compute exclusive prefix [0, f0, f0+f1, f0+f1+f2] */
            v4dS1 = _mm256_unpacklo_pd(v4dZeros, v4dCurr);
            v4dP1 = _mm256_add_pd(v4dCurr, v4dS1);
            v4dPairs = _mm256_unpackhi_pd(v4dP1, v4dP1);
            v4dCarryHi = _mm256_permute2f128_pd(v4dZeros, v4dPairs, 0x20);
            v4dExc = _mm256_add_pd(v4dS1, v4dCarryHi);
            /* Compute trapezoidal deltas: [0.5*f0, f0+0.5*f1, f0+f1+0.5*f2, f0+f1+f2+0.5*f3] */
            v4dDelta = _mm256_add_pd(v4dExc, _mm256_mul_pd(v4dCurr, v4dHalfs));

            /* Compute and store [output[idx], output[idx+1], output[idx+2], output[idx+3]] */
            v4dOut = _mm256_mul_pd(rbdIntegralKahanPeekAddV4dAvx(&acc, v4dDelta), v4dDeltaT);
            _mm256_storeu_pd(&output[idx], v4dOut);

            /* Advance all lanes of running Kahan state by [f0+f1+f2+f3, f0+f1+f2+f3, f0+f1+f2+f3, f0+f1+f2+f3] */
            v4dQuadSum = _mm256_add_pd(v4dPairs, _mm256_permute2f128_pd(v4dPairs, v4dPairs, 0x01));
            rbdIntegralKahanAddV4dAvx(&acc, v4dQuadSum);
            idx += V4D;
        }

        /* Extract low 128-bit lanes for tail management */
        accV2d.sum = _mm256_castpd256_pd128(acc.sum);
        accV2d.c = _mm256_castpd256_pd128(acc.c);
        v2dDeltaT = _mm256_castpd256_pd128(v4dDeltaT);

        /* Are at least 2 time instants remaining? */
        if ((idx + V2D) <= idxEnd) {
            /* Load [f0, f1] */
            v2dCurr = rbdIntegralEvalForwardV2dAvx(config, idx);
            /* Compute trapezoidal deltas: [0.5*f0, f0+0.5*f1] */
            v2dHalf = _mm_mul_pd(v2dCurr, v2dHalfs);
            v2dShift = _mm_unpacklo_pd(v2dZeros, v2dCurr);
            v2dDelta = _mm_add_pd(v2dHalf, v2dShift);

            /* Compute and store [output[idx], output[idx+1]] */
            v2dOut = _mm_mul_pd(rbdIntegralKahanPeekAddV2dAvx(&accV2d, v2dDelta), v2dDeltaT);
            _mm_storeu_pd(&output[idx], v2dOut);

            /* Advance both lanes of running Kahan state by [f0+f1, f0+f1] */
            v2dPairSum = _mm_add_pd(v2dCurr, _mm_shuffle_pd(v2dCurr, v2dCurr, 1));
            rbdIntegralKahanAddV2dAvx(&accV2d, v2dPairSum);
            idx += V2D;
        }

        /* Is 1 time instant remaining? */
        if (idx < idxEnd) {
            /* Load f0 */
            v2dCurr = rbdIntegralEvalForwardV1dAvx(config, idx);
            /* Compute trapezoidal delta: 0.5*f0 */
            v2dHalf = _mm_mul_sd(v2dCurr, v2dHalfs);
            /* Compute and store output[idx] */
            v2dOut = _mm_mul_sd(rbdIntegralKahanPeekAddV1dAvx(&accV2d, v2dHalf), v2dDeltaT);
            _mm_store_sd(&output[idx], v2dOut);
            /* Update Kahan state adding f0 */
            rbdIntegralKahanAddV1dAvx(&accV2d, v2dCurr);
        }

        /* Store low lane back to scalar carry register */
        _mm_store_sd(&data->carry.sum, accV2d.sum);
        _mm_store_sd(&data->carry.c, accV2d.c);

        return 0;
    }

    /* Convolution path (K > 0) requires global indexing [0 .. rangeEnd) */
    if (isLocal != 0U) {
        return -1;
    }

    /* Skip time instant 0 */
    idx = rangeStart;
    if (idx == 0U) {
        output[0] = 0.0;
        idx = 1U;
    }

    /* Equivalent-age path (EQUIVALENT_AGE flag set) */
    if ((config->flags & RBD_INTEGRAL_FLAG_EQUIVALENT_AGE) != 0U) {
        /* For each time instant to be processed (blocks of 4 time instants)... */
        while ((idx + V4D) <= rangeEnd) {
            /* Compute 4 consecutive equivalent-age integrals at once */
            _mm256_storeu_pd(&output[idx], rbdIntegralStepAgeV4dAvx(config, idx));
            idx += V4D;
        }
        /* Are at least 2 time instants remaining? */
        if ((idx + V2D) <= rangeEnd) {
            /* Compute 2 consecutive equivalent-age integrals at once */
            _mm_storeu_pd(&output[idx], rbdIntegralStepAgeV2dAvx(config, idx));
            idx += V2D;
        }
        /* Is 1 time instant remaining? */
        if (idx < rangeEnd) {
            /* Compute remaining equivalent-age integral */
            _mm_store_sd(&output[idx], rbdIntegralStepAgeV1dAvx(config, idx));
        }
    }
    else {
        /* For each time instant to be processed (blocks of 4 time instants)... */
        while ((idx + V4D) <= rangeEnd) {
            /* Compute 4 consecutive convolution integrals at once */
            _mm256_storeu_pd(&output[idx], rbdIntegralStepV4dAvx(config, idx));
            idx += V4D;
        }
        /* Are at least 2 time instants remaining? */
        if ((idx + V2D) <= rangeEnd) {
            /* Compute 2 consecutive convolution integrals at once */
            _mm_storeu_pd(&output[idx], rbdIntegralStepV2dAvx(config, idx));
            idx += V2D;
        }
        /* Is 1 time instant remaining? */
        if (idx < rangeEnd) {
            /* Compute remaining convolution integral */
            _mm_store_sd(&output[idx], rbdIntegralStepV1dAvx(config, idx));
        }
    }

    return 0;
}

/**
 * rbdIntegralApplyOffsetV4dAvx
 *
 * Add scaled carry prefix offset to an integral range with amd64 AVX 256bit
 *
 * Input:
 *      const struct rbdIntegralData *data
 *
 * Output:
 *      None
 *
 * Description:
 *  This function finalizes Pass 2 of the SMP parallel prefix-scan, adding the
 *  scaled carry prefix offset to every element in [data->rangeStart, data->rangeEnd)
 *  exploiting amd64 AVX 256bit
 *
 * Parameters:
 *      data: RBD integral batch data structure
 *
 * Return (int):
 *  0 in case of successful computation, -1 otherwise
 */
HIDDEN FUNCTION_TARGET("avx") int rbdIntegralApplyOffsetV4dAvx(const struct rbdIntegralData *data)
{
    const struct rbdIntegralConfig *config;
    double *output;
    unsigned int rangeStart;
    unsigned int rangeEnd;
    unsigned int idxStart;
    unsigned int idxEnd;
    unsigned int idx;
    __m128d v2dOffset;
    __m256d v4dOffset;
    __m256d v4dVal;
    __m128d v2dVal;

    /* Validate input parameters */
    if ((data == NULL) || (rbdIntegralValidateConfig(data->config) != 0) ||
        (data->output == NULL) || (data->rangeEnd > data->config->numTimes)) {
        return -1;
    }

    config = data->config;
    output = data->output;
    rangeStart = data->rangeStart;
    rangeEnd = data->rangeEnd;

    if (rangeStart >= rangeEnd) {
        return 0;
    }

    /* Compute left-most and right-most bounds */
    if ((config->flags & RBD_INTEGRAL_FLAG_SLICE_LOCAL) != 0U) {
        idxStart = 0U;
        idxEnd = rangeEnd - rangeStart;
    }
    else {
        idxStart = rangeStart;
        idxEnd = rangeEnd;
    }

    /* Finalize and scale scalar prefix carry offset */
    v2dOffset = _mm_sub_sd(_mm_load_sd(&data->carry.sum), _mm_load_sd(&data->carry.c));
    v2dOffset = _mm_mul_sd(v2dOffset, _mm_load_sd(&config->deltaT));
    v2dOffset = _mm_unpacklo_pd(v2dOffset, v2dOffset);
    v4dOffset = _mm256_insertf128_pd(_mm256_castpd128_pd256(v2dOffset), v2dOffset, 1);

    /* For each time instant to be processed (blocks of 4 time instants)... */
    idx = idxStart;
    while ((idx + V4D) <= idxEnd) {
        /* Add constant offset to all time instants */
        v4dVal = _mm256_loadu_pd(&output[idx]);
        v4dVal = _mm256_add_pd(v4dVal, v4dOffset);
        _mm256_storeu_pd(&output[idx], v4dVal);
        idx += V4D;
    }

    /* Are at least 2 time instants remaining? */
    if ((idx + V2D) <= idxEnd) {
        /* Add constant offset to both time instants */
        v2dVal = _mm_loadu_pd(&output[idx]);
        v2dVal = _mm_add_pd(v2dVal, v2dOffset);
        _mm_storeu_pd(&output[idx], v2dVal);
        idx += V2D;
    }

    /* Is 1 time instant remaining? */
    if (idx < idxEnd) {
        /* Add constant offset to remaining time instant */
        v2dVal = _mm_add_sd(_mm_load_sd(&output[idx]), v2dOffset);
        _mm_store_sd(&output[idx], v2dVal);
    }

    return 0;
}

/**
 * rbdIntegralFftV4dAvx
 *
 * Compute trapezoidal integral through FFT convolution with amd64 AVX 256bit
 *
 * Input:
 *      const struct rbdIntegralData *data
 *
 * Output:
 *      None
 *
 * Description:
 *  This function computes the trapezoidal integral over the full time range
 *  [0, data->config->numTimes) through FFT convolution exploiting amd64 AVX 256bit
 *
 * Parameters:
 *      data: RBD integral batch data structure
 *
 * Return (int):
 *  0 in case of successful computation, -1 otherwise
 */
HIDDEN FUNCTION_TARGET("avx") int rbdIntegralFftV4dAvx(const struct rbdIntegralData *data)
{
    unsigned int numTimes;
    unsigned int numSamples;
    unsigned int ii;
    unsigned int log2NumSamples;
    unsigned char isRev;
    struct rbdComplexCurve buf;
    struct rbdComplexCurve tw;
    const double *f;
    const double *g;
    double *out;
    __m256d v4dValF;
    __m256d v4dValG;
    __m256d v4dSumF;
    __m256d v4dSumG;
    __m256d v4dScaleF;
    __m256d v4dScaleG;
    __m256d v4dInvScaleF;
    __m256d v4dInvScaleG;
    __m256d v4dRe;
    __m256d v4dIm;
    __m256d v4dNegTol;
    __m256d v4dAnyBad;
    __m256d v4dOutScale;

    buf.re = NULL;
    buf.im = NULL;
    tw.re = NULL;
    tw.im = NULL;

    /* Retrieve parameters from RBD Integral Data */
    numTimes = data->config->numTimes;
    f = (data->config->numForward > 0U) ? data->config->forwardFactors[0U] : NULL;
    g = data->config->convolvedFactors[0U];
    out = data->output;

    /* Check validity of time instants */
    if ((numTimes == 0U) || (numTimes > (1U << 30U))) {
        return -1;
    }
    /* Early return for a single time instant */
    if (numTimes == 1U) {
        out[0U] = 0.0;
        return 0;
    }

    /* Compute the size of complex curves for FFT */
    numSamples = nextPow2((numTimes << 1U) - 1U);
    if ((numSamples == 0U) || ((size_t)numSamples > (SIZE_MAX / sizeof(double)))) {
        return -1;
    }
    log2NumSamples = log2_u32(numSamples);
    buf.len = numSamples;
    tw.len = numSamples;

    /* Pass 1 (read-only): compute L2 norms of F and G using both endpoints + interior [1 .. numTimes - 1) */
    isRev = !!(data->config->flags & RBD_INTEGRAL_FLAG_CONVOLVED_REVERSED);
    if (isRev != 0U) {
        v4dValG = _mm256_set_pd(0.0, 0.0, g[0U], 0.5 * g[numTimes - 1U]);
    }
    else {
        v4dValG = _mm256_set_pd(0.0, 0.0, g[numTimes - 1U], 0.5 * g[0U]);
    }
    v4dSumG = _mm256_mul_pd(v4dValG, v4dValG);

    if (f != NULL) {
        v4dValF = _mm256_set_pd(0.0, 0.0, f[numTimes - 1U], 0.5 * f[0U]);
        v4dSumF = _mm256_mul_pd(v4dValF, v4dValF);
        for (ii = 1U; (ii + V4D) <= (numTimes - 1U); ii += V4D) {
            v4dValF = _mm256_loadu_pd(&f[ii]);
            v4dValG = _mm256_loadu_pd(&g[ii]);
            v4dSumF = _mm256_add_pd(v4dSumF, _mm256_mul_pd(v4dValF, v4dValF));
            v4dSumG = _mm256_add_pd(v4dSumG, _mm256_mul_pd(v4dValG, v4dValG));
        }
        if ((ii + V2D) <= (numTimes - 1U)) {
            v4dValF = _mm256_insertf128_pd(v4dZeros, _mm_loadu_pd(&f[ii]), 0);
            v4dValG = _mm256_insertf128_pd(v4dZeros, _mm_loadu_pd(&g[ii]), 0);
            v4dSumF = _mm256_add_pd(v4dSumF, _mm256_mul_pd(v4dValF, v4dValF));
            v4dSumG = _mm256_add_pd(v4dSumG, _mm256_mul_pd(v4dValG, v4dValG));
            ii += V2D;
        }
        if (ii < (numTimes - 1U)) {
            v4dValF = _mm256_insertf128_pd(v4dZeros, _mm_load_sd(&f[ii]), 0);
            v4dValG = _mm256_insertf128_pd(v4dZeros, _mm_load_sd(&g[ii]), 0);
            v4dSumF = _mm256_add_pd(v4dSumF, _mm256_mul_pd(v4dValF, v4dValF));
            v4dSumG = _mm256_add_pd(v4dSumG, _mm256_mul_pd(v4dValG, v4dValG));
        }
        v4dSumF = _mm256_add_pd(v4dSumF, _mm256_permute_pd(v4dSumF, 0x05));
        v4dSumF = _mm256_add_pd(v4dSumF, _mm256_permute2f128_pd(v4dSumF, v4dSumF, 0x01));
    }
    else {
        v4dSumF = _mm256_set1_pd(0.25 + (double)(numTimes - 1U));
        for (ii = 1U; (ii + V4D) <= (numTimes - 1U); ii += V4D) {
            v4dValG = _mm256_loadu_pd(&g[ii]);
            v4dSumG = _mm256_add_pd(v4dSumG, _mm256_mul_pd(v4dValG, v4dValG));
        }
        if ((ii + V2D) <= (numTimes - 1U)) {
            v4dValG = _mm256_insertf128_pd(v4dZeros, _mm_loadu_pd(&g[ii]), 0);
            v4dSumG = _mm256_add_pd(v4dSumG, _mm256_mul_pd(v4dValG, v4dValG));
            ii += V2D;
        }
        if (ii < (numTimes - 1U)) {
            v4dValG = _mm256_insertf128_pd(v4dZeros, _mm_load_sd(&g[ii]), 0);
            v4dSumG = _mm256_add_pd(v4dSumG, _mm256_mul_pd(v4dValG, v4dValG));
        }
    }
    v4dSumG = _mm256_add_pd(v4dSumG, _mm256_permute_pd(v4dSumG, 0x05));
    v4dSumG = _mm256_add_pd(v4dSumG, _mm256_permute2f128_pd(v4dSumG, v4dSumG, 0x01));

    /* Trivial zero-factor exit: skips buffer allocation, twiddles, and both FFTs */
    if ((_mm_cvtsd_f64(_mm256_castpd256_pd128(v4dSumF)) == 0.0) ||
        (_mm_cvtsd_f64(_mm256_castpd256_pd128(v4dSumG)) == 0.0)) {
        RBD_MEMSET(out, 0, (size_t)numTimes * sizeof(double));
        return 0;
    }

    /* Allocate memory for the complex curve and zero-pad causal tail [numTimes .. numSamples) */
    buf.re = (double *)malloc((size_t)numSamples * sizeof(double));
    buf.im = (double *)malloc((size_t)numSamples * sizeof(double));
    if ((buf.re == NULL) || (buf.im == NULL)) {
        free(buf.re);
        free(buf.im);
        return -1;
    }
    RBD_MEMSET(&buf.re[numTimes], 0, (size_t)(numSamples - numTimes) * sizeof(double));
    RBD_MEMSET(&buf.im[numTimes], 0, (size_t)(numSamples - numTimes) * sizeof(double));

    /* Pass 2: single write to buf with L2-balanced scaling and optional reverse of G */
    v4dScaleF = _mm256_sqrt_pd(v4dSumF);
    v4dScaleG = _mm256_sqrt_pd(v4dSumG);
    v4dInvScaleF = _mm256_div_pd(v4dOnes, v4dScaleF);
    v4dInvScaleG = _mm256_div_pd(v4dOnes, v4dScaleG);
    if (isRev != 0U) {
        if (f != NULL) {
            _mm_store_sd(&buf.re[0U], _mm_mul_sd(_mm_mul_sd(_mm_load_sd(&f[0U]), v2dHalfs), _mm256_castpd256_pd128(v4dInvScaleF)));
            _mm_store_sd(&buf.im[0U], _mm_mul_sd(_mm_mul_sd(_mm_load_sd(&g[numTimes - 1U]), v2dHalfs), _mm256_castpd256_pd128(v4dInvScaleG)));
            for (ii = 1U; (ii + V4D) <= numTimes; ii += V4D) {
                v4dValG = _mm256_loadu_pd(&g[numTimes - 4U - ii]);
                v4dValG = rbdIntegralReverseV4dAvx(v4dValG);
                _mm256_storeu_pd(&buf.re[ii], _mm256_mul_pd(_mm256_loadu_pd(&f[ii]), v4dInvScaleF));
                _mm256_storeu_pd(&buf.im[ii], _mm256_mul_pd(v4dValG, v4dInvScaleG));
            }
            if ((ii + V2D) <= numTimes) {
                _mm_storeu_pd(&buf.re[ii], _mm_mul_pd(_mm_loadu_pd(&f[ii]), _mm256_castpd256_pd128(v4dInvScaleF)));
                _mm_storeu_pd(&buf.im[ii], _mm_mul_pd(_mm_permute_pd(_mm_loadu_pd(&g[numTimes - 2U - ii]), 0x01), _mm256_castpd256_pd128(v4dInvScaleG)));
                ii += V2D;
            }
            if (ii < numTimes) {
                _mm_store_sd(&buf.re[ii], _mm_mul_sd(_mm_load_sd(&f[ii]), _mm256_castpd256_pd128(v4dInvScaleF)));
                _mm_store_sd(&buf.im[ii], _mm_mul_sd(_mm_load_sd(&g[numTimes - 1U - ii]), _mm256_castpd256_pd128(v4dInvScaleG)));
            }
        }
        else {
            _mm_store_sd(&buf.re[0U], _mm_mul_sd(v2dHalfs, _mm256_castpd256_pd128(v4dInvScaleF)));
            _mm_store_sd(&buf.im[0U], _mm_mul_sd(_mm_mul_sd(_mm_load_sd(&g[numTimes - 1U]), v2dHalfs), _mm256_castpd256_pd128(v4dInvScaleG)));
            for (ii = 1U; (ii + V4D) <= numTimes; ii += V4D) {
                v4dValG = _mm256_loadu_pd(&g[numTimes - 4U - ii]);
                v4dValG = rbdIntegralReverseV4dAvx(v4dValG);
                _mm256_storeu_pd(&buf.re[ii], v4dInvScaleF);
                _mm256_storeu_pd(&buf.im[ii], _mm256_mul_pd(v4dValG, v4dInvScaleG));
            }
            if ((ii + V2D) <= numTimes) {
                _mm_storeu_pd(&buf.re[ii], _mm256_castpd256_pd128(v4dInvScaleF));
                _mm_storeu_pd(&buf.im[ii], _mm_mul_pd(_mm_permute_pd(_mm_loadu_pd(&g[numTimes - 2U - ii]), 0x01), _mm256_castpd256_pd128(v4dInvScaleG)));
                ii += V2D;
            }
            if (ii < numTimes) {
                _mm_store_sd(&buf.re[ii], _mm256_castpd256_pd128(v4dInvScaleF));
                _mm_store_sd(&buf.im[ii], _mm_mul_sd(_mm_load_sd(&g[numTimes - 1U - ii]), _mm256_castpd256_pd128(v4dInvScaleG)));
            }
        }
    }
    else {
        if (f != NULL) {
            _mm_store_sd(&buf.re[0U], _mm_mul_sd(_mm_mul_sd(_mm_load_sd(&f[0U]), v2dHalfs), _mm256_castpd256_pd128(v4dInvScaleF)));
            _mm_store_sd(&buf.im[0U], _mm_mul_sd(_mm_mul_sd(_mm_load_sd(&g[0U]), v2dHalfs), _mm256_castpd256_pd128(v4dInvScaleG)));
            for (ii = 1U; (ii + V4D) <= numTimes; ii += V4D) {
                _mm256_storeu_pd(&buf.re[ii], _mm256_mul_pd(_mm256_loadu_pd(&f[ii]), v4dInvScaleF));
                _mm256_storeu_pd(&buf.im[ii], _mm256_mul_pd(_mm256_loadu_pd(&g[ii]), v4dInvScaleG));
            }
            if ((ii + V2D) <= numTimes) {
                _mm_storeu_pd(&buf.re[ii], _mm_mul_pd(_mm_loadu_pd(&f[ii]), _mm256_castpd256_pd128(v4dInvScaleF)));
                _mm_storeu_pd(&buf.im[ii], _mm_mul_pd(_mm_loadu_pd(&g[ii]), _mm256_castpd256_pd128(v4dInvScaleG)));
                ii += V2D;
            }
            if (ii < numTimes) {
                _mm_store_sd(&buf.re[ii], _mm_mul_sd(_mm_load_sd(&f[ii]), _mm256_castpd256_pd128(v4dInvScaleF)));
                _mm_store_sd(&buf.im[ii], _mm_mul_sd(_mm_load_sd(&g[ii]), _mm256_castpd256_pd128(v4dInvScaleG)));
            }
        }
        else {
            _mm_store_sd(&buf.re[0U], _mm_mul_sd(v2dHalfs, _mm256_castpd256_pd128(v4dInvScaleF)));
            _mm_store_sd(&buf.im[0U], _mm_mul_sd(_mm_mul_sd(_mm_load_sd(&g[0U]), v2dHalfs), _mm256_castpd256_pd128(v4dInvScaleG)));
            for (ii = 1U; (ii + V4D) <= numTimes; ii += V4D) {
                _mm256_storeu_pd(&buf.re[ii], v4dInvScaleF);
                _mm256_storeu_pd(&buf.im[ii], _mm256_mul_pd(_mm256_loadu_pd(&g[ii]), v4dInvScaleG));
            }
            if ((ii + V2D) <= numTimes) {
                _mm_storeu_pd(&buf.re[ii], _mm256_castpd256_pd128(v4dInvScaleF));
                _mm_storeu_pd(&buf.im[ii], _mm_mul_pd(_mm_loadu_pd(&g[ii]), _mm256_castpd256_pd128(v4dInvScaleG)));
                ii += V2D;
            }
            if (ii < numTimes) {
                _mm_store_sd(&buf.re[ii], _mm256_castpd256_pd128(v4dInvScaleF));
                _mm_store_sd(&buf.im[ii], _mm_mul_sd(_mm_load_sd(&g[ii]), _mm256_castpd256_pd128(v4dInvScaleG)));
            }
        }
    }

    /* Build forward twiddle factors LUT */
    tw.re = (double *)malloc((size_t)numSamples * sizeof(double));
    tw.im = (double *)malloc((size_t)numSamples * sizeof(double));
    if ((tw.re == NULL) || (tw.im == NULL)) {
        free(buf.re);
        free(buf.im);
        free(tw.re);
        free(tw.im);
        return -1;
    }
    if (rbdFftTwiddles(numSamples, &tw) != 0) {
        free(buf.re);
        free(buf.im);
        free(tw.re);
        free(tw.im);
        return -1;
    }

    /* Forward in-place FFT: $Z = FFT(\tilde{F} / s_f + i \cdot \tilde{G} / s_g)$ */
    if (rbdFft(&buf, &buf, &tw, 0U) != 0) {
        free(buf.re);
        free(buf.im);
        free(tw.re);
        free(tw.im);
        return -1;
    }

    /* Pointwise square: $Z^2$ (numSamples >= 4 is always a multiple of V4D) */
    for (ii = 0U; ii < numSamples; ii += V4D) {
        v4dRe = _mm256_loadu_pd(&buf.re[ii]);
        v4dIm = _mm256_loadu_pd(&buf.im[ii]);
        _mm256_storeu_pd(&buf.re[ii], _mm256_sub_pd(_mm256_mul_pd(v4dRe, v4dRe), _mm256_mul_pd(v4dIm, v4dIm)));
        _mm256_storeu_pd(&buf.im[ii], _mm256_mul_pd(v4dTwos, _mm256_mul_pd(v4dRe, v4dIm)));
    }

    /* Inverse in-place FFT. Imaginary part holds $2 \cdot (\tilde{F} \ast \tilde{G})$ */
    if (rbdFft(&buf, &buf, &tw, 1U) != 0) {
        free(buf.re);
        free(buf.im);
        free(tw.re);
        free(tw.im);
        return -1;
    }

    /* Validate in normalized domain before writing out */
    v4dNegTol = _mm256_set1_pd(-128.0 * DBL_EPSILON * (double)log2NumSamples);
    v4dAnyBad = v4dZeros;
    for (ii = 1U; (ii + V4D) <= numTimes; ii += V4D) {
        v4dAnyBad = _mm256_or_pd(v4dAnyBad, _mm256_cmp_pd(_mm256_loadu_pd(&buf.im[ii]), v4dNegTol, _CMP_LT_OQ));
    }
    if ((ii + V2D) <= numTimes) {
        v4dValG = _mm256_insertf128_pd(v4dZeros, _mm_loadu_pd(&buf.im[ii]), 0);
        v4dAnyBad = _mm256_or_pd(v4dAnyBad, _mm256_cmp_pd(v4dValG, v4dNegTol, _CMP_LT_OQ));
        ii += V2D;
    }
    if (ii < numTimes) {
        v4dValG = _mm256_insertf128_pd(v4dZeros, _mm_load_sd(&buf.im[ii]), 0);
        v4dAnyBad = _mm256_or_pd(v4dAnyBad, _mm256_cmp_pd(v4dValG, v4dNegTol, _CMP_LT_OQ));
    }
    if (_mm256_movemask_pd(v4dAnyBad) != 0) {
        free(buf.re);
        free(buf.im);
        free(tw.re);
        free(tw.im);
        return -1;
    }

    /* Extract causal linear convolution with trapezoidal scaling */
    v4dOutScale = _mm256_mul_pd(_mm256_set1_pd(0.5 * data->config->deltaT), _mm256_mul_pd(v4dScaleF, v4dScaleG));
    out[0U] = 0.0;
    for (ii = 1U; (ii + V4D) <= numTimes; ii += V4D) {
        _mm256_storeu_pd(&out[ii], _mm256_max_pd(_mm256_mul_pd(v4dOutScale, _mm256_loadu_pd(&buf.im[ii])), v4dZeros));
    }
    if ((ii + V2D) <= numTimes) {
        _mm_storeu_pd(&out[ii], _mm_max_pd(_mm_mul_pd(_mm256_castpd256_pd128(v4dOutScale), _mm_loadu_pd(&buf.im[ii])), v2dZeros));
        ii += V2D;
    }
    if (ii < numTimes) {
        _mm_store_sd(&out[ii], _mm_max_sd(_mm_mul_sd(_mm256_castpd256_pd128(v4dOutScale), _mm_load_sd(&buf.im[ii])), v2dZeros));
    }

    free(buf.re);
    free(buf.im);
    free(tw.re);
    free(tw.im);
    return 0;
}


/**
 * rbdIntegralReduceForwardV4dAvx
 *
 * Pre-multiply M forward factors into a single array in O(T * M) with amd64 AVX 256bit
 *
 * Input:
 *      const double * const *factors
 *      unsigned int numFactors
 *      unsigned int numTimes
 *
 * Output:
 *      double *output
 *
 * Description:
 *  This function pre-multiplies M forward factor curves into a single output array
 *  exploiting amd64 AVX 256bit
 *
 * Parameters:
 *      factors: array of M pointers to forward curves
 *      numFactors: number of forward curves (M)
 *      numTimes: total number of time instants (T)
 *      output: output buffer of size numTimes
 *
 * Return (int):
 *  0 in case of success, -1 otherwise
 */
static FUNCTION_TARGET("avx") int rbdIntegralReduceForwardV4dAvx(
        const double * const *factors,
        unsigned int numFactors,
        unsigned int numTimes,
        double *output)
{
    unsigned int idx;
    unsigned int ii;
    __m256d v4dProd;
    __m128d v2dProd;

    /* Early exit if a single forward factor is provided */
    if (numFactors == 1U) {
        RBD_MEMCPY(output, factors[0], sizeof(double) * numTimes);
        return 0;
    }

    /* For each time instant to be processed (blocks of 4 time instants)... */
    idx = 0U;
    while ((idx + V4D) <= numTimes) {
        /* Compute the product of all forward factors */
        v4dProd = _mm256_loadu_pd(&factors[0][idx]);
        for (ii = 1U; ii < numFactors; ++ii) {
            v4dProd = _mm256_mul_pd(v4dProd, _mm256_loadu_pd(&factors[ii][idx]));
        }
        _mm256_storeu_pd(&output[idx], v4dProd);
        idx += V4D;
    }

    /* Are at least 2 time instants remaining? */
    if ((idx + V2D) <= numTimes) {
        /* Compute the product of all forward factors */
        v2dProd = _mm_loadu_pd(&factors[0][idx]);
        for (ii = 1U; ii < numFactors; ++ii) {
            v2dProd = _mm_mul_pd(v2dProd, _mm_loadu_pd(&factors[ii][idx]));
        }
        _mm_storeu_pd(&output[idx], v2dProd);
        idx += V2D;
    }

    /* Is 1 time instant remaining? */
    if (idx < numTimes) {
        /* Compute the product of all forward factors */
        v2dProd = _mm_load_sd(&factors[0][idx]);
        for (ii = 1U; ii < numFactors; ++ii) {
            v2dProd = _mm_mul_sd(v2dProd, _mm_load_sd(&factors[ii][idx]));
        }
        _mm_store_sd(&output[idx], v2dProd);
    }

    return 0;
}

/**
 * rbdIntegralPrepareReversedV4dAvx
 *
 * Pre-multiply K convolved factors and optionally flip them into reversed order with amd64 AVX 256bit
 *
 * Input:
 *      const double * const *factors
 *      unsigned int numFactors
 *      unsigned int numTimes
 *      unsigned char alreadyReversed
 *
 * Output:
 *      double *output
 *
 * Description:
 *  This function pre-multiplies K convolved factor curves into a single reversed output array
 *  exploiting amd64 AVX 256bit
 *
 * Parameters:
 *      factors: array of K pointers to convolved curves
 *      numFactors: number of convolved curves (K)
 *      numTimes: total number of time instants (T)
 *      alreadyReversed: non-zero if input factors are already in reversed order
 *      output: output buffer of size numTimes
 *
 * Return (int):
 *  0 in case of success, -1 otherwise
 */
static FUNCTION_TARGET("avx") int rbdIntegralPrepareReversedV4dAvx(
        const double * const *factors,
        unsigned int numFactors,
        unsigned int numTimes,
        unsigned char alreadyReversed,
        double *output)
{
    unsigned int idx;
    unsigned int ii;
    __m256d v4dProd;
    __m128d v2dProd;

    /* If already reversed, reuse forward reduction directly */
    if (alreadyReversed != 0U) {
        return rbdIntegralReduceForwardV4dAvx(factors, numFactors, numTimes, output);
    }

    /* For each time instant to be processed (blocks of 4 time instants)... */
    idx = 0U;
    while ((idx + V4D) <= numTimes) {
        /* Compute the product of all convolved factors and reverse the array */
        v4dProd = _mm256_loadu_pd(&factors[0][idx]);
        for (ii = 1U; ii < numFactors; ++ii) {
            v4dProd = _mm256_mul_pd(v4dProd, _mm256_loadu_pd(&factors[ii][idx]));
        }
        v4dProd = rbdIntegralReverseV4dAvx(v4dProd);
        _mm256_storeu_pd(&output[numTimes - V4D - idx], v4dProd);
        idx += V4D;
    }

    /* Are at least 2 time instants remaining? */
    if ((idx + V2D) <= numTimes) {
        /* Compute the product of all convolved factors and reverse the array */
        v2dProd = _mm_loadu_pd(&factors[0][idx]);
        for (ii = 1U; ii < numFactors; ++ii) {
            v2dProd = _mm_mul_pd(v2dProd, _mm_loadu_pd(&factors[ii][idx]));
        }
        v2dProd = _mm_shuffle_pd(v2dProd, v2dProd, 1);
        _mm_storeu_pd(&output[numTimes - V2D - idx], v2dProd);
        idx += V2D;
    }

    /* Is 1 time instant remaining? */
    if (idx < numTimes) {
        /* Compute the product of all convolved factors and reverse the array */
        v2dProd = _mm_load_sd(&factors[0][idx]);
        for (ii = 1U; ii < numFactors; ++ii) {
            v2dProd = _mm_mul_sd(v2dProd, _mm_load_sd(&factors[ii][idx]));
        }
        _mm_store_sd(&output[numTimes - 1U - idx], v2dProd);
    }

    return 0;
}

/**
 * rbdIntegralStepV4dAvx
 *
 * Compute trapezoidal integral at four consecutive time instants with amd64 AVX 256bit
 *
 * Input:
 *      const struct rbdIntegralConfig *config
 *      unsigned int time
 *
 * Output:
 *      None
 *
 * Description:
 *  This function computes four trapezoidal integrals:
 *  - I(t) = \int_0^t{\prod_{i=0}^{M-1}{f_i(\tau)} \cdot \prod_{j=0}^{K-1}{h_j(t-\tau)} d\tau}
 *  - I(t+1) = \int_0^{t+1}{\prod_{i=0}^{M-1}{f_i(\tau)} \cdot \prod_{j=0}^{K-1}{h_j(t+1-\tau)} d\tau}
 *  - I(t+2) = \int_0^{t+2}{\prod_{i=0}^{M-1}{f_i(\tau)} \cdot \prod_{j=0}^{K-1}{h_j(t+2-\tau)} d\tau}
 *  - I(t+3) = \int_0^{t+3}{\prod_{i=0}^{M-1}{f_i(\tau)} \cdot \prod_{j=0}^{K-1}{h_j(t+3-\tau)} d\tau}
 *  using internal Kahan compensated summation exploiting amd64 AVX 256bit
 *
 * Parameters:
 *      config: RBD integral configuration
 *      time: current time instant
 *
 * Return (__m256d):
 *  Computed integral values
 */
static FUNCTION_TARGET("avx") __m256d rbdIntegralStepV4dAvx(
        const struct rbdIntegralConfig *config,
        unsigned int time)
{
    struct rbdIntegralKahanAccV4dAvx acc;
    unsigned int tau;
    unsigned int base;
    unsigned int ii;
    const double *fwd;
    const double *conv;
    __m256d v4dFwd;
    __m256d v4dConv;
    __m256d v4dExtra;
    __m256d v4dBlk;
    __m256d v4dRes;
    __m128d v2dFwd;
    __m128d v2dConv;

    /* Initialize the Kahan summation accumulator */
    rbdIntegralKahanInitV4dAvx(&acc);

    /**
     * Is the number of forward factors equal to 1, and is the number of convolved factors
     * equal to 1 with the sole factor already reversed?
     */
    if ((config->numForward == 1U) && (config->numConvolved == 1U) &&
        ((config->flags & RBD_INTEGRAL_FLAG_CONVOLVED_REVERSED) != 0U)) {
        /* Retrieve forward and convolved factor */
        fwd = config->forwardFactors[0];
        conv = config->convolvedFactors[0];
        /* Compute base index */
        base = config->numTimes - V4D - time;

        /* Perform Blocked Kahan accumulation */
        tau = 1U;
        /* For each internal time instant inside a full Kahan Block... */
        while ((tau + RBD_INTEGRAL_KAHAN_BLOCK) <= time) {
            /* Initialize Blocked Kahan value */
            v4dBlk = v4dZeros;
            /* For each time instant inside the current Kahan Block... */
            for (ii = 0U; ii < RBD_INTEGRAL_KAHAN_BLOCK; ++ii) {
                /* Retrieve the forward and convolved factors */
                v4dFwd = _mm256_broadcast_sd(&fwd[tau + ii]);
                v4dConv = _mm256_loadu_pd(&conv[base + tau + ii]);
                /* Accumulate the product of forward and convolved factors */
                v4dBlk = _mm256_add_pd(v4dBlk, _mm256_mul_pd(v4dFwd, v4dConv));
            }
            /* Add the block accumulation to the Blocked Kahan accumulator, with weight 1 (internal node) */
            rbdIntegralKahanAddV4dAvx(&acc, v4dBlk);
            tau += RBD_INTEGRAL_KAHAN_BLOCK;
        }
        /* Are there internal time instants remaining? */
        if (tau < time) {
            /* Initialize Blocked Kahan value */
            v4dBlk = v4dZeros;
            /* For each remaining time instant inside the current Kahan Block... */
            for (; tau < time; ++tau) {
                /* Retrieve the forward and convolved factors */
                v4dFwd = _mm256_broadcast_sd(&fwd[tau]);
                v4dConv = _mm256_loadu_pd(&conv[base + tau]);
                /* Accumulate the product of forward and convolved factors */
                v4dBlk = _mm256_add_pd(v4dBlk, _mm256_mul_pd(v4dFwd, v4dConv));
            }
            /* Add the block accumulation to the Blocked Kahan accumulator, with weight 1 (internal node) */
            rbdIntegralKahanAddV4dAvx(&acc, v4dBlk);
        }

        /* Left boundary node: tau = 0, weight is 0.5 for all lanes */
        /* Retrieve the forward and convolved factors */
        v4dFwd = _mm256_broadcast_sd(&fwd[0]);
        v4dConv = _mm256_loadu_pd(&conv[base]);
        /* Compute the product of forward and convolved factors for the left-most bound */
        v4dBlk = _mm256_mul_pd(v4dFwd, v4dConv);

        /* Right boundary node: tau = t, weight is 0.5 for all lanes */
        /* Retrieve the forward and convolved factors */
        v4dFwd = _mm256_loadu_pd(&fwd[time]);
        v4dConv = _mm256_broadcast_sd(&conv[base + time + 3U]);
        v4dFwd = rbdIntegralReverseV4dAvx(v4dFwd);
        /* Accumulate the product of forward and convolved factors for the right-most bound */
        v4dBlk = _mm256_add_pd(v4dBlk, _mm256_mul_pd(v4dFwd, v4dConv));

        /* Multiply the block accumulation for 0.5 (external nodes) */
        v4dBlk = _mm256_mul_pd(v4dBlk, v4dHalfs);

        /* Extra internal node at tau = t: Lanes 0..2 get [F(t)*G(3), F(t)*G(2), F(t)*G(1)], Lane 3 = 0.0 */
        /* Retrieve the forward and convolved factors */
        v4dFwd = _mm256_broadcast_sd(&fwd[time]);
        v4dConv = _mm256_blend_pd(_mm256_loadu_pd(&conv[base + time]), v4dZeros, 0x08);
        /* Accumulate the product of forward and convolved factors for the internal nodes at tau = t */
        v4dBlk = _mm256_add_pd(v4dBlk, _mm256_mul_pd(v4dFwd, v4dConv));

        /* Extra internal node at tau = t + 1: Lanes 0..1 get [F(t+1)*G(2), F(t+1)*G(1)], Lanes 2..3 = 0.0 */
        /* Retrieve the forward and convolved factors */
        v2dFwd = _mm_load1_pd(&fwd[time + 1U]);
        v2dConv = _mm_loadu_pd(&conv[base + time + 1U]);
        v4dExtra = _mm256_insertf128_pd(v4dZeros, _mm_mul_pd(v2dFwd, v2dConv), 0);
        /* Accumulate the product of forward and convolved factors for the internal nodes at tau = t + 1 */
        v4dBlk = _mm256_add_pd(v4dBlk, v4dExtra);

        /* Extra internal node at tau = t + 2: Lane 0 gets F(t+2)*G(1), Lanes 1..3 = 0.0 */
        /* Retrieve the forward and convolved factors */
        v2dFwd = _mm_load_sd(&fwd[time + 2U]);
        v2dConv = _mm_load_sd(&conv[base + time + 2U]);
        v4dExtra = _mm256_insertf128_pd(v4dZeros, _mm_mul_sd(v2dFwd, v2dConv), 0);
        /* Accumulate the product of forward and convolved factors for the internal nodes at tau = t + 2 */
        v4dBlk = _mm256_add_pd(v4dBlk, v4dExtra);

        /* Add the block accumulation to the Blocked Kahan accumulator */
        rbdIntegralKahanAddV4dAvx(&acc, v4dBlk);
    }
    else {
        /* For each common internal time instant \tau... */
        for (tau = 1U; tau < time; ++tau) {
            /**
             * Compute [\prod_{i=0}^{M-1}{f_i(\tau)}, \prod_{i=0}^{M-1}{f_i(\tau)},
             *          \prod_{i=0}^{M-1}{f_i(\tau)}, \prod_{i=0}^{M-1}{f_i(\tau)}]
             */
            v4dFwd = rbdIntegralEvalForwardBroadcastV4dAvx(config, tau);
            /**
             * Compute [\prod_{j=0}^{K-1}{h_j(t+3-\tau)}, \prod_{j=0}^{K-1}{h_j(t+2-\tau)},
             *          \prod_{j=0}^{K-1}{h_j(t+1-\tau)}, \prod_{j=0}^{K-1}{h_j(t-\tau)}]
             */
            v4dConv = rbdIntegralEvalConvolvedQuadV4dAvx(config, time, tau);
            /* Accumulate the product of products using Kahan summation */
            rbdIntegralKahanAddV4dAvx(&acc, _mm256_mul_pd(v4dFwd, v4dConv));
        }

        /* Left boundary node: tau = 0, weight is 0.5 for all lanes */
        /**
         * Compute [0.5 \cdot \prod_{i=0}^{M-1}{f_i(0)}, 0.5 \cdot \prod_{i=0}^{M-1}{f_i(0)},
         *          0.5 \cdot \prod_{i=0}^{M-1}{f_i(0)}, 0.5 \cdot \prod_{i=0}^{M-1}{f_i(0)}]
         */
        v4dFwd = _mm256_mul_pd(rbdIntegralEvalForwardBroadcastV4dAvx(config, 0U), v4dHalfs);
        /**
         * Compute [\prod_{j=0}^{K-1}{h_j(t+3)}, \prod_{j=0}^{K-1}{h_j(t+2)},
         *          \prod_{j=0}^{K-1}{h_j(t+1)}, \prod_{j=0}^{K-1}{h_j(t)}]
         */
        v4dConv = rbdIntegralEvalConvolvedQuadV4dAvx(config, time, 0U);
        /* Accumulate the product of products using Kahan summation */
        rbdIntegralKahanAddV4dAvx(&acc, _mm256_mul_pd(v4dFwd, v4dConv));

        /* Extra internal node at tau = t: Lanes 0..2 get [F(t)*G(3), F(t)*G(2), F(t)*G(1)], Lane 3 = 0.0 */
        /**
         * Compute [\prod_{i=0}^{M-1}{f_i(t)}, \prod_{i=0}^{M-1}{f_i(t)},
         *          \prod_{i=0}^{M-1}{f_i(t)}, \prod_{i=0}^{M-1}{f_i(t)}]
         */
        v4dFwd = rbdIntegralEvalForwardBroadcastV4dAvx(config, time);
        /**
         * Compute [\prod_{j=0}^{K-1}{h_j(3)}, \prod_{j=0}^{K-1}{h_j(2)},
         *          \prod_{j=0}^{K-1}{h_j(1)}, 0]
         */
        v4dConv = _mm256_blend_pd(rbdIntegralEvalConvolvedQuadV4dAvx(config, time, time), v4dZeros, 0x08);
        /* Accumulate the product of products using Kahan summation */
        rbdIntegralKahanAddV4dAvx(&acc, _mm256_mul_pd(v4dFwd, v4dConv));

        /* Extra internal node at tau = t + 1: Lanes 0..1 get [F(t+1)*G(2), F(t+1)*G(1)], Lanes 2..3 = 0.0 */
        /* Compute [\prod_{i=0}^{M-1}{f_i(t+1)}, \prod_{i=0}^{M-1}{f_i(t+1)}, 0, 0] */
        v2dFwd = rbdIntegralEvalForwardBroadcastV2dAvx(config, time + 1U);
        /* Compute [\prod_{j=0}^{K-1}{h_j(2)}, \prod_{j=0}^{K-1}{h_j(1)}, 0, 0] */
        v2dConv = rbdIntegralEvalConvolvedPairV2dAvx(config, time + 2U, time + 1U);
        v4dExtra = _mm256_insertf128_pd(v4dZeros, _mm_mul_pd(v2dFwd, v2dConv), 0);
        /* Accumulate the product of products using Kahan summation */
        rbdIntegralKahanAddV4dAvx(&acc, v4dExtra);

        /* Extra internal node at tau = t + 2: Lane 0 gets F(t+2)*G(1), Lanes 1..3 = 0.0 */
        /* Compute [\prod_{i=0}^{M-1}{f_i(t+2)}, 0, 0, 0] */
        v2dFwd = rbdIntegralEvalForwardV1dAvx(config, time + 2U);
        /* Compute [\prod_{j=0}^{K-1}{h_j(1)}, 0, 0, 0] */
        v2dConv = rbdIntegralEvalConvolvedV1dAvx(config, time + 3U, time + 2U);
        v4dExtra = _mm256_insertf128_pd(v4dZeros, _mm_mul_sd(v2dFwd, v2dConv), 0);
        /* Accumulate the product of products using Kahan summation */
        rbdIntegralKahanAddV4dAvx(&acc, v4dExtra);

        /* Right boundary node: [0.5*F(t+3)*G(0), 0.5*F(t+2)*G(0), 0.5*F(t+1)*G(0), 0.5*F(t)*G(0)] */
        /**
         * Compute [\prod_{i=0}^{M-1}{f_i(t+3)}, \prod_{i=0}^{M-1}{f_i(t+2)},
         *          \prod_{i=0}^{M-1}{f_i(t+1)}, \prod_{i=0}^{M-1}{f_i(t)}]
         */
        v4dFwd = rbdIntegralReverseV4dAvx(rbdIntegralEvalForwardV4dAvx(config, time));
        /**
         * Compute [0.5 \cdot \prod_{j=0}^{K-1}{h_j(0)}, 0.5 \cdot \prod_{j=0}^{K-1}{h_j(0)},
         *          0.5 \cdot \prod_{j=0}^{K-1}{h_j(0)}, 0.5 \cdot \prod_{j=0}^{K-1}{h_j(0)}]
         */
        v4dConv = _mm256_mul_pd(rbdIntegralEvalConvolvedBroadcastV4dAvx(config, time, time), v4dHalfs);
        /* Accumulate the product of products using Kahan summation */
        rbdIntegralKahanAddV4dAvx(&acc, _mm256_mul_pd(v4dFwd, v4dConv));
    }

    /* Finalize, scale by deltaT, and swap lanes to return [I(t), I(t+1), I(t+2), I(t+3)] */
    v4dRes = _mm256_mul_pd(rbdIntegralKahanFinalizeV4dAvx(&acc), _mm256_broadcast_sd(&config->deltaT));
    return rbdIntegralReverseV4dAvx(v4dRes);
}

/**
 * rbdIntegralStepV2dAvx
 *
 * Compute trapezoidal integral at two consecutive time instants with amd64 AVX 128bit
 *
 * Input:
 *      const struct rbdIntegralConfig *config
 *      unsigned int time
 *
 * Output:
 *      None
 *
 * Description:
 *  This function computes two trapezoidal integrals:
 *  - I(t) = \int_0^t{\prod_{i=0}^{M-1}{f_i(\tau)} \cdot \prod_{j=0}^{K-1}{h_j(t-\tau)} d\tau}
 *  - I(t+1) = \int_0^{t+1}{\prod_{i=0}^{M-1}{f_i(\tau)} \cdot \prod_{j=0}^{K-1}{h_j(t+1-\tau)} d\tau}
 *  using internal Kahan compensated summation exploiting amd64 AVX 128bit
 *
 * Parameters:
 *      config: RBD integral configuration
 *      time: current time instant
 *
 * Return (__m128d):
 *  Computed integral values
 */
static FUNCTION_TARGET("avx") __m128d rbdIntegralStepV2dAvx(
        const struct rbdIntegralConfig *config,
        unsigned int time)
{
    struct rbdIntegralKahanAccV2dAvx acc;
    unsigned int tau;
    unsigned int base;
    unsigned int ii;
    const double *fwd;
    const double *conv;
    __m128d v2dFwd;
    __m128d v2dConv;
    __m128d v2dBlk;
    __m128d v2dRes;

    /* Initialize the Kahan summation accumulator */
    rbdIntegralKahanInitV2dAvx(&acc);

    /**
     * Is the number of forward factors equal to 1, and is the number of convolved factors
     * equal to 1 with the sole factor already reversed?
     */
    if ((config->numForward == 1U) && (config->numConvolved == 1U) &&
        ((config->flags & RBD_INTEGRAL_FLAG_CONVOLVED_REVERSED) != 0U)) {
        /* Retrieve forward and convolved factor */
        fwd = config->forwardFactors[0];
        conv = config->convolvedFactors[0];
        /* Compute base index */
        base = config->numTimes - V2D - time;

        /* Perform Blocked Kahan accumulation */
        tau = 1U;
        /* For each internal time instant inside a full Kahan Block... */
        while ((tau + RBD_INTEGRAL_KAHAN_BLOCK) <= time) {
            /* Initialize Blocked Kahan value */
            v2dBlk = v2dZeros;
            /* For each time instant inside the current Kahan Block... */
            for (ii = 0U; ii < RBD_INTEGRAL_KAHAN_BLOCK; ++ii) {
                /* Retrieve the forward and convolved factors */
                v2dFwd = _mm_load1_pd(&fwd[tau + ii]);
                v2dConv = _mm_loadu_pd(&conv[base + tau + ii]);
                /* Accumulate the product of forward and convolved factors */
                v2dBlk = _mm_add_pd(v2dBlk, _mm_mul_pd(v2dFwd, v2dConv));
            }
            /* Add the block accumulation to the Blocked Kahan accumulator, with weight 1 (internal node) */
            rbdIntegralKahanAddV2dAvx(&acc, v2dBlk);
            tau += RBD_INTEGRAL_KAHAN_BLOCK;
        }
        /* Are there internal time instants remaining? */
        if (tau < time) {
            /* Initialize Blocked Kahan value */
            v2dBlk = v2dZeros;
            /* For each remaining time instant inside the current Kahan Block... */
            for (; tau < time; ++tau) {
                /* Retrieve the forward and convolved factors */
                v2dFwd = _mm_load1_pd(&fwd[tau]);
                v2dConv = _mm_loadu_pd(&conv[base + tau]);
                /* Accumulate the product of forward and convolved factors */
                v2dBlk = _mm_add_pd(v2dBlk, _mm_mul_pd(v2dFwd, v2dConv));
            }
            /* Add the block accumulation to the Blocked Kahan accumulator, with weight 1 (internal node) */
            rbdIntegralKahanAddV2dAvx(&acc, v2dBlk);
        }

        /* Left boundary node: tau = 0, weight is 0.5 for both lanes */
        /* Retrieve the forward and convolved factors */
        v2dFwd = _mm_load1_pd(&fwd[0]);
        v2dConv = _mm_loadu_pd(&conv[base]);
        /* Compute the product of forward and convolved factors for the left-most bound */
        v2dBlk = _mm_mul_pd(v2dFwd, v2dConv);

        /* Right boundary node: tau = time, weight is 0.5 for both lanes */
        /* Retrieve the forward and convolved factors */
        v2dFwd = _mm_loadu_pd(&fwd[time]);
        v2dConv = _mm_load1_pd(&conv[base + time + 1U]);
        v2dFwd = _mm_shuffle_pd(v2dFwd, v2dFwd, 1);
        /* Accumulate the product of forward and convolved factors for the right-most bound */
        v2dBlk = _mm_add_pd(v2dBlk, _mm_mul_pd(v2dFwd, v2dConv));

        /* Multiply the block accumulation for 0.5 (external nodes) */
        v2dBlk = _mm_mul_pd(v2dBlk, v2dHalfs);

        /* Extra internal node for Lane 0 (I(t + 1)) at tau = t: F(t) * G(1), weight 1.0 */
        /* Retrieve the forward and convolved factors */
        v2dFwd = _mm_load_sd(&fwd[time]);
        v2dConv = _mm_load_sd(&conv[base + time]);
        /* Accumulate the product of forward and convolved factors for the internal node */
        v2dBlk = _mm_add_pd(v2dBlk, _mm_mul_pd(v2dFwd, v2dConv));

        /* Add the block accumulation to the Blocked Kahan accumulator */
        rbdIntegralKahanAddV2dAvx(&acc, v2dBlk);
    }
    else {
        /* For each common internal time instant \tau... */
        for (tau = 1U; tau < time; ++tau) {
            /* Compute [\prod_{i=0}^{M-1}{f_i(\tau)}, \prod_{i=0}^{M-1}{f_i(\tau)}] */
            v2dFwd = rbdIntegralEvalForwardBroadcastV2dAvx(config, tau);
            /* Compute [\prod_{j=0}^{K-1}{h_j(t+1-\tau)}, \prod_{j=0}^{K-1}{h_j(t-\tau)}] */
            v2dConv = rbdIntegralEvalConvolvedPairV2dAvx(config, time, tau);
            /* Accumulate the product of products using Kahan summation */
            rbdIntegralKahanAddV2dAvx(&acc, _mm_mul_pd(v2dFwd, v2dConv));
        }

        /* Left boundary node: tau = 0, weight is 0.5 for both lanes */
        /* Compute [0.5 \cdot \prod_{i=0}^{M-1}{f_i(0)}, 0.5 \cdot \prod_{i=0}^{M-1}{f_i(0)}] */
        v2dFwd = _mm_mul_pd(rbdIntegralEvalForwardBroadcastV2dAvx(config, 0U), v2dHalfs);
        /* Compute [\prod_{j=0}^{K-1}{h_j(t+1)}, \prod_{j=0}^{K-1}{h_j(t)}] */
        v2dConv = rbdIntegralEvalConvolvedPairV2dAvx(config, time, 0U);
        /* Accumulate the product of products using Kahan summation */
        rbdIntegralKahanAddV2dAvx(&acc, _mm_mul_pd(v2dFwd, v2dConv));

        /* Extra internal node for Lane 0 (I(t + 1)) at tau = t: F(t) * G(1), weight 1.0 */
        /* Compute \prod_{i=0}^{M-1}{f_i(t)} */
        v2dFwd = rbdIntegralEvalForwardV1dAvx(config, time);
        /* Compute \prod_{j=0}^{K-1}{h_j(1)} */
        v2dConv = rbdIntegralEvalConvolvedV1dAvx(config, time + 1U, time);
        /* Accumulate the product of products using Kahan summation */
        rbdIntegralKahanAddV1dAvx(&acc, _mm_mul_sd(v2dFwd, v2dConv));

        /* Right boundary node: Lane 0 = 0.5 * F(t + 1) * G(0), Lane 1 = 0.5 * F(t) * G(0) */
        /* Compute [\prod_{i=0}^{M-1}{f_i(t+1)}, \prod_{i=0}^{M-1}{f_i(t)}] */
        v2dFwd = rbdIntegralEvalForwardV2dAvx(config, time);
        v2dFwd = _mm_shuffle_pd(v2dFwd, v2dFwd, 1);
        /* Compute [0.5 \cdot \prod_{j=0}^{K-1}{h_j(0)}, 0.5 \cdot \prod_{j=0}^{K-1}{h_j(0)}] */
        v2dConv = _mm_mul_sd(rbdIntegralEvalConvolvedV1dAvx(config, time, time), v2dHalfs);
        v2dConv = _mm_unpacklo_pd(v2dConv, v2dConv);
        /* Accumulate the product of products using Kahan summation */
        rbdIntegralKahanAddV2dAvx(&acc, _mm_mul_pd(v2dFwd, v2dConv));
    }

    /* Finalize, scale by deltaT, and swap lanes to return [I(t), I(t+1)] */
    v2dRes = _mm_mul_pd(rbdIntegralKahanFinalizeV2dAvx(&acc), _mm_load1_pd(&config->deltaT));
    return _mm_shuffle_pd(v2dRes, v2dRes, 1);
}

/**
 * rbdIntegralStepV1dAvx
 *
 * Compute trapezoidal integral at a time instant with amd64 AVX 64bit
 *
 * Input:
 *      const struct rbdIntegralConfig *config
 *      unsigned int time
 *
 * Output:
 *      None
 *
 * Description:
 *  This function computes the trapezoidal integral:
 *  - I(t) = \int_0^t{\prod_{i=0}^{M-1}{f_i(\tau)} \cdot \prod_{j=0}^{K-1}{h_j(t-\tau)} d\tau}
 *  using internal Kahan compensated summation exploiting amd64 AVX 64bit
 *
 * Parameters:
 *      config: RBD integral configuration
 *      time: current time instant
 *
 * Return (__m128d):
 *  Computed integral value
 */
static FUNCTION_TARGET("avx") __m128d rbdIntegralStepV1dAvx(
        const struct rbdIntegralConfig *config,
        unsigned int time)
{
    struct rbdIntegralKahanAccV4dAvx acc;
    struct rbdIntegralKahanAccV2dAvx accV2d;
    unsigned int tau;
    unsigned int base;
    unsigned int ii;
    const double *fwd;
    const double *conv;
    __m256d v4dFwd;
    __m256d v4dConv;
    __m256d v4dBlk;
    __m128d v2dFwd;
    __m128d v2dConv;
    __m128d v1dLeft;
    __m128d v1dRight;
    __m128d v2dBound;

    /* Initialize the Kahan summation accumulator */
    rbdIntegralKahanInitV4dAvx(&acc);

    /* For each internal time instant to be processed (blocks of 4 time instants)... */
    tau = 1U;

    /**
     * Is the number of forward factors equal to 1, and is the number of convolved factors
     * equal to 1 with the sole factor already reversed?
     */
    if ((config->numForward == 1U) && (config->numConvolved == 1U) &&
        ((config->flags & RBD_INTEGRAL_FLAG_CONVOLVED_REVERSED) != 0U)) {
        /* Retrieve forward and convolved factor */
        fwd = config->forwardFactors[0];
        conv = config->convolvedFactors[0];
        /* Compute base index */
        base = config->numTimes - time - 1U;

        /* For each internal time instant inside a full Kahan Block... */
        while ((tau + (RBD_INTEGRAL_KAHAN_BLOCK * V4D)) <= time) {
            /* Initialize Blocked Kahan value */
            v4dBlk = v4dZeros;
            /* For each time instants inside the current Kahan Block (blocks of 4 time instants)... */
            for (ii = 0U; ii < (RBD_INTEGRAL_KAHAN_BLOCK * V4D); ii += V4D) {
                /* Retrieve the forward and convolved factors */
                v4dFwd = _mm256_loadu_pd(&fwd[tau + ii]);
                v4dConv = _mm256_loadu_pd(&conv[base + tau + ii]);
                /* Accumulate the product of forward and convolved factors */
                v4dBlk = _mm256_add_pd(v4dBlk, _mm256_mul_pd(v4dFwd, v4dConv));
            }
            /* Add the block accumulation to the Blocked Kahan accumulator */
            rbdIntegralKahanAddV4dAvx(&acc, v4dBlk);
            tau += (RBD_INTEGRAL_KAHAN_BLOCK * V4D);
        }

        /* Is at least 1 time instant remaining? */
        if (tau < time) {
            /* Initialize Blocked Kahan value */
            v4dBlk = v4dZeros;
            /* For each time instants inside the current Kahan Block (blocks of 4 time instants)... */
            while ((tau + V4D) <= time) {
                /* Retrieve the forward and convolved factors */
                v4dFwd = _mm256_loadu_pd(&fwd[tau]);
                v4dConv = _mm256_loadu_pd(&conv[base + tau]);
                /* Accumulate the product of forward and convolved factors */
                v4dBlk = _mm256_add_pd(v4dBlk, _mm256_mul_pd(v4dFwd, v4dConv));
                tau += V4D;
            }
            /* Are at least 2 time instants remaining? */
            if ((tau + V2D) <= time) {
                /* Retrieve the forward and convolved factors */
                v2dFwd = _mm_loadu_pd(&fwd[tau]);
                v2dConv = _mm_loadu_pd(&conv[base + tau]);
                /* Accumulate the product of forward and convolved factors */
                v2dBound = _mm_mul_pd(v2dFwd, v2dConv);
                v4dBlk = _mm256_add_pd(v4dBlk, _mm256_insertf128_pd(v4dZeros, v2dBound, 0));
                tau += V2D;
            }
            /* Is 1 time instant remaining? */
            if (tau < time) {
                /* Retrieve the forward and convolved factors */
                v2dFwd = _mm_load_sd(&fwd[tau]);
                v2dConv = _mm_load_sd(&conv[base + tau]);
                /* Accumulate the product of forward and convolved factors */
                v2dBound = _mm_mul_sd(v2dFwd, v2dConv);
                v4dBlk = _mm256_add_pd(v4dBlk, _mm256_insertf128_pd(v4dZeros, v2dBound, 0));
            }
            /* Add the block accumulation to the Blocked Kahan accumulator */
            rbdIntegralKahanAddV4dAvx(&acc, v4dBlk);
        }

        /* Fold 4-lane accumulator into 2-lane accumulator preserving Kahan precision */
        rbdIntegralKahanFoldV4dToV2dAvx(&acc, &accV2d);

        /* External boundary nodes: Lane 0 = 0.5 * F(0) * G(t), Lane 1 = 0.5 * F(t) * G(0) */
        /* Retrieve [F(0), F(t)] */
        v1dLeft = _mm_load_sd(&fwd[0]);
        v1dRight = _mm_load_sd(&fwd[time]);
        v2dFwd = _mm_unpacklo_pd(v1dLeft, v1dRight);
        /* Retrieve [G(t), G(0)] */
        v1dLeft = _mm_load_sd(&conv[base]);
        v1dRight = _mm_load_sd(&conv[base + time]);
        v2dConv = _mm_unpacklo_pd(v1dLeft, v1dRight);
        /* Multiply the forward and convolved factors */
        v2dBound = _mm_mul_pd(v2dFwd, v2dConv);
        /* Multiply the two boundary nodes for the weight 0.5 and accumulate using Kahan summation */
        rbdIntegralKahanAddV2dAvx(&accV2d, _mm_mul_pd(v2dBound, v2dHalfs));
    }
    else {
        /* For each internal time instant to be processed (blocks of 4 time instants)... */
        while ((tau + V4D) <= time) {
            /**
             * Compute [\prod_{i=0}^{M-1}{f_i(\tau)}, \prod_{i=0}^{M-1}{f_i(\tau+1)},
             *          \prod_{i=0}^{M-1}{f_i(\tau+2)}, \prod_{i=0}^{M-1}{f_i(\tau+3)}]
             */
            v4dFwd = rbdIntegralEvalForwardV4dAvx(config, tau);
            /**
             * Compute [\prod_{j=0}^{K-1}{h_j(t-\tau)}, \prod_{j=0}^{K-1}{h_j(t-\tau-1)},
             *          \prod_{j=0}^{K-1}{h_j(t-\tau-2)}, \prod_{j=0}^{K-1}{h_j(t-\tau-3)}]
             */
            v4dConv = rbdIntegralEvalConvolvedTauV4dAvx(config, time, tau);
            /* Accumulate the product of products using Kahan summation */
            rbdIntegralKahanAddV4dAvx(&acc, _mm256_mul_pd(v4dFwd, v4dConv));
            tau += V4D;
        }

        /* Fold 4-lane accumulator into 2-lane accumulator preserving Kahan precision */
        rbdIntegralKahanFoldV4dToV2dAvx(&acc, &accV2d);

        /* Are at least 2 internal time instants remaining? */
        if ((tau + V2D) <= time) {
            /* Compute [\prod_{i=0}^{M-1}{f_i(\tau)}, \prod_{i=0}^{M-1}{f_i(\tau+1)}] */
            v2dFwd = rbdIntegralEvalForwardV2dAvx(config, tau);
            /* Compute [\prod_{j=0}^{K-1}{h_j(t-\tau)}, \prod_{j=0}^{K-1}{h_j(t-\tau-1)}] */
            v2dConv = rbdIntegralEvalConvolvedTauV2dAvx(config, time, tau);
            /* Accumulate the product of products using Kahan summation */
            rbdIntegralKahanAddV2dAvx(&accV2d, _mm_mul_pd(v2dFwd, v2dConv));
            tau += V2D;
        }

        /* Is 1 internal time instant remaining? */
        if (tau < time) {
            /* Compute \prod_{i=0}^{M-1}{f_i(\tau)} */
            v2dFwd = rbdIntegralEvalForwardV1dAvx(config, tau);
            /* Compute \prod_{j=0}^{K-1}{h_j(t-\tau)} */
            v2dConv = rbdIntegralEvalConvolvedV1dAvx(config, time, tau);
            /* Accumulate the product of products using Kahan summation */
            rbdIntegralKahanAddV1dAvx(&accV2d, _mm_mul_sd(v2dFwd, v2dConv));
        }

        /* External boundary nodes: Lane 0 = 0.5 * F(0) * G(t), Lane 1 = 0.5 * F(t) * G(0) */
        /* Compute \prod_{i=0}^{M-1}{f_i(0)} */
        v2dFwd = rbdIntegralEvalForwardV1dAvx(config, 0U);
        /* Compute \prod_{j=0}^{K-1}{h_j(t)} */
        v2dConv = rbdIntegralEvalConvolvedV1dAvx(config, time, 0U);
        /* Multiply the two products */
        v1dLeft = _mm_mul_sd(v2dFwd, v2dConv);
        /* Compute \prod_{i=0}^{M-1}{f_i(t)} */
        v2dFwd = rbdIntegralEvalForwardV1dAvx(config, time);
        /* Compute \prod_{j=0}^{K-1}{h_j(0)} */
        v2dConv = rbdIntegralEvalConvolvedV1dAvx(config, time, time);
        /* Multiply the two products */
        v1dRight = _mm_mul_sd(v2dFwd, v2dConv);
        /* Multiply the two boundary nodes for the weight 0.5 and accumulate using Kahan summation */
        v2dBound = _mm_mul_pd(_mm_unpacklo_pd(v1dLeft, v1dRight), v2dHalfs);
        rbdIntegralKahanAddV2dAvx(&accV2d, v2dBound);
    }

    /* Horizontal compensated sum and scale by deltaT */
    return _mm_mul_sd(rbdIntegralKahanHsumV2dAvx(&accV2d), _mm_load_sd(&config->deltaT));
}

/**
 * rbdIntegralStepAgeV4dAvx
 *
 * Compute trapezoidal integral with equivalent-age offset and linear interpolation
 * at 4 consecutive time instants [time .. time + 3] with amd64 AVX 256bit
 *
 * Input:
 *      const struct rbdIntegralConfig *config
 *      unsigned int time
 *
 * Output:
 *      None
 *
 * Description:
 *  This function computes the trapezoidal integral:
 *  - I(t) = \int_0^t{\prod_{i=0}^{M-1}{f_i(\tau)} \cdot h_0((t - \tau) + u(\tau) + \epsilon(\tau)) d\tau}
 *  at 4 consecutive time instants [time .. time + 3] using linear interpolation on h_0
 *  and internal Kahan compensated summation exploiting amd64 AVX 256bit
 *
 * Parameters:
 *      config: RBD integral configuration (with RBD_INTEGRAL_FLAG_EQUIVALENT_AGE set)
 *      time: base time instant (must be >= 1)
 *
 * Return (__m256d):
 *  Computed integral values [I(time), I(time + 1), I(time + 2), I(time + 3)]
 */
static FUNCTION_TARGET("avx") __m256d rbdIntegralStepAgeV4dAvx(
        const struct rbdIntegralConfig *config,
        unsigned int time)
{
    struct rbdIntegralKahanAccV4dAvx acc;
    unsigned int tau;
    unsigned int ii;
    size_t cIdx;
    size_t cIdx0;
    size_t cIdx1;
    size_t cIdx2;
    size_t cIdx3;
    const double *fwd;
    const double *conv;
    const unsigned int *ageOffsets;
    const double *ageFracs;
    __m256d v4dFwd;
    __m256d v4dC0;
    __m256d v4dC1;
    __m256d v4dEps;
    __m256d v4dConv;
    __m256d v4dExtra;
    __m256d v4dBlk;
    __m128d v2dFwd;
    __m128d v2dC0;
    __m128d v2dC1;
    __m128d v2dEps;
    __m128d v2dConv;

    /* Initialize the Kahan summation accumulator */
    rbdIntegralKahanInitV4dAvx(&acc);

    conv = config->convolvedFactors[0];
    ageOffsets = config->ageOffsets;
    ageFracs = config->ageFracs;

    /* Fast path: single (or pre-reduced) forward factor with Blocked Kahan */
    if (config->numForward == 1U) {
        fwd = config->forwardFactors[0];

        /* Perform Blocked Kahan accumulation over common internal nodes tau in [1 .. time - 1] */
        tau = 1U;
        while ((tau + RBD_INTEGRAL_KAHAN_BLOCK) <= time) {
            v4dBlk = v4dZeros;
            for (ii = 0U; ii < RBD_INTEGRAL_KAHAN_BLOCK; ++ii) {
                cIdx = (size_t)(time - (tau + ii)) + (size_t)ageOffsets[tau + ii];
                v4dFwd = _mm256_broadcast_sd(&fwd[tau + ii]);
                v4dC0 = _mm256_loadu_pd(&conv[cIdx]);
                v4dC1 = _mm256_loadu_pd(&conv[cIdx + 1U]);
                v4dEps = _mm256_broadcast_sd(&ageFracs[tau + ii]);
                v4dConv = _mm256_add_pd(v4dC0, _mm256_mul_pd(v4dEps, _mm256_sub_pd(v4dC1, v4dC0)));
                v4dBlk = _mm256_add_pd(v4dBlk, _mm256_mul_pd(v4dFwd, v4dConv));
            }
            rbdIntegralKahanAddV4dAvx(&acc, v4dBlk);
            tau += RBD_INTEGRAL_KAHAN_BLOCK;
        }
        if (tau < time) {
            v4dBlk = v4dZeros;
            for (; tau < time; ++tau) {
                cIdx = (size_t)(time - tau) + (size_t)ageOffsets[tau];
                v4dFwd = _mm256_broadcast_sd(&fwd[tau]);
                v4dC0 = _mm256_loadu_pd(&conv[cIdx]);
                v4dC1 = _mm256_loadu_pd(&conv[cIdx + 1U]);
                v4dEps = _mm256_broadcast_sd(&ageFracs[tau]);
                v4dConv = _mm256_add_pd(v4dC0, _mm256_mul_pd(v4dEps, _mm256_sub_pd(v4dC1, v4dC0)));
                v4dBlk = _mm256_add_pd(v4dBlk, _mm256_mul_pd(v4dFwd, v4dConv));
            }
            rbdIntegralKahanAddV4dAvx(&acc, v4dBlk);
        }

        /* Left boundary node: tau = 0, weight 0.5 on all 4 lanes */
        cIdx = (size_t)time + (size_t)ageOffsets[0];
        v4dC0 = _mm256_loadu_pd(&conv[cIdx]);
        if (ageFracs[0] != 0.0) {
            v4dC1 = _mm256_loadu_pd(&conv[cIdx + 1U]);
            v4dEps = _mm256_broadcast_sd(&ageFracs[0]);
            v4dConv = _mm256_add_pd(v4dC0, _mm256_mul_pd(v4dEps, _mm256_sub_pd(v4dC1, v4dC0)));
        }
        else {
            v4dConv = v4dC0;
        }
        v4dBlk = _mm256_mul_pd(_mm256_broadcast_sd(&fwd[0]), v4dConv);

        /* Right boundary node: Lanes 0..3 at tau = time .. time + 3, weight 0.5 */
        cIdx0 = (size_t)ageOffsets[time];
        cIdx1 = (size_t)ageOffsets[time + 1U];
        cIdx2 = (size_t)ageOffsets[time + 2U];
        cIdx3 = (size_t)ageOffsets[time + 3U];
        v4dC0 = _mm256_set_pd(conv[cIdx3], conv[cIdx2], conv[cIdx1], conv[cIdx0]);
        v4dC1 = _mm256_set_pd(conv[cIdx3 + 1U], conv[cIdx2 + 1U], conv[cIdx1 + 1U], conv[cIdx0 + 1U]);
        v4dEps = _mm256_loadu_pd(&ageFracs[time]);
        v4dConv = _mm256_add_pd(v4dC0, _mm256_mul_pd(v4dEps, _mm256_sub_pd(v4dC1, v4dC0)));
        v4dBlk = _mm256_add_pd(v4dBlk, _mm256_mul_pd(_mm256_loadu_pd(&fwd[time]), v4dConv));

        /* Scale external nodes by trapezoidal weight 0.5 */
        v4dBlk = _mm256_mul_pd(v4dBlk, v4dHalfs);

        /* Extra internal node at tau = time: Lanes 1..3 active, Lane 0 = 0.0 */
        v4dC0 = _mm256_loadu_pd(&conv[cIdx0]);
        v4dC1 = _mm256_loadu_pd(&conv[cIdx0 + 1U]);
        v4dEps = _mm256_broadcast_sd(&ageFracs[time]);
        v4dConv = _mm256_add_pd(v4dC0, _mm256_mul_pd(v4dEps, _mm256_sub_pd(v4dC1, v4dC0)));
        v4dExtra = _mm256_blend_pd(_mm256_mul_pd(_mm256_broadcast_sd(&fwd[time]), v4dConv), v4dZeros, 0x01);
        v4dBlk = _mm256_add_pd(v4dBlk, v4dExtra);

        /* Extra internal node at tau = time + 1: Lanes 2..3 active, Lanes 0..1 = 0.0 */
        v2dC0 = _mm_loadu_pd(&conv[cIdx1 + 1U]);
        v2dC1 = _mm_loadu_pd(&conv[cIdx1 + 2U]);
        v2dEps = _mm_load1_pd(&ageFracs[time + 1U]);
        v2dConv = _mm_add_pd(v2dC0, _mm_mul_pd(v2dEps, _mm_sub_pd(v2dC1, v2dC0)));
        v2dFwd = _mm_load1_pd(&fwd[time + 1U]);
        v4dExtra = _mm256_insertf128_pd(v4dZeros, _mm_mul_pd(v2dFwd, v2dConv), 1);
        v4dBlk = _mm256_add_pd(v4dBlk, v4dExtra);

        /* Extra internal node at tau = time + 2: Lane 3 active, Lanes 0..2 = 0.0 */
        v2dC0 = _mm_load_sd(&conv[cIdx2 + 1U]);
        v2dC1 = _mm_load_sd(&conv[cIdx2 + 2U]);
        v2dEps = _mm_load_sd(&ageFracs[time + 2U]);
        v2dConv = _mm_add_sd(v2dC0, _mm_mul_sd(v2dEps, _mm_sub_sd(v2dC1, v2dC0)));
        v2dFwd = _mm_load_sd(&fwd[time + 2U]);
        v4dExtra = _mm256_insertf128_pd(v4dZeros, _mm_unpacklo_pd(v2dZeros, _mm_mul_sd(v2dFwd, v2dConv)), 1);
        v4dBlk = _mm256_add_pd(v4dBlk, v4dExtra);

        rbdIntegralKahanAddV4dAvx(&acc, v4dBlk);
    }
    else {
        /* Generic fallback for M == 0 or unreduced M > 1 */
        for (tau = 1U; tau < time; ++tau) {
            cIdx = (size_t)(time - tau) + (size_t)ageOffsets[tau];
            v4dFwd = rbdIntegralEvalForwardBroadcastV4dAvx(config, tau);
            v4dC0 = _mm256_loadu_pd(&conv[cIdx]);
            v4dC1 = _mm256_loadu_pd(&conv[cIdx + 1U]);
            v4dEps = _mm256_broadcast_sd(&ageFracs[tau]);
            v4dConv = _mm256_add_pd(v4dC0, _mm256_mul_pd(v4dEps, _mm256_sub_pd(v4dC1, v4dC0)));
            rbdIntegralKahanAddV4dAvx(&acc, _mm256_mul_pd(v4dFwd, v4dConv));
        }

        /* Left boundary node: tau = 0 */
        cIdx = (size_t)time + (size_t)ageOffsets[0];
        v4dC0 = _mm256_loadu_pd(&conv[cIdx]);
        if (ageFracs[0] != 0.0) {
            v4dC1 = _mm256_loadu_pd(&conv[cIdx + 1U]);
            v4dEps = _mm256_broadcast_sd(&ageFracs[0]);
            v4dConv = _mm256_add_pd(v4dC0, _mm256_mul_pd(v4dEps, _mm256_sub_pd(v4dC1, v4dC0)));
        }
        else {
            v4dConv = v4dC0;
        }
        v4dFwd = _mm256_mul_pd(rbdIntegralEvalForwardBroadcastV4dAvx(config, 0U), v4dHalfs);
        rbdIntegralKahanAddV4dAvx(&acc, _mm256_mul_pd(v4dFwd, v4dConv));

        /* Right boundary node: Lanes 0..3 at tau = time .. time + 3 */
        cIdx0 = (size_t)ageOffsets[time];
        cIdx1 = (size_t)ageOffsets[time + 1U];
        cIdx2 = (size_t)ageOffsets[time + 2U];
        cIdx3 = (size_t)ageOffsets[time + 3U];
        v4dC0 = _mm256_set_pd(conv[cIdx3], conv[cIdx2], conv[cIdx1], conv[cIdx0]);
        v4dC1 = _mm256_set_pd(conv[cIdx3 + 1U], conv[cIdx2 + 1U], conv[cIdx1 + 1U], conv[cIdx0 + 1U]);
        v4dEps = _mm256_loadu_pd(&ageFracs[time]);
        v4dConv = _mm256_add_pd(v4dC0, _mm256_mul_pd(v4dEps, _mm256_sub_pd(v4dC1, v4dC0)));
        v4dFwd = _mm256_mul_pd(rbdIntegralEvalForwardV4dAvx(config, time), v4dHalfs);
        rbdIntegralKahanAddV4dAvx(&acc, _mm256_mul_pd(v4dFwd, v4dConv));

        /* Extra internal node at tau = time: Lanes 1..3 active */
        v4dC0 = _mm256_loadu_pd(&conv[cIdx0]);
        v4dC1 = _mm256_loadu_pd(&conv[cIdx0 + 1U]);
        v4dEps = _mm256_broadcast_sd(&ageFracs[time]);
        v4dConv = _mm256_add_pd(v4dC0, _mm256_mul_pd(v4dEps, _mm256_sub_pd(v4dC1, v4dC0)));
        v4dFwd = rbdIntegralEvalForwardBroadcastV4dAvx(config, time);
        v4dExtra = _mm256_blend_pd(_mm256_mul_pd(v4dFwd, v4dConv), v4dZeros, 0x01);
        rbdIntegralKahanAddV4dAvx(&acc, v4dExtra);

        /* Extra internal node at tau = time + 1: Lanes 2..3 active */
        v2dC0 = _mm_loadu_pd(&conv[cIdx1 + 1U]);
        v2dC1 = _mm_loadu_pd(&conv[cIdx1 + 2U]);
        v2dEps = _mm_load1_pd(&ageFracs[time + 1U]);
        v2dConv = _mm_add_pd(v2dC0, _mm_mul_pd(v2dEps, _mm_sub_pd(v2dC1, v2dC0)));
        v2dFwd = rbdIntegralEvalForwardBroadcastV2dAvx(config, time + 1U);
        v4dExtra = _mm256_insertf128_pd(v4dZeros, _mm_mul_pd(v2dFwd, v2dConv), 1);
        rbdIntegralKahanAddV4dAvx(&acc, v4dExtra);

        /* Extra internal node at tau = time + 2: Lane 3 active */
        v2dC0 = _mm_load_sd(&conv[cIdx2 + 1U]);
        v2dC1 = _mm_load_sd(&conv[cIdx2 + 2U]);
        v2dEps = _mm_load_sd(&ageFracs[time + 2U]);
        v2dConv = _mm_add_sd(v2dC0, _mm_mul_sd(v2dEps, _mm_sub_sd(v2dC1, v2dC0)));
        v2dFwd = rbdIntegralEvalForwardV1dAvx(config, time + 2U);
        v4dExtra = _mm256_insertf128_pd(v4dZeros, _mm_unpacklo_pd(v2dZeros, _mm_mul_sd(v2dFwd, v2dConv)), 1);
        rbdIntegralKahanAddV4dAvx(&acc, v4dExtra);
    }

    /* Finalize and scale by deltaT: lanes are already [I(time) .. I(time + 3)] */
    return _mm256_mul_pd(rbdIntegralKahanFinalizeV4dAvx(&acc), _mm256_broadcast_sd(&config->deltaT));
}

/**
 * rbdIntegralStepAgeV2dAvx
 *
 * Compute trapezoidal integral with equivalent-age offset and linear interpolation
 * at 2 consecutive time instants [time, time + 1] with amd64 AVX 128bit
 *
 * Input:
 *      const struct rbdIntegralConfig *config
 *      unsigned int time
 *
 * Output:
 *      None
 *
 * Description:
 *  This function computes the trapezoidal integral:
 *  - I(t) = \int_0^t{\prod_{i=0}^{M-1}{f_i(\tau)} \cdot h_0((t - \tau) + u(\tau) + \epsilon(\tau)) d\tau}
 *  at 2 consecutive time instants [time, time + 1] using linear interpolation on h_0
 *  and internal Kahan compensated summation exploiting amd64 AVX 128bit
 *
 * Parameters:
 *      config: RBD integral configuration (with RBD_INTEGRAL_FLAG_EQUIVALENT_AGE set)
 *      time: base time instant (must be >= 1)
 *
 * Return (__m128d):
 *  Computed integral values [I(time), I(time + 1)]
 */
static FUNCTION_TARGET("avx") __m128d rbdIntegralStepAgeV2dAvx(
        const struct rbdIntegralConfig *config,
        unsigned int time)
{
    struct rbdIntegralKahanAccV2dAvx acc;
    unsigned int tau;
    unsigned int ii;
    size_t cIdx;
    size_t cIdx0;
    size_t cIdx1;
    const double *fwd;
    const double *conv;
    const unsigned int *ageOffsets;
    const double *ageFracs;
    __m128d v2dFwd;
    __m128d v2dC0;
    __m128d v2dC1;
    __m128d v2dEps;
    __m128d v2dConv;
    __m128d v2dBlk;

    /* Initialize the Kahan summation accumulator */
    rbdIntegralKahanInitV2dAvx(&acc);

    conv = config->convolvedFactors[0];
    ageOffsets = config->ageOffsets;
    ageFracs = config->ageFracs;

    /* Fast path: single (or pre-reduced) forward factor with Blocked Kahan */
    if (config->numForward == 1U) {
        fwd = config->forwardFactors[0];

        tau = 1U;
        while ((tau + RBD_INTEGRAL_KAHAN_BLOCK) <= time) {
            v2dBlk = v2dZeros;
            for (ii = 0U; ii < RBD_INTEGRAL_KAHAN_BLOCK; ++ii) {
                cIdx = (size_t)(time - (tau + ii)) + (size_t)ageOffsets[tau + ii];
                v2dFwd = _mm_load1_pd(&fwd[tau + ii]);
                v2dC0 = _mm_loadu_pd(&conv[cIdx]);
                v2dC1 = _mm_loadu_pd(&conv[cIdx + 1U]);
                v2dEps = _mm_load1_pd(&ageFracs[tau + ii]);
                v2dConv = _mm_add_pd(v2dC0, _mm_mul_pd(v2dEps, _mm_sub_pd(v2dC1, v2dC0)));
                v2dBlk = _mm_add_pd(v2dBlk, _mm_mul_pd(v2dFwd, v2dConv));
            }
            rbdIntegralKahanAddV2dAvx(&acc, v2dBlk);
            tau += RBD_INTEGRAL_KAHAN_BLOCK;
        }
        if (tau < time) {
            v2dBlk = v2dZeros;
            for (; tau < time; ++tau) {
                cIdx = (size_t)(time - tau) + (size_t)ageOffsets[tau];
                v2dFwd = _mm_load1_pd(&fwd[tau]);
                v2dC0 = _mm_loadu_pd(&conv[cIdx]);
                v2dC1 = _mm_loadu_pd(&conv[cIdx + 1U]);
                v2dEps = _mm_load1_pd(&ageFracs[tau]);
                v2dConv = _mm_add_pd(v2dC0, _mm_mul_pd(v2dEps, _mm_sub_pd(v2dC1, v2dC0)));
                v2dBlk = _mm_add_pd(v2dBlk, _mm_mul_pd(v2dFwd, v2dConv));
            }
            rbdIntegralKahanAddV2dAvx(&acc, v2dBlk);
        }

        /* Left boundary node: tau = 0, weight 0.5 on both lanes */
        cIdx = (size_t)time + (size_t)ageOffsets[0];
        v2dC0 = _mm_loadu_pd(&conv[cIdx]);
        if (ageFracs[0] != 0.0) {
            v2dC1 = _mm_loadu_pd(&conv[cIdx + 1U]);
            v2dEps = _mm_load1_pd(&ageFracs[0]);
            v2dConv = _mm_add_pd(v2dC0, _mm_mul_pd(v2dEps, _mm_sub_pd(v2dC1, v2dC0)));
        }
        else {
            v2dConv = v2dC0;
        }
        v2dBlk = _mm_mul_pd(_mm_load1_pd(&fwd[0]), v2dConv);

        /* Right boundary node: Lane 0 at tau = time, Lane 1 at tau = time + 1, weight 0.5 */
        cIdx0 = (size_t)ageOffsets[time];
        cIdx1 = (size_t)ageOffsets[time + 1U];
        v2dC0 = _mm_set_pd(conv[cIdx1], conv[cIdx0]);
        v2dC1 = _mm_set_pd(conv[cIdx1 + 1U], conv[cIdx0 + 1U]);
        v2dEps = _mm_loadu_pd(&ageFracs[time]);
        v2dConv = _mm_add_pd(v2dC0, _mm_mul_pd(v2dEps, _mm_sub_pd(v2dC1, v2dC0)));
        v2dBlk = _mm_add_pd(v2dBlk, _mm_mul_pd(_mm_loadu_pd(&fwd[time]), v2dConv));

        v2dBlk = _mm_mul_pd(v2dBlk, v2dHalfs);

        /* Extra internal node for Lane 1 (I(time + 1)) at tau = time: weight 1.0 */
        v2dC0 = _mm_load_sd(&conv[cIdx0 + 1U]);
        v2dC1 = _mm_load_sd(&conv[cIdx0 + 2U]);
        v2dEps = _mm_load_sd(&ageFracs[time]);
        v2dConv = _mm_add_sd(v2dC0, _mm_mul_sd(v2dEps, _mm_sub_sd(v2dC1, v2dC0)));
        v2dFwd = _mm_load_sd(&fwd[time]);
        v2dBlk = _mm_add_pd(v2dBlk, _mm_unpacklo_pd(v2dZeros, _mm_mul_sd(v2dFwd, v2dConv)));

        rbdIntegralKahanAddV2dAvx(&acc, v2dBlk);
    }
    else {
        /* Generic fallback for M == 0 or unreduced M > 1 */
        for (tau = 1U; tau < time; ++tau) {
            cIdx = (size_t)(time - tau) + (size_t)ageOffsets[tau];
            v2dFwd = rbdIntegralEvalForwardBroadcastV2dAvx(config, tau);
            v2dC0 = _mm_loadu_pd(&conv[cIdx]);
            v2dC1 = _mm_loadu_pd(&conv[cIdx + 1U]);
            v2dEps = _mm_load1_pd(&ageFracs[tau]);
            v2dConv = _mm_add_pd(v2dC0, _mm_mul_pd(v2dEps, _mm_sub_pd(v2dC1, v2dC0)));
            rbdIntegralKahanAddV2dAvx(&acc, _mm_mul_pd(v2dFwd, v2dConv));
        }

        /* Left boundary node: tau = 0 */
        cIdx = (size_t)time + (size_t)ageOffsets[0];
        v2dC0 = _mm_loadu_pd(&conv[cIdx]);
        if (ageFracs[0] != 0.0) {
            v2dC1 = _mm_loadu_pd(&conv[cIdx + 1U]);
            v2dEps = _mm_load1_pd(&ageFracs[0]);
            v2dConv = _mm_add_pd(v2dC0, _mm_mul_pd(v2dEps, _mm_sub_pd(v2dC1, v2dC0)));
        }
        else {
            v2dConv = v2dC0;
        }
        v2dFwd = _mm_mul_pd(rbdIntegralEvalForwardBroadcastV2dAvx(config, 0U), v2dHalfs);
        rbdIntegralKahanAddV2dAvx(&acc, _mm_mul_pd(v2dFwd, v2dConv));

        /* Right boundary node: Lane 0 at tau = time, Lane 1 at tau = time + 1 */
        cIdx0 = (size_t)ageOffsets[time];
        cIdx1 = (size_t)ageOffsets[time + 1U];
        v2dC0 = _mm_set_pd(conv[cIdx1], conv[cIdx0]);
        v2dC1 = _mm_set_pd(conv[cIdx1 + 1U], conv[cIdx0 + 1U]);
        v2dEps = _mm_loadu_pd(&ageFracs[time]);
        v2dConv = _mm_add_pd(v2dC0, _mm_mul_pd(v2dEps, _mm_sub_pd(v2dC1, v2dC0)));
        v2dFwd = _mm_mul_pd(rbdIntegralEvalForwardV2dAvx(config, time), v2dHalfs);
        rbdIntegralKahanAddV2dAvx(&acc, _mm_mul_pd(v2dFwd, v2dConv));

        /* Extra internal node for Lane 1 (I(time + 1)) at tau = time */
        v2dC0 = _mm_load_sd(&conv[cIdx0 + 1U]);
        v2dC1 = _mm_load_sd(&conv[cIdx0 + 2U]);
        v2dEps = _mm_load_sd(&ageFracs[time]);
        v2dConv = _mm_add_sd(v2dC0, _mm_mul_sd(v2dEps, _mm_sub_sd(v2dC1, v2dC0)));
        v2dFwd = rbdIntegralEvalForwardV1dAvx(config, time);
        rbdIntegralKahanAddV2dAvx(&acc, _mm_unpacklo_pd(v2dZeros, _mm_mul_sd(v2dFwd, v2dConv)));
    }

    /* Finalize and scale by deltaT: lanes are already [I(time), I(time + 1)] */
    return _mm_mul_pd(rbdIntegralKahanFinalizeV2dAvx(&acc), _mm_load1_pd(&config->deltaT));
}

/**
 * rbdIntegralStepAgeV1dAvx
 *
 * Compute trapezoidal integral with equivalent-age offset and linear interpolation
 * at a single time instant with amd64 AVX 256bit
 *
 * Input:
 *      const struct rbdIntegralConfig *config
 *      unsigned int time
 *
 * Output:
 *      None
 *
 * Description:
 *  This function computes the trapezoidal integral:
 *  - I(t) = \int_0^t{\prod_{i=0}^{M-1}{f_i(\tau)} \cdot h_0((t - \tau) + u(\tau) + \epsilon(\tau)) d\tau}
 *  using linear interpolation on h_0 and internal Kahan compensated summation
 *  exploiting amd64 AVX 256bit (4 tau nodes in parallel + horizontal compensated reduction)
 *
 * Parameters:
 *      config: RBD integral configuration (with RBD_INTEGRAL_FLAG_EQUIVALENT_AGE set)
 *      time: current time instant (must be >= 1)
 *
 * Return (__m128d):
 *  Computed integral value in low lane
 */
static FUNCTION_TARGET("avx") __m128d rbdIntegralStepAgeV1dAvx(
        const struct rbdIntegralConfig *config,
        unsigned int time)
{
    struct rbdIntegralKahanAccV4dAvx acc;
    struct rbdIntegralKahanAccV2dAvx accV2d;
    unsigned int tau;
    unsigned int ii;
    size_t cIdx0;
    size_t cIdx1;
    size_t cIdx2;
    size_t cIdx3;
    const double *fwd;
    const double *conv;
    const unsigned int *ageOffsets;
    const double *ageFracs;
    __m256d v4dFwd;
    __m256d v4dC0;
    __m256d v4dC1;
    __m256d v4dEps;
    __m256d v4dConv;
    __m256d v4dBlk;
    __m128d v2dFwd;
    __m128d v2dC0;
    __m128d v2dC1;
    __m128d v2dEps;
    __m128d v2dConv;
    __m128d v2dBlk;
    __m128d v2dBound;
    __m128d v1dLeft;
    __m128d v1dRight;

    /* Initialize the Kahan summation accumulator */
    rbdIntegralKahanInitV4dAvx(&acc);

    conv = config->convolvedFactors[0];
    ageOffsets = config->ageOffsets;
    ageFracs = config->ageFracs;

    tau = 1U;

    /* Fast path: single (or pre-reduced) forward factor with Blocked Kahan */
    if (config->numForward == 1U) {
        fwd = config->forwardFactors[0];

        /* For each internal time instant inside a full Kahan Block (4 tau nodes at a time)... */
        while ((tau + (RBD_INTEGRAL_KAHAN_BLOCK * V4D)) <= time) {
            v4dBlk = v4dZeros;
            for (ii = 0U; ii < (RBD_INTEGRAL_KAHAN_BLOCK * V4D); ii += V4D) {
                cIdx0 = (size_t)(time - (tau + ii)) + (size_t)ageOffsets[tau + ii];
                cIdx1 = (size_t)(time - (tau + ii + 1U)) + (size_t)ageOffsets[tau + ii + 1U];
                cIdx2 = (size_t)(time - (tau + ii + 2U)) + (size_t)ageOffsets[tau + ii + 2U];
                cIdx3 = (size_t)(time - (tau + ii + 3U)) + (size_t)ageOffsets[tau + ii + 3U];
                v4dFwd = _mm256_loadu_pd(&fwd[tau + ii]);
                v4dC0 = _mm256_set_pd(conv[cIdx3], conv[cIdx2], conv[cIdx1], conv[cIdx0]);
                v4dC1 = _mm256_set_pd(conv[cIdx3 + 1U], conv[cIdx2 + 1U], conv[cIdx1 + 1U], conv[cIdx0 + 1U]);
                v4dEps = _mm256_loadu_pd(&ageFracs[tau + ii]);
                v4dConv = _mm256_add_pd(v4dC0, _mm256_mul_pd(v4dEps, _mm256_sub_pd(v4dC1, v4dC0)));
                v4dBlk = _mm256_add_pd(v4dBlk, _mm256_mul_pd(v4dFwd, v4dConv));
            }
            rbdIntegralKahanAddV4dAvx(&acc, v4dBlk);
            tau += (RBD_INTEGRAL_KAHAN_BLOCK * V4D);
        }

        /* Remaining full 4-node groups */
        if ((tau + V4D) <= time) {
            v4dBlk = v4dZeros;
            while ((tau + V4D) <= time) {
                cIdx0 = (size_t)(time - tau) + (size_t)ageOffsets[tau];
                cIdx1 = (size_t)(time - (tau + 1U)) + (size_t)ageOffsets[tau + 1U];
                cIdx2 = (size_t)(time - (tau + 2U)) + (size_t)ageOffsets[tau + 2U];
                cIdx3 = (size_t)(time - (tau + 3U)) + (size_t)ageOffsets[tau + 3U];
                v4dFwd = _mm256_loadu_pd(&fwd[tau]);
                v4dC0 = _mm256_set_pd(conv[cIdx3], conv[cIdx2], conv[cIdx1], conv[cIdx0]);
                v4dC1 = _mm256_set_pd(conv[cIdx3 + 1U], conv[cIdx2 + 1U], conv[cIdx1 + 1U], conv[cIdx0 + 1U]);
                v4dEps = _mm256_loadu_pd(&ageFracs[tau]);
                v4dConv = _mm256_add_pd(v4dC0, _mm256_mul_pd(v4dEps, _mm256_sub_pd(v4dC1, v4dC0)));
                v4dBlk = _mm256_add_pd(v4dBlk, _mm256_mul_pd(v4dFwd, v4dConv));
                tau += V4D;
            }
            rbdIntegralKahanAddV4dAvx(&acc, v4dBlk);
        }

        /* Fold 4-lane accumulator into 2-lane accumulator preserving Kahan precision */
        rbdIntegralKahanFoldV4dToV2dAvx(&acc, &accV2d);

        /* Remaining 2-node or 1-node tail */
        if (tau < time) {
            v2dBlk = v2dZeros;
            if ((tau + V2D) <= time) {
                cIdx0 = (size_t)(time - tau) + (size_t)ageOffsets[tau];
                cIdx1 = (size_t)(time - (tau + 1U)) + (size_t)ageOffsets[tau + 1U];
                v2dFwd = _mm_loadu_pd(&fwd[tau]);
                v2dC0 = _mm_set_pd(conv[cIdx1], conv[cIdx0]);
                v2dC1 = _mm_set_pd(conv[cIdx1 + 1U], conv[cIdx0 + 1U]);
                v2dEps = _mm_loadu_pd(&ageFracs[tau]);
                v2dConv = _mm_add_pd(v2dC0, _mm_mul_pd(v2dEps, _mm_sub_pd(v2dC1, v2dC0)));
                v2dBlk = _mm_add_pd(v2dBlk, _mm_mul_pd(v2dFwd, v2dConv));
                tau += V2D;
            }
            if (tau < time) {
                cIdx0 = (size_t)(time - tau) + (size_t)ageOffsets[tau];
                v2dFwd = _mm_load_sd(&fwd[tau]);
                v2dC0 = _mm_load_sd(&conv[cIdx0]);
                v2dC1 = _mm_load_sd(&conv[cIdx0 + 1U]);
                v2dEps = _mm_load_sd(&ageFracs[tau]);
                v2dConv = _mm_add_sd(v2dC0, _mm_mul_sd(v2dEps, _mm_sub_sd(v2dC1, v2dC0)));
                v2dBlk = _mm_add_sd(v2dBlk, _mm_mul_sd(v2dFwd, v2dConv));
            }
            rbdIntegralKahanAddV2dAvx(&accV2d, v2dBlk);
        }

        /* External boundary nodes: Lane 0 = tau = 0, Lane 1 = tau = time, weight 0.5 */
        cIdx0 = (size_t)time + (size_t)ageOffsets[0];
        v1dLeft = _mm_load_sd(&conv[cIdx0]);
        if (ageFracs[0] != 0.0) {
            v1dLeft = _mm_add_sd(v1dLeft, _mm_mul_sd(_mm_load_sd(&ageFracs[0]), _mm_sub_sd(_mm_load_sd(&conv[cIdx0 + 1U]), v1dLeft)));
        }
        cIdx1 = (size_t)ageOffsets[time];
        v1dRight = _mm_load_sd(&conv[cIdx1]);
        v1dRight = _mm_add_sd(v1dRight, _mm_mul_sd(_mm_load_sd(&ageFracs[time]), _mm_sub_sd(_mm_load_sd(&conv[cIdx1 + 1U]), v1dRight)));

        v2dFwd = _mm_unpacklo_pd(_mm_load_sd(&fwd[0]), _mm_load_sd(&fwd[time]));
        v2dConv = _mm_unpacklo_pd(v1dLeft, v1dRight);
        v2dBound = _mm_mul_pd(v2dFwd, v2dConv);
        rbdIntegralKahanAddV2dAvx(&accV2d, _mm_mul_pd(v2dBound, v2dHalfs));
    }
    else {
        /* Generic fallback for M == 0 or unreduced M > 1 */
        while ((tau + V4D) <= time) {
            cIdx0 = (size_t)(time - tau) + (size_t)ageOffsets[tau];
            cIdx1 = (size_t)(time - (tau + 1U)) + (size_t)ageOffsets[tau + 1U];
            cIdx2 = (size_t)(time - (tau + 2U)) + (size_t)ageOffsets[tau + 2U];
            cIdx3 = (size_t)(time - (tau + 3U)) + (size_t)ageOffsets[tau + 3U];
            v4dFwd = rbdIntegralEvalForwardV4dAvx(config, tau);
            v4dC0 = _mm256_set_pd(conv[cIdx3], conv[cIdx2], conv[cIdx1], conv[cIdx0]);
            v4dC1 = _mm256_set_pd(conv[cIdx3 + 1U], conv[cIdx2 + 1U], conv[cIdx1 + 1U], conv[cIdx0 + 1U]);
            v4dEps = _mm256_loadu_pd(&ageFracs[tau]);
            v4dConv = _mm256_add_pd(v4dC0, _mm256_mul_pd(v4dEps, _mm256_sub_pd(v4dC1, v4dC0)));
            rbdIntegralKahanAddV4dAvx(&acc, _mm256_mul_pd(v4dFwd, v4dConv));
            tau += V4D;
        }

        /* Fold 4-lane accumulator into 2-lane accumulator preserving Kahan precision */
        rbdIntegralKahanFoldV4dToV2dAvx(&acc, &accV2d);

        if ((tau + V2D) <= time) {
            cIdx0 = (size_t)(time - tau) + (size_t)ageOffsets[tau];
            cIdx1 = (size_t)(time - (tau + 1U)) + (size_t)ageOffsets[tau + 1U];
            v2dFwd = rbdIntegralEvalForwardV2dAvx(config, tau);
            v2dC0 = _mm_set_pd(conv[cIdx1], conv[cIdx0]);
            v2dC1 = _mm_set_pd(conv[cIdx1 + 1U], conv[cIdx0 + 1U]);
            v2dEps = _mm_loadu_pd(&ageFracs[tau]);
            v2dConv = _mm_add_pd(v2dC0, _mm_mul_pd(v2dEps, _mm_sub_pd(v2dC1, v2dC0)));
            rbdIntegralKahanAddV2dAvx(&accV2d, _mm_mul_pd(v2dFwd, v2dConv));
            tau += V2D;
        }
        if (tau < time) {
            cIdx0 = (size_t)(time - tau) + (size_t)ageOffsets[tau];
            v2dFwd = rbdIntegralEvalForwardV1dAvx(config, tau);
            v2dC0 = _mm_load_sd(&conv[cIdx0]);
            v2dC1 = _mm_load_sd(&conv[cIdx0 + 1U]);
            v2dEps = _mm_load_sd(&ageFracs[tau]);
            v2dConv = _mm_add_sd(v2dC0, _mm_mul_sd(v2dEps, _mm_sub_sd(v2dC1, v2dC0)));
            rbdIntegralKahanAddV1dAvx(&accV2d, _mm_mul_sd(v2dFwd, v2dConv));
        }

        /* External boundary nodes: Lane 0 = tau = 0, Lane 1 = tau = time, weight 0.5 */
        cIdx0 = (size_t)time + (size_t)ageOffsets[0];
        v1dLeft = _mm_load_sd(&conv[cIdx0]);
        if (ageFracs[0] != 0.0) {
            v1dLeft = _mm_add_sd(v1dLeft, _mm_mul_sd(_mm_load_sd(&ageFracs[0]), _mm_sub_sd(_mm_load_sd(&conv[cIdx0 + 1U]), v1dLeft)));
        }
        v1dLeft = _mm_mul_sd(rbdIntegralEvalForwardV1dAvx(config, 0U), v1dLeft);

        cIdx1 = (size_t)ageOffsets[time];
        v1dRight = _mm_load_sd(&conv[cIdx1]);
        v1dRight = _mm_add_sd(v1dRight, _mm_mul_sd(_mm_load_sd(&ageFracs[time]), _mm_sub_sd(_mm_load_sd(&conv[cIdx1 + 1U]), v1dRight)));
        v1dRight = _mm_mul_sd(rbdIntegralEvalForwardV1dAvx(config, time), v1dRight);

        v2dBound = _mm_mul_pd(_mm_unpacklo_pd(v1dLeft, v1dRight), v2dHalfs);
        rbdIntegralKahanAddV2dAvx(&accV2d, v2dBound);
    }

    /* Horizontal compensated sum and scale by deltaT */
    return _mm_mul_sd(rbdIntegralKahanHsumV2dAvx(&accV2d), _mm_load_sd(&config->deltaT));
}


#endif /* defined(ARCH_AMD64) && (CPU_ENABLE_SIMD != 0) */
