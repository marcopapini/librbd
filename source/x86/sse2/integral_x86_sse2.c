/*
 *  Component: integral_x86_sse2.c
 *  Compute integral for RBD management - Optimized using x86 SSE2 instruction set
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
#include "../integral_x86.h"
#include "../../fft.h"


/**
 * Vector of Kahan compensated accumulator for x86 SSE2 128bit
 */
struct rbdIntegralKahanAccV2dSse2
{
    __m128d sum;                            /* Accumulated compensated sum */
    __m128d c;                              /* Kahan compensation error term */
};


static int rbdIntegralReduceForwardV2dSse2(const double * const *factors, unsigned int numFactors, unsigned int numTimes, double *output);
static int rbdIntegralPrepareReversedV2dSse2(const double * const *factors, unsigned int numFactors, unsigned int numTimes, unsigned char alreadyReversed, double *output);
static __m128d rbdIntegralStepV2dSse2(const struct rbdIntegralConfig *config, unsigned int time);
static __m128d rbdIntegralStepV1dSse2(const struct rbdIntegralConfig *config, unsigned int time);
static __m128d rbdIntegralStepAgeV2dSse2(const struct rbdIntegralConfig *config, unsigned int time);
static __m128d rbdIntegralStepAgeV1dSse2(const struct rbdIntegralConfig *config, unsigned int time);


/**
 * rbdIntegralKahanInitV2dSse2
 *
 * Initialize internal Kahan summation accumulator with x86 SSE2 128bit
 *
 * Input:
 *      None
 *
 * Output:
 *      struct rbdIntegralKahanAccV2dSse2 *acc
 *
 * Description:
 *  This function initializes the internal Kahan summation accumulator
 *  exploiting x86 SSE2 128bit
 *
 * Parameters:
 *      acc: Kahan summation accumulator to be initialized
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("sse2") void rbdIntegralKahanInitV2dSse2(
        struct rbdIntegralKahanAccV2dSse2 *acc)
{
    /* Initialize the Kahan summation accumulator */
    acc->sum = v2dZeros;
    acc->c = v2dZeros;
}

/**
 * rbdIntegralKahanAddV2dSse2
 *
 * Accumulate a value using Kahan's method with x86 SSE2 128bit
 *
 * Input:
 *      struct rbdIntegralKahanAccV2dSse2 *acc
 *      __m128d val
 *
 * Output:
 *      struct rbdIntegralKahanAccV2dSse2 *acc
 *
 * Description:
 *  This function accumulates a value using Kahan's method
 *  exploiting x86 SSE2 128bit
 *
 * Parameters:
 *      acc: Kahan summation accumulator
 *      val: value to be added
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("sse2") void rbdIntegralKahanAddV2dSse2(
        struct rbdIntegralKahanAccV2dSse2 *acc,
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
 * rbdIntegralKahanAddV1dSse2
 *
 * Accumulate a value using Kahan's method with x86 SSE2 64bit
 *
 * Input:
 *      struct rbdIntegralKahanAccV2dSse2 *acc
 *      __m128d val
 *
 * Output:
 *      struct rbdIntegralKahanAccV2dSse2 *acc
 *
 * Description:
 *  This function accumulates a value using Kahan's method
 *  exploiting x86 SSE2 64bit
 *
 * Parameters:
 *      acc: Kahan summation accumulator
 *      val: value to be added
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("sse2") void rbdIntegralKahanAddV1dSse2(
        struct rbdIntegralKahanAccV2dSse2 *acc,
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
 * rbdIntegralKahanFinalizeV2dSse2
 *
 * Finalize the compensated accumulated sum using Kahan's method with x86 SSE2 128bit
 *
 * Input:
 *      const struct rbdIntegralKahanAccV2dSse2 *acc
 *
 * Output:
 *      None
 *
 * Description:
 *  This function finalizes the computation of the compensated accumulated sum
 *  exploiting x86 SSE2 128bit
 *
 * Parameters:
 *      acc: Kahan summation accumulator
 *
 * Return (__m128d):
 *  The compensated accumulated sum
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("sse2") __m128d rbdIntegralKahanFinalizeV2dSse2(
        const struct rbdIntegralKahanAccV2dSse2 *acc)
{
    /* Return the accumulated sum compensated using Kahan's method */
    return _mm_sub_pd(acc->sum, acc->c);
}

/**
 * rbdIntegralKahanFinalizeV1dSse2
 *
 * Finalize the compensated accumulated sum using Kahan's method with x86 SSE2 64bit
 *
 * Input:
 *      const struct rbdIntegralKahanAccV2dSse2 *acc
 *
 * Output:
 *      None
 *
 * Description:
 *  This function finalizes the computation of the compensated accumulated sum
 *  exploiting x86 SSE2 64bit
 *
 * Parameters:
 *      acc: Kahan summation accumulator
 *
 * Return (__m128d):
 *  The compensated accumulated sum
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("sse2") __m128d rbdIntegralKahanFinalizeV1dSse2(
        const struct rbdIntegralKahanAccV2dSse2 *acc)
{
    /* Return the accumulated sum compensated using Kahan's method */
    return _mm_sub_sd(acc->sum, acc->c);
}

/**
 * rbdIntegralKahanPeekAddV2dSse2
 *
 * Add a value to a Kahan accumulator without mutating it with x86 SSE2 128bit
 *
 * Input:
 *      const struct rbdIntegralKahanAccV2dSse2 *acc
 *      __m128d val
 *
 * Output:
 *      None
 *
 * Description:
 *  This function adds a value to a Kahan accumulator using Kahan's method
 *  without updating the accumulator exploiting x86 SSE2 128bit
 *
 * Parameters:
 *      acc: Kahan summation accumulator
 *      val: value to be added
 *
 * Return (__m128d):
 *  The compensated accumulated sum
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("sse2") __m128d rbdIntegralKahanPeekAddV2dSse2(
        const struct rbdIntegralKahanAccV2dSse2 *acc,
        __m128d val)
{
    struct rbdIntegralKahanAccV2dSse2 tmp;

    /* Create a copy of the Kahan summation accumulator */
    tmp = *acc;
    /* Add the value to the temporary Kahan accumulator and finalize the result */
    rbdIntegralKahanAddV2dSse2(&tmp, val);
    return rbdIntegralKahanFinalizeV2dSse2(&tmp);
}

/**
 * rbdIntegralKahanPeekAddV1dSse2
 *
 * Add a value to a Kahan accumulator without mutating it with x86 SSE2 64bit
 *
 * Input:
 *      const struct rbdIntegralKahanAccV2dSse2 *acc
 *      __m128d val
 *
 * Output:
 *      None
 *
 * Description:
 *  This function adds a value to a Kahan accumulator using Kahan's method
 *  without updating the accumulator exploiting x86 SSE2 64bit
 *
 * Parameters:
 *      acc: Kahan summation accumulator
 *      val: value to be added
 *
 * Return (__m128d):
 *  The compensated accumulated sum
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("sse2") __m128d rbdIntegralKahanPeekAddV1dSse2(
        const struct rbdIntegralKahanAccV2dSse2 *acc,
        __m128d val)
{
    struct rbdIntegralKahanAccV2dSse2 tmp;

    /* Create a copy of the Kahan summation accumulator */
    tmp = *acc;
    /* Add the value to the temporary Kahan accumulator and finalize the result */
    rbdIntegralKahanAddV1dSse2(&tmp, val);
    return rbdIntegralKahanFinalizeV1dSse2(&tmp);
}

/**
 * rbdIntegralKahanHsumV2dSse2
 *
 * Horizontally merge lanes of a Kahan accumulator with x86 SSE2 128bit
 *
 * Input:
 *      const struct rbdIntegralKahanAccV2dSse2 *acc
 *
 * Output:
 *      None
 *
 * Description:
 *  This function performs the horizontal merge of all lanes of a vector Kahan accumulator
 *  exploiting x86 SSE2 128bit
 *
 * Parameters:
 *      acc: Kahan summation accumulator
 *
 * Return (__m128d):
 *  The horizontally merged accumulated sum
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("sse2") __m128d rbdIntegralKahanHsumV2dSse2(
        const struct rbdIntegralKahanAccV2dSse2 *acc)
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

    /* Merge Lane 1 sum into Lane 0 using Kahan summation */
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
 * rbdIntegralEvalForwardV1dSse2
 *
 * Evaluate product of forward factors at the current time instant with x86 SSE2 64bit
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
 *  exploiting x86 SSE2 64bit
 *
 * Parameters:
 *      config: RBD integral configuration
 *      time: current time instant
 *
 * Return (__m128d):
 *  The product of forward factors at the current time instant
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("sse2") __m128d rbdIntegralEvalForwardV1dSse2(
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
 * rbdIntegralEvalForwardBroadcastV2dSse2
 *
 * Evaluate product of forward factors at the current time instant with x86 SSE2 128bit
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
 *  exploiting x86 SSE2 128bit
 *
 * Parameters:
 *      config: RBD integral configuration
 *      time: current time instant
 *
 * Return (__m128d):
 *  The product of forward factors at the current time instant
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("sse2") __m128d rbdIntegralEvalForwardBroadcastV2dSse2(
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
 * rbdIntegralEvalForwardV2dSse2
 *
 * Evaluate product of forward factors at the time instants [time, time + 1] with x86 SSE2 128bit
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
 *  exploiting x86 SSE2 128bit
 *
 * Parameters:
 *      config: RBD integral configuration
 *      time: current time instants
 *
 * Return (__m128d):
 *  The product of forward factors at the current time instants
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("sse2") __m128d rbdIntegralEvalForwardV2dSse2(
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
 * rbdIntegralEvalConvolvedV1dSse2
 *
 * Evaluate product of convolved factors at the current shifted time instant (time - tau)
 * with x86 SSE2 64bit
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
 *  exploiting x86 SSE2 64bit
 *
 * Parameters:
 *      config: RBD integral configuration
 *      time: current time instant
 *      tau: current shift time instant
 *
 * Return (__m128d):
 *  The product of convolved factors at the current shifted time instant
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("sse2") __m128d rbdIntegralEvalConvolvedV1dSse2(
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
 * rbdIntegralEvalConvolvedPairV2dSse2
 *
 * Evaluate product of convolved factors for two consecutive target instants [time + 1, time] at shift tau
 * with x86 SSE2 128bit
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
 *  exploiting x86 SSE2 128bit.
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
static inline ALWAYS_INLINE FUNCTION_TARGET("sse2") __m128d rbdIntegralEvalConvolvedPairV2dSse2(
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
 * rbdIntegralEvalConvolvedTauV2dSse2
 *
 * Evaluate product of convolved factors for a single target instant time at [tau, tau + 1]
 * with x86 SSE2 128bit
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
 *  exploiting x86 SSE2 128bit.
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
static inline ALWAYS_INLINE FUNCTION_TARGET("sse2") __m128d rbdIntegralEvalConvolvedTauV2dSse2(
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
 * rbdIntegralPrepareV2dSse2
 *
 * Prepare a thread-safe read-only integral configuration before SMP execution with x86 SSE2 128bit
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
 *  reversed) into ws once in O(T) exploiting x86 SSE2 128bit
 *
 * Parameters:
 *      srcConfig: source RBD integral configuration
 *      ws: optional reusable scratch workspace
 *      prepared: prepared thread-safe RBD integral data structure
 *
 * Return (int):
 *  0 if the thread-safe integral configuration has been successfully created, -1 otherwise
 */
HIDDEN FUNCTION_TARGET("sse2") int rbdIntegralPrepareV2dSse2(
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
            if (rbdIntegralReduceForwardV2dSse2(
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
            if (rbdIntegralPrepareReversedV2dSse2(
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
 * rbdIntegralRangeV2dSse2
 *
 * Compute trapezoidal integral over the half-open time range
 * [data->rangeStart, data->rangeEnd) with x86 SSE2 128bit
 *
 * Input:
 *      struct rbdIntegralData *data
 *
 * Output:
 *      struct rbdIntegralData *data
 *
 * Description:
 *  This function computes the trapezoidal integral over the half-open
 *  time range [data->rangeStart, data->rangeEnd) exploiting x86 SSE2 128bit
 *
 * Parameters:
 *      data: RBD integral batch data structure
 *
 * Return (int):
 *  0 if the RBD Integral has been successfully computed, -1 otherwise
 */
HIDDEN FUNCTION_TARGET("sse2") int rbdIntegralRangeV2dSse2(struct rbdIntegralData *data)
{
    const struct rbdIntegralConfig *config;
    double *output;
    unsigned int rangeStart;
    unsigned int rangeEnd;
    struct rbdIntegralKahanAccV2dSse2 acc;
    unsigned char isLocal;
    unsigned int idxStart;
    unsigned int idxEnd;
    unsigned int idx;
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
        acc.sum = _mm_load1_pd(&data->carry.sum);
        acc.c = _mm_load1_pd(&data->carry.c);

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
            v2dCurr = _mm_mul_pd(rbdIntegralEvalForwardBroadcastV2dSse2(config, 0U), v2dHalfs);
            rbdIntegralKahanAddV2dSse2(&acc, v2dCurr);
            idx = 1U;
        }
        else {
            /* Resume directly from the accumulator */
            idx = idxStart;
        }

        v2dDeltaT = _mm_load1_pd(&config->deltaT);

        /* For each time instant to be processed (blocks of 2 time instants)... */
        while ((idx + V2D) <= idxEnd) {
            /* Load [f0, f1] */
            v2dCurr = rbdIntegralEvalForwardV2dSse2(config, idx);
            /* Compute trapezoidal deltas: [0.5*f0, f0+0.5*f1] */
            v2dHalf = _mm_mul_pd(v2dCurr, v2dHalfs);
            v2dShift = _mm_unpacklo_pd(v2dZeros, v2dCurr);
            v2dDelta = _mm_add_pd(v2dHalf, v2dShift);

            /* Compute and store [output[idx], output[idx+1]] */
            v2dOut = _mm_mul_pd(rbdIntegralKahanPeekAddV2dSse2(&acc, v2dDelta), v2dDeltaT);
            _mm_storeu_pd(&output[idx], v2dOut);

            /* Advance both lanes of running Kahan state by [f0+f1, f0+f1] */
            v2dPairSum = _mm_add_pd(v2dCurr, _mm_shuffle_pd(v2dCurr, v2dCurr, 1));
            rbdIntegralKahanAddV2dSse2(&acc, v2dPairSum);
            idx += V2D;
        }

        /* Is 1 time instant remaining? */
        if (idx < idxEnd) {
            /* Load f0 */
            v2dCurr = rbdIntegralEvalForwardV1dSse2(config, idx);
            /* Compute trapezoidal delta: 0.5*f0 */
            v2dHalf = _mm_mul_sd(v2dCurr, v2dHalfs);
            /* Compute and store output[idx] */
            v2dOut = _mm_mul_sd(rbdIntegralKahanPeekAddV1dSse2(&acc, v2dHalf), v2dDeltaT);
            _mm_store_sd(&output[idx], v2dOut);
            /* Update Kahan state adding f0 */
            rbdIntegralKahanAddV1dSse2(&acc, v2dCurr);
        }

        /* Store low lane back to scalar carry register */
        _mm_store_sd(&data->carry.sum, acc.sum);
        _mm_store_sd(&data->carry.c, acc.c);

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
        /* For each time instant to be processed (blocks of 2 time instants)... */
        while ((idx + V2D) <= rangeEnd) {
            /* Compute 2 consecutive equivalent-age integrals at once */
            _mm_storeu_pd(&output[idx], rbdIntegralStepAgeV2dSse2(config, idx));
            idx += V2D;
        }
        /* Is 1 time instant remaining? */
        if (idx < rangeEnd) {
            /* Compute remaining equivalent-age integral */
            _mm_store_sd(&output[idx], rbdIntegralStepAgeV1dSse2(config, idx));
        }
    }
    else {
        /* For each time instant to be processed (blocks of 2 time instants)... */
        while ((idx + V2D) <= rangeEnd) {
            /* Compute 2 consecutive convolution integrals at once */
            _mm_storeu_pd(&output[idx], rbdIntegralStepV2dSse2(config, idx));
            idx += V2D;
        }
        /* Is 1 time instant remaining? */
        if (idx < rangeEnd) {
            /* Compute remaining convolution integral */
            _mm_store_sd(&output[idx], rbdIntegralStepV1dSse2(config, idx));
        }
    }

    return 0;
}

/**
 * rbdIntegralApplyOffsetV2dSse2
 *
 * Add scaled carry prefix offset to an integral range with x86 SSE2 128bit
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
 *  exploiting x86 SSE2 128bit
 *
 * Parameters:
 *      data: RBD integral batch data structure
 *
 * Return (int):
 *  0 in case of successful computation, -1 otherwise
 */
HIDDEN FUNCTION_TARGET("sse2") int rbdIntegralApplyOffsetV2dSse2(const struct rbdIntegralData *data)
{
    const struct rbdIntegralConfig *config;
    double *output;
    unsigned int rangeStart;
    unsigned int rangeEnd;
    unsigned int idxStart;
    unsigned int idxEnd;
    unsigned int idx;
    __m128d v2dOffset;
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

    /* For each time instant to be processed (blocks of 2 time instants)... */
    idx = idxStart;
    while ((idx + V2D) <= idxEnd) {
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
 * rbdIntegralFftV2dSse2
 *
 * Compute trapezoidal integral through FFT convolution with x86 SSE2 128bit
 *
 * Input:
 *      const struct rbdIntegralData *data
 *
 * Output:
 *      None
 *
 * Description:
 *  This function computes the trapezoidal integral over the full time range
 *  [0, data->config->numTimes) through FFT convolution exploiting x86 SSE2 128bit
 *
 * Parameters:
 *      data: RBD integral batch data structure
 *
 * Return (int):
 *  0 in case of successful computation, -1 otherwise
 */
HIDDEN FUNCTION_TARGET("sse2") int rbdIntegralFftV2dSse2(const struct rbdIntegralData *data)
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
    __m128d v2dValF;
    __m128d v2dValG;
    __m128d v2dSumF;
    __m128d v2dSumG;
    __m128d v2dScaleF;
    __m128d v2dScaleG;
    __m128d v2dInvScaleF;
    __m128d v2dInvScaleG;
    __m128d v2dRe;
    __m128d v2dIm;
    __m128d v2dNegTol;
    __m128d v2dAnyBad;
    __m128d v2dOutScale;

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
        v2dValG = _mm_unpacklo_pd(_mm_mul_sd(_mm_load_sd(&g[numTimes - 1U]), v2dHalfs), _mm_load_sd(&g[0U]));
    }
    else {
        v2dValG = _mm_unpacklo_pd(_mm_mul_sd(_mm_load_sd(&g[0U]), v2dHalfs), _mm_load_sd(&g[numTimes - 1U]));
    }
    v2dSumG = _mm_mul_pd(v2dValG, v2dValG);

    if (f != NULL) {
        v2dValF = _mm_unpacklo_pd(_mm_mul_sd(_mm_load_sd(&f[0U]), v2dHalfs), _mm_load_sd(&f[numTimes - 1U]));
        v2dSumF = _mm_mul_pd(v2dValF, v2dValF);
        for (ii = 1U; (ii + V2D) <= (numTimes - 1U); ii += V2D) {
            v2dValF = _mm_loadu_pd(&f[ii]);
            v2dValG = _mm_loadu_pd(&g[ii]);
            v2dSumF = _mm_add_pd(v2dSumF, _mm_mul_pd(v2dValF, v2dValF));
            v2dSumG = _mm_add_pd(v2dSumG, _mm_mul_pd(v2dValG, v2dValG));
        }
        if (ii < (numTimes - 1U)) {
            v2dValF = _mm_load_sd(&f[ii]);
            v2dValG = _mm_load_sd(&g[ii]);
            v2dSumF = _mm_add_sd(v2dSumF, _mm_mul_sd(v2dValF, v2dValF));
            v2dSumG = _mm_add_sd(v2dSumG, _mm_mul_sd(v2dValG, v2dValG));
        }
        v2dSumF = _mm_add_pd(v2dSumF, _mm_shuffle_pd(v2dSumF, v2dSumF, 0x1));
    }
    else {
        v2dSumF = _mm_set1_pd(0.25 + (double)(numTimes - 1U));
        for (ii = 1U; (ii + V2D) <= (numTimes - 1U); ii += V2D) {
            v2dValG = _mm_loadu_pd(&g[ii]);
            v2dSumG = _mm_add_pd(v2dSumG, _mm_mul_pd(v2dValG, v2dValG));
        }
        if (ii < (numTimes - 1U)) {
            v2dValG = _mm_load_sd(&g[ii]);
            v2dSumG = _mm_add_sd(v2dSumG, _mm_mul_sd(v2dValG, v2dValG));
        }
    }
    v2dSumG = _mm_add_pd(v2dSumG, _mm_shuffle_pd(v2dSumG, v2dSumG, 0x1));

    /* Trivial zero-factor exit: skips buffer allocation, twiddles, and both FFTs */
    if ((_mm_cvtsd_f64(v2dSumF) == 0.0) || (_mm_cvtsd_f64(v2dSumG) == 0.0)) {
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
    v2dScaleF = _mm_sqrt_pd(v2dSumF);
    v2dScaleG = _mm_sqrt_pd(v2dSumG);
    v2dInvScaleF = _mm_div_pd(v2dOnes, v2dScaleF);
    v2dInvScaleG = _mm_div_pd(v2dOnes, v2dScaleG);
    if (isRev != 0U) {
        if (f != NULL) {
            _mm_store_sd(&buf.re[0U], _mm_mul_sd(_mm_mul_sd(_mm_load_sd(&f[0U]), v2dHalfs), v2dInvScaleF));
            _mm_store_sd(&buf.im[0U], _mm_mul_sd(_mm_mul_sd(_mm_load_sd(&g[numTimes - 1U]), v2dHalfs), v2dInvScaleG));
            for (ii = 1U; (ii + V2D) <= numTimes; ii += V2D) {
                v2dValG = _mm_loadu_pd(&g[numTimes - 2U - ii]);
                v2dValG = _mm_shuffle_pd(v2dValG, v2dValG, 0x1);
                _mm_storeu_pd(&buf.re[ii], _mm_mul_pd(_mm_loadu_pd(&f[ii]), v2dInvScaleF));
                _mm_storeu_pd(&buf.im[ii], _mm_mul_pd(v2dValG, v2dInvScaleG));
            }
            if (ii < numTimes) {
                _mm_store_sd(&buf.re[ii], _mm_mul_sd(_mm_load_sd(&f[ii]), v2dInvScaleF));
                _mm_store_sd(&buf.im[ii], _mm_mul_sd(_mm_load_sd(&g[numTimes - 1U - ii]), v2dInvScaleG));
            }
        }
        else {
            _mm_store_sd(&buf.re[0U], _mm_mul_sd(v2dHalfs, v2dInvScaleF));
            _mm_store_sd(&buf.im[0U], _mm_mul_sd(_mm_mul_sd(_mm_load_sd(&g[numTimes - 1U]), v2dHalfs), v2dInvScaleG));
            for (ii = 1U; (ii + V2D) <= numTimes; ii += V2D) {
                v2dValG = _mm_loadu_pd(&g[numTimes - 2U - ii]);
                v2dValG = _mm_shuffle_pd(v2dValG, v2dValG, 0x1);
                _mm_storeu_pd(&buf.re[ii], v2dInvScaleF);
                _mm_storeu_pd(&buf.im[ii], _mm_mul_pd(v2dValG, v2dInvScaleG));
            }
            if (ii < numTimes) {
                _mm_store_sd(&buf.re[ii], v2dInvScaleF);
                _mm_store_sd(&buf.im[ii], _mm_mul_sd(_mm_load_sd(&g[numTimes - 1U - ii]), v2dInvScaleG));
            }
        }
    }
    else {
        if (f != NULL) {
            _mm_store_sd(&buf.re[0U], _mm_mul_sd(_mm_mul_sd(_mm_load_sd(&f[0U]), v2dHalfs), v2dInvScaleF));
            _mm_store_sd(&buf.im[0U], _mm_mul_sd(_mm_mul_sd(_mm_load_sd(&g[0U]), v2dHalfs), v2dInvScaleG));
            for (ii = 1U; (ii + V2D) <= numTimes; ii += V2D) {
                _mm_storeu_pd(&buf.re[ii], _mm_mul_pd(_mm_loadu_pd(&f[ii]), v2dInvScaleF));
                _mm_storeu_pd(&buf.im[ii], _mm_mul_pd(_mm_loadu_pd(&g[ii]), v2dInvScaleG));
            }
            if (ii < numTimes) {
                _mm_store_sd(&buf.re[ii], _mm_mul_sd(_mm_load_sd(&f[ii]), v2dInvScaleF));
                _mm_store_sd(&buf.im[ii], _mm_mul_sd(_mm_load_sd(&g[ii]), v2dInvScaleG));
            }
        }
        else {
            _mm_store_sd(&buf.re[0U], _mm_mul_sd(v2dHalfs, v2dInvScaleF));
            _mm_store_sd(&buf.im[0U], _mm_mul_sd(_mm_mul_sd(_mm_load_sd(&g[0U]), v2dHalfs), v2dInvScaleG));
            for (ii = 1U; (ii + V2D) <= numTimes; ii += V2D) {
                _mm_storeu_pd(&buf.re[ii], v2dInvScaleF);
                _mm_storeu_pd(&buf.im[ii], _mm_mul_pd(_mm_loadu_pd(&g[ii]), v2dInvScaleG));
            }
            if (ii < numTimes) {
                _mm_store_sd(&buf.re[ii], v2dInvScaleF);
                _mm_store_sd(&buf.im[ii], _mm_mul_sd(_mm_load_sd(&g[ii]), v2dInvScaleG));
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

    /* Pointwise square: $Z^2$ (numSamples >= 2 is always a multiple of V2D) */
    for (ii = 0U; ii < numSamples; ii += V2D) {
        v2dRe = _mm_loadu_pd(&buf.re[ii]);
        v2dIm = _mm_loadu_pd(&buf.im[ii]);
        _mm_storeu_pd(&buf.re[ii], _mm_sub_pd(_mm_mul_pd(v2dRe, v2dRe), _mm_mul_pd(v2dIm, v2dIm)));
        _mm_storeu_pd(&buf.im[ii], _mm_mul_pd(v2dTwos, _mm_mul_pd(v2dRe, v2dIm)));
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
    v2dNegTol = _mm_set1_pd(-128.0 * DBL_EPSILON * (double)log2NumSamples);
    v2dAnyBad = v2dZeros;
    for (ii = 1U; (ii + V2D) <= numTimes; ii += V2D) {
        v2dAnyBad = _mm_or_pd(v2dAnyBad, _mm_cmplt_pd(_mm_loadu_pd(&buf.im[ii]), v2dNegTol));
    }
    if (ii < numTimes) {
        v2dAnyBad = _mm_or_pd(v2dAnyBad, _mm_cmplt_sd(_mm_load_sd(&buf.im[ii]), v2dNegTol));
    }
    if (_mm_movemask_pd(v2dAnyBad) != 0) {
        free(buf.re);
        free(buf.im);
        free(tw.re);
        free(tw.im);
        return -1;
    }

    /* Extract causal linear convolution with trapezoidal scaling */
    v2dOutScale = _mm_set1_pd(0.5 * data->config->deltaT);
    v2dOutScale = _mm_mul_pd(v2dOutScale, _mm_mul_pd(v2dScaleF, v2dScaleG));
    out[0U] = 0.0;
    for (ii = 1U; (ii + V2D) <= numTimes; ii += V2D) {
        _mm_storeu_pd(&out[ii], _mm_max_pd(_mm_mul_pd(v2dOutScale, _mm_loadu_pd(&buf.im[ii])), v2dZeros));
    }
    if (ii < numTimes) {
        _mm_store_sd(&out[ii], _mm_max_sd(_mm_mul_sd(v2dOutScale, _mm_load_sd(&buf.im[ii])), v2dZeros));
    }

    free(buf.re);
    free(buf.im);
    free(tw.re);
    free(tw.im);
    return 0;
}


/**
 * rbdIntegralReduceForwardV2dSse2
 *
 * Pre-multiply M forward factors into a single array in O(T * M) with x86 SSE2 128bit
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
 *  exploiting x86 SSE2 128bit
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
static FUNCTION_TARGET("sse2") int rbdIntegralReduceForwardV2dSse2(
        const double * const *factors,
        unsigned int numFactors,
        unsigned int numTimes,
        double *output)
{
    unsigned int idx;
    unsigned int ii;
    __m128d v2dProd;

    /* Early exit if a single forward factor is provided */
    if (numFactors == 1U) {
        RBD_MEMCPY(output, factors[0], sizeof(double) * numTimes);
        return 0;
    }

    /* For each time instant to be processed (blocks of 2 time instants)... */
    idx = 0U;
    while ((idx + V2D) <= numTimes) {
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
 * rbdIntegralPrepareReversedV2dSse2
 *
 * Pre-multiply K convolved factors and optionally flip them into reversed order with x86 SSE2 128bit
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
 *  exploiting x86 SSE2 128bit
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
static FUNCTION_TARGET("sse2") int rbdIntegralPrepareReversedV2dSse2(
        const double * const *factors,
        unsigned int numFactors,
        unsigned int numTimes,
        unsigned char alreadyReversed,
        double *output)
{
    unsigned int idx;
    unsigned int ii;
    __m128d v2dProd;

    /* Are convolved factors already reversed? */
    if (alreadyReversed != 0U) {
        /* Reuse forward reduction directly */
        return rbdIntegralReduceForwardV2dSse2(factors, numFactors, numTimes, output);
    }

    /* For each time instant to be processed (blocks of 2 time instants)... */
    idx = 0U;
    while ((idx + V2D) <= numTimes) {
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
 * rbdIntegralStepV2dSse2
 *
 * Compute trapezoidal integral at two consecutive time instants with x86 SSE2 128bit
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
 *  using internal Kahan compensated summation exploiting x86 SSE2 128bit
 *
 * Parameters:
 *      config: RBD integral configuration
 *      time: current time instant
 *
 * Return (__m128d):
 *  Computed integral values
 */
static FUNCTION_TARGET("sse2") __m128d rbdIntegralStepV2dSse2(
        const struct rbdIntegralConfig *config,
        unsigned int time)
{
    struct rbdIntegralKahanAccV2dSse2 acc;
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
    rbdIntegralKahanInitV2dSse2(&acc);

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
            rbdIntegralKahanAddV2dSse2(&acc, v2dBlk);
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
            rbdIntegralKahanAddV2dSse2(&acc, v2dBlk);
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
        rbdIntegralKahanAddV2dSse2(&acc, v2dBlk);
    }
    else {
        /* For each common internal time instant \tau... */
        for (tau = 1U; tau < time; ++tau) {
            /* Compute [\prod_{i=0}^{M-1}{f_i(\tau)}, \prod_{i=0}^{M-1}{f_i(\tau)}] */
            v2dFwd = rbdIntegralEvalForwardBroadcastV2dSse2(config, tau);
            /* Compute [\prod_{j=0}^{K-1}{h_j(t+1-\tau)}, \prod_{j=0}^{K-1}{h_j(t-\tau)}] */
            v2dConv = rbdIntegralEvalConvolvedPairV2dSse2(config, time, tau);
            /* Accumulate the product of products using Kahan summation */
            rbdIntegralKahanAddV2dSse2(&acc, _mm_mul_pd(v2dFwd, v2dConv));
        }

        /* Left boundary node: tau = 0, weight is 0.5 for both lanes */
        /* Compute [0.5 \cdot \prod_{i=0}^{M-1}{f_i(0)}, 0.5 \cdot \prod_{i=0}^{M-1}{f_i(0)}] */
        v2dFwd = _mm_mul_pd(rbdIntegralEvalForwardBroadcastV2dSse2(config, 0U), v2dHalfs);
        /* Compute [\prod_{j=0}^{K-1}{h_j(t+1)}, \prod_{j=0}^{K-1}{h_j(t)}] */
        v2dConv = rbdIntegralEvalConvolvedPairV2dSse2(config, time, 0U);
        /* Accumulate the product of products using Kahan summation */
        rbdIntegralKahanAddV2dSse2(&acc, _mm_mul_pd(v2dFwd, v2dConv));

        /* Extra internal node for Lane 0 (I(t + 1)) at tau = t: F(t) * G(1), weight 1.0 */
        /* Compute \prod_{i=0}^{M-1}{f_i(t)} */
        v2dFwd = rbdIntegralEvalForwardV1dSse2(config, time);
        /* Compute \prod_{j=0}^{K-1}{h_j(1)} */
        v2dConv = rbdIntegralEvalConvolvedV1dSse2(config, time + 1U, time);
        /* Accumulate the product of products using Kahan summation */
        rbdIntegralKahanAddV1dSse2(&acc, _mm_mul_sd(v2dFwd, v2dConv));

        /* Right boundary node: Lane 0 = 0.5 * F(t + 1) * G(0), Lane 1 = 0.5 * F(t) * G(0) */
        /* Compute [\prod_{i=0}^{M-1}{f_i(t+1)}, \prod_{i=0}^{M-1}{f_i(t)}] */
        v2dFwd = rbdIntegralEvalForwardV2dSse2(config, time);
        v2dFwd = _mm_shuffle_pd(v2dFwd, v2dFwd, 1);
        /* Compute [0.5 \cdot \prod_{j=0}^{K-1}{h_j(0)}, 0.5 \cdot \prod_{j=0}^{K-1}{h_j(0)}] */
        v2dConv = _mm_mul_sd(rbdIntegralEvalConvolvedV1dSse2(config, time, time), v2dHalfs);
        v2dConv = _mm_unpacklo_pd(v2dConv, v2dConv);
        /* Accumulate the product of products using Kahan summation */
        rbdIntegralKahanAddV2dSse2(&acc, _mm_mul_pd(v2dFwd, v2dConv));
    }

    /* Finalize, scale by deltaT, and swap lanes to return [I(t), I(t+1)] */
    v2dRes = _mm_mul_pd(rbdIntegralKahanFinalizeV2dSse2(&acc), _mm_load1_pd(&config->deltaT));
    return _mm_shuffle_pd(v2dRes, v2dRes, 1);
}

/**
 * rbdIntegralStepV1dSse2
 *
 * Compute trapezoidal integral at a time instant with x86 SSE2 64bit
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
 *  using internal Kahan compensated summation exploiting x86 SSE2 64bit
 *
 * Parameters:
 *      config: RBD integral configuration
 *      time: current time instant
 *
 * Return (__m128d):
 *  Computed integral value
 */
static FUNCTION_TARGET("sse2") __m128d rbdIntegralStepV1dSse2(
        const struct rbdIntegralConfig *config,
        unsigned int time)
{
    struct rbdIntegralKahanAccV2dSse2 acc;
    unsigned int tau;
    unsigned int base;
    unsigned int ii;
    const double *fwd;
    const double *conv;
    __m128d v2dFwd;
    __m128d v2dConv;
    __m128d v2dBlk;
    __m128d v2dBound;
    __m128d v1dLeft;
    __m128d v1dRight;

    /* Initialize the Kahan summation accumulator */
    rbdIntegralKahanInitV2dSse2(&acc);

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
        while ((tau + (RBD_INTEGRAL_KAHAN_BLOCK * V2D)) <= time) {
            /* Initialize Blocked Kahan value */
            v2dBlk = v2dZeros;
            /* For each time instants inside the current Kahan Block (blocks of 2 time instants)... */
            for (ii = 0U; ii < (RBD_INTEGRAL_KAHAN_BLOCK * V2D); ii += V2D) {
                /* Retrieve the forward and convolved factors */
                v2dFwd = _mm_loadu_pd(&fwd[tau + ii]);
                v2dConv = _mm_loadu_pd(&conv[base + tau + ii]);
                /* Accumulate the product of forward and convolved factors */
                v2dBlk = _mm_add_pd(v2dBlk, _mm_mul_pd(v2dFwd, v2dConv));
            }
            /* Add the block accumulation to the Blocked Kahan accumulator */
            rbdIntegralKahanAddV2dSse2(&acc, v2dBlk);
            tau += (RBD_INTEGRAL_KAHAN_BLOCK * V2D);
        }

        /* Is at least 1 time instant remaining? */
        if (tau < time) {
            /* Initialize Blocked Kahan value */
            v2dBlk = v2dZeros;
            /* For each time instants inside the current Kahan Block (blocks of 2 time instants)... */
            while ((tau + V2D) <= time) {
                /* Retrieve the forward and convolved factors */
                v2dFwd = _mm_loadu_pd(&fwd[tau]);
                v2dConv = _mm_loadu_pd(&conv[base + tau]);
                /* Accumulate the product of forward and convolved factors */
                v2dBlk = _mm_add_pd(v2dBlk, _mm_mul_pd(v2dFwd, v2dConv));
                tau += V2D;
            }
            /* Is 1 time instant remaining? */
            if (tau < time) {
                /* Retrieve the forward and convolved factors */
                v2dFwd = _mm_load_sd(&fwd[tau]);
                v2dConv = _mm_load_sd(&conv[base + tau]);
                /* Accumulate the product of forward and convolved factors */
                v2dBlk = _mm_add_sd(v2dBlk, _mm_mul_sd(v2dFwd, v2dConv));
            }
            /* Add the block accumulation to the Blocked Kahan accumulator */
            rbdIntegralKahanAddV2dSse2(&acc, v2dBlk);
        }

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
        rbdIntegralKahanAddV2dSse2(&acc, _mm_mul_pd(v2dBound, v2dHalfs));
    }
    else {
        /* For each internal time instant to be processed (blocks of 2 time instants)... */
        while ((tau + V2D) <= time) {
            /* Compute [\prod_{i=0}^{M-1}{f_i(\tau)}, \prod_{i=0}^{M-1}{f_i(\tau+1)}] */
            v2dFwd = rbdIntegralEvalForwardV2dSse2(config, tau);
            /* Compute [\prod_{j=0}^{K-1}{h_j(t-\tau)}, \prod_{j=0}^{K-1}{h_j(t-\tau-1)}] */
            v2dConv = rbdIntegralEvalConvolvedTauV2dSse2(config, time, tau);
            /* Accumulate the product of products using Kahan summation */
            rbdIntegralKahanAddV2dSse2(&acc, _mm_mul_pd(v2dFwd, v2dConv));
            tau += V2D;
        }

        /* Is 1 time instant remaining? */
        if (tau < time) {
            /* Compute \prod_{i=0}^{M-1}{f_i(\tau)} */
            v2dFwd = rbdIntegralEvalForwardV1dSse2(config, tau);
            /* Compute \prod_{j=0}^{K-1}{h_j(t-\tau)} */
            v2dConv = rbdIntegralEvalConvolvedV1dSse2(config, time, tau);
            /* Accumulate the product of products using Kahan summation */
            rbdIntegralKahanAddV1dSse2(&acc, _mm_mul_sd(v2dFwd, v2dConv));
        }

        /* External boundary nodes: Lane 0 = 0.5 * F(0) * G(t), Lane 1 = 0.5 * F(t) * G(0) */
        /* Compute \prod_{i=0}^{M-1}{f_i(0)} */
        v2dFwd = rbdIntegralEvalForwardV1dSse2(config, 0U);
        /* Compute \prod_{j=0}^{K-1}{h_j(t)} */
        v2dConv = rbdIntegralEvalConvolvedV1dSse2(config, time, 0U);
        /* Multiply the two products */
        v1dLeft = _mm_mul_sd(v2dFwd, v2dConv);
        /* Compute \prod_{i=0}^{M-1}{f_i(t)} */
        v2dFwd = rbdIntegralEvalForwardV1dSse2(config, time);
        /* Compute \prod_{j=0}^{K-1}{h_j(0)} */
        v2dConv = rbdIntegralEvalConvolvedV1dSse2(config, time, time);
        /* Multiply the two products */
        v1dRight = _mm_mul_sd(v2dFwd, v2dConv);
        /* Multiply the two boundary nodes for the weight 0.5 and accumulate using Kahan summation */
        v2dBound = _mm_mul_pd(_mm_unpacklo_pd(v1dLeft, v1dRight), v2dHalfs);
        rbdIntegralKahanAddV2dSse2(&acc, v2dBound);
    }

    /* Horizontal compensated sum and scale by deltaT */
    return _mm_mul_sd(rbdIntegralKahanHsumV2dSse2(&acc), _mm_load_sd(&config->deltaT));
}

/**
 * rbdIntegralStepAgeV2dSse2
 *
 * Compute trapezoidal integral with equivalent-age offset and linear interpolation
 * at 2 consecutive time instants [time, time + 1] with x86 SSE2 128bit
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
 *  and internal Kahan compensated summation exploiting x86 SSE2 128bit
 *
 * Parameters:
 *      config: RBD integral configuration (with RBD_INTEGRAL_FLAG_EQUIVALENT_AGE set)
 *      time: base time instant (must be >= 1)
 *
 * Return (__m128d):
 *  Computed integral values [I(time), I(time + 1)]
 */
static FUNCTION_TARGET("sse2") __m128d rbdIntegralStepAgeV2dSse2(
        const struct rbdIntegralConfig *config,
        unsigned int time)
{
    struct rbdIntegralKahanAccV2dSse2 acc;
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
    rbdIntegralKahanInitV2dSse2(&acc);

    conv = config->convolvedFactors[0];
    ageOffsets = config->ageOffsets;
    ageFracs = config->ageFracs;

    /* Fast path: single (or pre-reduced) forward factor with Blocked Kahan */
    if (config->numForward == 1U) {
        fwd = config->forwardFactors[0];

        /* Perform Blocked Kahan accumulation over common internal nodes tau in [1 .. time - 1] */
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
            rbdIntegralKahanAddV2dSse2(&acc, v2dBlk);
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
            rbdIntegralKahanAddV2dSse2(&acc, v2dBlk);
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

        /* Scale external nodes by trapezoidal weight 0.5 */
        v2dBlk = _mm_mul_pd(v2dBlk, v2dHalfs);

        /* Extra internal node for Lane 1 (I(time + 1)) at tau = time: weight 1.0 */
        v2dC0 = _mm_load_sd(&conv[cIdx0 + 1U]);
        v2dC1 = _mm_load_sd(&conv[cIdx0 + 2U]);
        v2dEps = _mm_load_sd(&ageFracs[time]);
        v2dConv = _mm_add_sd(v2dC0, _mm_mul_sd(v2dEps, _mm_sub_sd(v2dC1, v2dC0)));
        v2dFwd = _mm_load_sd(&fwd[time]);
        v2dBlk = _mm_add_pd(v2dBlk, _mm_unpacklo_pd(v2dZeros, _mm_mul_sd(v2dFwd, v2dConv)));

        rbdIntegralKahanAddV2dSse2(&acc, v2dBlk);
    }
    else {
        /* Generic fallback for M == 0 or unreduced M > 1 */
        for (tau = 1U; tau < time; ++tau) {
            cIdx = (size_t)(time - tau) + (size_t)ageOffsets[tau];
            v2dFwd = rbdIntegralEvalForwardBroadcastV2dSse2(config, tau);
            v2dC0 = _mm_loadu_pd(&conv[cIdx]);
            v2dC1 = _mm_loadu_pd(&conv[cIdx + 1U]);
            v2dEps = _mm_load1_pd(&ageFracs[tau]);
            v2dConv = _mm_add_pd(v2dC0, _mm_mul_pd(v2dEps, _mm_sub_pd(v2dC1, v2dC0)));
            rbdIntegralKahanAddV2dSse2(&acc, _mm_mul_pd(v2dFwd, v2dConv));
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
        v2dFwd = _mm_mul_pd(rbdIntegralEvalForwardBroadcastV2dSse2(config, 0U), v2dHalfs);
        rbdIntegralKahanAddV2dSse2(&acc, _mm_mul_pd(v2dFwd, v2dConv));

        /* Right boundary node: Lane 0 at tau = time, Lane 1 at tau = time + 1 */
        cIdx0 = (size_t)ageOffsets[time];
        cIdx1 = (size_t)ageOffsets[time + 1U];
        v2dC0 = _mm_set_pd(conv[cIdx1], conv[cIdx0]);
        v2dC1 = _mm_set_pd(conv[cIdx1 + 1U], conv[cIdx0 + 1U]);
        v2dEps = _mm_loadu_pd(&ageFracs[time]);
        v2dConv = _mm_add_pd(v2dC0, _mm_mul_pd(v2dEps, _mm_sub_pd(v2dC1, v2dC0)));
        v2dFwd = _mm_mul_pd(rbdIntegralEvalForwardV2dSse2(config, time), v2dHalfs);
        rbdIntegralKahanAddV2dSse2(&acc, _mm_mul_pd(v2dFwd, v2dConv));

        /* Extra internal node for Lane 1 (I(time + 1)) at tau = time */
        v2dC0 = _mm_load_sd(&conv[cIdx0 + 1U]);
        v2dC1 = _mm_load_sd(&conv[cIdx0 + 2U]);
        v2dEps = _mm_load_sd(&ageFracs[time]);
        v2dConv = _mm_add_sd(v2dC0, _mm_mul_sd(v2dEps, _mm_sub_sd(v2dC1, v2dC0)));
        v2dFwd = rbdIntegralEvalForwardV1dSse2(config, time);
        rbdIntegralKahanAddV2dSse2(&acc, _mm_unpacklo_pd(v2dZeros, _mm_mul_sd(v2dFwd, v2dConv)));
    }

    /* Finalize and scale by deltaT: lanes are already [I(time), I(time + 1)] */
    return _mm_mul_pd(rbdIntegralKahanFinalizeV2dSse2(&acc), _mm_load1_pd(&config->deltaT));
}

/**
 * rbdIntegralStepAgeV1dSse2
 *
 * Compute trapezoidal integral with equivalent-age offset and linear interpolation
 * at a single time instant with x86 SSE2 128bit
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
 *  exploiting x86 SSE2 128bit (2 tau nodes in parallel + horizontal compensated reduction)
 *
 * Parameters:
 *      config: RBD integral configuration (with RBD_INTEGRAL_FLAG_EQUIVALENT_AGE set)
 *      time: current time instant (must be >= 1)
 *
 * Return (__m128d):
 *  Computed integral value in low lane
 */
static FUNCTION_TARGET("sse2") __m128d rbdIntegralStepAgeV1dSse2(
        const struct rbdIntegralConfig *config,
        unsigned int time)
{
    struct rbdIntegralKahanAccV2dSse2 acc;
    unsigned int tau;
    unsigned int ii;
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
    __m128d v2dBound;
    __m128d v1dLeft;
    __m128d v1dRight;

    /* Initialize the Kahan summation accumulator */
    rbdIntegralKahanInitV2dSse2(&acc);

    conv = config->convolvedFactors[0];
    ageOffsets = config->ageOffsets;
    ageFracs = config->ageFracs;

    tau = 1U;

    /* Fast path: single (or pre-reduced) forward factor with Blocked Kahan */
    if (config->numForward == 1U) {
        fwd = config->forwardFactors[0];

        /* For each internal time instant inside a full Kahan Block... */
        while ((tau + (RBD_INTEGRAL_KAHAN_BLOCK * V2D)) <= time) {
            v2dBlk = v2dZeros;
            for (ii = 0U; ii < (RBD_INTEGRAL_KAHAN_BLOCK * V2D); ii += V2D) {
                cIdx0 = (size_t)(time - (tau + ii)) + (size_t)ageOffsets[tau + ii];
                cIdx1 = (size_t)(time - (tau + ii + 1U)) + (size_t)ageOffsets[tau + ii + 1U];
                v2dFwd = _mm_loadu_pd(&fwd[tau + ii]);
                v2dC0 = _mm_set_pd(conv[cIdx1], conv[cIdx0]);
                v2dC1 = _mm_set_pd(conv[cIdx1 + 1U], conv[cIdx0 + 1U]);
                v2dEps = _mm_loadu_pd(&ageFracs[tau + ii]);
                v2dConv = _mm_add_pd(v2dC0, _mm_mul_pd(v2dEps, _mm_sub_pd(v2dC1, v2dC0)));
                v2dBlk = _mm_add_pd(v2dBlk, _mm_mul_pd(v2dFwd, v2dConv));
            }
            rbdIntegralKahanAddV2dSse2(&acc, v2dBlk);
            tau += (RBD_INTEGRAL_KAHAN_BLOCK * V2D);
        }

        /* Is at least 1 internal time instant remaining? */
        if (tau < time) {
            v2dBlk = v2dZeros;
            while ((tau + V2D) <= time) {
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
            rbdIntegralKahanAddV2dSse2(&acc, v2dBlk);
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
        rbdIntegralKahanAddV2dSse2(&acc, _mm_mul_pd(v2dBound, v2dHalfs));
    }
    else {
        /* Generic fallback for M == 0 or unreduced M > 1 */
        while ((tau + V2D) <= time) {
            cIdx0 = (size_t)(time - tau) + (size_t)ageOffsets[tau];
            cIdx1 = (size_t)(time - (tau + 1U)) + (size_t)ageOffsets[tau + 1U];
            v2dFwd = rbdIntegralEvalForwardV2dSse2(config, tau);
            v2dC0 = _mm_set_pd(conv[cIdx1], conv[cIdx0]);
            v2dC1 = _mm_set_pd(conv[cIdx1 + 1U], conv[cIdx0 + 1U]);
            v2dEps = _mm_loadu_pd(&ageFracs[tau]);
            v2dConv = _mm_add_pd(v2dC0, _mm_mul_pd(v2dEps, _mm_sub_pd(v2dC1, v2dC0)));
            rbdIntegralKahanAddV2dSse2(&acc, _mm_mul_pd(v2dFwd, v2dConv));
            tau += V2D;
        }
        if (tau < time) {
            cIdx0 = (size_t)(time - tau) + (size_t)ageOffsets[tau];
            v2dFwd = rbdIntegralEvalForwardV1dSse2(config, tau);
            v2dC0 = _mm_load_sd(&conv[cIdx0]);
            v2dC1 = _mm_load_sd(&conv[cIdx0 + 1U]);
            v2dEps = _mm_load_sd(&ageFracs[tau]);
            v2dConv = _mm_add_sd(v2dC0, _mm_mul_sd(v2dEps, _mm_sub_sd(v2dC1, v2dC0)));
            rbdIntegralKahanAddV1dSse2(&acc, _mm_mul_sd(v2dFwd, v2dConv));
        }

        /* External boundary nodes: Lane 0 = tau = 0, Lane 1 = tau = time, weight 0.5 */
        cIdx0 = (size_t)time + (size_t)ageOffsets[0];
        v1dLeft = _mm_load_sd(&conv[cIdx0]);
        if (ageFracs[0] != 0.0) {
            v1dLeft = _mm_add_sd(v1dLeft, _mm_mul_sd(_mm_load_sd(&ageFracs[0]), _mm_sub_sd(_mm_load_sd(&conv[cIdx0 + 1U]), v1dLeft)));
        }
        v1dLeft = _mm_mul_sd(rbdIntegralEvalForwardV1dSse2(config, 0U), v1dLeft);

        cIdx1 = (size_t)ageOffsets[time];
        v1dRight = _mm_load_sd(&conv[cIdx1]);
        v1dRight = _mm_add_sd(v1dRight, _mm_mul_sd(_mm_load_sd(&ageFracs[time]), _mm_sub_sd(_mm_load_sd(&conv[cIdx1 + 1U]), v1dRight)));
        v1dRight = _mm_mul_sd(rbdIntegralEvalForwardV1dSse2(config, time), v1dRight);

        v2dBound = _mm_mul_pd(_mm_unpacklo_pd(v1dLeft, v1dRight), v2dHalfs);
        rbdIntegralKahanAddV2dSse2(&acc, v2dBound);
    }

    /* Horizontal compensated sum and scale by deltaT */
    return _mm_mul_sd(rbdIntegralKahanHsumV2dSse2(&acc), _mm_load_sd(&config->deltaT));
}


#endif /* (defined(ARCH_X86) || defined(ARCH_AMD64)) && (CPU_ENABLE_SIMD != 0) */
