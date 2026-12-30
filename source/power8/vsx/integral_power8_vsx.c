/*
 *  Component: integral_power8_vsx.c
 *  Compute integral for RBD management - Optimized using POWER8 VSX instruction set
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
#include "../integral_power8.h"
#include "../../fft.h"


/**
 * Vector of Kahan compensated accumulator for POWER8 VSX 128bit
 */
struct rbdIntegralKahanAccV2dVsx
{
    double64x2 sum;                         /* Accumulated compensated sum */
    double64x2 c;                           /* Kahan compensation error term */
};


static int rbdIntegralReduceForwardV2dVsx(const double * const *factors, unsigned int numFactors, unsigned int numTimes, double *output);
static int rbdIntegralPrepareReversedV2dVsx(const double * const *factors, unsigned int numFactors, unsigned int numTimes, unsigned char alreadyReversed, double *output);
static double64x2 rbdIntegralStepV2dVsx(const struct rbdIntegralConfig *config, unsigned int time);
static double64x2 rbdIntegralStepV1dVsx(const struct rbdIntegralConfig *config, unsigned int time);
static double64x2 rbdIntegralStepAgeV2dVsx(const struct rbdIntegralConfig *config, unsigned int time);
static double64x2 rbdIntegralStepAgeV1dVsx(const struct rbdIntegralConfig *config, unsigned int time);


/**
 * rbdIntegralKahanInitV2dVsx
 *
 * Initialize internal Kahan summation accumulator with POWER8 VSX 128bit
 *
 * Input:
 *      None
 *
 * Output:
 *      struct rbdIntegralKahanAccV2dVsx *acc
 *
 * Description:
 *  This function initializes the internal Kahan summation accumulator
 *  exploiting POWER8 VSX 128bit
 *
 * Parameters:
 *      acc: Kahan summation accumulator to be initialized
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("vsx") void rbdIntegralKahanInitV2dVsx(
        struct rbdIntegralKahanAccV2dVsx *acc)
{
    /* Initialize the Kahan summation accumulator */
    acc->sum = v2dZeros;
    acc->c = v2dZeros;
}

/**
 * rbdIntegralKahanAddV2dVsx
 *
 * Accumulate a value using Kahan's method with POWER8 VSX 128bit
 *
 * Input:
 *      struct rbdIntegralKahanAccV2dVsx *acc
 *      double64x2 val
 *
 * Output:
 *      struct rbdIntegralKahanAccV2dVsx *acc
 *
 * Description:
 *  This function accumulates a value using Kahan's method
 *  exploiting POWER8 VSX 128bit
 *
 * Parameters:
 *      acc: Kahan summation accumulator
 *      val: value to be added
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("vsx") void rbdIntegralKahanAddV2dVsx(
        struct rbdIntegralKahanAccV2dVsx *acc,
        double64x2 val)
{
    double64x2 v2dY;
    double64x2 v2dTSum;

    /* Accumulate the value using Kahan's method */
    v2dY = vec_sub(val, acc->c);
    v2dTSum = vec_add(acc->sum, v2dY);
    acc->c = vec_sub(vec_sub(v2dTSum, acc->sum), v2dY);
    acc->sum = v2dTSum;
}

/**
 * rbdIntegralKahanAddMulV2dVsx
 *
 * Accumulate a product of two values using Kahan's method with POWER8 VSX 128bit
 *
 * Input:
 *      struct rbdIntegralKahanAccV2dVsx *acc
 *      double64x2 valA
 *      double64x2 valB
 *
 * Output:
 *      struct rbdIntegralKahanAccV2dVsx *acc
 *
 * Description:
 *  This function accumulates the product (valA * valB) using Kahan's method
 *  with fused multiply-subtract exploiting POWER8 VSX 128bit
 *
 * Parameters:
 *      acc: Kahan summation accumulator
 *      valA: first factor to be multiplied
 *      valB: second factor to be multiplied
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("vsx") void rbdIntegralKahanAddMulV2dVsx(
        struct rbdIntegralKahanAccV2dVsx *acc,
        double64x2 valA,
        double64x2 valB)
{
    double64x2 v2dY;
    double64x2 v2dTSum;

    /* Accumulate the product (valA * valB) using Kahan's method */
    v2dY = vec_msub(valA, valB, acc->c);
    v2dTSum = vec_add(acc->sum, v2dY);
    acc->c = vec_sub(vec_sub(v2dTSum, acc->sum), v2dY);
    acc->sum = v2dTSum;
}

/**
 * rbdIntegralKahanFinalizeV2dVsx
 *
 * Finalize the compensated accumulated sum using Kahan's method with POWER8 VSX 128bit
 *
 * Input:
 *      const struct rbdIntegralKahanAccV2dVsx *acc
 *
 * Output:
 *      None
 *
 * Description:
 *  This function finalizes the computation of the compensated accumulated sum
 *  exploiting POWER8 VSX 128bit
 *
 * Parameters:
 *      acc: Kahan summation accumulator
 *
 * Return (double64x2):
 *  The compensated accumulated sum
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("vsx") double64x2 rbdIntegralKahanFinalizeV2dVsx(
        const struct rbdIntegralKahanAccV2dVsx *acc)
{
    /* Return the accumulated sum compensated using Kahan's method */
    return vec_sub(acc->sum, acc->c);
}

/**
 * rbdIntegralKahanPeekAddV2dVsx
 *
 * Add a value to a Kahan accumulator without mutating it with POWER8 VSX 128bit
 *
 * Input:
 *      const struct rbdIntegralKahanAccV2dVsx *acc
 *      double64x2 val
 *
 * Output:
 *      None
 *
 * Description:
 *  This function adds a value to a Kahan accumulator using Kahan's method
 *  without updating the accumulator exploiting POWER8 VSX 128bit
 *
 * Parameters:
 *      acc: Kahan summation accumulator
 *      val: value to be added
 *
 * Return (double64x2):
 *  The compensated accumulated sum
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("vsx") double64x2 rbdIntegralKahanPeekAddV2dVsx(
        const struct rbdIntegralKahanAccV2dVsx *acc,
        double64x2 val)
{
    struct rbdIntegralKahanAccV2dVsx tmp;

    /* Create a copy of the Kahan summation accumulator */
    tmp = *acc;
    /* Add the value to the temporary Kahan accumulator and finalize the result */
    rbdIntegralKahanAddV2dVsx(&tmp, val);
    return rbdIntegralKahanFinalizeV2dVsx(&tmp);
}

/**
 * rbdIntegralKahanHsumV2dVsx
 *
 * Horizontally merge lanes of a Kahan accumulator with POWER8 VSX 128bit
 *
 * Input:
 *      const struct rbdIntegralKahanAccV2dVsx *acc
 *
 * Output:
 *      None
 *
 * Description:
 *  This function performs the horizontal merge of all lanes of a vector Kahan accumulator
 *  exploiting POWER8 VSX 128bit
 *
 * Parameters:
 *      acc: Kahan summation accumulator
 *
 * Return (double64x2):
 *  The horizontally merged accumulated sum
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("vsx") double64x2 rbdIntegralKahanHsumV2dVsx(
        const struct rbdIntegralKahanAccV2dVsx *acc)
{
    struct rbdIntegralKahanAccV2dVsx merged;
    double64x2 v2dSwapSum;
    double64x2 v2dSwapC;

    merged = *acc;
    v2dSwapSum = vec_xxpermdi(merged.sum, merged.sum, 0x02);
    v2dSwapC = vec_xxpermdi(merged.c, merged.c, 0x02);

    /* Merge Lane 1 sum and negated compensation term into Lane 0 */
    rbdIntegralKahanAddV2dVsx(&merged, v2dSwapSum);
    rbdIntegralKahanAddV2dVsx(&merged, vec_sub(v2dZeros, v2dSwapC));

    return rbdIntegralKahanFinalizeV2dVsx(&merged);
}

/**
 * rbdIntegralEvalForwardV1dVsx
 *
 * Evaluate product of forward factors at the current time instant with POWER8 VSX 64bit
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
 *  RBD integral configuration at the provided current time instant in Lane 0 (Lane 1 = 0.0)
 *  exploiting POWER8 VSX 64bit
 *
 * Parameters:
 *      config: RBD integral configuration
 *      time: current time instant
 *
 * Return (double64x2):
 *  The product of forward factors at the current time instant in Lane 0
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("vsx") double64x2 rbdIntegralEvalForwardV1dVsx(
        const struct rbdIntegralConfig *config,
        unsigned int time)
{
    double64x2 v2dProd;
    unsigned int idx;

    /* The product of M forward factors is 1 when M is 0 */
    if (config->numForward == 0U) {
        return vec_insert(1.0, v2dZeros, 0);
    }

    /* Perform the product of the M forward factors */
    v2dProd = vec_insert(config->forwardFactors[0][time], v2dZeros, 0);
    for (idx = 1U; idx < config->numForward; ++idx) {
        v2dProd = vec_mul(v2dProd, vec_insert(config->forwardFactors[idx][time], v2dZeros, 0));
    }

    return v2dProd;
}

/**
 * rbdIntegralEvalForwardBroadcastV2dVsx
 *
 * Evaluate product of forward factors at the current time instant with POWER8 VSX 128bit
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
 *  exploiting POWER8 VSX 128bit
 *
 * Parameters:
 *      config: RBD integral configuration
 *      time: current time instant
 *
 * Return (double64x2):
 *  The product of forward factors at the current time instant
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("vsx") double64x2 rbdIntegralEvalForwardBroadcastV2dVsx(
        const struct rbdIntegralConfig *config,
        unsigned int time)
{
    double64x2 v2dProd;
    unsigned int idx;

    /* The product of M forward factors is 1 when M is 0 */
    if (config->numForward == 0U) {
        return v2dOnes;
    }

    /* Perform the product of the M forward factors */
    v2dProd = vec_splats(config->forwardFactors[0][time]);
    for (idx = 1U; idx < config->numForward; ++idx) {
        v2dProd = vec_mul(v2dProd, vec_splats(config->forwardFactors[idx][time]));
    }

    return v2dProd;
}

/**
 * rbdIntegralEvalForwardV2dVsx
 *
 * Evaluate product of forward factors at the time instants [time, time + 1] with POWER8 VSX 128bit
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
 *  exploiting POWER8 VSX 128bit
 *
 * Parameters:
 *      config: RBD integral configuration
 *      time: current time instants
 *
 * Return (double64x2):
 *  The product of forward factors at the current time instants
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("vsx") double64x2 rbdIntegralEvalForwardV2dVsx(
        const struct rbdIntegralConfig *config,
        unsigned int time)
{
    double64x2 v2dProd;
    unsigned int idx;

    /* The product of M forward factors is 1 when M is 0 */
    if (config->numForward == 0U) {
        return v2dOnes;
    }

    /* Perform the product of the M forward factors */
    v2dProd = vectorLoad(&config->forwardFactors[0][time]);
    for (idx = 1U; idx < config->numForward; ++idx) {
        v2dProd = vec_mul(v2dProd, vectorLoad(&config->forwardFactors[idx][time]));
    }

    return v2dProd;
}

/**
 * rbdIntegralEvalConvolvedV1dVsx
 *
 * Evaluate product of convolved factors at the current shifted time instant (time - tau)
 * with POWER8 VSX 64bit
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
 *  in Lane 0 (Lane 1 = 0.0) exploiting POWER8 VSX 64bit
 *
 * Parameters:
 *      config: RBD integral configuration
 *      time: current time instant
 *      tau: current shift time instant
 *
 * Return (double64x2):
 *  The product of convolved factors at the current shifted time instant in Lane 0
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("vsx") double64x2 rbdIntegralEvalConvolvedV1dVsx(
        const struct rbdIntegralConfig *config,
        unsigned int time,
        unsigned int tau)
{
    double64x2 v2dProd;
    unsigned int idx;
    unsigned int cIdx;

    /* The product of K convolved factors is 1 when K is 0 */
    if (config->numConvolved == 0U) {
        return vec_insert(1.0, v2dZeros, 0);
    }

    /* Compute the index of the shifted time instant */
    cIdx = ((config->flags & RBD_INTEGRAL_FLAG_CONVOLVED_REVERSED) != 0U)
         ? ((config->numTimes - 1U - time) + tau)
         : (time - tau);

    /* Perform the product of the K convolved factors */
    v2dProd = vec_insert(config->convolvedFactors[0][cIdx], v2dZeros, 0);
    for (idx = 1U; idx < config->numConvolved; ++idx) {
        v2dProd = vec_mul(v2dProd, vec_insert(config->convolvedFactors[idx][cIdx], v2dZeros, 0));
    }

    return v2dProd;
}

/**
 * rbdIntegralEvalConvolvedBroadcastV2dVsx
 *
 * Evaluate product of convolved factors at the current shifted time instant (time - tau)
 * with POWER8 VSX 128bit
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
 *  exploiting POWER8 VSX 128bit
 *
 * Parameters:
 *      config: RBD integral configuration
 *      time: current time instant
 *      tau: current shift time instant
 *
 * Return (double64x2):
 *  The product of convolved factors at the current shifted time instant
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("vsx") double64x2 rbdIntegralEvalConvolvedBroadcastV2dVsx(
        const struct rbdIntegralConfig *config,
        unsigned int time,
        unsigned int tau)
{
    double64x2 v2dProd;
    unsigned int idx;
    unsigned int cIdx;

    /* The product of K convolved factors is 1 when K is 0 */
    if (config->numConvolved == 0U) {
        return v2dOnes;
    }

    /* Compute the index of the shifted time instant */
    cIdx = ((config->flags & RBD_INTEGRAL_FLAG_CONVOLVED_REVERSED) != 0U)
         ? ((config->numTimes - 1U - time) + tau)
         : (time - tau);

    /* Perform the product of the K convolved factors */
    v2dProd = vec_splats(config->convolvedFactors[0][cIdx]);
    for (idx = 1U; idx < config->numConvolved; ++idx) {
        v2dProd = vec_mul(v2dProd, vec_splats(config->convolvedFactors[idx][cIdx]));
    }

    return v2dProd;
}

/**
 * rbdIntegralEvalConvolvedPairV2dVsx
 *
 * Evaluate product of convolved factors for two consecutive target instants [time + 1, time] at shift tau
 * with POWER8 VSX 128bit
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
 *  exploiting POWER8 VSX 128bit.
 *  It is responsible to compute:
 * - G(time + 1 - tau)
 * - G(time - tau)
 *
 * Parameters:
 *      config: RBD integral configuration
 *      time: current time instant
 *      tau: current shift time instant
 *
 * Return (double64x2):
 *  The product of convolved factors at the current shifted time instants
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("vsx") double64x2 rbdIntegralEvalConvolvedPairV2dVsx(
        const struct rbdIntegralConfig *config,
        unsigned int time,
        unsigned int tau)
{
    double64x2 v2dProd;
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
        v2dProd = vectorLoad(&config->convolvedFactors[0][baseIdx]);
        for (idx = 1U; idx < config->numConvolved; ++idx) {
            v2dProd = vec_mul(v2dProd, vectorLoad(&config->convolvedFactors[idx][baseIdx]));
        }
        return v2dProd;
    }

    /* Base time (time + 1 - \tau) corresponds to index (time - \tau) */
    baseIdx = time - tau;
    /* Perform the product of the K convolved factors */
    v2dProd = vectorLoad(&config->convolvedFactors[0][baseIdx]);
    for (idx = 1U; idx < config->numConvolved; ++idx) {
        v2dProd = vec_mul(v2dProd, vectorLoad(&config->convolvedFactors[idx][baseIdx]));
    }
    /* Swap lanes to get K convolved factors at times [time + 1 - \tau, time - \tau] */
    return vec_xxpermdi(v2dProd, v2dProd, 0x02);
}

/**
 * rbdIntegralEvalConvolvedTauV2dVsx
 *
 * Evaluate product of convolved factors for a single target instant time at [tau, tau + 1]
 * with POWER8 VSX 128bit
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
 *  exploiting POWER8 VSX 128bit.
 *  It is responsible to compute:
 * - G(time - tau)
 * - G(time - tau - 1)
 *
 * Parameters:
 *      config: RBD integral configuration
 *      time: current time instant
 *      tau: current shift time instant
 *
 * Return (double64x2):
 *  The product of convolved factors at the current shifted time instants
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("vsx") double64x2 rbdIntegralEvalConvolvedTauV2dVsx(
        const struct rbdIntegralConfig *config,
        unsigned int time,
        unsigned int tau)
{
    double64x2 v2dProd;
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
        v2dProd = vectorLoad(&config->convolvedFactors[0][baseIdx]);
        for (idx = 1U; idx < config->numConvolved; ++idx) {
            v2dProd = vec_mul(v2dProd, vectorLoad(&config->convolvedFactors[idx][baseIdx]));
        }
        return v2dProd;
    }

    /* Base time (time - \tau) corresponds to index (time - \tau - 1) */
    baseIdx = time - tau - 1U;
    /* Perform the product of the K convolved factors */
    v2dProd = vectorLoad(&config->convolvedFactors[0][baseIdx]);
    for (idx = 1U; idx < config->numConvolved; ++idx) {
        v2dProd = vec_mul(v2dProd, vectorLoad(&config->convolvedFactors[idx][baseIdx]));
    }
    /* Swap lanes to get K convolved factors at times [time - \tau, time - \tau - 1] */
    return vec_xxpermdi(v2dProd, v2dProd, 0x02);
}


/**
 * rbdIntegralPrepareV2dVsx
 *
 * Prepare a thread-safe read-only integral configuration before SMP execution with POWER8 VSX 128bit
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
 *  reversed) into ws once in O(T) exploiting POWER8 VSX 128bit.
 *
 * Parameters:
 *      srcConfig: source RBD integral configuration
 *      ws: optional reusable scratch workspace
 *      prepared: prepared thread-safe RBD integral data structure
 *
 * Return (int):
 *  0 if the thread-safe integral configuration has been successfully created, -1 otherwise
 */
HIDDEN FUNCTION_TARGET("vsx") int rbdIntegralPrepareV2dVsx(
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
            if (rbdIntegralReduceForwardV2dVsx(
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
            if (rbdIntegralPrepareReversedV2dVsx(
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
 * rbdIntegralRangeV2dVsx
 *
 * Compute trapezoidal integral over the half-open time range
 * [data->rangeStart, data->rangeEnd) with POWER8 VSX 128bit
 *
 * Input:
 *      struct rbdIntegralData *data
 *
 * Output:
 *      struct rbdIntegralData *data
 *
 * Description:
 *  This function computes the trapezoidal integral over the half-open
 *  time range [data->rangeStart, data->rangeEnd) exploiting POWER8 VSX 128bit
 *
 * Parameters:
 *      data: RBD integral batch data structure
 *
 * Return (int):
 *  0 if the RBD Integral has been successfully computed, -1 otherwise
 */
HIDDEN FUNCTION_TARGET("vsx") int rbdIntegralRangeV2dVsx(struct rbdIntegralData *data)
{
    const struct rbdIntegralConfig *config;
    double *output;
    unsigned int rangeStart;
    unsigned int rangeEnd;
    struct rbdIntegralKahanAccV2dVsx acc;
    unsigned char isLocal;
    unsigned int idxStart;
    unsigned int idxEnd;
    unsigned int idx;
    double64x2 v2dDeltaT;
    double64x2 v2dCurr;
    double64x2 v2dHalf;
    double64x2 v2dShift;
    double64x2 v2dDelta;
    double64x2 v2dPairSum;
    double64x2 v2dOut;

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
        acc.sum = vec_splats(data->carry.sum);
        acc.c = vec_splats(data->carry.c);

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
            rbdIntegralKahanAddMulV2dVsx(&acc, rbdIntegralEvalForwardBroadcastV2dVsx(config, 0U), v2dHalfs);
            idx = 1U;
        }
        else {
            /* Resume directly from the accumulator */
            idx = idxStart;
        }

        v2dDeltaT = vec_splats(config->deltaT);

        /* For each time instant to be processed (blocks of 2 time instants)... */
        while ((idx + V2D) <= idxEnd) {
            /* Load [f0, f1] */
            v2dCurr = rbdIntegralEvalForwardV2dVsx(config, idx);
            /* Compute trapezoidal deltas: [0.5*f0, f0+0.5*f1] */
            v2dShift = vec_mergeh(v2dZeros, v2dCurr);
            v2dDelta = vec_madd(v2dCurr, v2dHalfs, v2dShift);

            /* Compute and store [output[idx], output[idx+1]] */
            v2dOut = vec_mul(rbdIntegralKahanPeekAddV2dVsx(&acc, v2dDelta), v2dDeltaT);
            vectorStore(&output[idx], v2dOut);

            /* Advance both lanes of running Kahan state by [f0+f1, f0+f1] */
            v2dPairSum = vec_add(v2dCurr, vec_xxpermdi(v2dCurr, v2dCurr, 0x02));
            rbdIntegralKahanAddV2dVsx(&acc, v2dPairSum);
            idx += V2D;
        }

        /* Is 1 time instant remaining? */
        if (idx < idxEnd) {
            /* Load f0 in Lane 0 (Lane 1 = 0.0) */
            v2dCurr = rbdIntegralEvalForwardV1dVsx(config, idx);
            /* Compute trapezoidal delta: 0.5*f0 */
            v2dHalf = vec_mul(v2dCurr, v2dHalfs);
            /* Compute and store output[idx] */
            v2dOut = vec_mul(rbdIntegralKahanPeekAddV2dVsx(&acc, v2dHalf), v2dDeltaT);
            output[idx] = vec_extract(v2dOut, 0);
            /* Update Kahan state adding f0 */
            rbdIntegralKahanAddV2dVsx(&acc, v2dCurr);
        }

        /* Store low lane back to scalar carry register */
        data->carry.sum = vec_extract(acc.sum, 0);
        data->carry.c = vec_extract(acc.c, 0);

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
            vectorStore(&output[idx], rbdIntegralStepAgeV2dVsx(config, idx));
            idx += V2D;
        }
        /* Is 1 time instant remaining? */
        if (idx < rangeEnd) {
            /* Compute remaining equivalent-age integral */
            output[idx] = vec_extract(rbdIntegralStepAgeV1dVsx(config, idx), 0);
        }
    }
    else {
        /* For each time instant to be processed (blocks of 2 time instants)... */
        while ((idx + V2D) <= rangeEnd) {
            /* Compute 2 consecutive convolution integrals at once */
            vectorStore(&output[idx], rbdIntegralStepV2dVsx(config, idx));
            idx += V2D;
        }
        /* Is 1 time instant remaining? */
        if (idx < rangeEnd) {
            /* Compute remaining convolution integral */
            output[idx] = vec_extract(rbdIntegralStepV1dVsx(config, idx), 0);
        }
    }

    return 0;
}

/**
 * rbdIntegralApplyOffsetV2dVsx
 *
 * Add scaled carry prefix offset to an integral range with POWER8 VSX 128bit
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
 *  exploiting POWER8 VSX 128bit
 *
 * Parameters:
 *      data: RBD integral batch data structure
 *
 * Return (int):
 *  0 in case of successful computation, -1 otherwise
 */
HIDDEN FUNCTION_TARGET("vsx") int rbdIntegralApplyOffsetV2dVsx(const struct rbdIntegralData *data)
{
    const struct rbdIntegralConfig *config;
    double *output;
    unsigned int rangeStart;
    unsigned int rangeEnd;
    unsigned int idxStart;
    unsigned int idxEnd;
    unsigned int idx;
    double64x2 v2dOffset;
    double64x2 v2dVal;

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
    v2dOffset = vec_mul(vec_sub(vec_splats(data->carry.sum), vec_splats(data->carry.c)), vec_splats(config->deltaT));

    /* For each time instant to be processed (blocks of 2 time instants)... */
    idx = idxStart;
    while ((idx + V2D) <= idxEnd) {
        /* Add constant offset to both time instants */
        v2dVal = vectorLoad(&output[idx]);
        v2dVal = vec_add(v2dVal, v2dOffset);
        vectorStore(&output[idx], v2dVal);
        idx += V2D;
    }

    /* Is 1 time instant remaining? */
    if (idx < idxEnd) {
        /* Add constant offset to remaining time instant */
        v2dVal = vec_add(vec_insert(output[idx], v2dZeros, 0), v2dOffset);
        output[idx] = vec_extract(v2dVal, 0);
    }

    return 0;
}

/**
 * rbdIntegralFftV2dVsx
 *
 * Compute trapezoidal integral through FFT convolution with POWER8 VSX 128bit
 *
 * Input:
 *      const struct rbdIntegralData *data
 *
 * Output:
 *      None
 *
 * Description:
 *  This function computes the trapezoidal integral over the full time range
 *  [0, data->config->numTimes) through FFT convolution exploiting POWER8 VSX 128bit
 *
 * Parameters:
 *      data: RBD integral batch data structure
 *
 * Return (int):
 *  0 in case of successful computation, -1 otherwise
 */
HIDDEN FUNCTION_TARGET("vsx") int rbdIntegralFftV2dVsx(const struct rbdIntegralData *data)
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
    double64x2 v2dValF;
    double64x2 v2dValG;
    double64x2 v2dSumF;
    double64x2 v2dSumG;
    double64x2 v2dScaleF;
    double64x2 v2dScaleG;
    double64x2 v2dInvScaleF;
    double64x2 v2dInvScaleG;
    double64x2 v2dRe;
    double64x2 v2dIm;
    double64x2 v2dNegTol;
    double64x2 v2dOutScale;
    uint64x2 v2uAnyBad;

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
        v2dValG = (double64x2){0.5 * g[numTimes - 1U], g[0U]};
    }
    else {
        v2dValG = (double64x2){0.5 * g[0U], g[numTimes - 1U]};
    }
    v2dSumG = vec_mul(v2dValG, v2dValG);

    if (f != NULL) {
        v2dValF = (double64x2){0.5 * f[0U], f[numTimes - 1U]};
        v2dSumF = vec_mul(v2dValF, v2dValF);
        for (ii = 1U; (ii + V2D) <= (numTimes - 1U); ii += V2D) {
            v2dValF = vectorLoad(&f[ii]);
            v2dValG = vectorLoad(&g[ii]);
            v2dSumF = vec_madd(v2dValF, v2dValF, v2dSumF);
            v2dSumG = vec_madd(v2dValG, v2dValG, v2dSumG);
        }
        if (ii < (numTimes - 1U)) {
            v2dValF = vec_insert(f[ii], v2dZeros, 0);
            v2dValG = vec_insert(g[ii], v2dZeros, 0);
            v2dSumF = vec_madd(v2dValF, v2dValF, v2dSumF);
            v2dSumG = vec_madd(v2dValG, v2dValG, v2dSumG);
        }
        v2dSumF = vec_add(v2dSumF, vec_xxpermdi(v2dSumF, v2dSumF, 0x02));
    }
    else {
        v2dSumF = vec_splats(0.25 + (double)(numTimes - 1U));
        for (ii = 1U; (ii + V2D) <= (numTimes - 1U); ii += V2D) {
            v2dValG = vectorLoad(&g[ii]);
            v2dSumG = vec_madd(v2dValG, v2dValG, v2dSumG);
        }
        if (ii < (numTimes - 1U)) {
            v2dValG = vec_insert(g[ii], v2dZeros, 0);
            v2dSumG = vec_madd(v2dValG, v2dValG, v2dSumG);
        }
    }
    v2dSumG = vec_add(v2dSumG, vec_xxpermdi(v2dSumG, v2dSumG, 0x02));

    /* Trivial zero-factor exit: skips buffer allocation, twiddles, and both FFTs */
    if ((vec_extract(v2dSumF, 0) == 0.0) || (vec_extract(v2dSumG, 0) == 0.0)) {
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
    v2dScaleF = vec_sqrt(v2dSumF);
    v2dScaleG = vec_sqrt(v2dSumG);
    v2dInvScaleF = vec_div(v2dOnes, v2dScaleF);
    v2dInvScaleG = vec_div(v2dOnes, v2dScaleG);
    if (isRev != 0U) {
        if (f != NULL) {
            buf.re[0U] = 0.5 * f[0U] * vec_extract(v2dInvScaleF, 0);
            buf.im[0U] = 0.5 * g[numTimes - 1U] * vec_extract(v2dInvScaleG, 0);
            for (ii = 1U; (ii + V2D) <= numTimes; ii += V2D) {
                v2dValG = vectorLoad(&g[numTimes - 2U - ii]);
                v2dValG = vec_xxpermdi(v2dValG, v2dValG, 0x02);
                vectorStore(&buf.re[ii], vec_mul(vectorLoad(&f[ii]), v2dInvScaleF));
                vectorStore(&buf.im[ii], vec_mul(v2dValG, v2dInvScaleG));
            }
            if (ii < numTimes) {
                buf.re[ii] = f[ii] * vec_extract(v2dInvScaleF, 0);
                buf.im[ii] = g[numTimes - 1U - ii] * vec_extract(v2dInvScaleG, 0);
            }
        }
        else {
            buf.re[0U] = 0.5 * vec_extract(v2dInvScaleF, 0);
            buf.im[0U] = 0.5 * g[numTimes - 1U] * vec_extract(v2dInvScaleG, 0);
            for (ii = 1U; (ii + V2D) <= numTimes; ii += V2D) {
                v2dValG = vectorLoad(&g[numTimes - 2U - ii]);
                v2dValG = vec_xxpermdi(v2dValG, v2dValG, 0x02);
                vectorStore(&buf.re[ii], v2dInvScaleF);
                vectorStore(&buf.im[ii], vec_mul(v2dValG, v2dInvScaleG));
            }
            if (ii < numTimes) {
                buf.re[ii] = vec_extract(v2dInvScaleF, 0);
                buf.im[ii] = g[numTimes - 1U - ii] * vec_extract(v2dInvScaleG, 0);
            }
        }
    }
    else {
        if (f != NULL) {
            buf.re[0U] = 0.5 * f[0U] * vec_extract(v2dInvScaleF, 0);
            buf.im[0U] = 0.5 * g[0U] * vec_extract(v2dInvScaleG, 0);
            for (ii = 1U; (ii + V2D) <= numTimes; ii += V2D) {
                vectorStore(&buf.re[ii], vec_mul(vectorLoad(&f[ii]), v2dInvScaleF));
                vectorStore(&buf.im[ii], vec_mul(vectorLoad(&g[ii]), v2dInvScaleG));
            }
            if (ii < numTimes) {
                buf.re[ii] = f[ii] * vec_extract(v2dInvScaleF, 0);
                buf.im[ii] = g[ii] * vec_extract(v2dInvScaleG, 0);
            }
        }
        else {
            buf.re[0U] = 0.5 * vec_extract(v2dInvScaleF, 0);
            buf.im[0U] = 0.5 * g[0U] * vec_extract(v2dInvScaleG, 0);
            for (ii = 1U; (ii + V2D) <= numTimes; ii += V2D) {
                vectorStore(&buf.re[ii], v2dInvScaleF);
                vectorStore(&buf.im[ii], vec_mul(vectorLoad(&g[ii]), v2dInvScaleG));
            }
            if (ii < numTimes) {
                buf.re[ii] = vec_extract(v2dInvScaleF, 0);
                buf.im[ii] = g[ii] * vec_extract(v2dInvScaleG, 0);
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

    /* Pointwise square: $Z^2$ (numSamples >= 4 is always a multiple of V2D) */
    for (ii = 0U; ii < numSamples; ii += V2D) {
        v2dRe = vectorLoad(&buf.re[ii]);
        v2dIm = vectorLoad(&buf.im[ii]);
        vectorStore(&buf.re[ii], vec_msub(v2dRe, v2dRe, vec_mul(v2dIm, v2dIm)));
        vectorStore(&buf.im[ii], vec_mul(v2dTwos, vec_mul(v2dRe, v2dIm)));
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
    v2dNegTol = vec_splats(-128.0 * DBL_EPSILON * (double)log2NumSamples);
    v2uAnyBad = (uint64x2){0ULL, 0ULL};
    for (ii = 1U; (ii + V2D) <= numTimes; ii += V2D) {
        v2uAnyBad = vec_or(v2uAnyBad, (uint64x2)vec_cmplt(vectorLoad(&buf.im[ii]), v2dNegTol));
    }
    if (ii < numTimes) {
        v2uAnyBad = vec_or(v2uAnyBad, (uint64x2)vec_cmplt(vec_insert(buf.im[ii], v2dZeros, 0), v2dNegTol));
    }
    if ((vec_extract(v2uAnyBad, 0) | vec_extract(v2uAnyBad, 1)) != 0ULL) {
        free(buf.re);
        free(buf.im);
        free(tw.re);
        free(tw.im);
        return -1;
    }

    /* Extract causal linear convolution with trapezoidal scaling */
    v2dOutScale = vec_mul(vec_splats(0.5 * data->config->deltaT), vec_mul(v2dScaleF, v2dScaleG));
    out[0U] = 0.0;
    for (ii = 1U; (ii + V2D) <= numTimes; ii += V2D) {
        vectorStore(&out[ii], vec_max(vec_mul(v2dOutScale, vectorLoad(&buf.im[ii])), v2dZeros));
    }
    if (ii < numTimes) {
        out[ii] = vec_extract(vec_max(vec_mul(v2dOutScale, vec_insert(buf.im[ii], v2dZeros, 0)), v2dZeros), 0);
    }

    free(buf.re);
    free(buf.im);
    free(tw.re);
    free(tw.im);
    return 0;
}


/**
 * rbdIntegralReduceForwardV2dVsx
 *
 * Pre-multiply M forward factors into a single array in O(T * M) with POWER8 VSX 128bit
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
 *  exploiting POWER8 VSX 128bit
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
static FUNCTION_TARGET("vsx") int rbdIntegralReduceForwardV2dVsx(
        const double * const *factors,
        unsigned int numFactors,
        unsigned int numTimes,
        double *output)
{
    unsigned int idx;
    unsigned int ii;
    double64x2 v2dProd;

    /* Early exit if a single forward factor is provided */
    if (numFactors == 1U) {
        RBD_MEMCPY(output, factors[0], sizeof(double) * numTimes);
        return 0;
    }

    /* For each time instant to be processed (blocks of 2 time instants)... */
    idx = 0U;
    while ((idx + V2D) <= numTimes) {
        /* Compute the product of all forward factors */
        v2dProd = vectorLoad(&factors[0][idx]);
        for (ii = 1U; ii < numFactors; ++ii) {
            v2dProd = vec_mul(v2dProd, vectorLoad(&factors[ii][idx]));
        }
        vectorStore(&output[idx], v2dProd);
        idx += V2D;
    }

    /* Is 1 time instant remaining? */
    if (idx < numTimes) {
        /* Compute the product of all forward factors */
        v2dProd = vec_insert(factors[0][idx], v2dZeros, 0);
        for (ii = 1U; ii < numFactors; ++ii) {
            v2dProd = vec_mul(v2dProd, vec_insert(factors[ii][idx], v2dZeros, 0));
        }
        output[idx] = vec_extract(v2dProd, 0);
    }

    return 0;
}

/**
 * rbdIntegralPrepareReversedV2dVsx
 *
 * Pre-multiply K convolved factors and optionally flip them into reversed order
 * with POWER8 VSX 128bit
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
 *  exploiting POWER8 VSX 128bit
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
static FUNCTION_TARGET("vsx") int rbdIntegralPrepareReversedV2dVsx(
        const double * const *factors,
        unsigned int numFactors,
        unsigned int numTimes,
        unsigned char alreadyReversed,
        double *output)
{
    unsigned int idx;
    unsigned int ii;
    double64x2 v2dProd;

    /* If already reversed, reuse forward reduction directly */
    if (alreadyReversed != 0U) {
        return rbdIntegralReduceForwardV2dVsx(factors, numFactors, numTimes, output);
    }

    /* For each time instant to be processed (blocks of 2 time instants)... */
    idx = 0U;
    while ((idx + V2D) <= numTimes) {
        /* Compute the product of all convolved factors and reverse the array */
        v2dProd = vectorLoad(&factors[0][idx]);
        for (ii = 1U; ii < numFactors; ++ii) {
            v2dProd = vec_mul(v2dProd, vectorLoad(&factors[ii][idx]));
        }
        v2dProd = vec_xxpermdi(v2dProd, v2dProd, 0x02);
        vectorStore(&output[numTimes - V2D - idx], v2dProd);
        idx += V2D;
    }

    /* Is 1 time instant remaining? */
    if (idx < numTimes) {
        /* Compute the product of all convolved factors and reverse the array */
        v2dProd = vec_insert(factors[0][idx], v2dZeros, 0);
        for (ii = 1U; ii < numFactors; ++ii) {
            v2dProd = vec_mul(v2dProd, vec_insert(factors[ii][idx], v2dZeros, 0));
        }
        output[numTimes - 1U - idx] = vec_extract(v2dProd, 0);
    }

    return 0;
}

/**
 * rbdIntegralStepV2dVsx
 *
 * Compute trapezoidal integral at two consecutive time instants with POWER8 VSX 128bit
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
 *  using internal Kahan compensated summation exploiting POWER8 VSX 128bit
 *
 * Parameters:
 *      config: RBD integral configuration
 *      time: current time instant
 *
 * Return (double64x2):
 *  Computed integral values
 */
static FUNCTION_TARGET("vsx") double64x2 rbdIntegralStepV2dVsx(
        const struct rbdIntegralConfig *config,
        unsigned int time)
{
    struct rbdIntegralKahanAccV2dVsx acc;
    unsigned int tau;
    unsigned int base;
    unsigned int ii;
    const double *fwd;
    const double *conv;
    double64x2 v2dFwd;
    double64x2 v2dConv;
    double64x2 v2dBlk;
    double64x2 v2dRes;

    /* Initialize the Kahan summation accumulator */
    rbdIntegralKahanInitV2dVsx(&acc);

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
                v2dFwd = vec_splats(fwd[tau + ii]);
                v2dConv = vectorLoad(&conv[base + tau + ii]);
                /* Accumulate the product of forward and convolved factors */
                v2dBlk = vec_madd(v2dFwd, v2dConv, v2dBlk);
            }
            /* Add the block accumulation to the Blocked Kahan accumulator, with weight 1 (internal node) */
            rbdIntegralKahanAddV2dVsx(&acc, v2dBlk);
            tau += RBD_INTEGRAL_KAHAN_BLOCK;
        }
        /* Are there internal time instants remaining? */
        if (tau < time) {
            /* Initialize Blocked Kahan value */
            v2dBlk = v2dZeros;
            /* For each remaining time instant inside the current Kahan Block... */
            for (; tau < time; ++tau) {
                /* Retrieve the forward and convolved factors */
                v2dFwd = vec_splats(fwd[tau]);
                v2dConv = vectorLoad(&conv[base + tau]);
                /* Accumulate the product of forward and convolved factors */
                v2dBlk = vec_madd(v2dFwd, v2dConv, v2dBlk);
            }
            /* Add the block accumulation to the Blocked Kahan accumulator, with weight 1 (internal node) */
            rbdIntegralKahanAddV2dVsx(&acc, v2dBlk);
        }

        /* Left boundary node: tau = 0, weight is 0.5 for both lanes */
        /* Retrieve the forward and convolved factors */
        v2dFwd = vec_splats(fwd[0]);
        v2dConv = vectorLoad(&conv[base]);
        /* Compute the product of forward and convolved factors for the left-most bound */
        v2dBlk = vec_mul(v2dFwd, v2dConv);

        /* Right boundary node: tau = time, weight is 0.5 for both lanes */
        /* Retrieve the forward and convolved factors */
        v2dFwd = vectorLoad(&fwd[time]);
        v2dConv = vec_splats(conv[base + time + 1U]);
        v2dFwd = vec_xxpermdi(v2dFwd, v2dFwd, 0x02);
        /* Accumulate the product of forward and convolved factors for the right-most bound */
        v2dBlk = vec_madd(v2dFwd, v2dConv, v2dBlk);

        /* Multiply the block accumulation for 0.5 (external nodes) */
        v2dBlk = vec_mul(v2dBlk, v2dHalfs);

        /* Extra internal node for Lane 0 (I(t + 1)) at tau = t: F(t) * G(1), weight 1.0 */
        /* Retrieve the forward and convolved factors */
        v2dFwd = vec_insert(fwd[time], v2dZeros, 0);
        v2dConv = vec_insert(conv[base + time], v2dZeros, 0);
        /* Accumulate the product of forward and convolved factors for the internal node */
        v2dBlk = vec_madd(v2dFwd, v2dConv, v2dBlk);

        /* Add the block accumulation to the Blocked Kahan accumulator */
        rbdIntegralKahanAddV2dVsx(&acc, v2dBlk);
    }
    else {
        /* For each common internal time instant \tau... */
        for (tau = 1U; tau < time; ++tau) {
            /* Compute [\prod_{i=0}^{M-1}{f_i(\tau)}, \prod_{i=0}^{M-1}{f_i(\tau)}] */
            v2dFwd = rbdIntegralEvalForwardBroadcastV2dVsx(config, tau);
            /* Compute [\prod_{j=0}^{K-1}{h_j(t+1-\tau)}, \prod_{j=0}^{K-1}{h_j(t-\tau)}] */
            v2dConv = rbdIntegralEvalConvolvedPairV2dVsx(config, time, tau);
            /* Accumulate the product of products using Kahan summation */
            rbdIntegralKahanAddMulV2dVsx(&acc, v2dFwd, v2dConv);
        }

        /* Left boundary node: tau = 0, weight is 0.5 for both lanes */
        /* Compute [0.5 \cdot \prod_{i=0}^{M-1}{f_i(0)}, 0.5 \cdot \prod_{i=0}^{M-1}{f_i(0)}] */
        v2dFwd = vec_mul(rbdIntegralEvalForwardBroadcastV2dVsx(config, 0U), v2dHalfs);
        /* Compute [\prod_{j=0}^{K-1}{h_j(t+1)}, \prod_{j=0}^{K-1}{h_j(t)}] */
        v2dConv = rbdIntegralEvalConvolvedPairV2dVsx(config, time, 0U);
        /* Accumulate the product of products using Kahan summation */
        rbdIntegralKahanAddMulV2dVsx(&acc, v2dFwd, v2dConv);

        /* Extra internal node for Lane 0 (I(t + 1)) at tau = t: F(t) * G(1), weight 1.0 */
        /* Compute [\prod_{i=0}^{M-1}{f_i(t)}, 0] */
        v2dFwd = rbdIntegralEvalForwardV1dVsx(config, time);
        /* Compute [\prod_{j=0}^{K-1}{h_j(1)}, 0] */
        v2dConv = rbdIntegralEvalConvolvedV1dVsx(config, time + 1U, time);
        /* Accumulate the product of products using Kahan summation */
        rbdIntegralKahanAddMulV2dVsx(&acc, v2dFwd, v2dConv);

        /* Right boundary node: Lane 0 = 0.5 * F(t + 1) * G(0), Lane 1 = 0.5 * F(t) * G(0) */
        /* Compute [\prod_{i=0}^{M-1}{f_i(t+1)}, \prod_{i=0}^{M-1}{f_i(t)}] */
        v2dFwd = rbdIntegralEvalForwardV2dVsx(config, time);
        v2dFwd = vec_xxpermdi(v2dFwd, v2dFwd, 0x02);
        /* Compute [0.5 \cdot \prod_{j=0}^{K-1}{h_j(0)}, 0.5 \cdot \prod_{j=0}^{K-1}{h_j(0)}] */
        v2dConv = vec_mul(rbdIntegralEvalConvolvedBroadcastV2dVsx(config, time, time), v2dHalfs);
        /* Accumulate the product of products using Kahan summation */
        rbdIntegralKahanAddMulV2dVsx(&acc, v2dFwd, v2dConv);
    }

    /* Finalize, scale by deltaT, and swap lanes to return [I(t), I(t+1)] */
    v2dRes = vec_mul(rbdIntegralKahanFinalizeV2dVsx(&acc), vec_splats(config->deltaT));
    return vec_xxpermdi(v2dRes, v2dRes, 0x02);
}

/**
 * rbdIntegralStepV1dVsx
 *
 * Compute trapezoidal integral at a time instant with POWER8 VSX 64bit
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
 *  using internal Kahan compensated summation exploiting POWER8 VSX 64bit
 *
 * Parameters:
 *      config: RBD integral configuration
 *      time: current time instant
 *
 * Return (double64x2):
 *  Computed integral value in Lane 0
 */
static FUNCTION_TARGET("vsx") double64x2 rbdIntegralStepV1dVsx(
        const struct rbdIntegralConfig *config,
        unsigned int time)
{
    struct rbdIntegralKahanAccV2dVsx acc;
    unsigned int tau;
    unsigned int base;
    unsigned int ii;
    const double *fwd;
    const double *conv;
    double64x2 v2dFwd;
    double64x2 v2dConv;
    double64x2 v2dBlk;

    /* Initialize the Kahan summation accumulator */
    rbdIntegralKahanInitV2dVsx(&acc);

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
                v2dFwd = vectorLoad(&fwd[tau + ii]);
                v2dConv = vectorLoad(&conv[base + tau + ii]);
                /* Accumulate the product of forward and convolved factors */
                v2dBlk = vec_madd(v2dFwd, v2dConv, v2dBlk);
            }
            /* Add the block accumulation to the Blocked Kahan accumulator */
            rbdIntegralKahanAddV2dVsx(&acc, v2dBlk);
            tau += (RBD_INTEGRAL_KAHAN_BLOCK * V2D);
        }

        /* Is at least 1 time instant remaining? */
        if (tau < time) {
            /* Initialize Blocked Kahan value */
            v2dBlk = v2dZeros;
            /* For each time instants inside the current Kahan Block (blocks of 2 time instants)... */
            while ((tau + V2D) <= time) {
                /* Retrieve the forward and convolved factors */
                v2dFwd = vectorLoad(&fwd[tau]);
                v2dConv = vectorLoad(&conv[base + tau]);
                /* Accumulate the product of forward and convolved factors */
                v2dBlk = vec_madd(v2dFwd, v2dConv, v2dBlk);
                tau += V2D;
            }
            /* Is 1 time instant remaining? */
            if (tau < time) {
                /* Retrieve the forward and convolved factors */
                v2dFwd = vec_insert(fwd[tau], v2dZeros, 0);
                v2dConv = vec_insert(conv[base + tau], v2dZeros, 0);
                /* Accumulate the product of forward and convolved factors */
                v2dBlk = vec_madd(v2dFwd, v2dConv, v2dBlk);
            }
            /* Add the block accumulation to the Blocked Kahan accumulator */
            rbdIntegralKahanAddV2dVsx(&acc, v2dBlk);
        }

        /* External boundary nodes: Lane 0 = 0.5 * F(0) * G(t), Lane 1 = 0.5 * F(t) * G(0) */
        /* Retrieve [F(0), F(t)] */
        v2dFwd = vec_insert(fwd[0], v2dZeros, 0);
        v2dFwd = vec_mul(vec_insert(fwd[time], v2dFwd, 1), v2dHalfs);
        /* Retrieve [G(t), G(0)] */
        v2dConv = vec_insert(conv[base], v2dZeros, 0);
        v2dConv = vec_insert(conv[base + time], v2dConv, 1);
        /* Accumulate the product of products for the two boundary nodes using Kahan summation */
        rbdIntegralKahanAddMulV2dVsx(&acc, v2dFwd, v2dConv);
    }
    else {
        /* For each internal time instant to be processed (blocks of 2 time instants)... */
        while ((tau + V2D) <= time) {
            /* Compute [\prod_{i=0}^{M-1}{f_i(\tau)}, \prod_{i=0}^{M-1}{f_i(\tau+1)}] */
            v2dFwd = rbdIntegralEvalForwardV2dVsx(config, tau);
            /* Compute [\prod_{j=0}^{K-1}{h_j(t-\tau)}, \prod_{j=0}^{K-1}{h_j(t-\tau-1)}] */
            v2dConv = rbdIntegralEvalConvolvedTauV2dVsx(config, time, tau);
            /* Accumulate the product of products using Kahan summation */
            rbdIntegralKahanAddMulV2dVsx(&acc, v2dFwd, v2dConv);
            tau += V2D;
        }

        /* Is 1 internal time instant remaining? */
        if (tau < time) {
            /* Compute [\prod_{i=0}^{M-1}{f_i(\tau)}, 0] */
            v2dFwd = rbdIntegralEvalForwardV1dVsx(config, tau);
            /* Compute [\prod_{j=0}^{K-1}{h_j(t-\tau)}, 0] */
            v2dConv = rbdIntegralEvalConvolvedV1dVsx(config, time, tau);
            /* Accumulate the product of products using Kahan summation */
            rbdIntegralKahanAddMulV2dVsx(&acc, v2dFwd, v2dConv);
        }

        /* External boundary nodes: Lane 0 = 0.5 * F(0) * G(t), Lane 1 = 0.5 * F(t) * G(0) */
        /* Compute [0.5 \cdot \prod_{i=0}^{M-1}{f_i(0)}, 0.5 \cdot \prod_{i=0}^{M-1}{f_i(t)}] */
        v2dFwd = vec_mul(vec_mergeh(rbdIntegralEvalForwardV1dVsx(config, 0U),
                rbdIntegralEvalForwardV1dVsx(config, time)),
                v2dHalfs);
        /* Compute [\prod_{j=0}^{K-1}{h_j(t)}, \prod_{j=0}^{K-1}{h_j(0)}] */
        v2dConv = vec_mergeh(rbdIntegralEvalConvolvedV1dVsx(config, time, 0U),
                rbdIntegralEvalConvolvedV1dVsx(config, time, time));
        /* Accumulate the product of products using Kahan summation */
        rbdIntegralKahanAddMulV2dVsx(&acc, v2dFwd, v2dConv);
    }

    /* Horizontal compensated sum and scale by deltaT */
    return vec_mul(rbdIntegralKahanHsumV2dVsx(&acc), vec_splats(config->deltaT));
}

/**
 * rbdIntegralStepAgeV2dVsx
 *
 * Compute trapezoidal integral with equivalent-age offset and linear interpolation
 * at 2 consecutive time instants [time, time + 1] with POWER8 VSX 128bit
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
 *  and internal Kahan compensated summation exploiting POWER8 VSX 128bit
 *
 * Parameters:
 *      config: RBD integral configuration (with RBD_INTEGRAL_FLAG_EQUIVALENT_AGE set)
 *      time: base time instant (must be >= 1)
 *
 * Return (double64x2):
 *  Computed integral values [I(time), I(time + 1)]
 */
static FUNCTION_TARGET("vsx") double64x2 rbdIntegralStepAgeV2dVsx(
        const struct rbdIntegralConfig *config,
        unsigned int time)
{
    struct rbdIntegralKahanAccV2dVsx acc;
    unsigned int tau;
    unsigned int ii;
    size_t cIdx;
    size_t cIdx0;
    size_t cIdx1;
    const double *fwd;
    const double *conv;
    const unsigned int *ageOffsets;
    const double *ageFracs;
    double64x2 v2dFwd;
    double64x2 v2dC0;
    double64x2 v2dC1;
    double64x2 v2dEps;
    double64x2 v2dConv;
    double64x2 v2dBlk;

    /* Initialize the Kahan summation accumulator */
    rbdIntegralKahanInitV2dVsx(&acc);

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
                v2dFwd = vec_splats(fwd[tau + ii]);
                v2dC0 = vectorLoad(&conv[cIdx]);
                v2dC1 = vectorLoad(&conv[cIdx + 1U]);
                v2dEps = vec_splats(ageFracs[tau + ii]);
                v2dConv = vec_madd(v2dEps, vec_sub(v2dC1, v2dC0), v2dC0);
                v2dBlk = vec_madd(v2dFwd, v2dConv, v2dBlk);
            }
            rbdIntegralKahanAddV2dVsx(&acc, v2dBlk);
            tau += RBD_INTEGRAL_KAHAN_BLOCK;
        }
        if (tau < time) {
            v2dBlk = v2dZeros;
            for (; tau < time; ++tau) {
                cIdx = (size_t)(time - tau) + (size_t)ageOffsets[tau];
                v2dFwd = vec_splats(fwd[tau]);
                v2dC0 = vectorLoad(&conv[cIdx]);
                v2dC1 = vectorLoad(&conv[cIdx + 1U]);
                v2dEps = vec_splats(ageFracs[tau]);
                v2dConv = vec_madd(v2dEps, vec_sub(v2dC1, v2dC0), v2dC0);
                v2dBlk = vec_madd(v2dFwd, v2dConv, v2dBlk);
            }
            rbdIntegralKahanAddV2dVsx(&acc, v2dBlk);
        }

        /* Left boundary node: tau = 0, weight 0.5 on both lanes */
        cIdx = (size_t)time + (size_t)ageOffsets[0];
        v2dC0 = vectorLoad(&conv[cIdx]);
        if (ageFracs[0] != 0.0) {
            v2dC1 = vectorLoad(&conv[cIdx + 1U]);
            v2dEps = vec_splats(ageFracs[0]);
            v2dConv = vec_madd(v2dEps, vec_sub(v2dC1, v2dC0), v2dC0);
        }
        else {
            v2dConv = v2dC0;
        }
        v2dBlk = vec_mul(vec_splats(fwd[0]), v2dConv);

        /* Right boundary node: Lane 0 at tau = time, Lane 1 at tau = time + 1, weight 0.5 */
        cIdx0 = (size_t)ageOffsets[time];
        cIdx1 = (size_t)ageOffsets[time + 1U];
        v2dC0 = vec_insert(conv[cIdx0], v2dZeros, 0);
        v2dC0 = vec_insert(conv[cIdx1], v2dC0, 1);
        v2dC1 = vec_insert(conv[cIdx0 + 1U], v2dZeros, 0);
        v2dC1 = vec_insert(conv[cIdx1 + 1U], v2dC1, 1);
        v2dEps = vectorLoad(&ageFracs[time]);
        v2dConv = vec_madd(v2dEps, vec_sub(v2dC1, v2dC0), v2dC0);
        v2dBlk = vec_madd(vectorLoad(&fwd[time]), v2dConv, v2dBlk);

        /* Scale external nodes by trapezoidal weight 0.5 */
        v2dBlk = vec_mul(v2dBlk, v2dHalfs);

        /* Extra internal node for Lane 1 (I(time + 1)) at tau = time: weight 1.0 */
        v2dC0 = vec_insert(conv[cIdx0 + 1U], v2dZeros, 1);
        v2dC1 = vec_insert(conv[cIdx0 + 2U], v2dZeros, 1);
        v2dEps = vec_splats(ageFracs[time]);
        v2dConv = vec_madd(v2dEps, vec_sub(v2dC1, v2dC0), v2dC0);
        v2dFwd = vec_insert(fwd[time], v2dZeros, 1);
        v2dBlk = vec_madd(v2dFwd, v2dConv, v2dBlk);

        rbdIntegralKahanAddV2dVsx(&acc, v2dBlk);
    }
    else {
        /* Generic fallback for M == 0 or unreduced M > 1 */
        for (tau = 1U; tau < time; ++tau) {
            cIdx = (size_t)(time - tau) + (size_t)ageOffsets[tau];
            v2dFwd = rbdIntegralEvalForwardBroadcastV2dVsx(config, tau);
            v2dC0 = vectorLoad(&conv[cIdx]);
            v2dC1 = vectorLoad(&conv[cIdx + 1U]);
            v2dEps = vec_splats(ageFracs[tau]);
            v2dConv = vec_madd(v2dEps, vec_sub(v2dC1, v2dC0), v2dC0);
            rbdIntegralKahanAddMulV2dVsx(&acc, v2dFwd, v2dConv);
        }

        /* Left boundary node: tau = 0 */
        cIdx = (size_t)time + (size_t)ageOffsets[0];
        v2dC0 = vectorLoad(&conv[cIdx]);
        if (ageFracs[0] != 0.0) {
            v2dC1 = vectorLoad(&conv[cIdx + 1U]);
            v2dEps = vec_splats(ageFracs[0]);
            v2dConv = vec_madd(v2dEps, vec_sub(v2dC1, v2dC0), v2dC0);
        }
        else {
            v2dConv = v2dC0;
        }
        v2dFwd = vec_mul(rbdIntegralEvalForwardBroadcastV2dVsx(config, 0U), v2dHalfs);
        rbdIntegralKahanAddMulV2dVsx(&acc, v2dFwd, v2dConv);

        /* Right boundary node: Lane 0 at tau = time, Lane 1 at tau = time + 1 */
        cIdx0 = (size_t)ageOffsets[time];
        cIdx1 = (size_t)ageOffsets[time + 1U];
        v2dC0 = vec_insert(conv[cIdx0], v2dZeros, 0);
        v2dC0 = vec_insert(conv[cIdx1], v2dC0, 1);
        v2dC1 = vec_insert(conv[cIdx0 + 1U], v2dZeros, 0);
        v2dC1 = vec_insert(conv[cIdx1 + 1U], v2dC1, 1);
        v2dEps = vectorLoad(&ageFracs[time]);
        v2dConv = vec_madd(v2dEps, vec_sub(v2dC1, v2dC0), v2dC0);
        v2dFwd = vec_mul(rbdIntegralEvalForwardV2dVsx(config, time), v2dHalfs);
        rbdIntegralKahanAddMulV2dVsx(&acc, v2dFwd, v2dConv);

        /* Extra internal node for Lane 1 (I(time + 1)) at tau = time */
        v2dC0 = vec_insert(conv[cIdx0 + 1U], v2dZeros, 1);
        v2dC1 = vec_insert(conv[cIdx0 + 2U], v2dZeros, 1);
        v2dEps = vec_splats(ageFracs[time]);
        v2dConv = vec_madd(v2dEps, vec_sub(v2dC1, v2dC0), v2dC0);
        v2dFwd = vec_mergeh(v2dZeros, rbdIntegralEvalForwardV1dVsx(config, time));
        rbdIntegralKahanAddMulV2dVsx(&acc, v2dFwd, v2dConv);
    }

    /* Finalize and scale by deltaT: lanes are already [I(time), I(time + 1)] */
    return vec_mul(rbdIntegralKahanFinalizeV2dVsx(&acc), vec_splats(config->deltaT));
}

/**
 * rbdIntegralStepAgeV1dVsx
 *
 * Compute trapezoidal integral with equivalent-age offset and linear interpolation
 * at a single time instant with POWER8 VSX 128bit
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
 *  exploiting POWER8 VSX 128bit (2 tau nodes in parallel + horizontal compensated reduction)
 *
 * Parameters:
 *      config: RBD integral configuration (with RBD_INTEGRAL_FLAG_EQUIVALENT_AGE set)
 *      time: current time instant (must be >= 1)
 *
 * Return (double64x2):
 *  Computed integral value in Lane 0
 */
static FUNCTION_TARGET("vsx") double64x2 rbdIntegralStepAgeV1dVsx(
        const struct rbdIntegralConfig *config,
        unsigned int time)
{
    struct rbdIntegralKahanAccV2dVsx acc;
    unsigned int tau;
    unsigned int ii;
    size_t cIdx0;
    size_t cIdx1;
    const double *fwd;
    const double *conv;
    const unsigned int *ageOffsets;
    const double *ageFracs;
    double64x2 v2dFwd;
    double64x2 v2dC0;
    double64x2 v2dC1;
    double64x2 v2dEps;
    double64x2 v2dConv;
    double64x2 v2dBlk;

    /* Initialize the Kahan summation accumulator */
    rbdIntegralKahanInitV2dVsx(&acc);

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
                v2dFwd = vectorLoad(&fwd[tau + ii]);
                v2dC0 = vec_insert(conv[cIdx0], v2dZeros, 0);
                v2dC0 = vec_insert(conv[cIdx1], v2dC0, 1);
                v2dC1 = vec_insert(conv[cIdx0 + 1U], v2dZeros, 0);
                v2dC1 = vec_insert(conv[cIdx1 + 1U], v2dC1, 1);
                v2dEps = vectorLoad(&ageFracs[tau + ii]);
                v2dConv = vec_madd(v2dEps, vec_sub(v2dC1, v2dC0), v2dC0);
                v2dBlk = vec_madd(v2dFwd, v2dConv, v2dBlk);
            }
            rbdIntegralKahanAddV2dVsx(&acc, v2dBlk);
            tau += (RBD_INTEGRAL_KAHAN_BLOCK * V2D);
        }

        /* Is at least 1 internal time instant remaining? */
        if (tau < time) {
            v2dBlk = v2dZeros;
            while ((tau + V2D) <= time) {
                cIdx0 = (size_t)(time - tau) + (size_t)ageOffsets[tau];
                cIdx1 = (size_t)(time - (tau + 1U)) + (size_t)ageOffsets[tau + 1U];
                v2dFwd = vectorLoad(&fwd[tau]);
                v2dC0 = vec_insert(conv[cIdx0], v2dZeros, 0);
                v2dC0 = vec_insert(conv[cIdx1], v2dC0, 1);
                v2dC1 = vec_insert(conv[cIdx0 + 1U], v2dZeros, 0);
                v2dC1 = vec_insert(conv[cIdx1 + 1U], v2dC1, 1);
                v2dEps = vectorLoad(&ageFracs[tau]);
                v2dConv = vec_madd(v2dEps, vec_sub(v2dC1, v2dC0), v2dC0);
                v2dBlk = vec_madd(v2dFwd, v2dConv, v2dBlk);
                tau += V2D;
            }
            if (tau < time) {
                cIdx0 = (size_t)(time - tau) + (size_t)ageOffsets[tau];
                v2dFwd = vec_insert(fwd[tau], v2dZeros, 0);
                v2dC0 = vec_insert(conv[cIdx0], v2dZeros, 0);
                v2dC1 = vec_insert(conv[cIdx0 + 1U], v2dZeros, 0);
                v2dEps = vec_insert(ageFracs[tau], v2dZeros, 0);
                v2dConv = vec_madd(v2dEps, vec_sub(v2dC1, v2dC0), v2dC0);
                v2dBlk = vec_madd(v2dFwd, v2dConv, v2dBlk);
            }
            rbdIntegralKahanAddV2dVsx(&acc, v2dBlk);
        }

        /* External boundary nodes: Lane 0 = tau = 0, Lane 1 = tau = time, weight 0.5 */
        cIdx0 = (size_t)time + (size_t)ageOffsets[0];
        cIdx1 = (size_t)ageOffsets[time];
        v2dC0 = vec_insert(conv[cIdx0], v2dZeros, 0);
        v2dC0 = vec_insert(conv[cIdx1], v2dC0, 1);
        if (ageFracs[0] != 0.0) {
            v2dC1 = vec_insert(conv[cIdx0 + 1U], v2dZeros, 0);
            v2dEps = vec_insert(ageFracs[0], v2dZeros, 0);
        }
        else {
            v2dC1 = v2dZeros;
            v2dEps = v2dZeros;
        }
        v2dC1 = vec_insert(conv[cIdx1 + 1U], v2dC1, 1);
        v2dEps = vec_insert(ageFracs[time], v2dEps, 1);
        v2dConv = vec_madd(v2dEps, vec_sub(v2dC1, v2dC0), v2dC0);

        v2dFwd = vec_insert(fwd[0], v2dZeros, 0);
        v2dFwd = vec_mul(vec_insert(fwd[time], v2dFwd, 1), v2dHalfs);
        rbdIntegralKahanAddMulV2dVsx(&acc, v2dFwd, v2dConv);
    }
    else {
        /* Generic fallback for M == 0 or unreduced M > 1 */
        while ((tau + V2D) <= time) {
            cIdx0 = (size_t)(time - tau) + (size_t)ageOffsets[tau];
            cIdx1 = (size_t)(time - (tau + 1U)) + (size_t)ageOffsets[tau + 1U];
            v2dFwd = rbdIntegralEvalForwardV2dVsx(config, tau);
            v2dC0 = vec_insert(conv[cIdx0], v2dZeros, 0);
            v2dC0 = vec_insert(conv[cIdx1], v2dC0, 1);
            v2dC1 = vec_insert(conv[cIdx0 + 1U], v2dZeros, 0);
            v2dC1 = vec_insert(conv[cIdx1 + 1U], v2dC1, 1);
            v2dEps = vectorLoad(&ageFracs[tau]);
            v2dConv = vec_madd(v2dEps, vec_sub(v2dC1, v2dC0), v2dC0);
            rbdIntegralKahanAddMulV2dVsx(&acc, v2dFwd, v2dConv);
            tau += V2D;
        }
        if (tau < time) {
            cIdx0 = (size_t)(time - tau) + (size_t)ageOffsets[tau];
            v2dFwd = rbdIntegralEvalForwardV1dVsx(config, tau);
            v2dC0 = vec_insert(conv[cIdx0], v2dZeros, 0);
            v2dC1 = vec_insert(conv[cIdx0 + 1U], v2dZeros, 0);
            v2dEps = vec_insert(ageFracs[tau], v2dZeros, 0);
            v2dConv = vec_madd(v2dEps, vec_sub(v2dC1, v2dC0), v2dC0);
            rbdIntegralKahanAddMulV2dVsx(&acc, v2dFwd, v2dConv);
        }

        /* External boundary nodes: Lane 0 = tau = 0, Lane 1 = tau = time, weight 0.5 */
        cIdx0 = (size_t)time + (size_t)ageOffsets[0];
        cIdx1 = (size_t)ageOffsets[time];
        v2dC0 = vec_insert(conv[cIdx0], v2dZeros, 0);
        v2dC0 = vec_insert(conv[cIdx1], v2dC0, 1);
        if (ageFracs[0] != 0.0) {
            v2dC1 = vec_insert(conv[cIdx0 + 1U], v2dZeros, 0);
            v2dEps = vec_insert(ageFracs[0], v2dZeros, 0);
        }
        else {
            v2dC1 = v2dZeros;
            v2dEps = v2dZeros;
        }
        v2dC1 = vec_insert(conv[cIdx1 + 1U], v2dC1, 1);
        v2dEps = vec_insert(ageFracs[time], v2dEps, 1);
        v2dConv = vec_madd(v2dEps, vec_sub(v2dC1, v2dC0), v2dC0);

        v2dFwd = vec_mul(vec_mergeh(rbdIntegralEvalForwardV1dVsx(config, 0U),
                rbdIntegralEvalForwardV1dVsx(config, time)),
                v2dHalfs);
        rbdIntegralKahanAddMulV2dVsx(&acc, v2dFwd, v2dConv);
    }

    /* Horizontal compensated sum and scale by deltaT */
    return vec_mul(rbdIntegralKahanHsumV2dVsx(&acc), vec_splats(config->deltaT));
}


#endif /* defined(ARCH_POWER8) && (CPU_ENABLE_SIMD != 0) */
