/*
 *  Component: integral_aarch64_neon.c
 *  Compute integral for RBD management - Optimized using AArch64 NEON instruction set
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
#include "../integral_aarch64.h"
#include "../../fft.h"


/**
 * Vector of Kahan compensated accumulator for AArch64 NEON 128bit
 */
struct rbdIntegralKahanAccV2dNeon
{
    float64x2_t sum;                        /* Accumulated compensated sum */
    float64x2_t c;                          /* Kahan compensation error term */
};

/**
 * Vector of Kahan compensated accumulator for AArch64 NEON 64bit
 */
struct rbdIntegralKahanAccV1dNeon
{
    float64x1_t sum;                        /* Accumulated compensated sum */
    float64x1_t c;                          /* Kahan compensation error term */
};


static int rbdIntegralReduceForwardV2dNeon(const double * const *factors, unsigned int numFactors, unsigned int numTimes, double *output);
static int rbdIntegralPrepareReversedV2dNeon(const double * const *factors, unsigned int numFactors, unsigned int numTimes, unsigned char alreadyReversed, double *output);
static float64x2_t rbdIntegralStepV2dNeon(const struct rbdIntegralConfig *config, unsigned int time);
static float64x1_t rbdIntegralStepV1dNeon(const struct rbdIntegralConfig *config, unsigned int time);
static float64x2_t rbdIntegralStepAgeV2dNeon(const struct rbdIntegralConfig *config, unsigned int time);
static float64x1_t rbdIntegralStepAgeV1dNeon(const struct rbdIntegralConfig *config, unsigned int time);


/**
 * rbdIntegralKahanInitV2dNeon
 *
 * Initialize internal Kahan summation accumulator with AArch64 NEON 128bit
 *
 * Input:
 *      None
 *
 * Output:
 *      struct rbdIntegralKahanAccV2dNeon *acc
 *
 * Description:
 *  This function initializes the internal Kahan summation accumulator
 *  exploiting AArch64 NEON 128bit
 *
 * Parameters:
 *      acc: Kahan summation accumulator to be initialized
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("+simd") void rbdIntegralKahanInitV2dNeon(
        struct rbdIntegralKahanAccV2dNeon *acc)
{
    /* Initialize the Kahan summation accumulator */
    acc->sum = v2dZeros;
    acc->c = v2dZeros;
}

/**
 * rbdIntegralKahanAddV2dNeon
 *
 * Accumulate a value using Kahan's method with AArch64 NEON 128bit
 *
 * Input:
 *      struct rbdIntegralKahanAccV2dNeon *acc
 *      float64x2_t val
 *
 * Output:
 *      struct rbdIntegralKahanAccV2dNeon *acc
 *
 * Description:
 *  This function accumulates a value using Kahan's method
 *  exploiting AArch64 NEON 128bit
 *
 * Parameters:
 *      acc: Kahan summation accumulator
 *      val: value to be added
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("+simd") void rbdIntegralKahanAddV2dNeon(
        struct rbdIntegralKahanAccV2dNeon *acc,
        float64x2_t val)
{
    float64x2_t v2dY;
    float64x2_t v2dTSum;

    /* Accumulate the value using Kahan's method */
    v2dY = vsubq_f64(val, acc->c);
    v2dTSum = vaddq_f64(acc->sum, v2dY);
    acc->c = vsubq_f64(vsubq_f64(v2dTSum, acc->sum), v2dY);
    acc->sum = v2dTSum;
}

/**
 * rbdIntegralKahanAddV1dNeon
 *
 * Accumulate a value using Kahan's method with AArch64 NEON 64bit
 *
 * Input:
 *      struct rbdIntegralKahanAccV1dNeon *acc
 *      float64x1_t val
 *
 * Output:
 *      struct rbdIntegralKahanAccV1dNeon *acc
 *
 * Description:
 *  This function accumulates a value using Kahan's method
 *  exploiting AArch64 NEON 64bit
 *
 * Parameters:
 *      acc: Kahan summation accumulator
 *      val: value to be added
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("+simd") void rbdIntegralKahanAddV1dNeon(
        struct rbdIntegralKahanAccV1dNeon *acc,
        float64x1_t val)
{
    float64x1_t v1dY;
    float64x1_t v1dTSum;

    /* Accumulate the value using Kahan's method */
    v1dY = vsub_f64(val, acc->c);
    v1dTSum = vadd_f64(acc->sum, v1dY);
    acc->c = vsub_f64(vsub_f64(v1dTSum, acc->sum), v1dY);
    acc->sum = v1dTSum;
}

/**
 * rbdIntegralKahanAddMulV2dNeon
 *
 * Accumulate a product of two values using Kahan's method with AArch64 NEON 128bit
 *
 * Input:
 *      struct rbdIntegralKahanAccV2dNeon *acc
 *      float64x2_t valA
 *      float64x2_t valB
 *
 * Output:
 *      struct rbdIntegralKahanAccV2dNeon *acc
 *
 * Description:
 *  This function accumulates the product (valA * valB) using Kahan's method
 *  with fused multiply-subtract exploiting AArch64 NEON 128bit
 *
 * Parameters:
 *      acc: Kahan summation accumulator
 *      valA: first factor to be multiplied
 *      valB: second factor to be multiplied
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("+simd") void rbdIntegralKahanAddMulV2dNeon(
        struct rbdIntegralKahanAccV2dNeon *acc,
        float64x2_t valA,
        float64x2_t valB)
{
    float64x2_t v2dMinusY;
    float64x2_t v2dTSum;

    /**
     * Accumulate the product (valA * valB) using Kahan's method.
     * NEON vfmsq_f64(a, b, c) computes (a - b * c), yielding -y = c - (valA * valB)
     */
    v2dMinusY = vfmsq_f64(acc->c, valA, valB);
    v2dTSum = vsubq_f64(acc->sum, v2dMinusY);
    acc->c = vaddq_f64(vsubq_f64(v2dTSum, acc->sum), v2dMinusY);
    acc->sum = v2dTSum;
}

/**
 * rbdIntegralKahanFinalizeV2dNeon
 *
 * Finalize the compensated accumulated sum using Kahan's method with AArch64 NEON 128bit
 *
 * Input:
 *      const struct rbdIntegralKahanAccV2dNeon *acc
 *
 * Output:
 *      None
 *
 * Description:
 *  This function finalizes the computation of the compensated accumulated sum
 *  exploiting AArch64 NEON 128bit
 *
 * Parameters:
 *      acc: Kahan summation accumulator
 *
 * Return (float64x2_t):
 *  The compensated accumulated sum
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("+simd") float64x2_t rbdIntegralKahanFinalizeV2dNeon(
        const struct rbdIntegralKahanAccV2dNeon *acc)
{
    /* Return the accumulated sum compensated using Kahan's method */
    return vsubq_f64(acc->sum, acc->c);
}

/**
 * rbdIntegralKahanFinalizeV1dNeon
 *
 * Finalize the compensated accumulated sum using Kahan's method with AArch64 NEON 64bit
 *
 * Input:
 *      const struct rbdIntegralKahanAccV1dNeon *acc
 *
 * Output:
 *      None
 *
 * Description:
 *  This function finalizes the computation of the compensated accumulated sum
 *  exploiting AArch64 NEON 64bit
 *
 * Parameters:
 *      acc: Kahan summation accumulator
 *
 * Return (float64x1_t):
 *  The compensated accumulated sum
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("+simd") float64x1_t rbdIntegralKahanFinalizeV1dNeon(
        const struct rbdIntegralKahanAccV1dNeon *acc)
{
    /* Return the accumulated sum compensated using Kahan's method */
    return vsub_f64(acc->sum, acc->c);
}

/**
 * rbdIntegralKahanPeekAddV2dNeon
 *
 * Add a value to a Kahan accumulator without mutating it with AArch64 NEON 128bit
 *
 * Input:
 *      const struct rbdIntegralKahanAccV2dNeon *acc
 *      float64x2_t val
 *
 * Output:
 *      None
 *
 * Description:
 *  This function adds a value to a Kahan accumulator using Kahan's method
 *  without updating the accumulator exploiting AArch64 NEON 128bit
 *
 * Parameters:
 *      acc: Kahan summation accumulator
 *      val: value to be added
 *
 * Return (float64x2_t):
 *  The compensated accumulated sum
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("+simd") float64x2_t rbdIntegralKahanPeekAddV2dNeon(
        const struct rbdIntegralKahanAccV2dNeon *acc,
        float64x2_t val)
{
    struct rbdIntegralKahanAccV2dNeon tmp;

    /* Create a copy of the Kahan summation accumulator */
    tmp = *acc;
    /* Add the value to the temporary Kahan accumulator and finalize the result */
    rbdIntegralKahanAddV2dNeon(&tmp, val);
    return rbdIntegralKahanFinalizeV2dNeon(&tmp);
}

/**
 * rbdIntegralKahanPeekAddV1dNeon
 *
 * Add a value to a Kahan accumulator without mutating it with AArch64 NEON 64bit
 *
 * Input:
 *      const struct rbdIntegralKahanAccV1dNeon *acc
 *      float64x1_t val
 *
 * Output:
 *      None
 *
 * Description:
 *  This function adds a value to a Kahan accumulator using Kahan's method
 *  without updating the accumulator exploiting AArch64 NEON 64bit
 *
 * Parameters:
 *      acc: Kahan summation accumulator
 *      val: value to be added
 *
 * Return (float64x1_t):
 *  The compensated accumulated sum
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("+simd") float64x1_t rbdIntegralKahanPeekAddV1dNeon(
        const struct rbdIntegralKahanAccV1dNeon *acc,
        float64x1_t val)
{
    struct rbdIntegralKahanAccV1dNeon tmp;

    /* Create a copy of the Kahan summation accumulator */
    tmp = *acc;
    /* Add the value to the temporary Kahan accumulator and finalize the result */
    rbdIntegralKahanAddV1dNeon(&tmp, val);
    return rbdIntegralKahanFinalizeV1dNeon(&tmp);
}

/**
 * rbdIntegralKahanHsumV2dNeon
 *
 * Horizontally merge lanes of a Kahan accumulator with AArch64 NEON 128bit
 *
 * Input:
 *      const struct rbdIntegralKahanAccV2dNeon *acc
 *
 * Output:
 *      None
 *
 * Description:
 *  This function performs the horizontal merge of all lanes of a vector Kahan accumulator
 *  exploiting AArch64 NEON 128bit
 *
 * Parameters:
 *      acc: Kahan summation accumulator
 *
 * Return (float64x1_t):
 *  The horizontally merged accumulated sum
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("+simd") float64x1_t rbdIntegralKahanHsumV2dNeon(
        const struct rbdIntegralKahanAccV2dNeon *acc)
{
    struct rbdIntegralKahanAccV1dNeon merged;

    merged.sum = vget_low_f64(acc->sum);
    merged.c = vget_low_f64(acc->c);

    /* Merge Lane 1 sum and negated compensation term into Lane 0 */
    rbdIntegralKahanAddV1dNeon(&merged, vget_high_f64(acc->sum));
    rbdIntegralKahanAddV1dNeon(&merged, vneg_f64(vget_high_f64(acc->c)));

    return rbdIntegralKahanFinalizeV1dNeon(&merged);
}

/**
 * rbdIntegralEvalForwardV1dNeon
 *
 * Evaluate product of forward factors at the current time instant with AArch64 NEON 64bit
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
 *  exploiting AArch64 NEON 64bit
 *
 * Parameters:
 *      config: RBD integral configuration
 *      time: current time instant
 *
 * Return (float64x1_t):
 *  The product of forward factors at the current time instant
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("+simd") float64x1_t rbdIntegralEvalForwardV1dNeon(
        const struct rbdIntegralConfig *config,
        unsigned int time)
{
    float64x1_t v1dProd;
    unsigned int idx;

    /* The product of M forward factors is 1 when M is 0 */
    if (config->numForward == 0U) {
        return v1dOnes;
    }

    /* Perform the product of the M forward factors */
    v1dProd = vld1_f64(&config->forwardFactors[0][time]);
    for (idx = 1U; idx < config->numForward; ++idx) {
        v1dProd = vmul_f64(v1dProd, vld1_f64(&config->forwardFactors[idx][time]));
    }

    return v1dProd;
}

/**
 * rbdIntegralEvalForwardBroadcastV2dNeon
 *
 * Evaluate product of forward factors at the current time instant with AArch64 NEON 128bit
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
 *  exploiting AArch64 NEON 128bit
 *
 * Parameters:
 *      config: RBD integral configuration
 *      time: current time instant
 *
 * Return (float64x2_t):
 *  The product of forward factors at the current time instant
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("+simd") float64x2_t rbdIntegralEvalForwardBroadcastV2dNeon(
        const struct rbdIntegralConfig *config,
        unsigned int time)
{
    float64x2_t v2dProd;
    unsigned int idx;

    /* The product of M forward factors is 1 when M is 0 */
    if (config->numForward == 0U) {
        return v2dOnes;
    }

    /* Perform the product of the M forward factors */
    v2dProd = vld1q_dup_f64(&config->forwardFactors[0][time]);
    for (idx = 1U; idx < config->numForward; ++idx) {
        v2dProd = vmulq_f64(v2dProd, vld1q_dup_f64(&config->forwardFactors[idx][time]));
    }

    return v2dProd;
}

/**
 * rbdIntegralEvalForwardV2dNeon
 *
 * Evaluate product of forward factors at the time instants [time, time + 1] with AArch64 NEON 128bit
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
 *  exploiting AArch64 NEON 128bit
 *
 * Parameters:
 *      config: RBD integral configuration
 *      time: current time instants
 *
 * Return (float64x2_t):
 *  The product of forward factors at the current time instants
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("+simd") float64x2_t rbdIntegralEvalForwardV2dNeon(
        const struct rbdIntegralConfig *config,
        unsigned int time)
{
    float64x2_t v2dProd;
    unsigned int idx;

    /* The product of M forward factors is 1 when M is 0 */
    if (config->numForward == 0U) {
        return v2dOnes;
    }

    /* Perform the product of the M forward factors */
    v2dProd = vld1q_f64(&config->forwardFactors[0][time]);
    for (idx = 1U; idx < config->numForward; ++idx) {
        v2dProd = vmulq_f64(v2dProd, vld1q_f64(&config->forwardFactors[idx][time]));
    }

    return v2dProd;
}

/**
 * rbdIntegralEvalConvolvedV1dNeon
 *
 * Evaluate product of convolved factors at the current shifted time instant (time - tau)
 * with AArch64 NEON 64bit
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
 *  exploiting AArch64 NEON 64bit
 *
 * Parameters:
 *      config: RBD integral configuration
 *      time: current time instant
 *      tau: current shift time instant
 *
 * Return (float64x1_t):
 *  The product of convolved factors at the current shifted time instant
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("+simd") float64x1_t rbdIntegralEvalConvolvedV1dNeon(
        const struct rbdIntegralConfig *config,
        unsigned int time,
        unsigned int tau)
{
    float64x1_t v1dProd;
    unsigned int idx;
    unsigned int cIdx;

    /* The product of K convolved factors is 1 when K is 0 */
    if (config->numConvolved == 0U) {
        return v1dOnes;
    }

    /* Compute the index of the shifted time instant */
    cIdx = ((config->flags & RBD_INTEGRAL_FLAG_CONVOLVED_REVERSED) != 0U)
         ? ((config->numTimes - 1U - time) + tau)
         : (time - tau);

    /* Perform the product of the K convolved factors */
    v1dProd = vld1_f64(&config->convolvedFactors[0][cIdx]);
    for (idx = 1U; idx < config->numConvolved; ++idx) {
        v1dProd = vmul_f64(v1dProd, vld1_f64(&config->convolvedFactors[idx][cIdx]));
    }

    return v1dProd;
}

/**
 * rbdIntegralEvalConvolvedBroadcastV2dNeon
 *
 * Evaluate product of convolved factors at the current shifted time instant (time - tau)
 * with AArch64 NEON 128bit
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
 *  exploiting AArch64 NEON 128bit
 *
 * Parameters:
 *      config: RBD integral configuration
 *      time: current time instant
 *      tau: current shift time instant
 *
 * Return (float64x2_t):
 *  The product of convolved factors at the current shifted time instant
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("+simd") float64x2_t rbdIntegralEvalConvolvedBroadcastV2dNeon(
        const struct rbdIntegralConfig *config,
        unsigned int time,
        unsigned int tau)
{
    float64x2_t v2dProd;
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
    v2dProd = vld1q_dup_f64(&config->convolvedFactors[0][cIdx]);
    for (idx = 1U; idx < config->numConvolved; ++idx) {
        v2dProd = vmulq_f64(v2dProd, vld1q_dup_f64(&config->convolvedFactors[idx][cIdx]));
    }

    return v2dProd;
}

/**
 * rbdIntegralEvalConvolvedPairV2dNeon
 *
 * Evaluate product of convolved factors for two consecutive target instants [time + 1, time] at shift tau
 * with AArch64 NEON 128bit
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
 *  exploiting AArch64 NEON 128bit.
 *  It is responsible to compute:
 * - G(time + 1 - tau)
 * - G(time - tau)
 *
 * Parameters:
 *      config: RBD integral configuration
 *      time: current time instant
 *      tau: current shift time instant
 *
 * Return (float64x2_t):
 *  The product of convolved factors at the current shifted time instants
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("+simd") float64x2_t rbdIntegralEvalConvolvedPairV2dNeon(
        const struct rbdIntegralConfig *config,
        unsigned int time,
        unsigned int tau)
{
    float64x2_t v2dProd;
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
        v2dProd = vld1q_f64(&config->convolvedFactors[0][baseIdx]);
        for (idx = 1U; idx < config->numConvolved; ++idx) {
            v2dProd = vmulq_f64(v2dProd, vld1q_f64(&config->convolvedFactors[idx][baseIdx]));
        }
        return v2dProd;
    }

    /* Base time (time + 1 - \tau) corresponds to index (time - \tau) */
    baseIdx = time - tau;
    /* Perform the product of the K convolved factors */
    v2dProd = vld1q_f64(&config->convolvedFactors[0][baseIdx]);
    for (idx = 1U; idx < config->numConvolved; ++idx) {
        v2dProd = vmulq_f64(v2dProd, vld1q_f64(&config->convolvedFactors[idx][baseIdx]));
    }
    /* Swap lanes to get K convolved factors at times [time + 1 - \tau, time - \tau] */
    return vextq_f64(v2dProd, v2dProd, 1);
}

/**
 * rbdIntegralEvalConvolvedTauV2dNeon
 *
 * Evaluate product of convolved factors for a single target instant time at [tau, tau + 1]
 * with AArch64 NEON 128bit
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
 *  exploiting AArch64 NEON 128bit.
 *  It is responsible to compute:
 * - G(time - tau)
 * - G(time - tau - 1)
 *
 * Parameters:
 *      config: RBD integral configuration
 *      time: current time instant
 *      tau: current shift time instant
 *
 * Return (float64x2_t):
 *  The product of convolved factors at the current shifted time instants
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("+simd") float64x2_t rbdIntegralEvalConvolvedTauV2dNeon(
        const struct rbdIntegralConfig *config,
        unsigned int time,
        unsigned int tau)
{
    float64x2_t v2dProd;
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
        v2dProd = vld1q_f64(&config->convolvedFactors[0][baseIdx]);
        for (idx = 1U; idx < config->numConvolved; ++idx) {
            v2dProd = vmulq_f64(v2dProd, vld1q_f64(&config->convolvedFactors[idx][baseIdx]));
        }
        return v2dProd;
    }

    /* Base time (time - \tau) corresponds to index (time - \tau - 1) */
    baseIdx = time - tau - 1U;
    /* Perform the product of the K convolved factors */
    v2dProd = vld1q_f64(&config->convolvedFactors[0][baseIdx]);
    for (idx = 1U; idx < config->numConvolved; ++idx) {
        v2dProd = vmulq_f64(v2dProd, vld1q_f64(&config->convolvedFactors[idx][baseIdx]));
    }
    /* Swap lanes to get K convolved factors at times [time - \tau, time - \tau - 1] */
    return vextq_f64(v2dProd, v2dProd, 1);
}


/**
 * rbdIntegralPrepareV2dNeon
 *
 * Prepare a thread-safe read-only integral configuration before SMP execution with AArch64 NEON 128bit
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
 *  reversed) into ws once in O(T) exploiting AArch64 NEON 128bit
 *
 * Parameters:
 *      srcConfig: source RBD integral configuration
 *      ws: optional reusable scratch workspace
 *      prepared: prepared thread-safe RBD integral data structure
 *
 * Return (int):
 *  0 if the thread-safe integral configuration has been successfully created, -1 otherwise
 */
HIDDEN FUNCTION_TARGET("+simd") int rbdIntegralPrepareV2dNeon(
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
            if (rbdIntegralReduceForwardV2dNeon(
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
            if (rbdIntegralPrepareReversedV2dNeon(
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
 * rbdIntegralRangeV2dNeon
 *
 * Compute trapezoidal integral over the half-open time range
 * [data->rangeStart, data->rangeEnd) with AArch64 NEON 128bit
 *
 * Input:
 *      struct rbdIntegralData *data
 *
 * Output:
 *      struct rbdIntegralData *data
 *
 * Description:
 *  This function computes the trapezoidal integral over the half-open
 *  time range [data->rangeStart, data->rangeEnd) exploiting AArch64 NEON 128bit
 *
 * Parameters:
 *      data: RBD integral batch data structure
 *
 * Return (int):
 *  0 if the RBD Integral has been successfully computed, -1 otherwise
 */
HIDDEN FUNCTION_TARGET("+simd") int rbdIntegralRangeV2dNeon(struct rbdIntegralData *data)
{
    const struct rbdIntegralConfig *config;
    double *output;
    unsigned int rangeStart;
    unsigned int rangeEnd;
    struct rbdIntegralKahanAccV2dNeon acc;
    struct rbdIntegralKahanAccV1dNeon accV1d;
    unsigned char isLocal;
    unsigned int idxStart;
    unsigned int idxEnd;
    unsigned int idx;
    float64x2_t v2dDeltaT;
    float64x2_t v2dCurr;
    float64x2_t v2dShift;
    float64x2_t v2dDelta;
    float64x2_t v2dPairSum;
    float64x2_t v2dOut;
    float64x1_t v1dCurr;
    float64x1_t v1dHalf;
    float64x1_t v1dOut;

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
        acc.sum = vld1q_dup_f64(&data->carry.sum);
        acc.c = vld1q_dup_f64(&data->carry.c);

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
            rbdIntegralKahanAddMulV2dNeon(&acc, rbdIntegralEvalForwardBroadcastV2dNeon(config, 0U), v2dHalfs);
            idx = 1U;
        }
        else {
            /* Resume directly from the accumulator */
            idx = idxStart;
        }

        v2dDeltaT = vld1q_dup_f64(&config->deltaT);

        /* For each time instant to be processed (blocks of 2 time instants)... */
        while ((idx + V2D) <= idxEnd) {
            /* Load [f0, f1] */
            v2dCurr = rbdIntegralEvalForwardV2dNeon(config, idx);
            /* Compute trapezoidal deltas: [0.5*f0, f0+0.5*f1] via vfmaq_f64(a, b, c) = a + b*c */
            v2dShift = vzip1q_f64(v2dZeros, v2dCurr);
            v2dDelta = vfmaq_f64(v2dShift, v2dCurr, v2dHalfs);

            /* Compute and store [output[idx], output[idx+1]] */
            v2dOut = vmulq_f64(rbdIntegralKahanPeekAddV2dNeon(&acc, v2dDelta), v2dDeltaT);
            vst1q_f64(&output[idx], v2dOut);

            /* Advance both lanes of running Kahan state by [f0+f1, f0+f1] */
            v2dPairSum = vaddq_f64(v2dCurr, vextq_f64(v2dCurr, v2dCurr, 1));
            rbdIntegralKahanAddV2dNeon(&acc, v2dPairSum);
            idx += V2D;
        }

        /* Extract low 64-bit lane for tail management */
        accV1d.sum = vget_low_f64(acc.sum);
        accV1d.c = vget_low_f64(acc.c);

        /* Is 1 time instant remaining? */
        if (idx < idxEnd) {
            /* Load f0 */
            v1dCurr = rbdIntegralEvalForwardV1dNeon(config, idx);
            /* Compute trapezoidal delta: 0.5*f0 */
            v1dHalf = vmul_f64(v1dCurr, v1dHalfs);
            /* Compute and store output[idx] */
            v1dOut = vmul_f64(rbdIntegralKahanPeekAddV1dNeon(&accV1d, v1dHalf), vget_low_f64(v2dDeltaT));
            vst1_f64(&output[idx], v1dOut);
            /* Update Kahan state adding f0 */
            rbdIntegralKahanAddV1dNeon(&accV1d, v1dCurr);
        }

        /* Store low lane back to scalar carry register */
        vst1_f64(&data->carry.sum, accV1d.sum);
        vst1_f64(&data->carry.c, accV1d.c);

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
            vst1q_f64(&output[idx], rbdIntegralStepAgeV2dNeon(config, idx));
            idx += V2D;
        }
        /* Is 1 time instant remaining? */
        if (idx < rangeEnd) {
            /* Compute remaining equivalent-age integral */
            vst1_f64(&output[idx], rbdIntegralStepAgeV1dNeon(config, idx));
        }
    }
    else {
        /* For each time instant to be processed (blocks of 2 time instants)... */
        while ((idx + V2D) <= rangeEnd) {
            /* Compute 2 consecutive convolution integrals at once */
            vst1q_f64(&output[idx], rbdIntegralStepV2dNeon(config, idx));
            idx += V2D;
        }
        /* Is 1 time instant remaining? */
        if (idx < rangeEnd) {
            /* Compute remaining convolution integral */
            vst1_f64(&output[idx], rbdIntegralStepV1dNeon(config, idx));
        }
    }

    return 0;
}

/**
 * rbdIntegralApplyOffsetV2dNeon
 *
 * Add scaled carry prefix offset to an integral range with AArch64 NEON 128bit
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
 *  exploiting AArch64 NEON 128bit
 *
 * Parameters:
 *      data: RBD integral batch data structure
 *
 * Return (int):
 *  0 in case of successful computation, -1 otherwise
 */
HIDDEN FUNCTION_TARGET("+simd") int rbdIntegralApplyOffsetV2dNeon(const struct rbdIntegralData *data)
{
    const struct rbdIntegralConfig *config;
    double *output;
    unsigned int rangeStart;
    unsigned int rangeEnd;
    unsigned int idxStart;
    unsigned int idxEnd;
    unsigned int idx;
    float64x1_t v1dOffset;
    float64x2_t v2dOffset;
    float64x2_t v2dVal;
    float64x1_t v1dVal;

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
    v1dOffset = vsub_f64(vld1_f64(&data->carry.sum), vld1_f64(&data->carry.c));
    v1dOffset = vmul_f64(v1dOffset, vld1_f64(&config->deltaT));
    v2dOffset = vcombine_f64(v1dOffset, v1dOffset);

    /* For each time instant to be processed (blocks of 2 time instants)... */
    idx = idxStart;
    while ((idx + V2D) <= idxEnd) {
        /* Add constant offset to both time instants */
        v2dVal = vld1q_f64(&output[idx]);
        v2dVal = vaddq_f64(v2dVal, v2dOffset);
        vst1q_f64(&output[idx], v2dVal);
        idx += V2D;
    }

    /* Is 1 time instant remaining? */
    if (idx < idxEnd) {
        /* Add constant offset to remaining time instant */
        v1dVal = vadd_f64(vld1_f64(&output[idx]), v1dOffset);
        vst1_f64(&output[idx], v1dVal);
    }

    return 0;
}

/**
 * rbdIntegralFftV2dNeon
 *
 * Compute trapezoidal integral through FFT convolution with AArch64 NEON 128bit
 *
 * Input:
 *      const struct rbdIntegralData *data
 *
 * Output:
 *      None
 *
 * Description:
 *  This function computes the trapezoidal integral over the full time range
 *  [0, data->config->numTimes) through FFT convolution exploiting AArch64 NEON 128bit
 *
 * Parameters:
 *      data: RBD integral batch data structure
 *
 * Return (int):
 *  0 in case of successful computation, -1 otherwise
 */
HIDDEN FUNCTION_TARGET("+simd") int rbdIntegralFftV2dNeon(const struct rbdIntegralData *data)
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
    float64x2_t v2dValF;
    float64x2_t v2dValG;
    float64x2_t v2dSumF;
    float64x2_t v2dSumG;
    float64x2_t v2dScaleF;
    float64x2_t v2dScaleG;
    float64x2_t v2dInvScaleF;
    float64x2_t v2dInvScaleG;
    float64x2_t v2dRe;
    float64x2_t v2dIm;
    float64x2_t v2dNegTol;
    float64x2_t v2dOutScale;
    uint64x2_t v2uAnyBad;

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
        v2dValG = vcombine_f64(vmul_f64(vld1_f64(&g[numTimes - 1U]), v1dHalfs), vld1_f64(&g[0U]));
    }
    else {
        v2dValG = vcombine_f64(vmul_f64(vld1_f64(&g[0U]), v1dHalfs), vld1_f64(&g[numTimes - 1U]));
    }
    v2dSumG = vmulq_f64(v2dValG, v2dValG);

    if (f != NULL) {
        v2dValF = vcombine_f64(vmul_f64(vld1_f64(&f[0U]), v1dHalfs), vld1_f64(&f[numTimes - 1U]));
        v2dSumF = vmulq_f64(v2dValF, v2dValF);
        for (ii = 1U; (ii + V2D) <= (numTimes - 1U); ii += V2D) {
            v2dValF = vld1q_f64(&f[ii]);
            v2dValG = vld1q_f64(&g[ii]);
            v2dSumF = vfmaq_f64(v2dSumF, v2dValF, v2dValF);
            v2dSumG = vfmaq_f64(v2dSumG, v2dValG, v2dValG);
        }
        if (ii < (numTimes - 1U)) {
            v2dValF = vcombine_f64(vld1_f64(&f[ii]), v1dZeros);
            v2dValG = vcombine_f64(vld1_f64(&g[ii]), v1dZeros);
            v2dSumF = vfmaq_f64(v2dSumF, v2dValF, v2dValF);
            v2dSumG = vfmaq_f64(v2dSumG, v2dValG, v2dValG);
        }
        v2dSumF = vpaddq_f64(v2dSumF, v2dSumF);
    }
    else {
        v2dSumF = vdupq_n_f64(0.25 + (double)(numTimes - 1U));
        for (ii = 1U; (ii + V2D) <= (numTimes - 1U); ii += V2D) {
            v2dValG = vld1q_f64(&g[ii]);
            v2dSumG = vfmaq_f64(v2dSumG, v2dValG, v2dValG);
        }
        if (ii < (numTimes - 1U)) {
            v2dValG = vcombine_f64(vld1_f64(&g[ii]), v1dZeros);
            v2dSumG = vfmaq_f64(v2dSumG, v2dValG, v2dValG);
        }
    }
    v2dSumG = vpaddq_f64(v2dSumG, v2dSumG);

    /* Trivial zero-factor exit: skips buffer allocation, twiddles, and both FFTs */
    if ((vgetq_lane_f64(v2dSumF, 0) == 0.0) || (vgetq_lane_f64(v2dSumG, 0) == 0.0)) {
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
    v2dScaleF = vsqrtq_f64(v2dSumF);
    v2dScaleG = vsqrtq_f64(v2dSumG);
    v2dInvScaleF = vdivq_f64(v2dOnes, v2dScaleF);
    v2dInvScaleG = vdivq_f64(v2dOnes, v2dScaleG);
    if (isRev != 0U) {
        if (f != NULL) {
            vst1_f64(&buf.re[0U], vmul_f64(vmul_f64(vld1_f64(&f[0U]), v1dHalfs), vget_low_f64(v2dInvScaleF)));
            vst1_f64(&buf.im[0U], vmul_f64(vmul_f64(vld1_f64(&g[numTimes - 1U]), v1dHalfs), vget_low_f64(v2dInvScaleG)));
            for (ii = 1U; (ii + V2D) <= numTimes; ii += V2D) {
                v2dValG = vld1q_f64(&g[numTimes - 2U - ii]);
                v2dValG = vextq_f64(v2dValG, v2dValG, 1);
                vst1q_f64(&buf.re[ii], vmulq_f64(vld1q_f64(&f[ii]), v2dInvScaleF));
                vst1q_f64(&buf.im[ii], vmulq_f64(v2dValG, v2dInvScaleG));
            }
            if (ii < numTimes) {
                vst1_f64(&buf.re[ii], vmul_f64(vld1_f64(&f[ii]), vget_low_f64(v2dInvScaleF)));
                vst1_f64(&buf.im[ii], vmul_f64(vld1_f64(&g[numTimes - 1U - ii]), vget_low_f64(v2dInvScaleG)));
            }
        }
        else {
            vst1_f64(&buf.re[0U], vmul_f64(v1dHalfs, vget_low_f64(v2dInvScaleF)));
            vst1_f64(&buf.im[0U], vmul_f64(vmul_f64(vld1_f64(&g[numTimes - 1U]), v1dHalfs), vget_low_f64(v2dInvScaleG)));
            for (ii = 1U; (ii + V2D) <= numTimes; ii += V2D) {
                v2dValG = vld1q_f64(&g[numTimes - 2U - ii]);
                v2dValG = vextq_f64(v2dValG, v2dValG, 1);
                vst1q_f64(&buf.re[ii], v2dInvScaleF);
                vst1q_f64(&buf.im[ii], vmulq_f64(v2dValG, v2dInvScaleG));
            }
            if (ii < numTimes) {
                vst1_f64(&buf.re[ii], vget_low_f64(v2dInvScaleF));
                vst1_f64(&buf.im[ii], vmul_f64(vld1_f64(&g[numTimes - 1U - ii]), vget_low_f64(v2dInvScaleG)));
            }
        }
    }
    else {
        if (f != NULL) {
            vst1_f64(&buf.re[0U], vmul_f64(vmul_f64(vld1_f64(&f[0U]), v1dHalfs), vget_low_f64(v2dInvScaleF)));
            vst1_f64(&buf.im[0U], vmul_f64(vmul_f64(vld1_f64(&g[0U]), v1dHalfs), vget_low_f64(v2dInvScaleG)));
            for (ii = 1U; (ii + V2D) <= numTimes; ii += V2D) {
                vst1q_f64(&buf.re[ii], vmulq_f64(vld1q_f64(&f[ii]), v2dInvScaleF));
                vst1q_f64(&buf.im[ii], vmulq_f64(vld1q_f64(&g[ii]), v2dInvScaleG));
            }
            if (ii < numTimes) {
                vst1_f64(&buf.re[ii], vmul_f64(vld1_f64(&f[ii]), vget_low_f64(v2dInvScaleF)));
                vst1_f64(&buf.im[ii], vmul_f64(vld1_f64(&g[ii]), vget_low_f64(v2dInvScaleG)));
            }
        }
        else {
            vst1_f64(&buf.re[0U], vmul_f64(v1dHalfs, vget_low_f64(v2dInvScaleF)));
            vst1_f64(&buf.im[0U], vmul_f64(vmul_f64(vld1_f64(&g[0U]), v1dHalfs), vget_low_f64(v2dInvScaleG)));
            for (ii = 1U; (ii + V2D) <= numTimes; ii += V2D) {
                vst1q_f64(&buf.re[ii], v2dInvScaleF);
                vst1q_f64(&buf.im[ii], vmulq_f64(vld1q_f64(&g[ii]), v2dInvScaleG));
            }
            if (ii < numTimes) {
                vst1_f64(&buf.re[ii], vget_low_f64(v2dInvScaleF));
                vst1_f64(&buf.im[ii], vmul_f64(vld1_f64(&g[ii]), vget_low_f64(v2dInvScaleG)));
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
        v2dRe = vld1q_f64(&buf.re[ii]);
        v2dIm = vld1q_f64(&buf.im[ii]);
        vst1q_f64(&buf.re[ii], vfmsq_f64(vmulq_f64(v2dRe, v2dRe), v2dIm, v2dIm));
        vst1q_f64(&buf.im[ii], vmulq_f64(v2dTwos, vmulq_f64(v2dRe, v2dIm)));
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
    v2dNegTol = vdupq_n_f64(-128.0 * DBL_EPSILON * (double)log2NumSamples);
    v2uAnyBad = vdupq_n_u64(0ULL);
    for (ii = 1U; (ii + V2D) <= numTimes; ii += V2D) {
        v2uAnyBad = vorrq_u64(v2uAnyBad, vcltq_f64(vld1q_f64(&buf.im[ii]), v2dNegTol));
    }
    if (ii < numTimes) {
        v2uAnyBad = vorrq_u64(v2uAnyBad, vcltq_f64(vcombine_f64(vld1_f64(&buf.im[ii]), v1dZeros), v2dNegTol));
    }
    if ((vgetq_lane_u64(v2uAnyBad, 0) | vgetq_lane_u64(v2uAnyBad, 1)) != 0ULL) {
        free(buf.re);
        free(buf.im);
        free(tw.re);
        free(tw.im);
        return -1;
    }

    /* Extract causal linear convolution with trapezoidal scaling */
    v2dOutScale = vmulq_f64(vdupq_n_f64(0.5 * data->config->deltaT), vmulq_f64(v2dScaleF, v2dScaleG));
    out[0U] = 0.0;
    for (ii = 1U; (ii + V2D) <= numTimes; ii += V2D) {
        vst1q_f64(&out[ii], vmaxnmq_f64(vmulq_f64(v2dOutScale, vld1q_f64(&buf.im[ii])), v2dZeros));
    }
    if (ii < numTimes) {
        vst1_f64(&out[ii], vmaxnm_f64(vmul_f64(vget_low_f64(v2dOutScale), vld1_f64(&buf.im[ii])), v1dZeros));
    }

    free(buf.re);
    free(buf.im);
    free(tw.re);
    free(tw.im);
    return 0;
}


/**
 * rbdIntegralReduceForwardV2dNeon
 *
 * Pre-multiply M forward factors into a single array in O(T * M) with AArch64 NEON 128bit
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
 *  exploiting AArch64 NEON 128bit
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
static FUNCTION_TARGET("+simd") int rbdIntegralReduceForwardV2dNeon(
        const double * const *factors,
        unsigned int numFactors,
        unsigned int numTimes,
        double *output)
{
    unsigned int idx;
    unsigned int ii;
    float64x2_t v2dProd;
    float64x1_t v1dProd;

    /* Early exit if a single forward factor is provided */
    if (numFactors == 1U) {
        RBD_MEMCPY(output, factors[0], sizeof(double) * numTimes);
        return 0;
    }

    /* For each time instant to be processed (blocks of 2 time instants)... */
    idx = 0U;
    while ((idx + V2D) <= numTimes) {
        /* Compute the product of all forward factors */
        v2dProd = vld1q_f64(&factors[0][idx]);
        for (ii = 1U; ii < numFactors; ++ii) {
            v2dProd = vmulq_f64(v2dProd, vld1q_f64(&factors[ii][idx]));
        }
        vst1q_f64(&output[idx], v2dProd);
        idx += V2D;
    }

    /* Is 1 time instant remaining? */
    if (idx < numTimes) {
        /* Compute the product of all forward factors */
        v1dProd = vld1_f64(&factors[0][idx]);
        for (ii = 1U; ii < numFactors; ++ii) {
            v1dProd = vmul_f64(v1dProd, vld1_f64(&factors[ii][idx]));
        }
        vst1_f64(&output[idx], v1dProd);
    }

    return 0;
}

/**
 * rbdIntegralPrepareReversedV2dNeon
 *
 * Pre-multiply K convolved factors and optionally flip them into reversed order
 * with AArch64 NEON 128bit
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
 *  exploiting AArch64 NEON 128bit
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
static FUNCTION_TARGET("+simd") int rbdIntegralPrepareReversedV2dNeon(
        const double * const *factors,
        unsigned int numFactors,
        unsigned int numTimes,
        unsigned char alreadyReversed,
        double *output)
{
    unsigned int idx;
    unsigned int ii;
    float64x2_t v2dProd;
    float64x1_t v1dProd;

    /* If already reversed, reuse forward reduction directly */
    if (alreadyReversed != 0U) {
        return rbdIntegralReduceForwardV2dNeon(factors, numFactors, numTimes, output);
    }

    /* For each time instant to be processed (blocks of 2 time instants)... */
    idx = 0U;
    while ((idx + V2D) <= numTimes) {
        /* Compute the product of all convolved factors and reverse the array */
        v2dProd = vld1q_f64(&factors[0][idx]);
        for (ii = 1U; ii < numFactors; ++ii) {
            v2dProd = vmulq_f64(v2dProd, vld1q_f64(&factors[ii][idx]));
        }
        v2dProd = vextq_f64(v2dProd, v2dProd, 1);
        vst1q_f64(&output[numTimes - V2D - idx], v2dProd);
        idx += V2D;
    }

    /* Is 1 time instant remaining? */
    if (idx < numTimes) {
        /* Compute the product of all convolved factors and reverse the array */
        v1dProd = vld1_f64(&factors[0][idx]);
        for (ii = 1U; ii < numFactors; ++ii) {
            v1dProd = vmul_f64(v1dProd, vld1_f64(&factors[ii][idx]));
        }
        vst1_f64(&output[numTimes - 1U - idx], v1dProd);
    }

    return 0;
}

/**
 * rbdIntegralStepV2dNeon
 *
 * Compute trapezoidal integral at two consecutive time instants with AArch64 NEON 128bit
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
 *  using internal Kahan compensated summation exploiting AArch64 NEON 128bit
 *
 * Parameters:
 *      config: RBD integral configuration
 *      time: current time instant
 *
 * Return (float64x2_t):
 *  Computed integral values
 */
static FUNCTION_TARGET("+simd") float64x2_t rbdIntegralStepV2dNeon(
        const struct rbdIntegralConfig *config,
        unsigned int time)
{
    struct rbdIntegralKahanAccV2dNeon acc;
    unsigned int tau;
    unsigned int base;
    unsigned int ii;
    const double *fwd;
    const double *conv;
    float64x2_t v2dFwd;
    float64x2_t v2dConv;
    float64x2_t v2dBlk;
    float64x2_t v2dRes;

    /* Initialize the Kahan summation accumulator */
    rbdIntegralKahanInitV2dNeon(&acc);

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
                v2dFwd = vld1q_dup_f64(&fwd[tau + ii]);
                v2dConv = vld1q_f64(&conv[base + tau + ii]);
                /* Accumulate the product of forward and convolved factors */
                v2dBlk = vfmaq_f64(v2dBlk, v2dFwd, v2dConv);
            }
            /* Add the block accumulation to the Blocked Kahan accumulator, with weight 1 (internal node) */
            rbdIntegralKahanAddV2dNeon(&acc, v2dBlk);
            tau += RBD_INTEGRAL_KAHAN_BLOCK;
        }
        /* Are there internal time instants remaining? */
        if (tau < time) {
            /* Initialize Blocked Kahan value */
            v2dBlk = v2dZeros;
            /* For each remaining time instant inside the current Kahan Block... */
            for (; tau < time; ++tau) {
                /* Retrieve the forward and convolved factors */
                v2dFwd = vld1q_dup_f64(&fwd[tau]);
                v2dConv = vld1q_f64(&conv[base + tau]);
                /* Accumulate the product of forward and convolved factors */
                v2dBlk = vfmaq_f64(v2dBlk, v2dFwd, v2dConv);
            }
            /* Add the block accumulation to the Blocked Kahan accumulator, with weight 1 (internal node) */
            rbdIntegralKahanAddV2dNeon(&acc, v2dBlk);
        }

        /* Left boundary node: tau = 0, weight is 0.5 for both lanes */
        /* Retrieve the forward and convolved factors */
        v2dFwd = vld1q_dup_f64(&fwd[0]);
        v2dConv = vld1q_f64(&conv[base]);
        /* Compute the product of forward and convolved factors for the left-most bound */
        v2dBlk = vmulq_f64(v2dFwd, v2dConv);

        /* Right boundary node: tau = time, weight is 0.5 for both lanes */
        /* Retrieve the forward and convolved factors */
        v2dFwd = vld1q_f64(&fwd[time]);
        v2dConv = vld1q_dup_f64(&conv[base + time + 1U]);
        v2dFwd = vextq_f64(v2dFwd, v2dFwd, 1);
        /* Accumulate the product of forward and convolved factors for the right-most bound */
        v2dBlk = vfmaq_f64(v2dBlk, v2dFwd, v2dConv);

        /* Multiply the block accumulation for 0.5 (external nodes) */
        v2dBlk = vmulq_f64(v2dBlk, v2dHalfs);

        /* Extra internal node for Lane 0 (I(t + 1)) at tau = t: F(t) * G(1), weight 1.0 */
        /* Retrieve the forward and convolved factors */
        v2dFwd = vcombine_f64(vld1_f64(&fwd[time]), v1dZeros);
        v2dConv = vcombine_f64(vld1_f64(&conv[base + time]), v1dZeros);
        /* Accumulate the product of forward and convolved factors for the internal node */
        v2dBlk = vfmaq_f64(v2dBlk, v2dFwd, v2dConv);

        /* Add the block accumulation to the Blocked Kahan accumulator */
        rbdIntegralKahanAddV2dNeon(&acc, v2dBlk);
    }
    else {
        /* For each common internal time instant \tau... */
        for (tau = 1U; tau < time; ++tau) {
            /* Compute [\prod_{i=0}^{M-1}{f_i(\tau)}, \prod_{i=0}^{M-1}{f_i(\tau)}] */
            v2dFwd = rbdIntegralEvalForwardBroadcastV2dNeon(config, tau);
            /* Compute [\prod_{j=0}^{K-1}{h_j(t+1-\tau)}, \prod_{j=0}^{K-1}{h_j(t-\tau)}] */
            v2dConv = rbdIntegralEvalConvolvedPairV2dNeon(config, time, tau);
            /* Accumulate the product of products using Kahan summation */
            rbdIntegralKahanAddMulV2dNeon(&acc, v2dFwd, v2dConv);
        }

        /* Left boundary node: tau = 0, weight is 0.5 for both lanes */
        /* Compute [0.5 \cdot \prod_{i=0}^{M-1}{f_i(0)}, 0.5 \cdot \prod_{i=0}^{M-1}{f_i(0)}] */
        v2dFwd = vmulq_f64(rbdIntegralEvalForwardBroadcastV2dNeon(config, 0U), v2dHalfs);
        /* Compute [\prod_{j=0}^{K-1}{h_j(t+1)}, \prod_{j=0}^{K-1}{h_j(t)}] */
        v2dConv = rbdIntegralEvalConvolvedPairV2dNeon(config, time, 0U);
        /* Accumulate the product of products using Kahan summation */
        rbdIntegralKahanAddMulV2dNeon(&acc, v2dFwd, v2dConv);

        /* Extra internal node for Lane 0 (I(t + 1)) at tau = t: F(t) * G(1), weight 1.0 */
        /* Compute [\prod_{i=0}^{M-1}{f_i(t)}, 0] */
        v2dFwd = vcombine_f64(rbdIntegralEvalForwardV1dNeon(config, time), v1dZeros);
        /* Compute [\prod_{j=0}^{K-1}{h_j(1)}, 0] */
        v2dConv = vcombine_f64(rbdIntegralEvalConvolvedV1dNeon(config, time + 1U, time), v1dZeros);
        /* Accumulate the product of products using Kahan summation */
        rbdIntegralKahanAddMulV2dNeon(&acc, v2dFwd, v2dConv);

        /* Right boundary node: Lane 0 = 0.5 * F(t + 1) * G(0), Lane 1 = 0.5 * F(t) * G(0) */
        /* Compute [\prod_{i=0}^{M-1}{f_i(t+1)}, \prod_{i=0}^{M-1}{f_i(t)}] */
        v2dFwd = rbdIntegralEvalForwardV2dNeon(config, time);
        v2dFwd = vextq_f64(v2dFwd, v2dFwd, 1);
        /* Compute [0.5 \cdot \prod_{j=0}^{K-1}{h_j(0)}, 0.5 \cdot \prod_{j=0}^{K-1}{h_j(0)}] */
        v2dConv = vmulq_f64(rbdIntegralEvalConvolvedBroadcastV2dNeon(config, time, time), v2dHalfs);
        /* Accumulate the product of products using Kahan summation */
        rbdIntegralKahanAddMulV2dNeon(&acc, v2dFwd, v2dConv);
    }

    /* Finalize, scale by deltaT, and swap lanes to return [I(t), I(t+1)] */
    v2dRes = vmulq_f64(rbdIntegralKahanFinalizeV2dNeon(&acc), vld1q_dup_f64(&config->deltaT));
    return vextq_f64(v2dRes, v2dRes, 1);
}

/**
 * rbdIntegralStepV1dNeon
 *
 * Compute trapezoidal integral at a time instant with AArch64 NEON 64bit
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
 *  using internal Kahan compensated summation exploiting AArch64 NEON 64bit
 *
 * Parameters:
 *      config: RBD integral configuration
 *      time: current time instant
 *
 * Return (float64x1_t):
 *  Computed integral value
 */
static FUNCTION_TARGET("+simd") float64x1_t rbdIntegralStepV1dNeon(
        const struct rbdIntegralConfig *config,
        unsigned int time)
{
    struct rbdIntegralKahanAccV2dNeon acc;
    unsigned int tau;
    unsigned int base;
    unsigned int ii;
    const double *fwd;
    const double *conv;
    float64x2_t v2dFwd;
    float64x2_t v2dConv;
    float64x2_t v2dBlk;

    /* Initialize the Kahan summation accumulator */
    rbdIntegralKahanInitV2dNeon(&acc);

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
                v2dFwd = vld1q_f64(&fwd[tau + ii]);
                v2dConv = vld1q_f64(&conv[base + tau + ii]);
                /* Accumulate the product of forward and convolved factors */
                v2dBlk = vfmaq_f64(v2dBlk, v2dFwd, v2dConv);
            }
            /* Add the block accumulation to the Blocked Kahan accumulator */
            rbdIntegralKahanAddV2dNeon(&acc, v2dBlk);
            tau += (RBD_INTEGRAL_KAHAN_BLOCK * V2D);
        }

        /* Is at least 1 time instant remaining? */
        if (tau < time) {
            /* Initialize Blocked Kahan value */
            v2dBlk = v2dZeros;
            /* For each time instants inside the current Kahan Block (blocks of 2 time instants)... */
            while ((tau + V2D) <= time) {
                /* Retrieve the forward and convolved factors */
                v2dFwd = vld1q_f64(&fwd[tau]);
                v2dConv = vld1q_f64(&conv[base + tau]);
                /* Accumulate the product of forward and convolved factors */
                v2dBlk = vfmaq_f64(v2dBlk, v2dFwd, v2dConv);
                tau += V2D;
            }
            /* Is 1 time instant remaining? */
            if (tau < time) {
                /* Retrieve the forward and convolved factors */
                v2dFwd = vcombine_f64(vld1_f64(&fwd[tau]), v1dZeros);
                v2dConv = vcombine_f64(vld1_f64(&conv[base + tau]), v1dZeros);
                /* Accumulate the product of forward and convolved factors */
                v2dBlk = vfmaq_f64(v2dBlk, v2dFwd, v2dConv);
            }
            /* Add the block accumulation to the Blocked Kahan accumulator */
            rbdIntegralKahanAddV2dNeon(&acc, v2dBlk);
        }

        /* External boundary nodes: Lane 0 = 0.5 * F(0) * G(t), Lane 1 = 0.5 * F(t) * G(0) */
        /* Retrieve [0.5 \cdot F(0), 0.5 \cdot F(t)] */
        v2dFwd = vmulq_f64(vcombine_f64(vld1_f64(&fwd[0]), vld1_f64(&fwd[time])), v2dHalfs);
        /* Retrieve [G(t), G(0)] */
        v2dConv = vcombine_f64(vld1_f64(&conv[base]), vld1_f64(&conv[base + time]));
        /* Accumulate the product of products for the two boundary nodes using Kahan summation */
        rbdIntegralKahanAddMulV2dNeon(&acc, v2dFwd, v2dConv);
    }
    else {
        /* For each internal time instant to be processed (blocks of 2 time instants)... */
        while ((tau + V2D) <= time) {
            /* Compute [\prod_{i=0}^{M-1}{f_i(\tau)}, \prod_{i=0}^{M-1}{f_i(\tau+1)}] */
            v2dFwd = rbdIntegralEvalForwardV2dNeon(config, tau);
            /* Compute [\prod_{j=0}^{K-1}{h_j(t-\tau)}, \prod_{j=0}^{K-1}{h_j(t-\tau-1)}] */
            v2dConv = rbdIntegralEvalConvolvedTauV2dNeon(config, time, tau);
            /* Accumulate the product of products using Kahan summation */
            rbdIntegralKahanAddMulV2dNeon(&acc, v2dFwd, v2dConv);
            tau += V2D;
        }

        /* Is 1 internal time instant remaining? */
        if (tau < time) {
            /* Compute [\prod_{i=0}^{M-1}{f_i(\tau)}, 0] */
            v2dFwd = vcombine_f64(rbdIntegralEvalForwardV1dNeon(config, tau), v1dZeros);
            /* Compute [\prod_{j=0}^{K-1}{h_j(t-\tau)}, 0] */
            v2dConv = vcombine_f64(rbdIntegralEvalConvolvedV1dNeon(config, time, tau), v1dZeros);
            /* Accumulate the product of products using Kahan summation */
            rbdIntegralKahanAddMulV2dNeon(&acc, v2dFwd, v2dConv);
        }

        /* External boundary nodes: Lane 0 = 0.5 * F(0) * G(t), Lane 1 = 0.5 * F(t) * G(0) */
        /* Compute [0.5 \cdot \prod_{i=0}^{M-1}{f_i(0)}, 0.5 \cdot \prod_{i=0}^{M-1}{f_i(t)}] */
        v2dFwd = vmulq_f64(vcombine_f64(rbdIntegralEvalForwardV1dNeon(config, 0U),
                rbdIntegralEvalForwardV1dNeon(config, time)),
                v2dHalfs);
        /* Compute [\prod_{j=0}^{K-1}{h_j(t)}, \prod_{j=0}^{K-1}{h_j(0)}] */
        v2dConv = vcombine_f64(rbdIntegralEvalConvolvedV1dNeon(config, time, 0U),
                rbdIntegralEvalConvolvedV1dNeon(config, time, time));
        /* Accumulate the product of products using Kahan summation */
        rbdIntegralKahanAddMulV2dNeon(&acc, v2dFwd, v2dConv);
    }

    /* Horizontal compensated sum and scale by deltaT */
    return vmul_f64(rbdIntegralKahanHsumV2dNeon(&acc), vld1_f64(&config->deltaT));
}

/**
 * rbdIntegralStepAgeV2dNeon
 *
 * Compute trapezoidal integral with equivalent-age offset and linear interpolation
 * at 2 consecutive time instants [time, time + 1] with AArch64 NEON 128bit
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
 *  and internal Kahan compensated summation exploiting AArch64 NEON 128bit
 *
 * Parameters:
 *      config: RBD integral configuration (with RBD_INTEGRAL_FLAG_EQUIVALENT_AGE set)
 *      time: base time instant (must be >= 1)
 *
 * Return (float64x2_t):
 *  Computed integral values [I(time), I(time + 1)]
 */
static FUNCTION_TARGET("+simd") float64x2_t rbdIntegralStepAgeV2dNeon(
        const struct rbdIntegralConfig *config,
        unsigned int time)
{
    struct rbdIntegralKahanAccV2dNeon acc;
    unsigned int tau;
    unsigned int ii;
    size_t cIdx;
    size_t cIdx0;
    size_t cIdx1;
    const double *fwd;
    const double *conv;
    const unsigned int *ageOffsets;
    const double *ageFracs;
    float64x2_t v2dFwd;
    float64x2_t v2dC0;
    float64x2_t v2dC1;
    float64x2_t v2dEps;
    float64x2_t v2dConv;
    float64x2_t v2dBlk;

    /* Initialize the Kahan summation accumulator */
    rbdIntegralKahanInitV2dNeon(&acc);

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
                v2dFwd = vld1q_dup_f64(&fwd[tau + ii]);
                v2dC0 = vld1q_f64(&conv[cIdx]);
                v2dC1 = vld1q_f64(&conv[cIdx + 1U]);
                v2dEps = vld1q_dup_f64(&ageFracs[tau + ii]);
                v2dConv = vfmaq_f64(v2dC0, v2dEps, vsubq_f64(v2dC1, v2dC0));
                v2dBlk = vfmaq_f64(v2dBlk, v2dFwd, v2dConv);
            }
            rbdIntegralKahanAddV2dNeon(&acc, v2dBlk);
            tau += RBD_INTEGRAL_KAHAN_BLOCK;
        }
        if (tau < time) {
            v2dBlk = v2dZeros;
            for (; tau < time; ++tau) {
                cIdx = (size_t)(time - tau) + (size_t)ageOffsets[tau];
                v2dFwd = vld1q_dup_f64(&fwd[tau]);
                v2dC0 = vld1q_f64(&conv[cIdx]);
                v2dC1 = vld1q_f64(&conv[cIdx + 1U]);
                v2dEps = vld1q_dup_f64(&ageFracs[tau]);
                v2dConv = vfmaq_f64(v2dC0, v2dEps, vsubq_f64(v2dC1, v2dC0));
                v2dBlk = vfmaq_f64(v2dBlk, v2dFwd, v2dConv);
            }
            rbdIntegralKahanAddV2dNeon(&acc, v2dBlk);
        }

        /* Left boundary node: tau = 0, weight 0.5 on both lanes */
        cIdx = (size_t)time + (size_t)ageOffsets[0];
        v2dC0 = vld1q_f64(&conv[cIdx]);
        if (ageFracs[0] != 0.0) {
            v2dC1 = vld1q_f64(&conv[cIdx + 1U]);
            v2dEps = vld1q_dup_f64(&ageFracs[0]);
            v2dConv = vfmaq_f64(v2dC0, v2dEps, vsubq_f64(v2dC1, v2dC0));
        }
        else {
            v2dConv = v2dC0;
        }
        v2dBlk = vmulq_f64(vld1q_dup_f64(&fwd[0]), v2dConv);

        /* Right boundary node: Lane 0 at tau = time, Lane 1 at tau = time + 1, weight 0.5 */
        cIdx0 = (size_t)ageOffsets[time];
        cIdx1 = (size_t)ageOffsets[time + 1U];
        v2dC0 = vcombine_f64(vld1_f64(&conv[cIdx0]), vld1_f64(&conv[cIdx1]));
        v2dC1 = vcombine_f64(vld1_f64(&conv[cIdx0 + 1U]), vld1_f64(&conv[cIdx1 + 1U]));
        v2dEps = vld1q_f64(&ageFracs[time]);
        v2dConv = vfmaq_f64(v2dC0, v2dEps, vsubq_f64(v2dC1, v2dC0));
        v2dBlk = vfmaq_f64(v2dBlk, vld1q_f64(&fwd[time]), v2dConv);

        /* Scale external nodes by trapezoidal weight 0.5 */
        v2dBlk = vmulq_f64(v2dBlk, v2dHalfs);

        /* Extra internal node for Lane 1 (I(time + 1)) at tau = time: weight 1.0 */
        v2dC0 = vcombine_f64(v1dZeros, vld1_f64(&conv[cIdx0 + 1U]));
        v2dC1 = vcombine_f64(v1dZeros, vld1_f64(&conv[cIdx0 + 2U]));
        v2dEps = vld1q_dup_f64(&ageFracs[time]);
        v2dConv = vfmaq_f64(v2dC0, v2dEps, vsubq_f64(v2dC1, v2dC0));
        v2dFwd = vcombine_f64(v1dZeros, vld1_f64(&fwd[time]));
        v2dBlk = vfmaq_f64(v2dBlk, v2dFwd, v2dConv);

        rbdIntegralKahanAddV2dNeon(&acc, v2dBlk);
    }
    else {
        /* Generic fallback for M == 0 or unreduced M > 1 */
        for (tau = 1U; tau < time; ++tau) {
            cIdx = (size_t)(time - tau) + (size_t)ageOffsets[tau];
            v2dFwd = rbdIntegralEvalForwardBroadcastV2dNeon(config, tau);
            v2dC0 = vld1q_f64(&conv[cIdx]);
            v2dC1 = vld1q_f64(&conv[cIdx + 1U]);
            v2dEps = vld1q_dup_f64(&ageFracs[tau]);
            v2dConv = vfmaq_f64(v2dC0, v2dEps, vsubq_f64(v2dC1, v2dC0));
            rbdIntegralKahanAddMulV2dNeon(&acc, v2dFwd, v2dConv);
        }

        /* Left boundary node: tau = 0 */
        cIdx = (size_t)time + (size_t)ageOffsets[0];
        v2dC0 = vld1q_f64(&conv[cIdx]);
        if (ageFracs[0] != 0.0) {
            v2dC1 = vld1q_f64(&conv[cIdx + 1U]);
            v2dEps = vld1q_dup_f64(&ageFracs[0]);
            v2dConv = vfmaq_f64(v2dC0, v2dEps, vsubq_f64(v2dC1, v2dC0));
        }
        else {
            v2dConv = v2dC0;
        }
        v2dFwd = vmulq_f64(rbdIntegralEvalForwardBroadcastV2dNeon(config, 0U), v2dHalfs);
        rbdIntegralKahanAddMulV2dNeon(&acc, v2dFwd, v2dConv);

        /* Right boundary node: Lane 0 at tau = time, Lane 1 at tau = time + 1 */
        cIdx0 = (size_t)ageOffsets[time];
        cIdx1 = (size_t)ageOffsets[time + 1U];
        v2dC0 = vcombine_f64(vld1_f64(&conv[cIdx0]), vld1_f64(&conv[cIdx1]));
        v2dC1 = vcombine_f64(vld1_f64(&conv[cIdx0 + 1U]), vld1_f64(&conv[cIdx1 + 1U]));
        v2dEps = vld1q_f64(&ageFracs[time]);
        v2dConv = vfmaq_f64(v2dC0, v2dEps, vsubq_f64(v2dC1, v2dC0));
        v2dFwd = vmulq_f64(rbdIntegralEvalForwardV2dNeon(config, time), v2dHalfs);
        rbdIntegralKahanAddMulV2dNeon(&acc, v2dFwd, v2dConv);

        /* Extra internal node for Lane 1 (I(time + 1)) at tau = time */
        v2dC0 = vcombine_f64(v1dZeros, vld1_f64(&conv[cIdx0 + 1U]));
        v2dC1 = vcombine_f64(v1dZeros, vld1_f64(&conv[cIdx0 + 2U]));
        v2dEps = vld1q_dup_f64(&ageFracs[time]);
        v2dConv = vfmaq_f64(v2dC0, v2dEps, vsubq_f64(v2dC1, v2dC0));
        v2dFwd = vcombine_f64(v1dZeros, rbdIntegralEvalForwardV1dNeon(config, time));
        rbdIntegralKahanAddMulV2dNeon(&acc, v2dFwd, v2dConv);
    }

    /* Finalize and scale by deltaT: lanes are already [I(time), I(time + 1)] */
    return vmulq_f64(rbdIntegralKahanFinalizeV2dNeon(&acc), vld1q_dup_f64(&config->deltaT));
}

/**
 * rbdIntegralStepAgeV1dNeon
 *
 * Compute trapezoidal integral with equivalent-age offset and linear interpolation
 * at a single time instant with AArch64 NEON 128bit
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
 *  exploiting AArch64 NEON 128bit (2 tau nodes in parallel + horizontal compensated reduction)
 *
 * Parameters:
 *      config: RBD integral configuration (with RBD_INTEGRAL_FLAG_EQUIVALENT_AGE set)
 *      time: current time instant (must be >= 1)
 *
 * Return (float64x1_t):
 *  Computed integral value
 */
static FUNCTION_TARGET("+simd") float64x1_t rbdIntegralStepAgeV1dNeon(
        const struct rbdIntegralConfig *config,
        unsigned int time)
{
    struct rbdIntegralKahanAccV2dNeon acc;
    unsigned int tau;
    unsigned int ii;
    size_t cIdx0;
    size_t cIdx1;
    const double *fwd;
    const double *conv;
    const unsigned int *ageOffsets;
    const double *ageFracs;
    float64x2_t v2dFwd;
    float64x2_t v2dC0;
    float64x2_t v2dC1;
    float64x2_t v2dEps;
    float64x2_t v2dConv;
    float64x2_t v2dBlk;

    /* Initialize the Kahan summation accumulator */
    rbdIntegralKahanInitV2dNeon(&acc);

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
                v2dFwd = vld1q_f64(&fwd[tau + ii]);
                v2dC0 = vcombine_f64(vld1_f64(&conv[cIdx0]), vld1_f64(&conv[cIdx1]));
                v2dC1 = vcombine_f64(vld1_f64(&conv[cIdx0 + 1U]), vld1_f64(&conv[cIdx1 + 1U]));
                v2dEps = vld1q_f64(&ageFracs[tau + ii]);
                v2dConv = vfmaq_f64(v2dC0, v2dEps, vsubq_f64(v2dC1, v2dC0));
                v2dBlk = vfmaq_f64(v2dBlk, v2dFwd, v2dConv);
            }
            rbdIntegralKahanAddV2dNeon(&acc, v2dBlk);
            tau += (RBD_INTEGRAL_KAHAN_BLOCK * V2D);
        }

        /* Is at least 1 internal time instant remaining? */
        if (tau < time) {
            v2dBlk = v2dZeros;
            while ((tau + V2D) <= time) {
                cIdx0 = (size_t)(time - tau) + (size_t)ageOffsets[tau];
                cIdx1 = (size_t)(time - (tau + 1U)) + (size_t)ageOffsets[tau + 1U];
                v2dFwd = vld1q_f64(&fwd[tau]);
                v2dC0 = vcombine_f64(vld1_f64(&conv[cIdx0]), vld1_f64(&conv[cIdx1]));
                v2dC1 = vcombine_f64(vld1_f64(&conv[cIdx0 + 1U]), vld1_f64(&conv[cIdx1 + 1U]));
                v2dEps = vld1q_f64(&ageFracs[tau]);
                v2dConv = vfmaq_f64(v2dC0, v2dEps, vsubq_f64(v2dC1, v2dC0));
                v2dBlk = vfmaq_f64(v2dBlk, v2dFwd, v2dConv);
                tau += V2D;
            }
            if (tau < time) {
                cIdx0 = (size_t)(time - tau) + (size_t)ageOffsets[tau];
                v2dFwd = vcombine_f64(vld1_f64(&fwd[tau]), v1dZeros);
                v2dC0 = vcombine_f64(vld1_f64(&conv[cIdx0]), v1dZeros);
                v2dC1 = vcombine_f64(vld1_f64(&conv[cIdx0 + 1U]), v1dZeros);
                v2dEps = vcombine_f64(vld1_f64(&ageFracs[tau]), v1dZeros);
                v2dConv = vfmaq_f64(v2dC0, v2dEps, vsubq_f64(v2dC1, v2dC0));
                v2dBlk = vfmaq_f64(v2dBlk, v2dFwd, v2dConv);
            }
            rbdIntegralKahanAddV2dNeon(&acc, v2dBlk);
        }

        /* External boundary nodes: Lane 0 = tau = 0, Lane 1 = tau = time, weight 0.5 */
        cIdx0 = (size_t)time + (size_t)ageOffsets[0];
        cIdx1 = (size_t)ageOffsets[time];
        v2dC0 = vcombine_f64(vld1_f64(&conv[cIdx0]), vld1_f64(&conv[cIdx1]));
        if (ageFracs[0] != 0.0) {
            v2dC1 = vcombine_f64(vld1_f64(&conv[cIdx0 + 1U]), vld1_f64(&conv[cIdx1 + 1U]));
            v2dEps = vcombine_f64(vld1_f64(&ageFracs[0]), vld1_f64(&ageFracs[time]));
        }
        else {
            v2dC1 = vcombine_f64(v1dZeros, vld1_f64(&conv[cIdx1 + 1U]));
            v2dEps = vcombine_f64(v1dZeros, vld1_f64(&ageFracs[time]));
        }
        v2dConv = vfmaq_f64(v2dC0, v2dEps, vsubq_f64(v2dC1, v2dC0));

        v2dFwd = vmulq_f64(vcombine_f64(vld1_f64(&fwd[0]), vld1_f64(&fwd[time])), v2dHalfs);
        rbdIntegralKahanAddMulV2dNeon(&acc, v2dFwd, v2dConv);
    }
    else {
        /* Generic fallback for M == 0 or unreduced M > 1 */
        while ((tau + V2D) <= time) {
            cIdx0 = (size_t)(time - tau) + (size_t)ageOffsets[tau];
            cIdx1 = (size_t)(time - (tau + 1U)) + (size_t)ageOffsets[tau + 1U];
            v2dFwd = rbdIntegralEvalForwardV2dNeon(config, tau);
            v2dC0 = vcombine_f64(vld1_f64(&conv[cIdx0]), vld1_f64(&conv[cIdx1]));
            v2dC1 = vcombine_f64(vld1_f64(&conv[cIdx0 + 1U]), vld1_f64(&conv[cIdx1 + 1U]));
            v2dEps = vld1q_f64(&ageFracs[tau]);
            v2dConv = vfmaq_f64(v2dC0, v2dEps, vsubq_f64(v2dC1, v2dC0));
            rbdIntegralKahanAddMulV2dNeon(&acc, v2dFwd, v2dConv);
            tau += V2D;
        }
        if (tau < time) {
            cIdx0 = (size_t)(time - tau) + (size_t)ageOffsets[tau];
            v2dFwd = vcombine_f64(rbdIntegralEvalForwardV1dNeon(config, tau), v1dZeros);
            v2dC0 = vcombine_f64(vld1_f64(&conv[cIdx0]), v1dZeros);
            v2dC1 = vcombine_f64(vld1_f64(&conv[cIdx0 + 1U]), v1dZeros);
            v2dEps = vcombine_f64(vld1_f64(&ageFracs[tau]), v1dZeros);
            v2dConv = vfmaq_f64(v2dC0, v2dEps, vsubq_f64(v2dC1, v2dC0));
            rbdIntegralKahanAddMulV2dNeon(&acc, v2dFwd, v2dConv);
        }

        /* External boundary nodes: Lane 0 = tau = 0, Lane 1 = tau = time, weight 0.5 */
        cIdx0 = (size_t)time + (size_t)ageOffsets[0];
        cIdx1 = (size_t)ageOffsets[time];
        v2dC0 = vcombine_f64(vld1_f64(&conv[cIdx0]), vld1_f64(&conv[cIdx1]));
        if (ageFracs[0] != 0.0) {
            v2dC1 = vcombine_f64(vld1_f64(&conv[cIdx0 + 1U]), vld1_f64(&conv[cIdx1 + 1U]));
            v2dEps = vcombine_f64(vld1_f64(&ageFracs[0]), vld1_f64(&ageFracs[time]));
        }
        else {
            v2dC1 = vcombine_f64(v1dZeros, vld1_f64(&conv[cIdx1 + 1U]));
            v2dEps = vcombine_f64(v1dZeros, vld1_f64(&ageFracs[time]));
        }
        v2dConv = vfmaq_f64(v2dC0, v2dEps, vsubq_f64(v2dC1, v2dC0));

        v2dFwd = vmulq_f64(vcombine_f64(rbdIntegralEvalForwardV1dNeon(config, 0U),
                rbdIntegralEvalForwardV1dNeon(config, time)),
                v2dHalfs);
        rbdIntegralKahanAddMulV2dNeon(&acc, v2dFwd, v2dConv);
    }

    /* Horizontal compensated sum and scale by deltaT */
    return vmul_f64(rbdIntegralKahanHsumV2dNeon(&acc), vld1_f64(&config->deltaT));
}


#endif /* defined(ARCH_AARCH64) && (CPU_ENABLE_SIMD != 0) */
