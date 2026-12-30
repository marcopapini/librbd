/*
 *  Component: integral_aarch64_sve.c
 *  Compute integral for RBD management - Optimized using AArch64 SVE instruction set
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
#if !defined(COMPILER_VS)
#include "../rbd_internal_aarch64.h"
#include "../integral_aarch64.h"
#include "../../fft.h"


static int rbdIntegralReduceForwardVNdSve(const double * const *factors, unsigned int numFactors, unsigned int numTimes, double *output);
static int rbdIntegralPrepareReversedVNdSve(const double * const *factors, unsigned int numFactors, unsigned int numTimes, unsigned char alreadyReversed, double *output);
static svfloat64_t rbdIntegralStepVNdSve(svbool_t pg, const struct rbdIntegralConfig *config, unsigned int time);
static svfloat64_t rbdIntegralStepAgeVNdSve(svbool_t pg, const struct rbdIntegralConfig *config, unsigned int time);


/**
 * rbdIntegralKahanInitVNdSve
 *
 * Initialize internal Kahan summation accumulator with AArch64 SVE
 *
 * Input:
 *      None
 *
 * Output:
 *      svfloat64_t *vNdSum
 *      svfloat64_t *vNdC
 *
 * Description:
 *  This function initializes the internal Kahan summation accumulator
 *  exploiting AArch64 SVE
 *
 * Parameters:
 *      vNdSum: Kahan accumulated sum vector to be initialized
 *      vNdC: Kahan compensation error vector to be initialized
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("+sve") void rbdIntegralKahanInitVNdSve(
        svfloat64_t *vNdSum,
        svfloat64_t *vNdC)
{
    /* Initialize the Kahan summation accumulator */
    *vNdSum = svdup_n_f64(0.0);
    *vNdC = svdup_n_f64(0.0);
}

/**
 * rbdIntegralKahanAddVNdSve
 *
 * Accumulate a value using Kahan's method with AArch64 SVE
 *
 * Input:
 *      svbool_t pg
 *      svfloat64_t *vNdSum
 *      svfloat64_t *vNdC
 *      svfloat64_t vNdVal
 *
 * Output:
 *      svfloat64_t *vNdSum
 *      svfloat64_t *vNdC
 *
 * Description:
 *  This function accumulates a value on active lanes using Kahan's method
 *  preserving inactive lanes exploiting AArch64 SVE
 *
 * Parameters:
 *      pg: SVE predicate for lane access
 *      vNdSum: Kahan accumulated sum vector
 *      vNdC: Kahan compensation error vector
 *      vNdVal: value to be added
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("+sve") void rbdIntegralKahanAddVNdSve(
        svbool_t pg,
        svfloat64_t *vNdSum,
        svfloat64_t *vNdC,
        svfloat64_t vNdVal)
{
    svfloat64_t vNdY;
    svfloat64_t vNdTSum;

    /* Accumulate the value using Kahan's method preserving inactive lanes */
    vNdY = svsub_f64_z(pg, vNdVal, *vNdC);
    vNdTSum = svadd_f64_m(pg, *vNdSum, vNdY);
    *vNdC = svsel_f64(pg, svsub_f64_x(pg, svsub_f64_x(pg, vNdTSum, *vNdSum), vNdY), *vNdC);
    *vNdSum = vNdTSum;
}

/**
 * rbdIntegralKahanAddMulVNdSve
 *
 * Accumulate a product of two values using Kahan's method with AArch64 SVE
 *
 * Input:
 *      svbool_t pg
 *      svfloat64_t *vNdSum
 *      svfloat64_t *vNdC
 *      svfloat64_t vNdValA
 *      svfloat64_t vNdValB
 *
 * Output:
 *      svfloat64_t *vNdSum
 *      svfloat64_t *vNdC
 *
 * Description:
 *  This function accumulates the product (vNdValA * vNdValB) on active lanes using Kahan's method
 *  with fused multiply-subtract preserving inactive lanes exploiting AArch64 SVE
 *
 * Parameters:
 *      pg: SVE predicate for lane access
 *      vNdSum: Kahan accumulated sum vector
 *      vNdC: Kahan compensation error vector
 *      vNdValA: first factor to be multiplied
 *      vNdValB: second factor to be multiplied
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("+sve") void rbdIntegralKahanAddMulVNdSve(
        svbool_t pg,
        svfloat64_t *vNdSum,
        svfloat64_t *vNdC,
        svfloat64_t vNdValA,
        svfloat64_t vNdValB)
{
    svfloat64_t vNdMinusY;
    svfloat64_t vNdTSum;

    /**
     * Accumulate the product (vNdValA * vNdValB) using Kahan's method preserving inactive lanes.
     * SVE svmls_f64_x(pg, a, b, c) computes (a - b * c), yielding -y = c - (vNdValA * vNdValB)
     */
    vNdMinusY = svmls_f64_x(pg, *vNdC, vNdValA, vNdValB);
    vNdTSum = svsub_f64_m(pg, *vNdSum, vNdMinusY);
    *vNdC = svsel_f64(pg, svadd_f64_x(pg, svsub_f64_x(pg, vNdTSum, *vNdSum), vNdMinusY), *vNdC);
    *vNdSum = vNdTSum;
}

/**
 * rbdIntegralKahanFinalizeVNdSve
 *
 * Finalize the compensated accumulated sum using Kahan's method with AArch64 SVE
 *
 * Input:
 *      svbool_t pg
 *      svfloat64_t vNdSum
 *      svfloat64_t vNdC
 *
 * Output:
 *      None
 *
 * Description:
 *  This function finalizes the computation of the compensated accumulated sum
 *  exploiting AArch64 SVE
 *
 * Parameters:
 *      pg: SVE predicate for lane access
 *      vNdSum: Kahan accumulated sum vector
 *      vNdC: Kahan compensation error vector
 *
 * Return (svfloat64_t):
 *  The compensated accumulated sum
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("+sve") svfloat64_t rbdIntegralKahanFinalizeVNdSve(
        svbool_t pg,
        svfloat64_t vNdSum,
        svfloat64_t vNdC)
{
    /* Return the accumulated sum compensated using Kahan's method */
    return svsub_f64_z(pg, vNdSum, vNdC);
}

/**
 * rbdIntegralKahanPeekAddVNdSve
 *
 * Add a value to a Kahan accumulator without mutating it with AArch64 SVE
 *
 * Input:
 *      svbool_t pg
 *      svfloat64_t vNdSum
 *      svfloat64_t vNdC
 *      svfloat64_t vNdVal
 *
 * Output:
 *      None
 *
 * Description:
 *  This function adds a value to a Kahan accumulator using Kahan's method
 *  without updating the accumulator exploiting AArch64 SVE
 *
 * Parameters:
 *      pg: SVE predicate for lane access
 *      vNdSum: Kahan accumulated sum vector
 *      vNdC: Kahan compensation error vector
 *      vNdVal: value to be added
 *
 * Return (svfloat64_t):
 *  The compensated accumulated sum
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("+sve") svfloat64_t rbdIntegralKahanPeekAddVNdSve(
        svbool_t pg,
        svfloat64_t vNdSum,
        svfloat64_t vNdC,
        svfloat64_t vNdVal)
{
    svfloat64_t vNdTmpSum;
    svfloat64_t vNdTmpC;

    /* Create a copy of the Kahan summation accumulator */
    vNdTmpSum = vNdSum;
    vNdTmpC = vNdC;
    /* Add the value to the temporary Kahan accumulator and finalize the result */
    rbdIntegralKahanAddVNdSve(pg, &vNdTmpSum, &vNdTmpC, vNdVal);
    return rbdIntegralKahanFinalizeVNdSve(pg, vNdTmpSum, vNdTmpC);
}

/**
 * rbdIntegralEvalForwardBroadcastVNdSve
 *
 * Evaluate product of forward factors at the current time instant with AArch64 SVE
 *
 * Input:
 *      svbool_t pg
 *      const struct rbdIntegralConfig *config
 *      unsigned int time
 *
 * Output:
 *      None
 *
 * Description:
 *  This function evaluates the product of M forward factors included in the provided
 *  RBD integral configuration at the provided current time instant
 *  exploiting AArch64 SVE
 *
 * Parameters:
 *      pg: SVE predicate for lane access
 *      config: RBD integral configuration
 *      time: current time instant
 *
 * Return (svfloat64_t):
 *  The product of forward factors at the current time instant
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("+sve") svfloat64_t rbdIntegralEvalForwardBroadcastVNdSve(
        svbool_t pg,
        const struct rbdIntegralConfig *config,
        unsigned int time)
{
    svfloat64_t vNdProd;
    unsigned int idx;

    /* The product of M forward factors is 1 when M is 0 */
    if (config->numForward == 0U) {
        return svdup_n_f64_z(pg, 1.0);
    }

    /* Perform the product of the M forward factors */
    vNdProd = svdup_n_f64_z(pg, config->forwardFactors[0][time]);
    for (idx = 1U; idx < config->numForward; ++idx) {
        vNdProd = svmul_n_f64_z(pg, vNdProd, config->forwardFactors[idx][time]);
    }

    return vNdProd;
}

/**
 * rbdIntegralEvalForwardVNdSve
 *
 * Evaluate product of forward factors at (at most) N consecutive time instants
 * [time, ..., time + N - 1] with AArch64 SVE
 *
 * Input:
 *      svbool_t pg
 *      const struct rbdIntegralConfig *config
 *      unsigned int time
 *
 * Output:
 *      None
 *
 * Description:
 *  This function evaluates the product of M forward factors included in the
 *  provided RBD integral configuration at (at most) N consecutive time instants
 *  [time, ..., time + N - 1] exploiting AArch64 SVE
 *
 * Parameters:
 *      pg: SVE predicate for lane access
 *      config: RBD integral configuration
 *      time: current time instant
 *
 * Return (svfloat64_t):
 *  The product of forward factors at the current time instants
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("+sve") svfloat64_t rbdIntegralEvalForwardVNdSve(
        svbool_t pg,
        const struct rbdIntegralConfig *config,
        unsigned int time)
{
    svfloat64_t vNdProd;
    unsigned int idx;

    /* The product of M forward factors is 1 when M is 0 */
    if (config->numForward == 0U) {
        return svdup_n_f64_z(pg, 1.0);
    }

    /* Perform the product of the M forward factors */
    vNdProd = svld1_f64(pg, &config->forwardFactors[0][time]);
    for (idx = 1U; idx < config->numForward; ++idx) {
        vNdProd = svmul_f64_z(pg, vNdProd, svld1_f64(pg, &config->forwardFactors[idx][time]));
    }

    return vNdProd;
}

/**
 * rbdIntegralEvalConvolvedBroadcastVNdSve
 *
 * Evaluate product of convolved factors at the current shifted time instant (time - tau)
 * with AArch64 SVE
 *
 * Input:
 *      svbool_t pg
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
 *  exploiting AArch64 SVE
 *
 * Parameters:
 *      pg: SVE predicate for lane access
 *      config: RBD integral configuration
 *      time: current time instant
 *      tau: current shift time instant
 *
 * Return (svfloat64_t):
 *  The product of convolved factors at the current shifted time instant
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("+sve") svfloat64_t rbdIntegralEvalConvolvedBroadcastVNdSve(
        svbool_t pg,
        const struct rbdIntegralConfig *config,
        unsigned int time,
        unsigned int tau)
{
    svfloat64_t vNdProd;
    unsigned int idx;
    unsigned int cIdx;

    /* The product of K convolved factors is 1 when K is 0 */
    if (config->numConvolved == 0U) {
        return svdup_n_f64_z(pg, 1.0);
    }

    /* Compute the index of the shifted time instant */
    cIdx = ((config->flags & RBD_INTEGRAL_FLAG_CONVOLVED_REVERSED) != 0U)
         ? ((config->numTimes - 1U - time) + tau)
         : (time - tau);

    /* Perform the product of the K convolved factors */
    vNdProd = svdup_n_f64_z(pg, config->convolvedFactors[0][cIdx]);
    for (idx = 1U; idx < config->numConvolved; ++idx) {
        vNdProd = svmul_n_f64_z(pg, vNdProd, config->convolvedFactors[idx][cIdx]);
    }

    return vNdProd;
}

/**
 * rbdIntegralEvalConvolvedBlockVNdSve
 *
 * Evaluate product of convolved factors for (at most) N consecutive target instants
 * [time + count - 1, ..., time] at shift tau with AArch64 SVE
 *
 * Input:
 *      svbool_t pg
 *      unsigned int count
 *      svuint64_t vNuRevIdx
 *      const struct rbdIntegralConfig *config
 *      unsigned int time
 *      unsigned int tau
 *
 * Output:
 *      None
 *
 * Description:
 *  This function evaluates the product of K convolved factors included in the
 *  provided RBD integral configuration for count consecutive target instants
 *  [time + count - 1, ..., time] at shift tau exploiting AArch64 SVE.
 *  Lane k (0 <= k < count) receives G(time + count - 1 - k - tau).
 *
 * Parameters:
 *      pg: SVE predicate for lane access
 *      count: number of active lanes (1 <= count <= svcntd())
 *      vNuRevIdx: lane-reversal permutation vector for count active lanes
 *      config: RBD integral configuration
 *      time: current time instant
 *      tau: current shift time instant
 *
 * Return (svfloat64_t):
 *  The product of convolved factors at the current shifted time instants
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("+sve") svfloat64_t rbdIntegralEvalConvolvedBlockVNdSve(
        svbool_t pg,
        unsigned int count,
        svuint64_t vNuRevIdx,
        const struct rbdIntegralConfig *config,
        unsigned int time,
        unsigned int tau)
{
    svfloat64_t vNdProd;
    unsigned int idx;
    unsigned int baseIdx;

    /* The product of K convolved factors is 1 when K is 0 */
    if (config->numConvolved == 0U) {
        return svdup_n_f64_z(pg, 1.0);
    }

    /* Are the convolved factors already reversed? */
    if ((config->flags & RBD_INTEGRAL_FLAG_CONVOLVED_REVERSED) != 0U) {
        /* Base time (time + count - 1 - \tau) corresponds to index (numTimes - count - time + \tau) */
        baseIdx = (config->numTimes - count - time) + tau;
        /* Perform the product of the K convolved factors */
        vNdProd = svld1_f64(pg, &config->convolvedFactors[0][baseIdx]);
        for (idx = 1U; idx < config->numConvolved; ++idx) {
            vNdProd = svmul_f64_z(pg, vNdProd, svld1_f64(pg, &config->convolvedFactors[idx][baseIdx]));
        }
        return vNdProd;
    }

    /* Base time (time + count - 1 - \tau) corresponds to index (time - \tau) */
    baseIdx = time - tau;
    /* Perform the product of the K convolved factors */
    vNdProd = svld1_f64(pg, &config->convolvedFactors[0][baseIdx]);
    for (idx = 1U; idx < config->numConvolved; ++idx) {
        vNdProd = svmul_f64_z(pg, vNdProd, svld1_f64(pg, &config->convolvedFactors[idx][baseIdx]));
    }
    /* Reverse active lanes to get K convolved factors at [time + count - 1 - \tau, ..., time - \tau] */
    return svsel_f64(pg, svtbl_f64(vNdProd, vNuRevIdx), svdup_n_f64(0.0));
}

/**
 * rbdIntegralForwardStepVNdSve
 *
 * Process (at most) N consecutive forward-only (K == 0) trapezoidal integral instants
 * with AArch64 SVE
 *
 * Input:
 *      svbool_t pg
 *      unsigned int count
 *      svuint64_t vNuBaseIdx
 *      const struct rbdIntegralConfig *config
 *      svfloat64_t *vNdSum
 *      svfloat64_t *vNdC
 *      svfloat64_t vNdDeltaT
 *      unsigned int idx
 *
 * Output:
 *      svfloat64_t *vNdSum
 *      svfloat64_t *vNdC
 *      double *output
 *
 * Description:
 *  This function performs a vector-length agnostic Hillis-Steele prefix-scan over forward factors
 *  for count consecutive time instants, writes the scaled trapezoidal integral outputs
 *  for active lanes, and advances the running Kahan accumulator by the sum of all active lanes
 *  exploiting AArch64 SVE
 *
 * Parameters:
 *      pg: SVE predicate for lane access
 *      count: number of active lanes (1 <= count <= svcntd())
 *      vNuBaseIdx: lane index vector [0, 1, ..., N - 1]
 *      config: RBD integral configuration
 *      vNdSum: running Kahan accumulated sum vector (all lanes synchronized)
 *      vNdC: running Kahan compensation error vector (all lanes synchronized)
 *      vNdDeltaT: broadcasted deltaT vector
 *      idx: starting index in forward/output arrays
 *      output: output buffer
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("+sve") void rbdIntegralForwardStepVNdSve(
        svbool_t pg,
        unsigned int count,
        svuint64_t vNuBaseIdx,
        const struct rbdIntegralConfig *config,
        svfloat64_t *vNdSum,
        svfloat64_t *vNdC,
        svfloat64_t vNdDeltaT,
        unsigned int idx,
        double *output)
{
    svbool_t shiftPg;
    svuint64_t vNuShiftIdx;
    svfloat64_t vNdCurr;
    svfloat64_t vNdInc;
    svfloat64_t vNdExc;
    svfloat64_t vNdDelta;
    svfloat64_t vNdBlockSum;
    svfloat64_t vNdOut;
    unsigned int dist;

    /* Load [f0, ..., f_{count-1}] (zero-padded on inactive lanes) */
    vNdCurr = rbdIntegralEvalForwardVNdSve(pg, config, idx);

    /* Compute inclusive prefix [f0, f0+f1, ..., f0+...+f_{count-1}] via Hillis-Steele scan */
    vNdInc = vNdCurr;
    for (dist = 1U; dist < count; dist <<= 1U) {
        shiftPg = svcmpge_n_u64(pg, vNuBaseIdx, (uint64_t)dist);
        vNuShiftIdx = svsub_n_u64_z(shiftPg, vNuBaseIdx, (uint64_t)dist);
        vNdInc = svadd_f64_m(shiftPg, vNdInc, svtbl_f64(vNdInc, vNuShiftIdx));
    }

    /* Derive exclusive prefix [0, f0, f0+f1, ..., f0+...+f_{count-2}] and trapezoidal deltas */
    vNdExc = svinsr_n_f64(vNdInc, 0.0);
    vNdDelta = svmla_f64_z(pg, vNdExc, vNdCurr, svdup_n_f64(0.5));

    /* Compute and store output[idx .. idx + count - 1] */
    vNdOut = svmul_f64_z(pg, rbdIntegralKahanPeekAddVNdSve(pg, *vNdSum, *vNdC, vNdDelta), vNdDeltaT);
    svst1_f64(pg, &output[idx], vNdOut);

    /* Broadcast total active sum (last active lane of vNdInc) and advance running Kahan state */
    vNdBlockSum = svdup_n_f64(svlastb_f64(pg, vNdInc));
    rbdIntegralKahanAddVNdSve(svptrue_b64(), vNdSum, vNdC, vNdBlockSum);
}


/**
 * rbdIntegralPrepareVNdSve
 *
 * Prepare a thread-safe read-only integral configuration before SMP execution with AArch64 SVE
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
 *  reversed) into ws once in O(T) exploiting AArch64 SVE
 *
 * Parameters:
 *      srcConfig: source RBD integral configuration
 *      ws: optional reusable scratch workspace
 *      prepared: prepared thread-safe RBD integral data structure
 *
 * Return (int):
 *  0 if the thread-safe integral configuration has been successfully created, -1 otherwise
 */
HIDDEN FUNCTION_TARGET("+sve") int rbdIntegralPrepareVNdSve(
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
        /* Set CPU affinity */
        setAArch64ThreadAffinitySve(0U);

        /* Reduce forward multi-factors */
        if ((srcConfig->numForward > 1U) && (ws->forwardScratch != NULL)) {
            if (rbdIntegralReduceForwardVNdSve(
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
            if (rbdIntegralPrepareReversedVNdSve(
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
 * rbdIntegralRangeVNdSve
 *
 * Compute trapezoidal integral over the half-open time range
 * [data->rangeStart, data->rangeEnd) with AArch64 SVE
 *
 * Input:
 *      struct rbdIntegralData *data
 *
 * Output:
 *      struct rbdIntegralData *data
 *
 * Description:
 *  This function computes the trapezoidal integral over the half-open
 *  time range [data->rangeStart, data->rangeEnd) exploiting AArch64 SVE
 *
 * Parameters:
 *      data: RBD integral batch data structure
 *
 * Return (int):
 *  0 if the RBD Integral has been successfully computed, -1 otherwise
 */
HIDDEN FUNCTION_TARGET("+sve") int rbdIntegralRangeVNdSve(struct rbdIntegralData *data)
{
    const struct rbdIntegralConfig *config;
    double *output;
    unsigned int rangeStart;
    unsigned int rangeEnd;
    unsigned char isLocal;
    unsigned int idxStart;
    unsigned int idxEnd;
    unsigned int idx;
    unsigned int count;
    svbool_t pgAll;
    svbool_t pg;
    svuint64_t vNuBaseIdx;
    svfloat64_t vNdSum;
    svfloat64_t vNdC;
    svfloat64_t vNdDeltaT;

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

    /* Set CPU affinity */
    setAArch64ThreadAffinitySve(data->batchIdx);

    isLocal = !!(config->flags & RBD_INTEGRAL_FLAG_SLICE_LOCAL);
    pgAll = svptrue_b64();

    /* Forward-only path (K == 0): O(rangeEnd - rangeStart) scan */
    if (config->numConvolved == 0U) {
        /* Set the accumulator with the carry register */
        vNdSum = svdup_n_f64(data->carry.sum);
        vNdC = svdup_n_f64(data->carry.c);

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
            rbdIntegralKahanAddMulVNdSve(pgAll, &vNdSum, &vNdC,
                    rbdIntegralEvalForwardBroadcastVNdSve(pgAll, config, 0U), svdup_n_f64(0.5));
            idx = 1U;
        }
        else {
            /* Resume directly from the accumulator */
            idx = idxStart;
        }

        vNdDeltaT = svdup_n_f64(config->deltaT);
        vNuBaseIdx = svindex_u64(0U, 1U);

        /* For each time instant to be processed (blocks of N time instants)... */
        while (idx < idxEnd) {
            pg = svwhilelt_b64(idx, idxEnd);
            count = (unsigned int)svcntp_b64(pgAll, pg);
            rbdIntegralForwardStepVNdSve(pg, count, vNuBaseIdx, config, &vNdSum, &vNdC, vNdDeltaT, idx, output);
            idx += count;
        }

        /* Store low lane back to scalar carry register */
        data->carry.sum = svlasta_f64(svpfalse_b(), vNdSum);
        data->carry.c = svlasta_f64(svpfalse_b(), vNdC);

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
        /* For each time instant to be processed (blocks of N time instants)... */
        while (idx < rangeEnd) {
            pg = svwhilelt_b64(idx, rangeEnd);
            count = (unsigned int)svcntp_b64(pgAll, pg);
            /* Compute N consecutive equivalent-age integrals at once */
            svst1_f64(pg, &output[idx], rbdIntegralStepAgeVNdSve(pg, config, idx));
            idx += count;
        }
    }
    else {
        /* For each time instant to be processed (blocks of N time instants)... */
        while (idx < rangeEnd) {
            pg = svwhilelt_b64(idx, rangeEnd);
            count = (unsigned int)svcntp_b64(pgAll, pg);
            /* Compute N consecutive convolution integrals at once */
            svst1_f64(pg, &output[idx], rbdIntegralStepVNdSve(pg, config, idx));
            idx += count;
        }
    }

    return 0;
}

/**
 * rbdIntegralApplyOffsetVNdSve
 *
 * Add scaled carry prefix offset to an integral range with AArch64 SVE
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
 *  exploiting AArch64 SVE
 *
 * Parameters:
 *      data: RBD integral batch data structure
 *
 * Return (int):
 *  0 in case of successful computation, -1 otherwise
 */
HIDDEN FUNCTION_TARGET("+sve") int rbdIntegralApplyOffsetVNdSve(const struct rbdIntegralData *data)
{
    const struct rbdIntegralConfig *config;
    double *output;
    unsigned int rangeStart;
    unsigned int rangeEnd;
    unsigned int idxStart;
    unsigned int idxEnd;
    unsigned int idx;
    unsigned int count;
    svbool_t pgAll;
    svbool_t pg;
    svfloat64_t vNdOffset;
    svfloat64_t vNdVal;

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

    /* Set CPU affinity */
    setAArch64ThreadAffinitySve(data->batchIdx);

    /* Compute left-most and right-most bounds */
    if ((config->flags & RBD_INTEGRAL_FLAG_SLICE_LOCAL) != 0U) {
        idxStart = 0U;
        idxEnd = rangeEnd - rangeStart;
    }
    else {
        idxStart = rangeStart;
        idxEnd = rangeEnd;
    }

    pgAll = svptrue_b64();

    /* Finalize and scale scalar prefix carry offset */
    vNdOffset = svsub_f64_z(pgAll, svdup_n_f64(data->carry.sum), svdup_n_f64(data->carry.c));
    vNdOffset = svmul_n_f64_z(pgAll, vNdOffset, config->deltaT);

    /* For each time instant to be processed (blocks of N time instants)... */
    idx = idxStart;
    while (idx < idxEnd) {
        pg = svwhilelt_b64(idx, idxEnd);
        count = (unsigned int)svcntp_b64(pgAll, pg);
        /* Add constant offset to active time instants */
        vNdVal = svld1_f64(pg, &output[idx]);
        vNdVal = svadd_f64_z(pg, vNdVal, vNdOffset);
        svst1_f64(pg, &output[idx], vNdVal);
        idx += count;
    }

    return 0;
}

/**
 * rbdIntegralFftVNdSve
 *
 * Compute trapezoidal integral through FFT convolution with AArch64 SVE
 *
 * Input:
 *      const struct rbdIntegralData *data
 *
 * Output:
 *      None
 *
 * Description:
 *  This function computes the trapezoidal integral over the full time range
 *  [0, data->config->numTimes) through FFT convolution exploiting AArch64 SVE
 *
 * Parameters:
 *      data: RBD integral batch data structure
 *
 * Return (int):
 *  0 in case of successful computation, -1 otherwise
 */
HIDDEN FUNCTION_TARGET("+sve") int rbdIntegralFftVNdSve(const struct rbdIntegralData *data)
{
    unsigned int numTimes;
    unsigned int numSamples;
    unsigned int ii;
    unsigned int vlen;
    unsigned int log2NumSamples;
    unsigned char isRev;
    double s1dSumF;
    double s1dSumG;
    struct rbdComplexCurve buf;
    struct rbdComplexCurve tw;
    const double *f;
    const double *g;
    double *out;
    svbool_t pgAll;
    svbool_t pg;
    svbool_t pgAnyBad;
    svfloat64_t vNdValF;
    svfloat64_t vNdValG;
    svfloat64_t vNdSumF;
    svfloat64_t vNdSumG;
    svfloat64_t vNdInvScaleF;
    svfloat64_t vNdInvScaleG;
    svfloat64_t vNdRe;
    svfloat64_t vNdIm;
    svfloat64_t vNdNegTol;
    svfloat64_t vNdOutScale;
    svfloat64_t vNdZeros;
    svfloat64_t vNdScale;
    svfloat64_t vNdInvScale;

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

    /* Set CPU affinity */
    setAArch64ThreadAffinitySve(0U);
    /* Retrieve the VLEN and compute the full predicate */
    vlen = (unsigned int)svcntd();
    pgAll = svptrue_b64();

    /* Pass 1 (read-only): compute L2 norms of F and G using both endpoints + interior [1 .. numTimes - 1) */
    isRev = !!(data->config->flags & RBD_INTEGRAL_FLAG_CONVOLVED_REVERSED);
    vNdSumG = svdup_n_f64(0.0);
    if (f != NULL) {
        vNdSumF = svdup_n_f64(0.0);
        for (ii = 1U; ii < (numTimes - 1U); ii += vlen) {
            pg = svwhilelt_b64_u32(ii, numTimes - 1U);
            vNdValF = svld1_f64(pg, &f[ii]);
            vNdValG = svld1_f64(pg, &g[ii]);
            vNdSumF = svmla_f64_m(pg, vNdSumF, vNdValF, vNdValF);
            vNdSumG = svmla_f64_m(pg, vNdSumG, vNdValG, vNdValG);
        }
        s1dSumF = (0.25 * f[0U] * f[0U]) + (f[numTimes - 1U] * f[numTimes - 1U]) + svaddv_f64(pgAll, vNdSumF);
    }
    else {
        s1dSumF = 0.25 + (double)(numTimes - 1U);
        for (ii = 1U; ii < (numTimes - 1U); ii += vlen) {
            pg = svwhilelt_b64_u32(ii, numTimes - 1U);
            vNdValG = svld1_f64(pg, &g[ii]);
            vNdSumG = svmla_f64_m(pg, vNdSumG, vNdValG, vNdValG);
        }
    }
    if (isRev != 0U) {
        s1dSumG = (0.25 * g[numTimes - 1U] * g[numTimes - 1U]) + (g[0U] * g[0U]) + svaddv_f64(pgAll, vNdSumG);
    }
    else {
        s1dSumG = (0.25 * g[0U] * g[0U]) + (g[numTimes - 1U] * g[numTimes - 1U]) + svaddv_f64(pgAll, vNdSumG);
    }

    /* Trivial zero-factor exit: skips buffer allocation, twiddles, and both FFTs */
    if ((s1dSumF == 0.0) || (s1dSumG == 0.0)) {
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
    pg = svptrue_pat_b64(SV_VL2);
    vNdScale = svsqrt_f64_x(pg, svtrn1_f64(svdup_n_f64(s1dSumF), svdup_n_f64(s1dSumG)));
    vNdInvScale = svdiv_f64_x(pg, svdup_n_f64(1.0), vNdScale);
    vNdInvScaleF = svdup_lane_f64(vNdInvScale, 0U);
    vNdInvScaleG = svdup_lane_f64(vNdInvScale, 1U);
    if (isRev != 0U) {
        if (f != NULL) {
            buf.re[0U] = 0.5 * f[0U] * svlasta_f64(svpfalse_b(), vNdInvScaleF);
            buf.im[0U] = 0.5 * g[numTimes - 1U] * svlasta_f64(svpfalse_b(), vNdInvScaleG);
            for (ii = 1U; (ii + vlen) <= numTimes; ii += vlen) {
                vNdValG = svrev_f64(svld1_f64(pgAll, &g[numTimes - vlen - ii]));
                svst1_f64(pgAll, &buf.re[ii], svmul_f64_x(pgAll, svld1_f64(pgAll, &f[ii]), vNdInvScaleF));
                svst1_f64(pgAll, &buf.im[ii], svmul_f64_x(pgAll, vNdValG, vNdInvScaleG));
            }
            if (ii < numTimes) {
                pg = svwhilelt_b64_u32(ii, numTimes);
                vNdValG = svld1_gather_s64index_f64(pg, &g[0U], svindex_s64((int64_t)(numTimes - 1U - ii), -1LL));
                svst1_f64(pg, &buf.re[ii], svmul_f64_x(pg, svld1_f64(pg, &f[ii]), vNdInvScaleF));
                svst1_f64(pg, &buf.im[ii], svmul_f64_x(pg, vNdValG, vNdInvScaleG));
            }
        }
        else {
            buf.re[0U] = 0.5 * svlasta_f64(svpfalse_b(), vNdInvScaleF);
            buf.im[0U] = 0.5 * g[numTimes - 1U] * svlasta_f64(svpfalse_b(), vNdInvScaleG);
            for (ii = 1U; (ii + vlen) <= numTimes; ii += vlen) {
                vNdValG = svrev_f64(svld1_f64(pgAll, &g[numTimes - vlen - ii]));
                svst1_f64(pgAll, &buf.re[ii], vNdInvScaleF);
                svst1_f64(pgAll, &buf.im[ii], svmul_f64_x(pgAll, vNdValG, vNdInvScaleG));
            }
            if (ii < numTimes) {
                pg = svwhilelt_b64_u32(ii, numTimes);
                vNdValG = svld1_gather_s64index_f64(pg, &g[0U], svindex_s64((int64_t)(numTimes - 1U - ii), -1LL));
                svst1_f64(pg, &buf.re[ii], vNdInvScaleF);
                svst1_f64(pg, &buf.im[ii], svmul_f64_x(pg, vNdValG, vNdInvScaleG));
            }
        }
    }
    else {
        if (f != NULL) {
            buf.re[0U] = 0.5 * f[0U] * svlasta_f64(svpfalse_b(), vNdInvScaleF);
            buf.im[0U] = 0.5 * g[0U] * svlasta_f64(svpfalse_b(), vNdInvScaleG);
            for (ii = 1U; ii < numTimes; ii += vlen) {
                pg = svwhilelt_b64_u32(ii, numTimes);
                svst1_f64(pg, &buf.re[ii], svmul_f64_x(pg, svld1_f64(pg, &f[ii]), vNdInvScaleF));
                svst1_f64(pg, &buf.im[ii], svmul_f64_x(pg, svld1_f64(pg, &g[ii]), vNdInvScaleG));
            }
        }
        else {
            buf.re[0U] = 0.5 * svlasta_f64(svpfalse_b(), vNdInvScaleF);
            buf.im[0U] = 0.5 * g[0U] * svlasta_f64(svpfalse_b(), vNdInvScaleG);
            for (ii = 1U; ii < numTimes; ii += vlen) {
                pg = svwhilelt_b64_u32(ii, numTimes);
                svst1_f64(pg, &buf.re[ii], vNdInvScaleF);
                svst1_f64(pg, &buf.im[ii], svmul_f64_x(pg, svld1_f64(pg, &g[ii]), vNdInvScaleG));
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

    /* Pointwise square: $Z^2$ */
    for (ii = 0U; ii < numSamples; ii += vlen) {
        pg = svwhilelt_b64_u32(ii, numSamples);
        vNdRe = svld1_f64(pg, &buf.re[ii]);
        vNdIm = svld1_f64(pg, &buf.im[ii]);
        svst1_f64(pg, &buf.re[ii], svmls_f64_x(pg, svmul_f64_x(pg, vNdRe, vNdRe), vNdIm, vNdIm));
        svst1_f64(pg, &buf.im[ii], svmul_n_f64_x(pg, svmul_f64_x(pg, vNdRe, vNdIm), 2.0));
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
    vNdNegTol = svdup_n_f64(-128.0 * DBL_EPSILON * (double)log2NumSamples);
    pgAnyBad = svpfalse_b();
    for (ii = 1U; ii < numTimes; ii += vlen) {
        pg = svwhilelt_b64_u32(ii, numTimes);
        pgAnyBad = svorr_b_z(pgAll, pgAnyBad, svcmplt_f64(pg, svld1_f64(pg, &buf.im[ii]), vNdNegTol));
    }
    if (svptest_any(pgAll, pgAnyBad)) {
        free(buf.re);
        free(buf.im);
        free(tw.re);
        free(tw.im);
        return -1;
    }

    /* Extract causal linear convolution with trapezoidal scaling */
    vNdOutScale = svmul_f64_x(pgAll, svdup_n_f64(0.5 * data->config->deltaT),
                              svmul_f64_x(pgAll, svdup_lane_f64(vNdScale, 0U), svdup_lane_f64(vNdScale, 1U)));
    vNdZeros = svdup_n_f64(0.0);
    out[0U] = 0.0;
    for (ii = 1U; ii < numTimes; ii += vlen) {
        pg = svwhilelt_b64_u32(ii, numTimes);
        svst1_f64(pg, &out[ii], svmaxnm_f64_x(pg, svmul_f64_x(pg, vNdOutScale, svld1_f64(pg, &buf.im[ii])), vNdZeros));
    }

    free(buf.re);
    free(buf.im);
    free(tw.re);
    free(tw.im);
    return 0;
}


/**
 * rbdIntegralReduceForwardVNdSve
 *
 * Pre-multiply M forward factors into a single array in O(T * M) with AArch64 SVE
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
 *  exploiting AArch64 SVE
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
static FUNCTION_TARGET("+sve") int rbdIntegralReduceForwardVNdSve(
        const double * const *factors,
        unsigned int numFactors,
        unsigned int numTimes,
        double *output)
{
    unsigned int idx;
    unsigned int ii;
    unsigned int count;
    svbool_t pgAll;
    svbool_t pg;
    svfloat64_t vNdProd;

    /* Early exit if a single forward factor is provided */
    if (numFactors == 1U) {
        RBD_MEMCPY(output, factors[0], sizeof(double) * numTimes);
        return 0;
    }

    pgAll = svptrue_b64();

    /* For each time instant to be processed (blocks of N time instants)... */
    idx = 0U;
    while (idx < numTimes) {
        pg = svwhilelt_b64(idx, numTimes);
        count = (unsigned int)svcntp_b64(pgAll, pg);
        /* Compute the product of all forward factors */
        vNdProd = svld1_f64(pg, &factors[0][idx]);
        for (ii = 1U; ii < numFactors; ++ii) {
            vNdProd = svmul_f64_z(pg, vNdProd, svld1_f64(pg, &factors[ii][idx]));
        }
        svst1_f64(pg, &output[idx], vNdProd);
        idx += count;
    }

    return 0;
}

/**
 * rbdIntegralPrepareReversedVNdSve
 *
 * Pre-multiply K convolved factors and optionally flip them into reversed order
 * with AArch64 SVE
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
 *  exploiting AArch64 SVE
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
static FUNCTION_TARGET("+sve") int rbdIntegralPrepareReversedVNdSve(
        const double * const *factors,
        unsigned int numFactors,
        unsigned int numTimes,
        unsigned char alreadyReversed,
        double *output)
{
    unsigned int idx;
    unsigned int ii;
    unsigned int count;
    svbool_t pgAll;
    svbool_t pg;
    svuint64_t vNuBaseIdx;
    svuint64_t vNuRevIdx;
    svfloat64_t vNdProd;

    /* If already reversed, reuse forward reduction directly */
    if (alreadyReversed != 0U) {
        return rbdIntegralReduceForwardVNdSve(factors, numFactors, numTimes, output);
    }

    pgAll = svptrue_b64();
    vNuBaseIdx = svindex_u64(0U, 1U);

    /* For each time instant to be processed (blocks of N time instants)... */
    idx = 0U;
    while (idx < numTimes) {
        pg = svwhilelt_b64(idx, numTimes);
        count = (unsigned int)svcntp_b64(pgAll, pg);
        vNuRevIdx = svsub_u64_z(pg, svdup_n_u64((uint64_t)(count - 1U)), vNuBaseIdx);

        /* Compute the product of all convolved factors and reverse the array */
        vNdProd = svld1_f64(pg, &factors[0][idx]);
        for (ii = 1U; ii < numFactors; ++ii) {
            vNdProd = svmul_f64_z(pg, vNdProd, svld1_f64(pg, &factors[ii][idx]));
        }
        vNdProd = svtbl_f64(vNdProd, vNuRevIdx);
        svst1_f64(pg, &output[numTimes - count - idx], vNdProd);
        idx += count;
    }

    return 0;
}

/**
 * rbdIntegralStepVNdSve
 *
 * Compute trapezoidal integral at (at most) N consecutive time instants with AArch64 SVE
 *
 * Input:
 *      svbool_t pg
 *      const struct rbdIntegralConfig *config
 *      unsigned int time
 *
 * Output:
 *      None
 *
 * Description:
 *  This function computes (at most) N trapezoidal integrals:
 *  - I(t) = \int_0^t{\prod_{i=0}^{M-1}{f_i(\tau)} \cdot \prod_{j=0}^{K-1}{h_j(t-\tau)} d\tau}
 *  - I(t+1) = \int_0^{t+1}{\prod_{i=0}^{M-1}{f_i(\tau)} \cdot \prod_{j=0}^{K-1}{h_j(t+1-\tau)} d\tau}
 *  - ...
 *  - I(t+N-1) = \int_0^{t+N-1}{\prod_{i=0}^{M-1}{f_i(\tau)} \cdot \prod_{j=0}^{K-1}{h_j(t+N-1-\tau)} d\tau}
 *  using internal Kahan compensated summation exploiting AArch64 SVE
 *
 * Parameters:
 *      pg: SVE predicate for lane access
 *      config: RBD integral configuration
 *      time: current time instant
 *
 * Return (svfloat64_t):
 *  Computed integral values
 */
static FUNCTION_TARGET("+sve") svfloat64_t rbdIntegralStepVNdSve(
        svbool_t pg,
        const struct rbdIntegralConfig *config,
        unsigned int time)
{
    svfloat64_t vNdSum;
    svfloat64_t vNdC;
    svfloat64_t vNdFwd;
    svfloat64_t vNdConv;
    svfloat64_t vNdBlk;
    svfloat64_t vNdRes;
    svuint64_t vNuBaseIdx;
    svuint64_t vNuRevIdx;
    svuint64_t vNuStepRev;
    svbool_t stepPg;
    unsigned int L;
    unsigned int tau;
    unsigned int step;
    unsigned int stepCount;
    unsigned int base;
    unsigned int ii;
    const double *fwd;
    const double *conv;

    /* Count active contiguous lanes L (1 <= L <= svcntd()) and build reversal permutation [L-1, ..., 0] */
    L = (unsigned int)svcntp_b64(svptrue_b64(), pg);
    vNuBaseIdx = svindex_u64(0U, 1U);
    vNuRevIdx = svsub_u64_z(pg, svdup_n_u64((uint64_t)(L - 1U)), vNuBaseIdx);

    /* Initialize the Kahan summation accumulator (Lane k accumulates I(t + L - 1 - k)) */
    rbdIntegralKahanInitVNdSve(&vNdSum, &vNdC);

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
        base = config->numTimes - L - time;

        /* Perform Blocked Kahan accumulation */
        tau = 1U;
        /* For each internal time instant inside a full Kahan Block... */
        while ((tau + RBD_INTEGRAL_KAHAN_BLOCK) <= time) {
            /* Initialize Blocked Kahan value */
            vNdBlk = svdup_n_f64(0.0);
            /* For each time instant inside the current Kahan Block... */
            for (ii = 0U; ii < RBD_INTEGRAL_KAHAN_BLOCK; ++ii) {
                /* Retrieve the forward and convolved factors */
                vNdFwd = svdup_n_f64_z(pg, fwd[tau + ii]);
                vNdConv = svld1_f64(pg, &conv[base + tau + ii]);
                /* Accumulate the product of forward and convolved factors */
                vNdBlk = svmla_f64_z(pg, vNdBlk, vNdFwd, vNdConv);
            }
            /* Add the block accumulation to the Blocked Kahan accumulator, with weight 1 (internal node) */
            rbdIntegralKahanAddVNdSve(pg, &vNdSum, &vNdC, vNdBlk);
            tau += RBD_INTEGRAL_KAHAN_BLOCK;
        }
        /* Are there internal time instants remaining? */
        if (tau < time) {
            /* Initialize Blocked Kahan value */
            vNdBlk = svdup_n_f64(0.0);
            /* For each remaining time instant inside the current Kahan Block... */
            for (; tau < time; ++tau) {
                /* Retrieve the forward and convolved factors */
                vNdFwd = svdup_n_f64_z(pg, fwd[tau]);
                vNdConv = svld1_f64(pg, &conv[base + tau]);
                /* Accumulate the product of forward and convolved factors */
                vNdBlk = svmla_f64_z(pg, vNdBlk, vNdFwd, vNdConv);
            }
            /* Add the block accumulation to the Blocked Kahan accumulator, with weight 1 (internal node) */
            rbdIntegralKahanAddVNdSve(pg, &vNdSum, &vNdC, vNdBlk);
        }

        /* Left boundary node: tau = 0, weight is 0.5 for all active lanes */
        /* Retrieve the forward and convolved factors */
        vNdFwd = svdup_n_f64_z(pg, fwd[0]);
        vNdConv = svld1_f64(pg, &conv[base]);
        /* Compute the product of forward and convolved factors for the left-most bound */
        vNdBlk = svmul_f64_z(pg, vNdFwd, vNdConv);

        /* Right boundary node: [0.5*F(t+L-1)*G(0), ..., 0.5*F(t)*G(0)] */
        /* Retrieve the forward and convolved factors */
        vNdFwd = svsel_f64(pg, svtbl_f64(svld1_f64(pg, &fwd[time]), vNuRevIdx), svdup_n_f64(0.0));
        vNdConv = svdup_n_f64_z(pg, conv[base + time + L - 1U]);
        /* Accumulate the product of forward and convolved factors */
        vNdBlk = svmla_f64_z(pg, vNdBlk, vNdFwd, vNdConv);

        /* Multiply the block accumulation for 0.5 (external nodes) */
        vNdBlk = svmul_f64_z(pg, vNdBlk, svdup_n_f64(0.5));

        /* Extra internal triangular nodes at tau = t + step (step = 0 .. L - 2), weight is 1.0 */
        for (step = 0U; (step + 1U) < L; ++step) {
            /* Active lanes 0 .. (L - 2 - step) receive F(t + step) * G(stepCount - k) */
            stepCount = L - 1U - step;
            stepPg = svwhilelt_b64(0U, stepCount);

            /* Retrieve the forward and convolved factors */
            vNdFwd = svdup_n_f64_z(stepPg, fwd[time + step]);
            vNdConv = svld1_f64(stepPg, &conv[base + time + step]);
            /* Accumulate the product of forward and convolved factors */
            vNdBlk = svmla_f64_m(stepPg, vNdBlk, vNdFwd, vNdConv);
        }

        /* Add the block accumulation to the Blocked Kahan accumulator */
        rbdIntegralKahanAddVNdSve(pg, &vNdSum, &vNdC, vNdBlk);
    }
    else {
        /* For each common internal time instant \tau... */
        for (tau = 1U; tau < time; ++tau) {
            /* Compute [\prod_{i=0}^{M-1}{f_i(\tau)}, ..., \prod_{i=0}^{M-1}{f_i(\tau)}] */
            vNdFwd = rbdIntegralEvalForwardBroadcastVNdSve(pg, config, tau);
            /* Compute [\prod_{j=0}^{K-1}{h_j(t+L-1-\tau)}, ..., \prod_{j=0}^{K-1}{h_j(t-\tau)}] */
            vNdConv = rbdIntegralEvalConvolvedBlockVNdSve(pg, L, vNuRevIdx, config, time, tau);
            /* Accumulate the product of products using Kahan summation */
            rbdIntegralKahanAddMulVNdSve(pg, &vNdSum, &vNdC, vNdFwd, vNdConv);
        }

        /* Left boundary node: tau = 0, weight is 0.5 for all active lanes */
        /* Compute [0.5 \cdot \prod_{i=0}^{M-1}{f_i(0)}, ..., 0.5 \cdot \prod_{i=0}^{M-1}{f_i(0)}] */
        vNdFwd = svmul_n_f64_z(pg, rbdIntegralEvalForwardBroadcastVNdSve(pg, config, 0U), 0.5);
        /* Compute [\prod_{j=0}^{K-1}{h_j(t+L-1)}, ..., \prod_{j=0}^{K-1}{h_j(t)}] */
        vNdConv = rbdIntegralEvalConvolvedBlockVNdSve(pg, L, vNuRevIdx, config, time, 0U);
        /* Accumulate the product of products using Kahan summation */
        rbdIntegralKahanAddMulVNdSve(pg, &vNdSum, &vNdC, vNdFwd, vNdConv);

        /* Extra internal triangular nodes at tau = t + step (step = 0 .. L - 2), weight is 1.0 */
        for (step = 0U; (step + 1U) < L; ++step) {
            /* Active lanes 0 .. (L - 2 - step) receive F(t + step) * G(stepCount - k) */
            stepCount = L - 1U - step;
            stepPg = svwhilelt_b64(0U, stepCount);
            vNuStepRev = svsub_u64_z(stepPg, svdup_n_u64((uint64_t)(stepCount - 1U)), vNuBaseIdx);

            /* Compute [\prod_{i=0}^{M-1}{f_i(t+step)}, ..., \prod_{i=0}^{M-1}{f_i(t+step)}] */
            vNdFwd = rbdIntegralEvalForwardBroadcastVNdSve(stepPg, config, time + step);
            /* Compute [\prod_{j=0}^{K-1}{h_j(stepCount)}, ..., \prod_{j=0}^{K-1}{h_j(1)}] */
            vNdConv = rbdIntegralEvalConvolvedBlockVNdSve(stepPg, stepCount, vNuStepRev, config, time + step + 1U, time + step);
            /* Accumulate the product of products using Kahan summation preserving inactive lanes */
            rbdIntegralKahanAddMulVNdSve(stepPg, &vNdSum, &vNdC, vNdFwd, vNdConv);
        }

        /* Right boundary node: [0.5*F(t+L-1)*G(0), ..., 0.5*F(t)*G(0)] */
        /* Compute [\prod_{i=0}^{M-1}{f_i(t+L-1)}, ..., \prod_{i=0}^{M-1}{f_i(t)}] */
        vNdFwd = svsel_f64(pg, svtbl_f64(rbdIntegralEvalForwardVNdSve(pg, config, time), vNuRevIdx), svdup_n_f64(0.0));
        /* Compute [0.5 \cdot \prod_{j=0}^{K-1}{h_j(0)}, ..., 0.5 \cdot \prod_{j=0}^{K-1}{h_j(0)}] */
        vNdConv = svmul_n_f64_z(pg, rbdIntegralEvalConvolvedBroadcastVNdSve(pg, config, time, time), 0.5);
        /* Accumulate the product of products using Kahan summation */
        rbdIntegralKahanAddMulVNdSve(pg, &vNdSum, &vNdC, vNdFwd, vNdConv);
    }

    /* Finalize, scale by deltaT, and reverse active lanes to return [I(t), ..., I(t+L-1)] */
    vNdRes = svmul_n_f64_z(pg, rbdIntegralKahanFinalizeVNdSve(pg, vNdSum, vNdC), config->deltaT);
    return svsel_f64(pg, svtbl_f64(vNdRes, vNuRevIdx), svdup_n_f64(0.0));
}

/**
 * rbdIntegralStepAgeVNdSve
 *
 * Compute trapezoidal integral with equivalent-age offset and linear interpolation
 * at N consecutive time instants [time .. time + L - 1] with AArch64 SVE
 *
 * Input:
 *      svbool_t pg
 *      const struct rbdIntegralConfig *config
 *      unsigned int time
 *
 * Output:
 *      None
 *
 * Description:
 *  This function computes the trapezoidal integral:
 *  - I(t) = \int_0^t{\prod_{i=0}^{M-1}{f_i(\tau)} \cdot h_0((t - \tau) + u(\tau) + \epsilon(\tau)) d\tau}
 *  at N consecutive time instants [time .. time + L - 1] using linear interpolation on h_0
 *  and internal Kahan compensated summation exploiting AArch64 SVE
 *
 * Parameters:
 *      pg: SVE predicate of active contiguous lanes (1 <= L <= svcntd())
 *      config: RBD integral configuration (with RBD_INTEGRAL_FLAG_EQUIVALENT_AGE set)
 *      time: base time instant (must be >= 1)
 *
 * Return (svfloat64_t):
 *  Computed integral values [I(time) .. I(time + L - 1)]
 */
static FUNCTION_TARGET("+sve") svfloat64_t rbdIntegralStepAgeVNdSve(
        svbool_t pg,
        const struct rbdIntegralConfig *config,
        unsigned int time)
{
    svfloat64_t vNdSum;
    svfloat64_t vNdC;
    svfloat64_t vNdFwd;
    svfloat64_t vNdC0;
    svfloat64_t vNdC1;
    svfloat64_t vNdEps;
    svfloat64_t vNdConv;
    svfloat64_t vNdBlk;
    svuint64_t vNuBaseIdx;
    svuint64_t vNuAgeIdx;
    svuint64_t vNuStepIdx;
    svbool_t stepPg;
    unsigned int L;
    unsigned int tau;
    unsigned int step;
    unsigned int ii;
    size_t cIdx;
    const double *fwd;
    const double *conv;
    const unsigned int *ageOffsets;
    const double *ageFracs;

    /* Count active contiguous lanes L (1 <= L <= svcntd()) */
    L = (unsigned int)svcntp_b64(svptrue_b64(), pg);
    vNuBaseIdx = svindex_u64(0U, 1U);

    /* Initialize the Kahan summation accumulator (Lane k accumulates I(time + k)) */
    rbdIntegralKahanInitVNdSve(&vNdSum, &vNdC);

    conv = config->convolvedFactors[0];
    ageOffsets = config->ageOffsets;
    ageFracs = config->ageFracs;

    /* Fast path: single (or pre-reduced) forward factor with Blocked Kahan */
    if (config->numForward == 1U) {
        fwd = config->forwardFactors[0];

        /* Perform Blocked Kahan accumulation over common internal nodes tau in [1 .. time - 1] */
        tau = 1U;
        while ((tau + RBD_INTEGRAL_KAHAN_BLOCK) <= time) {
            vNdBlk = svdup_n_f64(0.0);
            for (ii = 0U; ii < RBD_INTEGRAL_KAHAN_BLOCK; ++ii) {
                cIdx = (size_t)(time - (tau + ii)) + (size_t)ageOffsets[tau + ii];
                vNdFwd = svdup_n_f64_z(pg, fwd[tau + ii]);
                vNdC0 = svld1_f64(pg, &conv[cIdx]);
                vNdC1 = svld1_f64(pg, &conv[cIdx + 1U]);
                vNdEps = svdup_n_f64_z(pg, ageFracs[tau + ii]);
                vNdConv = svmla_f64_z(pg, vNdC0, vNdEps, svsub_f64_z(pg, vNdC1, vNdC0));
                vNdBlk = svmla_f64_z(pg, vNdBlk, vNdFwd, vNdConv);
            }
            rbdIntegralKahanAddVNdSve(pg, &vNdSum, &vNdC, vNdBlk);
            tau += RBD_INTEGRAL_KAHAN_BLOCK;
        }
        if (tau < time) {
            vNdBlk = svdup_n_f64(0.0);
            for (; tau < time; ++tau) {
                cIdx = (size_t)(time - tau) + (size_t)ageOffsets[tau];
                vNdFwd = svdup_n_f64_z(pg, fwd[tau]);
                vNdC0 = svld1_f64(pg, &conv[cIdx]);
                vNdC1 = svld1_f64(pg, &conv[cIdx + 1U]);
                vNdEps = svdup_n_f64_z(pg, ageFracs[tau]);
                vNdConv = svmla_f64_z(pg, vNdC0, vNdEps, svsub_f64_z(pg, vNdC1, vNdC0));
                vNdBlk = svmla_f64_z(pg, vNdBlk, vNdFwd, vNdConv);
            }
            rbdIntegralKahanAddVNdSve(pg, &vNdSum, &vNdC, vNdBlk);
        }

        /* Left boundary node: tau = 0, weight 0.5 on all active lanes */
        cIdx = (size_t)time + (size_t)ageOffsets[0];
        vNdC0 = svld1_f64(pg, &conv[cIdx]);
        if (ageFracs[0] != 0.0) {
            vNdC1 = svld1_f64(pg, &conv[cIdx + 1U]);
            vNdEps = svdup_n_f64_z(pg, ageFracs[0]);
            vNdConv = svmla_f64_z(pg, vNdC0, vNdEps, svsub_f64_z(pg, vNdC1, vNdC0));
        }
        else {
            vNdConv = vNdC0;
        }
        vNdFwd = svdup_n_f64_z(pg, fwd[0]);
        vNdBlk = svmul_f64_z(pg, vNdFwd, vNdConv);

        /* Right boundary node: Lane k at tau = time + k, weight 0.5 (HW predicated gather) */
        vNuAgeIdx = svld1uw_u64(pg, &ageOffsets[time]);
        vNdC0 = svld1_gather_u64index_f64(pg, conv, vNuAgeIdx);
        vNdC1 = svld1_gather_u64index_f64(pg, &conv[1U], vNuAgeIdx);
        vNdEps = svld1_f64(pg, &ageFracs[time]);
        vNdConv = svmla_f64_z(pg, vNdC0, vNdEps, svsub_f64_z(pg, vNdC1, vNdC0));
        vNdFwd = svld1_f64(pg, &fwd[time]);
        vNdBlk = svmla_f64_z(pg, vNdBlk, vNdFwd, vNdConv);

        /* Scale external nodes by trapezoidal weight 0.5 */
        vNdBlk = svmul_f64_z(pg, vNdBlk, svdup_n_f64(0.5));

        /* Extra internal triangular nodes at tau = time + step (step = 0 .. L - 2), weight 1.0 */
        for (step = 0U; (step + 1U) < L; ++step) {
            /* Active lanes (step + 1) .. (L - 1) receive F(time + step) * H(u[time + step] + k - step) */
            stepPg = svcmpgt_n_u64(pg, vNuBaseIdx, (uint64_t)step);
            cIdx = (size_t)ageOffsets[time + step];
            vNuStepIdx = svsub_n_u64_z(stepPg, vNuBaseIdx, (uint64_t)step);

            vNdFwd = svdup_n_f64_z(stepPg, fwd[time + step]);
            vNdC0 = svld1_gather_u64index_f64(stepPg, &conv[cIdx], vNuStepIdx);
            vNdC1 = svld1_gather_u64index_f64(stepPg, &conv[cIdx + 1U], vNuStepIdx);
            vNdEps = svdup_n_f64_z(stepPg, ageFracs[time + step]);
            vNdConv = svmla_f64_z(stepPg, vNdC0, vNdEps, svsub_f64_z(stepPg, vNdC1, vNdC0));
            vNdBlk = svmla_f64_m(stepPg, vNdBlk, vNdFwd, vNdConv);
        }

        rbdIntegralKahanAddVNdSve(pg, &vNdSum, &vNdC, vNdBlk);
    }
    else {
        /* Generic fallback for M == 0 or unreduced M > 1 */
        for (tau = 1U; tau < time; ++tau) {
            cIdx = (size_t)(time - tau) + (size_t)ageOffsets[tau];
            vNdFwd = rbdIntegralEvalForwardBroadcastVNdSve(pg, config, tau);
            vNdC0 = svld1_f64(pg, &conv[cIdx]);
            vNdC1 = svld1_f64(pg, &conv[cIdx + 1U]);
            vNdEps = svdup_n_f64_z(pg, ageFracs[tau]);
            vNdConv = svmla_f64_z(pg, vNdC0, vNdEps, svsub_f64_z(pg, vNdC1, vNdC0));
            rbdIntegralKahanAddMulVNdSve(pg, &vNdSum, &vNdC, vNdFwd, vNdConv);
        }

        /* Left boundary node: tau = 0 */
        cIdx = (size_t)time + (size_t)ageOffsets[0];
        vNdC0 = svld1_f64(pg, &conv[cIdx]);
        if (ageFracs[0] != 0.0) {
            vNdC1 = svld1_f64(pg, &conv[cIdx + 1U]);
            vNdEps = svdup_n_f64_z(pg, ageFracs[0]);
            vNdConv = svmla_f64_z(pg, vNdC0, vNdEps, svsub_f64_z(pg, vNdC1, vNdC0));
        }
        else {
            vNdConv = vNdC0;
        }
        vNdFwd = svmul_f64_z(pg, rbdIntegralEvalForwardBroadcastVNdSve(pg, config, 0U), svdup_n_f64(0.5));
        rbdIntegralKahanAddMulVNdSve(pg, &vNdSum, &vNdC, vNdFwd, vNdConv);

        /* Right boundary node: Lane k at tau = time + k */
        vNuAgeIdx = svld1uw_u64(pg, &ageOffsets[time]);
        vNdC0 = svld1_gather_u64index_f64(pg, conv, vNuAgeIdx);
        vNdC1 = svld1_gather_u64index_f64(pg, &conv[1U], vNuAgeIdx);
        vNdEps = svld1_f64(pg, &ageFracs[time]);
        vNdConv = svmla_f64_z(pg, vNdC0, vNdEps, svsub_f64_z(pg, vNdC1, vNdC0));
        vNdFwd = svmul_f64_z(pg, rbdIntegralEvalForwardVNdSve(pg, config, time), svdup_n_f64(0.5));
        rbdIntegralKahanAddMulVNdSve(pg, &vNdSum, &vNdC, vNdFwd, vNdConv);

        /* Extra internal triangular nodes at tau = time + step (step = 0 .. L - 2), weight 1.0 */
        for (step = 0U; (step + 1U) < L; ++step) {
            stepPg = svcmpgt_n_u64(pg, vNuBaseIdx, (uint64_t)step);
            cIdx = (size_t)ageOffsets[time + step];
            vNuStepIdx = svsub_n_u64_z(stepPg, vNuBaseIdx, (uint64_t)step);

            vNdFwd = rbdIntegralEvalForwardBroadcastVNdSve(stepPg, config, time + step);
            vNdC0 = svld1_gather_u64index_f64(stepPg, &conv[cIdx], vNuStepIdx);
            vNdC1 = svld1_gather_u64index_f64(stepPg, &conv[cIdx + 1U], vNuStepIdx);
            vNdEps = svdup_n_f64_z(stepPg, ageFracs[time + step]);
            vNdConv = svmla_f64_z(stepPg, vNdC0, vNdEps, svsub_f64_z(stepPg, vNdC1, vNdC0));
            rbdIntegralKahanAddMulVNdSve(stepPg, &vNdSum, &vNdC, vNdFwd, vNdConv);
        }
    }

    /* Finalize and scale by deltaT: lanes are already [I(time) .. I(time + L - 1)] */
    return svmul_f64_z(pg, rbdIntegralKahanFinalizeVNdSve(pg, vNdSum, vNdC), svdup_n_f64(config->deltaT));
}


#endif /* !defined(COMPILER_VS) */
#endif /* defined(ARCH_AARCH64) && (CPU_ENABLE_SIMD != 0) */
