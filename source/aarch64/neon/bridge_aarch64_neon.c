/*
 *  Component: bridge_aarch64_neon.c
 *  Bridge RBD management - Optimized using AArch64 NEON instruction set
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
#include "../bridge_aarch64.h"


static void rbdBridgeGenericStepV2dNeon(struct rbdBridgeData *data, unsigned int time);
static void rbdBridgeIdenticalStepV2dNeon(struct rbdBridgeData *data, unsigned int time);
static void rbdBridgeGenericStepV1dNeon(struct rbdBridgeData *data, unsigned int time);
static void rbdBridgeIdenticalStepV1dNeon(struct rbdBridgeData *data, unsigned int time);


/**
 * rbdBridgeGenericWorkerNeon
 *
 * Generic Bridge RBD Worker function with AArch64 NEON instruction set
 *
 * Input:
 *      struct rbdBridgeData *data
 *
 * Output:
 *      None
 *
 * Description:
 *  This function implements the generic Bridge RBD Worker exploiting AArch64 NEON instruction set.
 *  It is responsible to compute the reliabilities over a given batch of a Bridge RBD system
 *
 * Parameters:
 *      data: Bridge RBD data structure
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
HIDDEN int rbdBridgeGenericWorkerNeon(struct rbdBridgeData *data)
{
    unsigned int time;

    /* Retrieve first time instant to be processed by worker */
    time = data->batchIdx * V2D;

    /* For each time instant to be processed (blocks of 2 time instants)... */
    while ((time + V2D) <= data->numTimes) {
        /* Prefetch for next iteration */
        prefetchRead(data->reliabilities, data->numComponents, data->numTimes, time + (data->numCores * V2D));
        prefetchWrite(data->output, 1, data->numTimes, time + (data->numCores * V2D));
        /* Compute reliability of Bridge RBD at current time instant */
        rbdBridgeGenericStepV2dNeon(data, time);
        /* Increment current time instant */
        time += (data->numCores * V2D);
    }
    /* Is 1 time instant remaining? */
    if (time < data->numTimes) {
        /* Compute reliability of Bridge RBD at current time instant */
        rbdBridgeGenericStepV1dNeon(data, time);
    }

    return 0;
}

/**
 * rbdBridgeIdenticalWorkerNeon
 *
 * Identical Bridge RBD Worker function with AArch64 NEON instruction set
 *
 * Input:
 *      struct rbdBridgeData *data
 *
 * Output:
 *      None
 *
 * Description:
 *  This function implements the identical Bridge RBD Worker exploiting AArch64 NEON instruction set.
 *  It is responsible to compute the reliabilities over a given batch of an identical Bridge RBD system
 *
 * Parameters:
 *      data: Bridge RBD data structure
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
HIDDEN int rbdBridgeIdenticalWorkerNeon(struct rbdBridgeData *data)
{
    unsigned int time;

    /* Retrieve first time instant to be processed by worker */
    time = data->batchIdx * V2D;

    /* Are there at least 2 - 1 time instants to process? */
    if ((time + V2D) < data->numTimes) {
        /* Align, if possible, to vector size */
        if (((uintptr_t)&data->reliabilities[time] & (S1D * sizeof(double) - 1)) == 0) {
            if (((uintptr_t)&data->reliabilities[time] & (V2D * sizeof(double) - 1)) != 0) {
                /* Compute reliability of Bridge RBD at current time instant */
                rbdBridgeIdenticalStepV1dNeon(data, time);
                /* Increment current time instant */
                time += S1D;
            }
        }
    }
    /* For each time instant to be processed (blocks of 2 time instants)... */
    while ((time + V2D) <= data->numTimes) {
        /* Prefetch for next iteration */
        prefetchRead(data->reliabilities, 1, data->numTimes, time + (data->numCores * V2D));
        prefetchWrite(data->output, 1, data->numTimes, time + (data->numCores * V2D));
        /* Compute reliability of Bridge RBD at current time instant */
        rbdBridgeIdenticalStepV2dNeon(data, time);
        /* Increment current time instant */
        time += (data->numCores * V2D);
    }
    /* Is 1 time instant remaining? */
    if (time < data->numTimes) {
        /* Compute reliability of Bridge RBD at current time instant */
        rbdBridgeIdenticalStepV1dNeon(data, time);
    }

    return 0;
}


/**
 * rbdBridgeGenericStepV2dNeon
 *
 * Generic Bridge RBD step function with AArch64 NEON 128bit
 *
 * Input:
 *      struct rbdBridgeData *data
 *      unsigned int time
 *
 * Output:
 *      None
 *
 * Description:
 *  This function implements the generic Bridge RBD step exploiting AArch64 NEON 128bit.
 *  It is responsible to compute the reliability of a Bridge block with generic components
 *  given their reliabilities
 *
 * Parameters:
 *      data: Bridge RBD data structure
 *      time: current time instant over which Bridge RBD shall be computed
 */
static FUNCTION_TARGET("+simd") void rbdBridgeGenericStepV2dNeon(struct rbdBridgeData *data, unsigned int time)
{
    float64x2_t v2dR1, v2dR2, v2dR3, v2dR4, v2dR5;
    float64x2_t v2dTmp1, v2dTmp2;
    float64x2_t v2dRes;

    /* Load reliabilities */
    v2dR1 = vld1q_f64(&data->reliabilities[(0 * data->numTimes) + time]);
    v2dR2 = vld1q_f64(&data->reliabilities[(1 * data->numTimes) + time]);
    v2dR3 = vld1q_f64(&data->reliabilities[(2 * data->numTimes) + time]);
    v2dR4 = vld1q_f64(&data->reliabilities[(3 * data->numTimes) + time]);
    v2dR5 = vld1q_f64(&data->reliabilities[(4 * data->numTimes) + time]);

    /**
     * Formula:
     *   R = R5 * (1 - (F1 * F3)) * (1 - (F2 * F4)) + F5 * (1 - (1 - (R1 * R2)) * (1 - (R3 * R4)))
     *
     * Optimized formula:
     *   VAL1 = (R1 + R3 - (R1 * R3)) * (R2 + R4 - (R2 * R4))
     *   VAL2 = (R1 * R2) + (R3 * R4) - (R1 * R2 * R3 * R4)
     *   R = R5 * (VAL1 - VAL2) + VAL2
     */

    /* Compute reliability of Bridge block */
    v2dTmp1 = vaddq_f64(v2dR1, v2dR3);
    v2dTmp2 = vaddq_f64(v2dR2, v2dR4);
    v2dTmp1 = vfmsq_f64(v2dTmp1, v2dR1, v2dR3);
    v2dTmp2 = vfmsq_f64(v2dTmp2, v2dR2, v2dR4);
    v2dRes = vmulq_f64(v2dTmp1, v2dTmp2);
    /* At this point v2dRes vector contains VAL1 value */
    v2dTmp1 = vmulq_f64(v2dR3, v2dR4);
    v2dTmp2 = vmulq_f64(v2dR1, v2dR2);
    v2dTmp1 = vfmsq_f64(v2dTmp1, v2dTmp1, v2dTmp2);
    v2dTmp1 = vaddq_f64(v2dTmp1, v2dTmp2);
    /* At this point v2dTmp1 vector contains VAL2 value */
    v2dRes = vsubq_f64(v2dRes, v2dTmp1);
    v2dRes = vfmaq_f64(v2dTmp1, v2dR5, v2dRes);

    /* Cap the computed reliability and set it into output array */
    vst1q_f64(&data->output[time], capReliabilityV2dNeon(v2dRes));
}

/**
 * rbdBridgeIdenticalStepV2dNeon
 *
 * Identical Bridge RBD step function with AArch64 NEON 128bit
 *
 * Input:
 *      struct rbdBridgeData *data
 *      unsigned int time
 *
 * Output:
 *      None
 *
 * Description:
 *  This function implements the identical Bridge RBD step exploiting AArch64 NEON 128bit.
 *  It is responsible to compute the reliability of a Bridge block with identical components
 *  given their reliability
 *
 * Parameters:
 *      data: Bridge RBD data structure
 *      time: current time instant over which Bridge RBD shall be computed
 */
static FUNCTION_TARGET("+simd") void rbdBridgeIdenticalStepV2dNeon(struct rbdBridgeData *data, unsigned int time)
{
    float64x2_t v2dR, v2dU;
    float64x2_t v2dTmp;
    float64x2_t v2dRes;

    /* Load reliability */
    v2dR = vld1q_f64(&data->reliabilities[time]);

    /* Compute unreliability */
    v2dU = vsubq_f64(v2dOnes, v2dR);

    /* Compute reliability of Bridge block */
    v2dRes = vfmsq_f64(v2dTwos, v2dR, v2dR);
    v2dTmp = vfmaq_f64(v2dMinusTwos, v2dU, v2dU);
    v2dRes = vmulq_f64(v2dRes, v2dR);
    v2dTmp = vfmaq_f64(v2dRes, v2dTmp, v2dU);
    v2dTmp = vfmaq_f64(v2dOnes, v2dTmp, v2dU);
    v2dRes = vmulq_f64(v2dTmp, v2dR);

    /* Cap the computed reliability and set it into output array */
    vst1q_f64(&data->output[time], capReliabilityV2dNeon(v2dRes));
}

/**
 * rbdBridgeGenericStepV1dNeon
 *
 * Generic Bridge RBD step function with AArch64 NEON 64bit
 *
 * Input:
 *      struct rbdBridgeData *data
 *      unsigned int time
 *
 * Output:
 *      None
 *
 * Description:
 *  This function implements the generic Bridge RBD step exploiting AArch64 NEON 64bit.
 *  It is responsible to compute the reliability of a Bridge block with generic components
 *  given their reliabilities
 *
 * Parameters:
 *      data: Bridge RBD data structure
 *      time: current time instant over which Bridge RBD shall be computed
 */
static FUNCTION_TARGET("+simd") void rbdBridgeGenericStepV1dNeon(struct rbdBridgeData *data, unsigned int time)
{
    float64x1_t v1dR1, v1dR2, v1dR3, v1dR4, v1dR5;
    float64x1_t v1dTmp1, v1dTmp2;
    float64x1_t v1dRes;

    /* Load reliabilities */
    v1dR1 = vld1_f64(&data->reliabilities[(0 * data->numTimes) + time]);
    v1dR2 = vld1_f64(&data->reliabilities[(1 * data->numTimes) + time]);
    v1dR3 = vld1_f64(&data->reliabilities[(2 * data->numTimes) + time]);
    v1dR4 = vld1_f64(&data->reliabilities[(3 * data->numTimes) + time]);
    v1dR5 = vld1_f64(&data->reliabilities[(4 * data->numTimes) + time]);

    /**
     * Formula:
     *   R = R5 * (1 - (F1 * F3)) * (1 - (F2 * F4)) + F5 * (1 - (1 - (R1 * R2)) * (1 - (R3 * R4)))
     *
     * Optimized formula:
     *   VAL1 = (R1 + R3 - (R1 * R3)) * (R2 + R4 - (R2 * R4))
     *   VAL2 = (R1 * R2) + (R3 * R4) - (R1 * R2 * R3 * R4)
     *   R = R5 * (VAL1 - VAL2) + VAL2
     */

    /* Compute reliability of Bridge block */
    v1dTmp1 = vadd_f64(v1dR1, v1dR3);
    v1dTmp2 = vadd_f64(v1dR2, v1dR4);
    v1dTmp1 = vfms_f64(v1dTmp1, v1dR1, v1dR3);
    v1dTmp2 = vfms_f64(v1dTmp2, v1dR2, v1dR4);
    v1dRes = vmul_f64(v1dTmp1, v1dTmp2);
    /* At this point v2dRes vector contains VAL1 value */
    v1dTmp1 = vmul_f64(v1dR3, v1dR4);
    v1dTmp2 = vmul_f64(v1dR1, v1dR2);
    v1dTmp1 = vfms_f64(v1dTmp1, v1dTmp1, v1dTmp2);
    v1dTmp1 = vadd_f64(v1dTmp1, v1dTmp2);
    /* At this point v2dTmp1 vector contains VAL2 value */
    v1dRes = vsub_f64(v1dRes, v1dTmp1);
    v1dRes = vfma_f64(v1dTmp1, v1dR5, v1dRes);

    /* Cap the computed reliability and set it into output array */
    vst1_f64(&data->output[time], capReliabilityV1dNeon(v1dRes));
}

/**
 * rbdBridgeIdenticalStepV1dNeon
 *
 * Identical Bridge RBD step function with AArch64 NEON 64bit
 *
 * Input:
 *      struct rbdBridgeData *data
 *      unsigned int time
 *
 * Output:
 *      None
 *
 * Description:
 *  This function implements the identical Bridge RBD step exploiting AArch64 NEON 64bit.
 *  It is responsible to compute the reliability of a Bridge block with identical components
 *  given their reliability
 *
 * Parameters:
 *      data: Bridge RBD data structure
 *      time: current time instant over which Bridge RBD shall be computed
 */
static FUNCTION_TARGET("+simd") void rbdBridgeIdenticalStepV1dNeon(struct rbdBridgeData *data, unsigned int time)
{
    float64x1_t v1dR, v1dU;
    float64x1_t v1dTmp;
    float64x1_t v1dRes;

    /* Load reliability */
    v1dR = vld1_f64(&data->reliabilities[time]);

    /* Compute unreliability */
    v1dU = vsub_f64(v1dOnes, v1dR);

    /* Compute reliability of Bridge block */
    v1dRes = vfms_f64(v1dTwos, v1dR, v1dR);
    v1dTmp = vfma_f64(v1dMinusTwos, v1dU, v1dU);
    v1dRes = vmul_f64(v1dRes, v1dR);
    v1dTmp = vfma_f64(v1dRes, v1dTmp, v1dU);
    v1dTmp = vfma_f64(v1dOnes, v1dTmp, v1dU);
    v1dRes = vmul_f64(v1dTmp, v1dR);

    /* Cap the computed reliability and set it into output array */
    vst1_f64(&data->output[time], capReliabilityV1dNeon(v1dRes));
}


#endif /* defined(ARCH_AARCH64) && (CPU_ENABLE_SIMD != 0) */
