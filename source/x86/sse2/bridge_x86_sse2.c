/*
 *  Component: bridge_x86_sse2.c
 *  Bridge RBD management - Optimized using x86 SSE2 instruction set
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
#include "../bridge_x86.h"


static void rbdBridgeGenericStepV2dSse2(struct rbdBridgeData *data, unsigned int time);
static void rbdBridgeIdenticalStepV2dSse2(struct rbdBridgeData *data, unsigned int time);
static void rbdBridgeGenericStepV1dSse2(struct rbdBridgeData *data, unsigned int time);
static void rbdBridgeIdenticalStepV1dSse2(struct rbdBridgeData *data, unsigned int time);


/**
 * rbdBridgeGenericWorkerSse2
 *
 * Bridge RBD Worker function with x86 SSE2 instruction set
 *
 * Input:
 *      struct rbdBridgeData *data
 *
 * Output:
 *      None
 *
 * Description:
 *  This function implements the generic Bridge RBD Worker exploiting x86 SSE2 instruction set.
 *  It is responsible to compute the reliabilities over a given batch of a Bridge RBD system
 *
 * Parameters:
 *      data: Bridge RBD data structure
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
HIDDEN int rbdBridgeGenericWorkerSse2(struct rbdBridgeData *data)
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
        rbdBridgeGenericStepV2dSse2(data, time);
        /* Increment current time instant */
        time += (data->numCores * V2D);
    }
    /* Is 1 time instant remaining? */
    if (time < data->numTimes) {
        /* Compute reliability of Bridge RBD at current time instant */
        rbdBridgeGenericStepV1dSse2(data, time);
    }

    return 0;
}

/**
 * rbdBridgeIdenticalWorkerSse2
 *
 * Identical Bridge RBD Worker function with x86 SSE2 instruction set
 *
 * Input:
 *      struct rbdBridgeData *data
 *
 * Output:
 *      None
 *
 * Description:
 *  This function implements the identical Bridge RBD Worker exploiting x86 SSE2 instruction set.
 *  It is responsible to compute the reliabilities over a given batch of an identical Bridge RBD system
 *
 * Parameters:
 *      data: Bridge RBD data structure
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
HIDDEN int rbdBridgeIdenticalWorkerSse2(struct rbdBridgeData *data)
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
                rbdBridgeIdenticalStepV1dSse2(data, time);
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
        rbdBridgeIdenticalStepV2dSse2(data, time);
        /* Increment current time instant */
        time += (data->numCores * V2D);
    }
    /* Is 1 time instant remaining? */
    if (time < data->numTimes) {
        /* Compute reliability of Bridge RBD at current time instant */
        rbdBridgeIdenticalStepV1dSse2(data, time);
    }

    return 0;
}


/**
 * rbdBridgeGenericStepV2dSse2
 *
 * Generic Bridge RBD step function with x86 SSE2 128bit
 *
 * Input:
 *      struct rbdBridgeData *data
 *      unsigned int time
 *
 * Output:
 *      None
 *
 * Description:
 *  This function implements the generic Bridge RBD step exploiting x86 SSE2 128bit.
 *  It is responsible to compute the reliability of a Bridge block with generic components
 *  given their reliabilities
 *
 * Parameters:
 *      data: Bridge RBD data structure
 *      time: current time instant over which Bridge RBD shall be computed
 */
static FUNCTION_TARGET("sse2") void rbdBridgeGenericStepV2dSse2(struct rbdBridgeData *data, unsigned int time)
{
    __m128d v2dR1, v2dR2, v2dR3, v2dR4, v2dR5;
    __m128d v2dTmp1, v2dTmp2, v2dTmp3;
    __m128d v2dRes;

    /* Load reliabilities */
    v2dR1 = _mm_loadu_pd(&data->reliabilities[(0 * data->numTimes) + time]);
    v2dR2 = _mm_loadu_pd(&data->reliabilities[(1 * data->numTimes) + time]);
    v2dR3 = _mm_loadu_pd(&data->reliabilities[(2 * data->numTimes) + time]);
    v2dR4 = _mm_loadu_pd(&data->reliabilities[(3 * data->numTimes) + time]);
    v2dR5 = _mm_loadu_pd(&data->reliabilities[(4 * data->numTimes) + time]);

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
    v2dTmp1 = _mm_mul_pd(v2dR1, v2dR3);
    v2dTmp2 = _mm_mul_pd(v2dR2, v2dR4);
    v2dTmp1 = _mm_sub_pd(v2dR3, v2dTmp1);
    v2dTmp2 = _mm_sub_pd(v2dR4, v2dTmp2);
    v2dTmp1 = _mm_add_pd(v2dR1, v2dTmp1);
    v2dTmp2 = _mm_add_pd(v2dR2, v2dTmp2);
    v2dRes = _mm_mul_pd(v2dTmp1, v2dTmp2);
    /* At this point v2dRes vector contains VAL1 value */
    v2dTmp1 = _mm_mul_pd(v2dR3, v2dR4);
    v2dTmp2 = _mm_mul_pd(v2dR1, v2dR2);
    v2dTmp3 = _mm_mul_pd(v2dTmp1, v2dTmp2);
    v2dTmp1 = _mm_add_pd(v2dTmp1, v2dTmp2);
    v2dTmp1 = _mm_sub_pd(v2dTmp1, v2dTmp3);
    /* At this point v2dTmp1 vector contains VAL2 value */
    v2dRes = _mm_sub_pd(v2dRes, v2dTmp1);
    v2dRes = _mm_mul_pd(v2dR5, v2dRes);
    v2dRes = _mm_add_pd(v2dRes, v2dTmp1);

    /* Cap the computed reliability and set it into output array */
    _mm_storeu_pd(&data->output[time], capReliabilityV2dSse2(v2dRes));
}

/**
 * rbdBridgeIdenticalStepV2dSse2
 *
 * Identical Bridge RBD step function with x86 SSE2 128bit
 *
 * Input:
 *      struct rbdBridgeData *data
 *      unsigned int time
 *
 * Output:
 *      None
 *
 * Description:
 *  This function implements the identical Bridge RBD step exploiting x86 SSE2 128bit.
 *  It is responsible to compute the reliability of a Bridge block with identical components
 *  given their reliability
 *
 * Parameters:
 *      data: Bridge RBD data structure
 *      time: current time instant over which Bridge RBD shall be computed
 */
static FUNCTION_TARGET("sse2") void rbdBridgeIdenticalStepV2dSse2(struct rbdBridgeData *data, unsigned int time)
{
    __m128d v2dR, v2dU;
    __m128d v2dTmp;
    __m128d v2dRes;

    /* Load reliability */
    v2dR = _mm_loadu_pd(&data->reliabilities[time]);

    /* Compute unreliability */
    v2dU = _mm_sub_pd(v2dOnes, v2dR);

    /* Compute reliability of Bridge block */
    v2dRes = _mm_mul_pd(v2dR, v2dR);
    v2dRes = _mm_sub_pd(v2dTwos, v2dRes);
    v2dRes = _mm_mul_pd(v2dRes, v2dR);
    v2dTmp = _mm_mul_pd(v2dU, v2dU);
    v2dTmp = _mm_sub_pd(v2dTmp, v2dTwos);
    v2dTmp = _mm_mul_pd(v2dTmp, v2dU);
    v2dTmp = _mm_add_pd(v2dTmp, v2dRes);
    v2dTmp = _mm_mul_pd(v2dTmp, v2dU);
    v2dTmp = _mm_add_pd(v2dTmp, v2dOnes);
    v2dRes = _mm_mul_pd(v2dTmp, v2dR);

    /* Cap the computed reliability and set it into output array */
    _mm_storeu_pd(&data->output[time], capReliabilityV2dSse2(v2dRes));
}

/**
 * rbdBridgeGenericStepV1dSse2
 *
 * Generic Bridge RBD step function with x86 SSE2 64bit
 *
 * Input:
 *      struct rbdBridgeData *data
 *      unsigned int time
 *
 * Output:
 *      None
 *
 * Description:
 *  This function implements the generic Bridge RBD step exploiting x86 SSE2 64bit.
 *  It is responsible to compute the reliability of a Bridge block with generic components
 *  given their reliabilities
 *
 * Parameters:
 *      data: Bridge RBD data structure
 *      time: current time instant over which Bridge RBD shall be computed
 */
static FUNCTION_TARGET("sse2") void rbdBridgeGenericStepV1dSse2(struct rbdBridgeData *data, unsigned int time)
{
    __m128d v2dR1, v2dR2, v2dR3, v2dR4, v2dR5;
    __m128d v2dTmp1, v2dTmp2, v2dTmp3;
    __m128d v2dRes;

    /* Load reliabilities */
    v2dR1 = _mm_load_sd(&data->reliabilities[(0 * data->numTimes) + time]);
    v2dR2 = _mm_load_sd(&data->reliabilities[(1 * data->numTimes) + time]);
    v2dR3 = _mm_load_sd(&data->reliabilities[(2 * data->numTimes) + time]);
    v2dR4 = _mm_load_sd(&data->reliabilities[(3 * data->numTimes) + time]);
    v2dR5 = _mm_load_sd(&data->reliabilities[(4 * data->numTimes) + time]);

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
    v2dTmp1 = _mm_mul_sd(v2dR1, v2dR3);
    v2dTmp2 = _mm_mul_sd(v2dR2, v2dR4);
    v2dTmp1 = _mm_sub_sd(v2dR3, v2dTmp1);
    v2dTmp2 = _mm_sub_sd(v2dR4, v2dTmp2);
    v2dTmp1 = _mm_add_sd(v2dR1, v2dTmp1);
    v2dTmp2 = _mm_add_sd(v2dR2, v2dTmp2);
    v2dRes = _mm_mul_sd(v2dTmp1, v2dTmp2);
    /* At this point v2dRes vector contains VAL1 value */
    v2dTmp1 = _mm_mul_sd(v2dR3, v2dR4);
    v2dTmp2 = _mm_mul_sd(v2dR1, v2dR2);
    v2dTmp3 = _mm_mul_sd(v2dTmp1, v2dTmp2);
    v2dTmp1 = _mm_add_sd(v2dTmp1, v2dTmp2);
    v2dTmp1 = _mm_sub_sd(v2dTmp1, v2dTmp3);
    /* At this point v2dTmp1 vector contains VAL2 value */
    v2dRes = _mm_sub_sd(v2dRes, v2dTmp1);
    v2dRes = _mm_mul_sd(v2dR5, v2dRes);
    v2dRes = _mm_add_sd(v2dRes, v2dTmp1);

    /* Cap the computed reliability and set it into output array */
    _mm_store_sd(&data->output[time], capReliabilityV2dSse2(v2dRes));
}

/**
 * rbdBridgeIdenticalStepV1dSse2
 *
 * Identical Bridge RBD step function with x86 SSE2 64bit
 *
 * Input:
 *      struct rbdBridgeData *data
 *      unsigned int time
 *
 * Output:
 *      None
 *
 * Description:
 *  This function implements the identical Bridge RBD step exploiting x86 SSE2 64bit.
 *  It is responsible to compute the reliability of a Bridge block with identical components
 *  given their reliability
 *
 * Parameters:
 *      data: Bridge RBD data structure
 *      time: current time instant over which Bridge RBD shall be computed
 */
static FUNCTION_TARGET("sse2") void rbdBridgeIdenticalStepV1dSse2(struct rbdBridgeData *data, unsigned int time)
{
    __m128d v2dR, v2dU;
    __m128d v2dTmp;
    __m128d v2dRes;

    /* Load reliability */
    v2dR = _mm_load_sd(&data->reliabilities[time]);

    /* Compute unreliability */
    v2dU = _mm_sub_sd(v2dOnes, v2dR);

    /* Compute reliability of Bridge block */
    v2dRes = _mm_mul_sd(v2dR, v2dR);
    v2dRes = _mm_sub_sd(v2dTwos, v2dRes);
    v2dRes = _mm_mul_sd(v2dRes, v2dR);
    v2dTmp = _mm_mul_sd(v2dU, v2dU);
    v2dTmp = _mm_sub_sd(v2dTmp, v2dTwos);
    v2dTmp = _mm_mul_sd(v2dTmp, v2dU);
    v2dTmp = _mm_add_sd(v2dTmp, v2dRes);
    v2dTmp = _mm_mul_sd(v2dTmp, v2dU);
    v2dTmp = _mm_add_sd(v2dTmp, v2dOnes);
    v2dRes = _mm_mul_sd(v2dTmp, v2dR);

    /* Cap the computed reliability and set it into output array */
    _mm_store_sd(&data->output[time], capReliabilityV2dSse2(v2dRes));
}


#endif /* (defined(ARCH_X86) || defined(ARCH_AMD64)) && (CPU_ENABLE_SIMD != 0) */
