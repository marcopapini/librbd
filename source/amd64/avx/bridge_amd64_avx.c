/*
 *  Component: bridge_amd64_avx.c
 *  Bridge RBD management - Optimized using amd64 AVX instruction set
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
#include "../bridge_amd64.h"


static void rbdBridgeGenericStepV4dAvx(struct rbdBridgeData *data, unsigned int time);
static void rbdBridgeIdenticalStepV4dAvx(struct rbdBridgeData *data, unsigned int time);
static void rbdBridgeGenericStepV2dAvx(struct rbdBridgeData *data, unsigned int time);
static void rbdBridgeIdenticalStepV2dAvx(struct rbdBridgeData *data, unsigned int time);
static void rbdBridgeGenericStepV1dAvx(struct rbdBridgeData *data, unsigned int time);
static void rbdBridgeIdenticalStepV1dAvx(struct rbdBridgeData *data, unsigned int time);


/**
 * rbdBridgeGenericWorkerAvx
 *
 * Generic Bridge RBD Worker function with amd64 AVX instruction set
 *
 * Input:
 *      struct rbdBridgeData *data
 *
 * Output:
 *      None
 *
 * Description:
 *  This function implements the generic Bridge RBD Worker exploiting amd64 AVX instruction set.
 *  It is responsible to compute the reliabilities over a given batch of a Bridge RBD system
 *
 * Parameters:
 *      data: Bridge RBD data structure
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
HIDDEN int rbdBridgeGenericWorkerAvx(struct rbdBridgeData *data)
{
    unsigned int time;

    /* Retrieve first time instant to be processed by worker */
    time = data->batchIdx * V4D;

    /* For each time instant to be processed (blocks of 4 time instants)... */
    while ((time + V4D) <= data->numTimes) {
        /* Prefetch for next iteration */
        prefetchRead(data->reliabilities, data->numComponents, data->numTimes, time + (data->numCores * V4D));
        prefetchWrite(data->output, 1, data->numTimes, time + (data->numCores * V4D));
        /* Compute reliability of Bridge RBD at current time instant */
        rbdBridgeGenericStepV4dAvx(data, time);
        /* Increment current time instant */
        time += (data->numCores * V4D);
    }
    /* Are (at least) 2 time instants remaining? */
    if ((time + V2D) <= data->numTimes) {
        /* Compute reliability of Bridge RBD at current time instant */
        rbdBridgeGenericStepV2dAvx(data, time);
        /* Increment current time instant */
        time += V2D;
    }
    /* Is 1 time instant remaining? */
    if (time < data->numTimes) {
        /* Compute reliability of Bridge RBD at current time instant */
        rbdBridgeGenericStepV1dAvx(data, time);
    }

    return 0;
}

/**
 * rbdBridgeIdenticalWorkerAvx
 *
 * Identical Bridge RBD Worker function with amd64 AVX instruction set
 *
 * Input:
 *      struct rbdBridgeData *data
 *
 * Output:
 *      None
 *
 * Description:
 *  This function implements the identical Bridge RBD Worker exploiting amd64 AVX instruction set.
 *  It is responsible to compute the reliabilities over a given batch of an identical Bridge RBD system
 *
 * Parameters:
 *      data: Bridge RBD data structure
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
HIDDEN int rbdBridgeIdenticalWorkerAvx(struct rbdBridgeData *data)
{
    unsigned int time;

    /* Retrieve first time instant to be processed by worker */
    time = data->batchIdx * V4D;

    /* Are there at least 4 - 1 time instants to process? */
    if ((time + V4D) < data->numTimes) {
        /* Align, if possible, to vector size */
        if (((uintptr_t)&data->reliabilities[time] & (S1D * sizeof(double) - 1)) == 0) {
            if (((uintptr_t)&data->reliabilities[time] & (V2D * sizeof(double) - 1)) != 0) {
                /* Compute reliability of Bridge RBD at current time instant */
                rbdBridgeIdenticalStepV1dAvx(data, time);
                /* Increment current time instant */
                time += S1D;
            }
            if (((uintptr_t)&data->reliabilities[time] & (V4D * sizeof(double) - 1)) != 0) {
                /* Compute reliability of Bridge RBD at current time instant */
                rbdBridgeIdenticalStepV2dAvx(data, time);
                /* Increment current time instant */
                time += V2D;
            }
        }
    }
    /* For each time instant to be processed (blocks of 4 time instants)... */
    while ((time + V4D) <= data->numTimes) {
        /* Prefetch for next iteration */
        prefetchRead(data->reliabilities, 1, data->numTimes, time + (data->numCores * V4D));
        prefetchWrite(data->output, 1, data->numTimes, time + (data->numCores * V4D));
        /* Compute reliability of Bridge RBD at current time instant */
        rbdBridgeIdenticalStepV4dAvx(data, time);
        /* Increment current time instant */
        time += (data->numCores * V4D);
    }
    /* Are (at least) 2 time instants remaining? */
    if ((time + V2D) <= data->numTimes) {
        /* Compute reliability of Bridge RBD at current time instant */
        rbdBridgeIdenticalStepV2dAvx(data, time);
        /* Increment current time instant */
        time += V2D;
    }
    /* Is 1 time instant remaining? */
    if (time < data->numTimes) {
        /* Compute reliability of Bridge RBD at current time instant */
        rbdBridgeIdenticalStepV1dAvx(data, time);
    }

    return 0;
}


/**
 * rbdBridgeGenericStepV4dAvx
 *
 * Generic Bridge RBD step function with amd64 AVX 256bit
 *
 * Input:
 *      struct rbdBridgeData *data
 *      unsigned int time
 *
 * Output:
 *      None
 *
 * Description:
 *  This function implements the generic Bridge RBD step exploiting amd64 AVX 256bit.
 *  It is responsible to compute the reliability of a Bridge block with generic components
 *  given their reliabilities
 *
 * Parameters:
 *      data: Bridge RBD data structure
 *      time: current time instant over which Bridge RBD shall be computed
 */
static FUNCTION_TARGET("avx") void rbdBridgeGenericStepV4dAvx(struct rbdBridgeData *data, unsigned int time)
{
    __m256d v4dR1, v4dR2, v4dR3, v4dR4, v4dR5;
    __m256d v4dTmp1, v4dTmp2, v4dTmp3;
    __m256d v4dRes;

    /* Load reliabilities */
    v4dR1 = _mm256_loadu_pd(&data->reliabilities[(0 * data->numTimes) + time]);
    v4dR2 = _mm256_loadu_pd(&data->reliabilities[(1 * data->numTimes) + time]);
    v4dR3 = _mm256_loadu_pd(&data->reliabilities[(2 * data->numTimes) + time]);
    v4dR4 = _mm256_loadu_pd(&data->reliabilities[(3 * data->numTimes) + time]);
    v4dR5 = _mm256_loadu_pd(&data->reliabilities[(4 * data->numTimes) + time]);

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
    v4dTmp1 = _mm256_mul_pd(v4dR1, v4dR3);
    v4dTmp2 = _mm256_mul_pd(v4dR2, v4dR4);
    v4dTmp1 = _mm256_sub_pd(v4dR3, v4dTmp1);
    v4dTmp2 = _mm256_sub_pd(v4dR4, v4dTmp2);
    v4dTmp1 = _mm256_add_pd(v4dR1, v4dTmp1);
    v4dTmp2 = _mm256_add_pd(v4dR2, v4dTmp2);
    v4dRes = _mm256_mul_pd(v4dTmp1, v4dTmp2);
    /* At this point v4dRes vector contains VAL1 value */
    v4dTmp1 = _mm256_mul_pd(v4dR3, v4dR4);
    v4dTmp2 = _mm256_mul_pd(v4dR1, v4dR2);
    v4dTmp3 = _mm256_mul_pd(v4dTmp1, v4dTmp2);
    v4dTmp1 = _mm256_add_pd(v4dTmp1, v4dTmp2);
    v4dTmp1 = _mm256_sub_pd(v4dTmp1, v4dTmp3);
    /* At this point v4dTmp1 vector contains VAL2 value */
    v4dRes = _mm256_sub_pd(v4dRes, v4dTmp1);
    v4dRes = _mm256_mul_pd(v4dR5, v4dRes);
    v4dRes = _mm256_add_pd(v4dRes, v4dTmp1);

    /* Cap the computed reliability and set it into output array */
    _mm256_storeu_pd(&data->output[time], capReliabilityV4dAvx(v4dRes));
}

/**
 * rbdBridgeIdenticalStepV4dAvx
 *
 * Identical Bridge RBD step function with amd64 AVX 256bit
 *
 * Input:
 *      struct rbdBridgeData *data
 *      unsigned int time
 *
 * Output:
 *      None
 *
 * Description:
 *  This function implements the identical Bridge RBD step exploiting amd64 AVX 256bit.
 *  It is responsible to compute the reliability of a Bridge block with identical components
 *  given their reliability
 *
 * Parameters:
 *      data: Bridge RBD data structure
 *      time: current time instant over which Bridge RBD shall be computed
 */
static FUNCTION_TARGET("avx") void rbdBridgeIdenticalStepV4dAvx(struct rbdBridgeData *data, unsigned int time)
{
    __m256d v4dR, v4dU;
    __m256d v4dTmp;
    __m256d v4dRes;

    /* Load reliability */
    v4dR = _mm256_loadu_pd(&data->reliabilities[time]);

    /* Compute unreliability */
    v4dU = _mm256_sub_pd(v4dOnes, v4dR);

    /* Compute reliability of Bridge block */
    v4dRes = _mm256_mul_pd(v4dR, v4dR);
    v4dRes = _mm256_sub_pd(v4dTwos, v4dRes);
    v4dRes = _mm256_mul_pd(v4dRes, v4dR);
    v4dTmp = _mm256_mul_pd(v4dU, v4dU);
    v4dTmp = _mm256_sub_pd(v4dTmp, v4dTwos);
    v4dTmp = _mm256_mul_pd(v4dTmp, v4dU);
    v4dTmp = _mm256_add_pd(v4dTmp, v4dRes);
    v4dTmp = _mm256_mul_pd(v4dTmp, v4dU);
    v4dTmp = _mm256_add_pd(v4dTmp, v4dOnes);
    v4dRes = _mm256_mul_pd(v4dTmp, v4dR);

    /* Cap the computed reliability and set it into output array */
    _mm256_storeu_pd(&data->output[time], capReliabilityV4dAvx(v4dRes));
}

/**
 * rbdBridgeGenericStepV2dAvx
 *
 * Generic Bridge RBD step function with amd64 AVX 128bit
 *
 * Input:
 *      struct rbdBridgeData *data
 *      unsigned int time
 *
 * Output:
 *      None
 *
 * Description:
 *  This function implements the generic Bridge RBD step exploiting amd64 AVX 128bit.
 *  It is responsible to compute the reliability of a Bridge block with generic components
 *  given their reliabilities
 *
 * Parameters:
 *      data: Bridge RBD data structure
 *      time: current time instant over which Bridge RBD shall be computed
 */
static FUNCTION_TARGET("avx") void rbdBridgeGenericStepV2dAvx(struct rbdBridgeData *data, unsigned int time)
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
    _mm_storeu_pd(&data->output[time], capReliabilityV2dAvx(v2dRes));
}

/**
 * rbdBridgeIdenticalStepV2dAvx
 *
 * Identical Bridge RBD step function with amd64 AVX 128bit
 *
 * Input:
 *      struct rbdBridgeData *data
 *      unsigned int time
 *
 * Output:
 *      None
 *
 * Description:
 *  This function implements the identical Bridge RBD step exploiting amd64 AVX 128bit.
 *  It is responsible to compute the reliability of a Bridge block with identical components
 *  given their reliability
 *
 * Parameters:
 *      data: Bridge RBD data structure
 *      time: current time instant over which Bridge RBD shall be computed
 */
static FUNCTION_TARGET("avx") void rbdBridgeIdenticalStepV2dAvx(struct rbdBridgeData *data, unsigned int time)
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
    _mm_storeu_pd(&data->output[time], capReliabilityV2dAvx(v2dRes));
}

/**
 * rbdBridgeGenericStepV1dAvx
 *
 * Generic Bridge RBD step function with amd64 AVX 64bit
 *
 * Input:
 *      struct rbdBridgeData *data
 *      unsigned int time
 *
 * Output:
 *      None
 *
 * Description:
 *  This function implements the generic Bridge RBD step exploiting amd64 AVX 64bit.
 *  It is responsible to compute the reliability of a Bridge block with generic components
 *  given their reliabilities
 *
 * Parameters:
 *      data: Bridge RBD data structure
 *      time: current time instant over which Bridge RBD shall be computed
 */
static FUNCTION_TARGET("avx") void rbdBridgeGenericStepV1dAvx(struct rbdBridgeData *data, unsigned int time)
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
    _mm_store_sd(&data->output[time], capReliabilityV2dAvx(v2dRes));
}

/**
 * rbdBridgeIdenticalStepV1dAvx
 *
 * Identical Bridge RBD step function with amd64 AVX 64bit
 *
 * Input:
 *      struct rbdBridgeData *data
 *      unsigned int time
 *
 * Output:
 *      None
 *
 * Description:
 *  This function implements the identical Bridge RBD step exploiting amd64 AVX 64bit.
 *  It is responsible to compute the reliability of a Bridge block with identical components
 *  given their reliability
 *
 * Parameters:
 *      data: Bridge RBD data structure
 *      time: current time instant over which Bridge RBD shall be computed
 */
static FUNCTION_TARGET("avx") void rbdBridgeIdenticalStepV1dAvx(struct rbdBridgeData *data, unsigned int time)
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
    _mm_store_sd(&data->output[time], capReliabilityV2dAvx(v2dRes));
}


#endif /* defined(ARCH_AMD64) && (CPU_ENABLE_SIMD != 0) */
