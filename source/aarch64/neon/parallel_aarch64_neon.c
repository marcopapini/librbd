/*
 *  Component: parallel_aarch64_neon.c
 *  Parallel RBD management - Optimized using AArch64 NEON instruction set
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
#include "../parallel_aarch64.h"


static void rbdParallelGenericStepV2dNeon(struct rbdParallelData *data, unsigned int time);
static void rbdParallelIdenticalStepV2dNeon(struct rbdParallelData *data, unsigned int time);
static void rbdParallelGenericStepV1dNeon(struct rbdParallelData *data, unsigned int time);
static void rbdParallelIdenticalStepV1dNeon(struct rbdParallelData *data, unsigned int time);


/**
 * rbdParallelGenericWorkerNeon
 *
 * Generic Parallel RBD Worker function with AArch64 NEON instruction set
 *
 * Input:
 *      struct rbdParallelData *data
 *
 * Output:
 *      None
 *
 * Description:
 *  This function implements the generic Parallel RBD Worker exploiting AArch64 NEON instruction set.
 *  It is responsible to compute the reliabilities over a given batch of a Parallel RBD system
 *
 * Parameters:
 *      data: Parallel RBD data structure
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
HIDDEN int rbdParallelGenericWorkerNeon(struct rbdParallelData *data)
{
    unsigned int time;

    /* Retrieve first time instant to be processed by worker */
    time = data->batchIdx * V2D;

    /* For each time instant to be processed (blocks of 2 time instants)... */
    while ((time + V2D) <= data->numTimes) {
        /* Prefetch for next iteration */
        prefetchRead(data->reliabilities, data->numComponents, data->numTimes, time + (data->numCores * V2D));
        prefetchWrite(data->output, 1, data->numTimes, time + (data->numCores * V2D));
        /* Compute reliability of Parallel RBD at current time instant */
        rbdParallelGenericStepV2dNeon(data, time);
        /* Increment current time instant */
        time += (data->numCores * V2D);
    }
    /* Is 1 time instant remaining? */
    if (time < data->numTimes) {
        /* Compute reliability of Parallel RBD at current time instant */
        rbdParallelGenericStepV1dNeon(data, time);
    }

    return 0;
}

/**
 * rbdParallelIdenticalWorkerNeon
 *
 * Identical Parallel RBD Worker function with AArch64 NEON instruction set
 *
 * Input:
 *      struct rbdParallelData *data
 *
 * Output:
 *      None
 *
 * Description:
 *  This function implements the identical Parallel RBD Worker exploiting AArch64 NEON instruction set.
 *  It is responsible to compute the reliabilities over a given batch of an identical Parallel RBD system
 *
 * Parameters:
 *      data: Parallel RBD data structure
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
HIDDEN int rbdParallelIdenticalWorkerNeon(struct rbdParallelData *data)
{
    unsigned int time;

    /* Retrieve first time instant to be processed by worker */
    time = data->batchIdx * V2D;

    /* Are there at least 2 - 1 time instants to process? */
    if ((time + V2D) < data->numTimes) {
        /* Align, if possible, to vector size */
        if (((uintptr_t)&data->reliabilities[time] & (S1D * sizeof(double) - 1)) == 0) {
            if (((uintptr_t)&data->reliabilities[time] & (V2D * sizeof(double) - 1)) != 0) {
                /* Compute reliability of Parallel RBD at current time instant */
                rbdParallelIdenticalStepV1dNeon(data, time);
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
        /* Compute reliability of Parallel RBD at current time instant */
        rbdParallelIdenticalStepV2dNeon(data, time);
        /* Increment current time instant */
        time += (data->numCores * V2D);
    }
    /* Is 1 time instant remaining? */
    if (time < data->numTimes) {
        /* Compute reliability of Parallel RBD at current time instant */
        rbdParallelIdenticalStepV1dNeon(data, time);
    }

    return 0;
}


/**
 * rbdParallelGenericStepV2dNeon
 *
 * Generic Parallel RBD step function with AArch64 NEON 128bit
 *
 * Input:
 *      struct rbdParallelData *data
 *      unsigned int time
 *
 * Output:
 *      None
 *
 * Description:
 *  This function implements the generic Parallel RBD step exploiting AArch64 NEON 128bit.
 *  It is responsible to compute the reliability of a Parallel block with generic components
 *  given their reliabilities
 *
 * Parameters:
 *      data: Parallel RBD data structure
 *      time: current time instant over which Parallel RBD shall be computed
 */
static FUNCTION_TARGET("+simd") void rbdParallelGenericStepV2dNeon(struct rbdParallelData *data, unsigned int time)
{
    unsigned char component;
    float64x2_t v2dTmp;
    float64x2_t v2dRes;

    /* Compute reliability of Parallel RBD at current time instant */
    v2dRes = vld1q_f64(&data->reliabilities[(0 * data->numTimes) + time]);
    v2dRes = vsubq_f64(v2dOnes, v2dRes);
    for (component = 1; component < data->numComponents; ++component) {
        v2dTmp = vld1q_f64(&data->reliabilities[(component * data->numTimes) + time]);
        v2dRes = vfmsq_f64(v2dRes, v2dRes, v2dTmp);
    }
    v2dRes = vsubq_f64(v2dOnes, v2dRes);

    /* Cap the computed reliability and set it into output array */
    vst1q_f64(&data->output[time], capReliabilityV2dNeon(v2dRes));
}

/**
 * rbdParallelIdenticalStepV2dNeon
 *
 * Identical Parallel RBD step function with AArch64 NEON 128bit
 *
 * Input:
 *      struct rbdParallelData *data
 *      unsigned int time
 *
 * Output:
 *      None
 *
 * Description:
 *  This function implements the identical Parallel RBD step exploiting AArch64 NEON 128bit.
 *  It is responsible to compute the reliability of a Parallel block with identical components
 *  given their reliability
 *
 * Parameters:
 *      data: Parallel RBD data structure
 *      time: current time instant over which Parallel RBD shall be computed
 */
static FUNCTION_TARGET("+simd") void rbdParallelIdenticalStepV2dNeon(struct rbdParallelData *data, unsigned int time)
{
    unsigned char component;
    float64x2_t v2dU;
    float64x2_t v2dRes;

    /* Load unreliability */
    v2dU = vld1q_f64(&data->reliabilities[time]);
    v2dU = vsubq_f64(v2dOnes, v2dU);

    /* Compute reliability of Parallel RBD at current time instant */
    v2dRes = v2dU;
    for (component = (data->numComponents - 1); component > 0; --component) {
        v2dRes = vmulq_f64(v2dRes, v2dU);
    }
    v2dRes = vsubq_f64(v2dOnes, v2dRes);

    /* Cap the computed reliability and set it into output array */
    vst1q_f64(&data->output[time], capReliabilityV2dNeon(v2dRes));
}

/**
 * rbdParallelGenericStepV1dNeon
 *
 * Generic Parallel RBD step function with AArch64 NEON 64bit
 *
 * Input:
 *      struct rbdParallelData *data
 *      unsigned int time
 *
 * Output:
 *      None
 *
 * Description:
 *  This function implements the generic Parallel RBD step exploiting AArch64 NEON 64bit.
 *  It is responsible to compute the reliability of a Parallel block with generic components
 *  given their reliabilities
 *
 * Parameters:
 *      data: Parallel RBD data structure
 *      time: current time instant over which Parallel RBD shall be computed
 */
static FUNCTION_TARGET("+simd") void rbdParallelGenericStepV1dNeon(struct rbdParallelData *data, unsigned int time)
{
    unsigned char component;
    float64x1_t v1dTmp;
    float64x1_t v1dRes;

    /* Compute reliability of Parallel RBD at current time instant */
    v1dRes = vld1_f64(&data->reliabilities[(0 * data->numTimes) + time]);
    v1dRes = vsub_f64(v1dOnes, v1dRes);
    for (component = 1; component < data->numComponents; ++component) {
        v1dTmp = vld1_f64(&data->reliabilities[(component * data->numTimes) + time]);
        v1dRes = vfms_f64(v1dRes, v1dRes, v1dTmp);
    }
    v1dRes = vsub_f64(v1dOnes, v1dRes);

    /* Cap the computed reliability and set it into output array */
    vst1_f64(&data->output[time], capReliabilityV1dNeon(v1dRes));
}

/**
 * rbdParallelIdenticalStepV1dNeon
 *
 * Identical Parallel RBD step function with AArch64 NEON 64bit
 *
 * Input:
 *      struct rbdParallelData *data
 *      unsigned int time
 *
 * Output:
 *      None
 *
 * Description:
 *  This function implements the identical Parallel RBD step exploiting AArch64 NEON 64bit.
 *  It is responsible to compute the reliability of a Parallel block with identical components
 *  given their reliability
 *
 * Parameters:
 *      data: Parallel RBD data structure
 *      time: current time instant over which Parallel RBD shall be computed
 */
static FUNCTION_TARGET("+simd") void rbdParallelIdenticalStepV1dNeon(struct rbdParallelData *data, unsigned int time)
{
    unsigned char component;
    float64x1_t v1dU;
    float64x1_t v1dRes;

    /* Load unreliability */
    v1dU = vld1_f64(&data->reliabilities[time]);
    v1dU = vsub_f64(v1dOnes, v1dU);

    /* Compute reliability of Parallel RBD at current time instant */
    v1dRes = v1dU;
    for (component = (data->numComponents - 1); component > 0; --component) {
        v1dRes = vmul_f64(v1dRes, v1dU);
    }
    v1dRes = vsub_f64(v1dOnes, v1dRes);

    /* Cap the computed reliability and set it into output array */
    vst1_f64(&data->output[time], capReliabilityV1dNeon(v1dRes));
}


#endif /* defined(ARCH_AARCH64) && (CPU_ENABLE_SIMD != 0) */
