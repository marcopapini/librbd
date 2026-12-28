/*
 *  Component: series_aarch64_neon.c
 *  Series RBD management - Optimized using AArch64 NEON instruction set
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
#include "../series_aarch64.h"


static void rbdSeriesGenericStepV2dNeon(struct rbdSeriesData *data, unsigned int time);
static void rbdSeriesIdenticalStepV2dNeon(struct rbdSeriesData *data, unsigned int time);
static void rbdSeriesGenericStepV1dNeon(struct rbdSeriesData *data, unsigned int time);
static void rbdSeriesIdenticalStepV1dNeon(struct rbdSeriesData *data, unsigned int time);


/**
 * rbdSeriesGenericWorkerNeon
 *
 * Generic Series RBD Worker function with AArch64 NEON instruction set
 *
 * Input:
 *      struct rbdSeriesData *data
 *
 * Output:
 *      None
 *
 * Description:
 *  This function implements the generic Series RBD Worker exploiting AArch64 NEON instruction set.
 *  It is responsible to compute the reliabilities over a given batch of a generic Series RBD system
 *
 * Parameters:
 *      data: Series RBD data structure
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
HIDDEN int rbdSeriesGenericWorkerNeon(struct rbdSeriesData *data)
{
    unsigned int time;

    /* Retrieve first time instant to be processed by worker */
    time = data->batchIdx * V2D;

    /* For each time instant to be processed (blocks of 2 time instants)... */
    while ((time + V2D) <= data->numTimes) {
        /* Prefetch for next iteration */
        prefetchRead(data->reliabilities, data->numComponents, data->numTimes, time + (data->numCores * V2D));
        prefetchWrite(data->output, 1, data->numTimes, time + (data->numCores * V2D));
        /* Compute reliability of Series RBD at current time instant */
        rbdSeriesGenericStepV2dNeon(data, time);
        /* Increment current time instant */
        time += (data->numCores * V2D);
    }
    /* Is 1 time instant remaining? */
    if (time < data->numTimes) {
        /* Compute reliability of Series RBD at current time instant */
        rbdSeriesGenericStepV1dNeon(data, time);
    }

    return 0;
}

/**
 * rbdSeriesIdenticalWorkerNeon
 *
 * Identical Series RBD Worker function with AArch64 NEON instruction set
 *
 * Input:
 *      struct rbdSeriesData *data
 *
 * Output:
 *      None
 *
 * Description:
 *  This function implements the identical Series RBD Worker exploiting AArch64 NEON instruction set.
 *  It is responsible to compute the reliabilities over a given batch of an identical Series RBD system
 *
 * Parameters:
 *      data: Series RBD data structure
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
HIDDEN int rbdSeriesIdenticalWorkerNeon(struct rbdSeriesData *data)
{
    unsigned int time;

    /* Retrieve first time instant to be processed by worker */
    time = data->batchIdx * V2D;

    /* Are there at least 2 - 1 time instants to process? */
    if ((time + V2D) < data->numTimes) {
        /* Align, if possible, to vector size */
        if (((uintptr_t)&data->reliabilities[time] & (S1D * sizeof(double) - 1)) == 0) {
            if (((uintptr_t)&data->reliabilities[time] & (V2D * sizeof(double) - 1)) != 0) {
                /* Compute reliability of Series RBD at current time instant */
                rbdSeriesIdenticalStepV1dNeon(data, time);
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
        /* Compute reliability of Series RBD at current time instant */
        rbdSeriesIdenticalStepV2dNeon(data, time);
        /* Increment current time instant */
        time += (data->numCores * V2D);
    }
    /* Is 1 time instant remaining? */
    if (time < data->numTimes) {
        /* Compute reliability of Series RBD at current time instant */
        rbdSeriesIdenticalStepV1dNeon(data, time);
    }

    return 0;
}


/**
 * rbdSeriesGenericStepV2dNeon
 *
 * Generic Series RBD step function with AArch64 NEON 128bit
 *
 * Input:
 *      struct rbdSeriesData *data
 *      unsigned int time
 *
 * Output:
 *      None
 *
 * Description:
 *  This function implements the generic Series RBD step exploiting AArch64 NEON 128bit.
 *  It is responsible to compute the reliability of a Series block with generic components
 *  given their reliabilities
 *
 * Parameters:
 *      data: Series RBD data structure
 *      time: current time instant over which Series RBD shall be computed
 */
static FUNCTION_TARGET("+simd") void rbdSeriesGenericStepV2dNeon(struct rbdSeriesData *data, unsigned int time)
{
    unsigned char component;
    float64x2_t v2dTmp;
    float64x2_t v2dRes;

    /* Compute reliability of Series RBD at current time instant */
    v2dRes = vld1q_f64(&data->reliabilities[(0 * data->numTimes) + time]);
    for (component = 1; component < data->numComponents; ++component) {
        v2dTmp = vld1q_f64(&data->reliabilities[(component * data->numTimes) + time]);
        v2dRes = vmulq_f64(v2dRes, v2dTmp);
    }

    /* Cap the computed reliability and set it into output array */
    vst1q_f64(&data->output[time], capReliabilityV2dNeon(v2dRes));
}

/**
 * rbdSeriesIdenticalStepV2dNeon
 *
 * Identical Series RBD step function with AArch64 NEON 128bit
 *
 * Input:
 *      struct rbdSeriesData *data
 *      unsigned int time
 *
 * Output:
 *      None
 *
 * Description:
 *  This function implements the identical Series RBD step exploiting AArch64 NEON 128bit.
 *  It is responsible to compute the reliability of a Series block with identical components
 *  given their reliability
 *
 * Parameters:
 *      data: Series RBD data structure
 *      time: current time instant over which Series RBD shall be computed
 */
static FUNCTION_TARGET("+simd") void rbdSeriesIdenticalStepV2dNeon(struct rbdSeriesData *data, unsigned int time)
{
    unsigned char component;
    float64x2_t v2dTmp;
    float64x2_t v2dRes;

    /* Load reliability */
    v2dTmp = vld1q_f64(&data->reliabilities[time]);

    /* Compute reliability of Series RBD at current time instant */
    v2dRes = v2dTmp;
    for (component = (data->numComponents - 1); component > 0; --component) {
        v2dRes = vmulq_f64(v2dRes, v2dTmp);
    }

    /* Cap the computed reliability and set it into output array */
    vst1q_f64(&data->output[time], capReliabilityV2dNeon(v2dRes));
}

/**
 * rbdSeriesGenericStepV1dNeon
 *
 * Generic Series RBD step function with AArch64 NEON 64bit
 *
 * Input:
 *      struct rbdSeriesData *data
 *      unsigned int time
 *
 * Output:
 *      None
 *
 * Description:
 *  This function implements the generic Series RBD step exploiting AArch64 NEON 64bit.
 *  It is responsible to compute the reliability of a Series block with generic components
 *  given their reliabilities
 *
 * Parameters:
 *      data: Series RBD data structure
 *      time: current time instant over which Series RBD shall be computed
 */
static FUNCTION_TARGET("+simd") void rbdSeriesGenericStepV1dNeon(struct rbdSeriesData *data, unsigned int time)
{
    unsigned char component;
    float64x1_t v1dTmp;
    float64x1_t v1dRes;

    /* Compute reliability of Series RBD at current time instant */
    v1dRes = vld1_f64(&data->reliabilities[(0 * data->numTimes) + time]);
    for (component = 1; component < data->numComponents; ++component) {
        v1dTmp = vld1_f64(&data->reliabilities[(component * data->numTimes) + time]);
        v1dRes = vmul_f64(v1dRes, v1dTmp);
    }

    /* Cap the computed reliability and set it into output array */
    vst1_f64(&data->output[time], capReliabilityV1dNeon(v1dRes));
}

/**
 * rbdSeriesIdenticalStepV1dNeon
 *
 * Identical Series RBD step function with AArch64 NEON 64bit
 *
 * Input:
 *      struct rbdSeriesData *data
 *      unsigned int time
 *
 * Output:
 *      None
 *
 * Description:
 *  This function implements the identical Series RBD step exploiting AArch64 NEON 64bit.
 *  It is responsible to compute the reliability of a Series block with identical components
 *  given their reliability
 *
 * Parameters:
 *      data: Series RBD data structure
 *      time: current time instant over which Series RBD shall be computed
 */
static FUNCTION_TARGET("+simd") void rbdSeriesIdenticalStepV1dNeon(struct rbdSeriesData *data, unsigned int time)
{
    unsigned char component;
    float64x1_t v1dTmp;
    float64x1_t v1dRes;

    /* Load reliability */
    v1dTmp = vld1_f64(&data->reliabilities[time]);

    /* Compute reliability of Series RBD at current time instant */
    v1dRes = v1dTmp;
    for (component = (data->numComponents - 1); component > 0; --component) {
        v1dRes = vmul_f64(v1dRes, v1dTmp);
    }

    /* Cap the computed reliability and set it into output array */
    vst1_f64(&data->output[time], capReliabilityV1dNeon(v1dRes));
}


#endif /* defined(ARCH_AARCH64) && (CPU_ENABLE_SIMD != 0) */
