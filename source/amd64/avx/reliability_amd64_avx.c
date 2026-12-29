/*
 *  Component: reliability_amd64_avx.c
 *  Reliability RBD management - Optimized using amd64 AVX instruction set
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
#include "../reliability_amd64.h"


/**
 * rbdUnreliabilityWorkerAvx
 *
 * Unreliability RBD Worker function with amd64 AVX instruction set
 *
 * Input:
 *      struct rbdUnreliabilityData *data
 *
 * Output:
 *      None
 *
 * Description:
 *  This function implements the Unreliability RBD Worker exploiting amd64 AVX instruction set.
 *  It is responsible to compute the unreliability curve given its corresponding reliability curve
 *
 * Parameters:
 *      data: Unreliability RBD data structure
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
HIDDEN FUNCTION_TARGET("avx") int rbdUnreliabilityWorkerAvx(struct rbdUnreliabilityData *data)
{
    unsigned int time;
    __m256d v4dRes;
    __m128d v2dRes;

    /* Retrieve first time instant to be processed by worker */
    time = 0;

    /* For each time instant to be processed (blocks of 4 time instants)... */
    while ((time + V4D) <= data->numTimes) {
        /* Prefetch for next iteration */
        prefetchRead(data->reliability, 1, data->numTimes, time + V4D);
        prefetchWrite(data->unreliability, 1, data->numTimes, time + V4D);
        /* Compute unreliability at current time instant */
        v4dRes = _mm256_loadu_pd(&data->reliability[time]);
        v4dRes = _mm256_sub_pd(v4dOnes, v4dRes);
        _mm256_storeu_pd(&data->unreliability[time], capReliabilityV4dAvx(v4dRes));
        /* Increment current time instant */
        time += V4D;
    }
    /* Are (at least) 2 time instants remaining? */
    if ((time + V2D) <= data->numTimes) {
        /* Compute unreliability at current time instant */
        v2dRes = _mm_loadu_pd(&data->reliability[time]);
        v2dRes = _mm_sub_pd(v2dOnes, v2dRes);
        _mm_storeu_pd(&data->unreliability[time], capReliabilityV2dAvx(v2dRes));
        /* Increment current time instant */
        time += V2D;
    }
    /* Is 1 time instant remaining? */
    if (time < data->numTimes) {
        /* Compute unreliability at current time instant */
        v2dRes = _mm_load_sd(&data->reliability[time]);
        v2dRes = _mm_sub_sd(v2dOnes, v2dRes);
        _mm_store_sd(&data->unreliability[time], capReliabilityV2dAvx(v2dRes));
    }

    return 0;
}

/**
 * rbdReliabilitySumWorkerAvx
 *
 * Reliability Sum RBD Worker function with amd64 AVX instruction set
 *
 * Input:
 *      struct rbdReliabilityData *data
 *
 * Output:
 *      None
 *
 * Description:
 *  This function implements the Reliability Sum RBD Worker exploiting amd64 AVX instruction set.
 *  It is responsible to compute the sum of the given reliability curves
 *
 * Parameters:
 *      data: Reliability RBD data structure
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
HIDDEN FUNCTION_TARGET("avx") int rbdReliabilitySumWorkerAvx(struct rbdReliabilityData *data)
{
    unsigned int time;
    __m256d v4dRes;
    __m256d v4dTmp;
    __m128d v2dRes;
    __m128d v2dTmp;

    /* Retrieve first time instant to be processed by worker */
    time = 0;

    /* For each time instant to be processed (blocks of 4 time instants)... */
    while ((time + V4D) <= data->numTimes) {
        /* Prefetch for next iteration */
        prefetchRead(data->r1, 1, data->numTimes, time + V4D);
        prefetchRead(data->r2, 1, data->numTimes, time + V4D);
        prefetchWrite(data->output, 1, data->numTimes, time + V4D);
        /* Compute reliability sum at current time instant */
        v4dRes = _mm256_loadu_pd(&data->r1[time]);
        v4dTmp = _mm256_loadu_pd(&data->r2[time]);
        v4dRes = _mm256_add_pd(v4dRes, v4dTmp);
        _mm256_storeu_pd(&data->output[time], capReliabilityV4dAvx(v4dRes));
        /* Increment current time instant */
        time += V4D;
    }
    /* Are (at least) 2 time instants remaining? */
    if ((time + V2D) <= data->numTimes) {
        /* Compute reliability sum at current time instant */
        v2dRes = _mm_loadu_pd(&data->r1[time]);
        v2dTmp = _mm_loadu_pd(&data->r2[time]);
        v2dRes = _mm_add_pd(v2dRes, v2dTmp);
        _mm_storeu_pd(&data->output[time], capReliabilityV2dAvx(v2dRes));
        /* Increment current time instant */
        time += V2D;
    }
    /* Is 1 time instant remaining? */
    if (time < data->numTimes) {
        /* Compute reliability sum at current time instant */
        v2dRes = _mm_load_sd(&data->r1[time]);
        v2dTmp = _mm_load_sd(&data->r2[time]);
        v2dRes = _mm_add_sd(v2dRes, v2dTmp);
        _mm_store_sd(&data->output[time], capReliabilityV2dAvx(v2dRes));
    }

    return 0;
}

/**
 * rbdReliabilityMulWorkerAvx
 *
 * Reliability Mul RBD Worker function with amd64 AVX instruction set
 *
 * Input:
 *      struct rbdReliabilityData *data
 *
 * Output:
 *      None
 *
 * Description:
 *  This function implements the Reliability Mul RBD Worker exploiting amd64 AVX instruction set.
 *  It is responsible to compute the pointwise product of the given reliability curves
 *
 * Parameters:
 *      data: Reliability RBD data structure
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
HIDDEN FUNCTION_TARGET("avx") int rbdReliabilityMulWorkerAvx(struct rbdReliabilityData *data)
{
    unsigned int time;
    __m256d v4dRes;
    __m256d v4dTmp;
    __m128d v2dRes;
    __m128d v2dTmp;

    /* Retrieve first time instant to be processed by worker */
    time = 0U;

    /* For each time instant to be processed (blocks of 4 time instants)... */
    while ((time + V4D) <= data->numTimes) {
        /* Prefetch for next iteration */
        prefetchRead(data->r1, 1U, data->numTimes, time + V4D);
        prefetchRead(data->r2, 1U, data->numTimes, time + V4D);
        prefetchWrite(data->output, 1U, data->numTimes, time + V4D);
        /* Compute reliability product at current time instant */
        v4dRes = _mm256_loadu_pd(&data->r1[time]);
        v4dTmp = _mm256_loadu_pd(&data->r2[time]);
        v4dRes = _mm256_mul_pd(v4dRes, v4dTmp);
        _mm256_storeu_pd(&data->output[time], capReliabilityV4dAvx(v4dRes));
        /* Increment current time instant */
        time += V4D;
    }
    /* Are (at least) 2 time instants remaining? */
    if ((time + V2D) <= data->numTimes) {
        /* Compute reliability product at current time instant */
        v2dRes = _mm_loadu_pd(&data->r1[time]);
        v2dTmp = _mm_loadu_pd(&data->r2[time]);
        v2dRes = _mm_mul_pd(v2dRes, v2dTmp);
        _mm_storeu_pd(&data->output[time], capReliabilityV2dAvx(v2dRes));
        /* Increment current time instant */
        time += V2D;
    }
    /* Is 1 time instant remaining? */
    if (time < data->numTimes) {
        /* Compute reliability product at current time instant */
        v2dRes = _mm_load_sd(&data->r1[time]);
        v2dTmp = _mm_load_sd(&data->r2[time]);
        v2dRes = _mm_mul_sd(v2dRes, v2dTmp);
        _mm_store_sd(&data->output[time], capReliabilityV2dAvx(v2dRes));
    }

    return 0;
}

/**
 * rbdReliabilityScaleWorkerAvx
 *
 * Reliability Scale RBD Worker function with amd64 AVX instruction set
 *
 * Input:
 *      struct rbdReliabilityScaleData *data
 *
 * Output:
 *      None
 *
 * Description:
 *  This function implements the Reliability Scale RBD Worker exploiting amd64 AVX instruction set.
 *  It is responsible to scale the given reliability curve by a constant factor
 *
 * Parameters:
 *      data: Reliability Scale RBD data structure
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
HIDDEN FUNCTION_TARGET("avx") int rbdReliabilityScaleWorkerAvx(struct rbdReliabilityScaleData *data)
{
    unsigned int time;
    __m256d v4dFactor;
    __m256d v4dRes;
    __m128d v2dRes;

    /* Broadcast constant scaling factor */
    v4dFactor = _mm256_broadcast_sd(&data->factor);

    /* Retrieve first time instant to be processed by worker */
    time = 0U;

    /* For each time instant to be processed (blocks of 4 time instants)... */
    while ((time + V4D) <= data->numTimes) {
        /* Prefetch for next iteration */
        prefetchRead(data->reliability, 1U, data->numTimes, time + V4D);
        prefetchWrite(data->output, 1U, data->numTimes, time + V4D);
        /* Compute scaled reliability at current time instant */
        v4dRes = _mm256_loadu_pd(&data->reliability[time]);
        v4dRes = _mm256_mul_pd(v4dRes, v4dFactor);
        _mm256_storeu_pd(&data->output[time], capReliabilityV4dAvx(v4dRes));
        /* Increment current time instant */
        time += V4D;
    }
    /* Are (at least) 2 time instants remaining? */
    if ((time + V2D) <= data->numTimes) {
        /* Compute scaled reliability at current time instant */
        v2dRes = _mm_loadu_pd(&data->reliability[time]);
        v2dRes = _mm_mul_pd(v2dRes, _mm256_castpd256_pd128(v4dFactor));
        _mm_storeu_pd(&data->output[time], capReliabilityV2dAvx(v2dRes));
        /* Increment current time instant */
        time += V2D;
    }
    /* Is 1 time instant remaining? */
    if (time < data->numTimes) {
        /* Compute scaled reliability at current time instant */
        v2dRes = _mm_load_sd(&data->reliability[time]);
        v2dRes = _mm_mul_sd(v2dRes, _mm256_castpd256_pd128(v4dFactor));
        _mm_store_sd(&data->output[time], capReliabilityV2dAvx(v2dRes));
    }

    return 0;
}


#endif /* defined(ARCH_AMD64) && (CPU_ENABLE_SIMD != 0) */
