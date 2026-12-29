/*
 *  Component: reliability_amd64.c
 *  Reliability RBD management - amd64 platform-specific implementation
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


#include "../generic/rbd_internal_generic.h"

#if defined(ARCH_AMD64) && CPU_ENABLE_SIMD != 0
#include "rbd_internal_amd64.h"
#include "reliability_amd64.h"
#include "../x86/reliability_x86.h"
#include "../reliability.h"


/**
 * rbdUnreliabilityWorker
 *
 * Unreliability RBD Worker function with amd64 platform-specific instruction sets
 *
 * Input:
 *      void *arg
 *
 * Output:
 *      None
 *
 * Description:
 *  This function implements the Unreliability RBD Worker exploiting amd64 platform-specific instruction sets.
 *  It is responsible to compute the unreliability curve given the corresponding reliability curve
 *
 * Parameters:
 *      arg: this parameter shall be the pointer to an Unreliability RBD data provided as a void *
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
HIDDEN int rbdUnreliabilityWorker(void *arg)
{
    struct rbdUnreliabilityData *data;

    /* Retrieve Unreliability RBD data */
    data = (struct rbdUnreliabilityData *)arg;

    if (amd64Avx512fSupported()) {
        return rbdUnreliabilityWorkerAvx512f(data);
    }

    if (amd64AvxSupported()) {
        return rbdUnreliabilityWorkerAvx(data);
    }

    return rbdUnreliabilityWorkerSse2(data);
}

/**
 * rbdReliabilitySumWorker
 *
 * Reliability Sum RBD Worker function with amd64 platform-specific instruction sets
 *
 * Input:
 *      void *arg
 *
 * Output:
 *      None
 *
 * Description:
 *  This function implements the Reliability Sum RBD Worker exploiting amd64 platform-specific instruction sets.
 *  It is responsible to compute the sum of the given reliability curves
 *
 * Parameters:
 *      arg: this parameter shall be the pointer to a Reliability RBD data provided as a void *
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
HIDDEN int rbdReliabilitySumWorker(void *arg)
{
    struct rbdReliabilityData *data;

    /* Retrieve Reliability RBD data */
    data = (struct rbdReliabilityData *)arg;

    if (amd64Avx512fSupported()) {
        return rbdReliabilitySumWorkerAvx512f(data);
    }

    if (amd64AvxSupported()) {
        return rbdReliabilitySumWorkerAvx(data);
    }

    return rbdReliabilitySumWorkerSse2(data);
}

/**
 * rbdReliabilityMulWorker
 *
 * Reliability Mul RBD Worker function with amd64 platform-specific instruction sets
 *
 * Input:
 *      void *arg
 *
 * Output:
 *      None
 *
 * Description:
 *  This function implements the Reliability Mul RBD Worker exploiting amd64 platform-specific instruction sets.
 *  It is responsible to compute the pointwise product of the given reliability curves
 *
 * Parameters:
 *      arg: this parameter shall be the pointer to a Reliability RBD data provided as a void *
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
HIDDEN int rbdReliabilityMulWorker(void *arg)
{
    struct rbdReliabilityData *data;

    /* Retrieve Reliability RBD data */
    data = (struct rbdReliabilityData *)arg;

    if (amd64Avx512fSupported()) {
        return rbdReliabilityMulWorkerAvx512f(data);
    }

    if (amd64AvxSupported()) {
        return rbdReliabilityMulWorkerAvx(data);
    }

    return rbdReliabilityMulWorkerSse2(data);
}

/**
 * rbdReliabilityScaleWorker
 *
 * Reliability Scale RBD Worker function with amd64 platform-specific instruction sets
 *
 * Input:
 *      void *arg
 *
 * Output:
 *      None
 *
 * Description:
 *  This function implements the Reliability Scale RBD Worker exploiting amd64 platform-specific instruction sets.
 *  It is responsible to scale the given reliability curve by a constant factor
 *
 * Parameters:
 *      arg: this parameter shall be the pointer to a Reliability Scale RBD data provided as a void *
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
HIDDEN int rbdReliabilityScaleWorker(void *arg)
{
    struct rbdReliabilityScaleData *data;

    /* Retrieve Reliability Scale RBD data */
    data = (struct rbdReliabilityScaleData *)arg;

    if (amd64Avx512fSupported()) {
        return rbdReliabilityScaleWorkerAvx512f(data);
    }

    if (amd64AvxSupported()) {
        return rbdReliabilityScaleWorkerAvx(data);
    }

    return rbdReliabilityScaleWorkerSse2(data);
}


#endif /* defined(ARCH_AMD64) && CPU_ENABLE_SIMD != 0 */
