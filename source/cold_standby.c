/*
 *  Component: cold_standby.c
 *  Cold Stand-by RBD management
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


#include "generic/rbd_internal_generic.h"

#include "cold_standby.h"

#include "failure_density.h"
#include "integral.h"


/**
 * rbdColdStandby
 *
 * Compute reliability of a Cold Stand-by RBD system
 *
 * Input:
 *      double *reliabilities
 *      unsigned char numComponents
 *      unsigned int numTimes
 *      double deltaT
 *
 * Output:
 *      double *output
 *
 * Description:
 *  This function computes the reliabilities over time of a Cold Stand-by RBD system
 *
 * Parameters:
 *      reliabilities: this matrix contains the input reliabilities of all components
 *                      at the provided time instants. The matrix shall be provided as
 *                      a NxT one, where N is the number of components of Cold Stand-by RBD
 *                      system and T is the number of time instants. The first component
 *                      identifies the primary, the second one is the reserve and the third
 *                      one is the switch unit
 *      output: this array contains the reliabilities of Cold Stand-by RBD system computed at
 *                      the provided time instants
 *      numComponents: number of components in Cold Stand-by RBD system (N). The number of
 *                      components in a Cold Stand-by RBD block must be equal to 3
 *      numTimes: number of time instants over which Cold Stand-by RBD shall be computed (T)
 *      deltaT: time difference between two consecutive time instants
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
EXTERN int rbdColdStandby(double *reliabilities, double *output, unsigned char numComponents, unsigned int numTimes, double deltaT)
{
#if CPU_SMP != 0                                /* Under SMP conditional compiling */
    struct rbdColdStandbyData *data;
    void *threadHandles;
    unsigned int numCores;
    unsigned int idx;
#else                                           /* Under single processor-single thread conditional compiling */
    struct rbdColdStandbyData data[1];
#endif /* CPU_SMP */
    int res;
    double *primaryFailureDensity;
    const double *forwardFactors[2];
    const double *convolvedFactors[1];
    struct rbdIntegralConfig integralCfg;

    /* If N is different from RBD_COLD_STANDBY_COMPONENTS return -1 */
    if (numComponents != RBD_COLD_STANDBY_COMPONENTS) {
        return -1;
    }

    /* Check validity of time difference between two consecutive time instants */
    if (!(deltaT > 0.0)) {
        return -1;
    }

    /* Early return if T is equal to 0 */
    if (numTimes == 0U) {
        return 0;
    }

    res = 0;

    /* Allocate array for Primary Failure Density, return -1 in case of allocation failure */
    if (numTimes > (SIZE_MAX / sizeof(double))) {
        return -1;
    }
    primaryFailureDensity = (double *)malloc(sizeof(double) * numTimes);
    if (primaryFailureDensity == NULL) {
        return -1;
    }

    /* Compute Failure Density of the Primary component */
    if (rbdFailureDensityWorker(&reliabilities[0], &primaryFailureDensity[0], numTimes, deltaT) < 0) {
        free(primaryFailureDensity);
        return -1;
    }

    /* Configure convolved integral: \int_0^t f_pri(\tau) * R_swi(\tau) * R_sec(t - \tau) d\tau */
    forwardFactors[0] = primaryFailureDensity;
    forwardFactors[1] = &reliabilities[numTimes * 2U];
    convolvedFactors[0] = &reliabilities[numTimes];

    RBD_MEMSET(&integralCfg, 0, sizeof(struct rbdIntegralConfig));
    integralCfg.forwardFactors = forwardFactors;
    integralCfg.numForward = 2U;
    integralCfg.convolvedFactors = convolvedFactors;
    integralCfg.numConvolved = 1U;
    integralCfg.numTimes = numTimes;
    integralCfg.deltaT = deltaT;
    integralCfg.flags = 0U;

    /* Compute integral directly in-place into output array (with SMP + SIMD) */
    res = rbdIntegral(&integralCfg, output);

    /* Free Primary Failure Density array (no longer needed after integral computation) */
    free(primaryFailureDensity);

    if (res != 0) {
        return -1;
    }

#if CPU_SMP != 0                                /* Under SMP conditional compiling */
    /* Compute the number of used cores given the number of times */
    numCores = computeNumCores(numTimes);
    if (numCores > (SIZE_MAX / sizeof(struct rbdColdStandbyData))) {
        return -1;
    }

    /* Allocate Cold Stand-by RBD data array, return -1 in case of allocation failure */
    data = (struct rbdColdStandbyData *)malloc(sizeof(struct rbdColdStandbyData) * numCores);
    if (data == NULL) {
        return -1;
    }

    /* Is number of used cores greater than 1 (is SMP really needed)? */
    if (numCores > 1) {
        /* Allocate Thread ID array, return -1 in case of allocation failure */
        threadHandles = allocateThreadHandles(numCores - 1);
        if (threadHandles == NULL) {
            free(data);
            return -1;
        }

        /* For each available core... */
        for (idx = 1; idx < numCores; ++idx) {
            /* Prepare Cold Stand-by RBD data structure */
            data[idx].batchIdx = idx;
            data[idx].numCores = numCores;
            data[idx].primaryReliability = &reliabilities[0];
            data[idx].output = output;
            data[idx].numTimes = numTimes;

            /* Create the Cold Stand-by RBD Worker thread */
            if (createThread(threadHandles, idx - 1, &rbdColdStandbyWorker, &data[idx]) < 0) {
                res = -1;
                break;
            }
        }

        if (res == 0) {
            /* Prepare Cold Stand-by RBD data structure */
            data[0].batchIdx = 0;
            data[0].numCores = numCores;
            data[0].primaryReliability = &reliabilities[0];
            data[0].output = output;
            data[0].numTimes = numTimes;

            /* Directly invoke the Cold Stand-by RBD Worker */
            res = rbdColdStandbyWorker(&data[0]);
        }

        /* Wait for created threads completion */
        for (idx = 1; idx < numCores; ++idx) {
            if (waitThread(threadHandles, idx - 1) < 0) {
                res = -1;
            }
        }
        /* Free Thread ID array */
        free(threadHandles);
    }
    else {
#endif /* CPU_SMP */
        /* Prepare Cold Stand-by RBD data structure */
        data[0].batchIdx = 0;
        data[0].numCores = 1;
        data[0].primaryReliability = &reliabilities[0];
        data[0].output = output;
        data[0].numTimes = numTimes;

        /* Directly invoke the Cold Stand-by RBD Worker */
        res = rbdColdStandbyWorker(&data[0]);
#if CPU_SMP != 0                                /* Under SMP conditional compiling */
    }

    /* Free Parallel RBD data array */
    free(data);
#endif /* CPU_SMP */

    return res;
}
