/*
 *  Component: warm_standby.c
 *  Warm Stand-by RBD management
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

#include "warm_standby.h"

#include "failure_density.h"
#include "integral.h"
#include "reliability.h"


/**
 * rbdWarmStandby
 *
 * Compute reliability of a Warm Stand-by RBD system
 *
 * Input:
 *      double *reliabilities
 *      double *activeStandby
 *      unsigned char numComponents
 *      unsigned int numTimes
 *      unsigned int numTimesActive
 *      double deltaT
 *
 * Output:
 *      double *output
 *
 * Description:
 *  This function computes the reliabilities over time of a Warm Stand-by RBD system
 *  under the Cumulative Exposure Model:
 *  - R_{WSP}(t) = R_pri(t) + \int_0^t f_pri(\tau) * R_swi(\tau) * R_act(t - \tau + u(\tau)) d\tau
 *
 * Parameters:
 *      reliabilities: this matrix contains the input reliabilities of the three T-length
 *                      curves at the provided time instants (3xT matrix: row 0 = primary,
 *                      row 1 = warm standby, row 2 = switch)
 *      activeStandby: reliability curve of the standby component in active mode over
 *                      [0, numTimesActive), with numTimesActive >= numTimes
 *      output: this array contains the reliabilities of Warm Stand-by RBD system computed at
 *                      the provided time instants
 *      numComponents: number of components in Warm Stand-by RBD system (N). Must be equal to 3
 *      numTimes: number of time instants over which Warm Stand-by RBD shall be computed (T)
 *      numTimesActive: number of time instants of activeStandby (\tilde{T} >= T)
 *      deltaT: time difference between two consecutive time instants
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
EXTERN int rbdWarmStandby(double *reliabilities, double *output, unsigned char numComponents, unsigned int numTimes,
        double *activeStandby, unsigned int numTimesActive, double deltaT)
{
    int res;
    double *primaryFailureDensity;
    unsigned int *ageOffsets;
    double *ageFracs;
    const double *forwardFactors[2];
    const double *convolvedFactors[1];
    struct rbdIntegralConfig integralCfg;
    struct rbdReliabilityData sumData;

    /* Validate input parameters */
    if ((numComponents != RBD_WARM_STANDBY_COMPONENTS) || !(deltaT > 0.0) ||
        (numTimesActive < numTimes) || (numTimes > (SIZE_MAX / sizeof(double)))) {
        return -1;
    }

    /* Early return if T is equal to 0 */
    if (numTimes == 0U) {
        return 0;
    }

    /* Allocate temporary buffers for primary PDF and equivalent-age arrays */
    primaryFailureDensity = (double *)malloc(sizeof(double) * numTimes);
    ageOffsets = (unsigned int *)malloc(sizeof(unsigned int) * numTimes);
    ageFracs = (double *)malloc(sizeof(double) * numTimes);
    if ((primaryFailureDensity == NULL) || (ageOffsets == NULL) || (ageFracs == NULL)) {
        free(primaryFailureDensity);
        free(ageOffsets);
        free(ageFracs);
        return -1;
    }

    /* Compute equivalent-age offsets and interpolation weights offline */
    if (rbdIntegralComputeEquivalentAge(&reliabilities[numTimes], numTimes,
                                        activeStandby, numTimesActive, ageOffsets, ageFracs) < 0) {
        free(primaryFailureDensity);
        free(ageOffsets);
        free(ageFracs);
        return -1;
    }

    /* Compute Failure Density of the Primary component */
    if (rbdFailureDensityWorker(&reliabilities[0U], primaryFailureDensity, numTimes, deltaT) < 0) {
        free(primaryFailureDensity);
        free(ageOffsets);
        free(ageFracs);
        return -1;
    }

    /* Configure equivalent-age integral: \int_0^t f_pri(\tau) * R_swi(\tau) * R_act(t - \tau + u(\tau)) d\tau */
    forwardFactors[0U] = primaryFailureDensity;
    forwardFactors[1U] = &reliabilities[(size_t)numTimes * 2U];
    convolvedFactors[0U] = activeStandby;

    RBD_MEMSET(&integralCfg, 0, sizeof(struct rbdIntegralConfig));
    integralCfg.forwardFactors = forwardFactors;
    integralCfg.numForward = 2U;
    integralCfg.convolvedFactors = convolvedFactors;
    integralCfg.numConvolved = 1U;
    integralCfg.ageOffsets = ageOffsets;
    integralCfg.ageFracs = ageFracs;
    integralCfg.numTimes = numTimes;
    integralCfg.deltaT = deltaT;
    integralCfg.flags = RBD_INTEGRAL_FLAG_EQUIVALENT_AGE;

    /* Compute integral directly into output array */
    res = rbdIntegral(&integralCfg, output);

    /* Free temporary buffers */
    free(primaryFailureDensity);
    free(ageOffsets);
    free(ageFracs);

    if (res != 0) {
        return -1;
    }

    /* Finalize in-place: output = cap(R_pri + integral) */
    sumData.r1 = &reliabilities[0U];
    sumData.r2 = output;
    sumData.output = output;
    sumData.numTimes = numTimes;

    return rbdReliabilitySumWorker(&sumData);
}
