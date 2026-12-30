/*
 *  Component: hot_standby.c
 *  Hot Stand-by RBD management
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

#include "hot_standby.h"

#include "failure_density.h"
#include "integral.h"
#include "reliability.h"


/**
 * rbdHotStandby
 *
 * Compute reliability of a Hot Stand-by RBD system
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
 *  This function computes the reliabilities over time of a Hot Stand-by RBD system
 *
 * Parameters:
 *      reliabilities: this matrix contains the input reliabilities of all components
 *                      at the provided time instants. The matrix shall be provided as
 *                      a NxT one, where N is the number of components of Hot Stand-by RBD
 *                      system and T is the number of time instants. The first component
 *                      identifies the primary, the second one is the reserve and the third
 *                      one is the switch unit
 *      output: this array contains the reliabilities of Hot Stand-by RBD system computed at
 *                      the provided time instants
 *      numComponents: number of components in Hot Stand-by RBD system (N). The number of
 *                      components in a Hot Stand-by RBD block must be equal to 3
 *      numTimes: number of time instants over which Hot Stand-by RBD shall be computed (T)
 *      deltaT: time difference between two consecutive time instants
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
EXTERN int rbdHotStandby(double *reliabilities, double *output, unsigned char numComponents, unsigned int numTimes, double deltaT)
{
    int res;
    double *primaryFailureDensity;
    const double *forwardFactors[2];
    struct rbdIntegralConfig integralCfg;
    struct rbdReliabilityData relData;

    /* Validate input parameters */
    if ((numComponents != RBD_HOT_STANDBY_COMPONENTS) || !(deltaT > 0.0) ||
        (numTimes > (SIZE_MAX / sizeof(double)))) {
        return -1;
    }

    /* Early return if T is equal to 0 */
    if (numTimes == 0U) {
        return 0;
    }

    /* Allocate array for Primary Failure Density, return -1 in case of allocation failure */
    primaryFailureDensity = (double *)malloc(sizeof(double) * numTimes);
    if (primaryFailureDensity == NULL) {
        return -1;
    }

    /* Compute Failure Density of the Primary component */
    if (rbdFailureDensityWorker(&reliabilities[0U], primaryFailureDensity, numTimes, deltaT) < 0) {
        free(primaryFailureDensity);
        return -1;
    }

    /* Configure forward-only integral: \int_0^t f_pri(\tau) * R_swi(\tau) d\tau */
    forwardFactors[0U] = primaryFailureDensity;
    forwardFactors[1U] = &reliabilities[(size_t)numTimes * 2U];

    RBD_MEMSET(&integralCfg, 0, sizeof(struct rbdIntegralConfig));
    integralCfg.forwardFactors = forwardFactors;
    integralCfg.numForward = 2U;
    integralCfg.convolvedFactors = NULL;
    integralCfg.numConvolved = 0U;
    integralCfg.numTimes = numTimes;
    integralCfg.deltaT = deltaT;
    integralCfg.flags = RBD_INTEGRAL_FLAG_NONE;

    /* Compute integral directly in-place into output array (with SMP + SIMD) */
    res = rbdIntegral(&integralCfg, output);

    /* Free Primary Failure Density array */
    free(primaryFailureDensity);

    if (res != 0) {
        return -1;
    }

    /* Multiply in-place: output = R_sec * integral */
    relData.r1 = &reliabilities[numTimes];
    relData.r2 = output;
    relData.output = output;
    relData.numTimes = numTimes;
    if (rbdReliabilityMulWorker(&relData) < 0) {
        return -1;
    }

    /* Finalize in-place: output = cap(R_pri + R_sec * integral) */
    relData.r1 = &reliabilities[0U];
    relData.r2 = output;
    relData.output = output;
    relData.numTimes = numTimes;

    return rbdReliabilitySumWorker(&relData);
}
