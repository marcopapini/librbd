/*
 *  Component: pdep.c
 *  Probabilistic and Functional Dependency (P-DEP / F-DEP) RBD management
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

#include "pdep.h"

#include "reliability.h"


/**
 * rbdFdep
 *
 * Compute reliability of a Functional Dependency (F-DEP) RBD system
 *
 * Input:
 *      double *reliabilities
 *      unsigned char numComponents
 *      unsigned int numTimes
 *
 * Output:
 *      double *output
 *
 * Description:
 *  This function computes the reliabilities over time of a Functional Dependency (F-DEP) RBD system
 *
 * Parameters:
 *      reliabilities: this matrix contains the input reliabilities of all components
 *                      at the provided time instants. The matrix shall be provided as
 *                      a NxT one, where N is the number of components of F-DEP RBD
 *                      system and T is the number of time instants. The first component
 *                      identifies the trigger, the second one is the dependent
 *      output: this array contains the reliabilities of F-DEP RBD system computed at
 *                      the provided time instants
 *      numComponents: number of components in F-DEP RBD system (N). The number of
 *                      components in a F-DEP RBD block must be equal to 2
 *      numTimes: number of time instants over which F-DEP RBD shall be computed (T)
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
EXTERN int rbdFdep(double *reliabilities, double *output, unsigned char numComponents, unsigned int numTimes)
{
    return rbdPdep(reliabilities, output, numComponents, numTimes, 1.0);
}

/**
 * rbdPdep
 *
 * Compute reliability of a Probabilistic Dependency (P-DEP) RBD system
 *
 * Input:
 *      double *reliabilities
 *      unsigned char numComponents
 *      unsigned int numTimes
 *      double prob
 *
 * Output:
 *      double *output
 *
 * Description:
 *  This function computes the reliabilities over time of a Probabilistic Dependency (P-DEP) RBD system
 *
 * Parameters:
 *      reliabilities: this matrix contains the input reliabilities of all components
 *                      at the provided time instants. The matrix shall be provided as
 *                      a NxT one, where N is the number of components of P-DEP RBD
 *                      system and T is the number of time instants. The first component
 *                      identifies the trigger, the second one is the dependent
 *      output: this array contains the reliabilities of P-DEP RBD system computed at
 *                      the provided time instants
 *      numComponents: number of components in P-DEP RBD system (N). The number of
 *                      components in a P-DEP RBD block must be equal to 2
 *      numTimes: number of time instants over which P-DEP RBD shall be computed (T)
 *      prob: failure propagation probability in [0.0, 1.0]
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
EXTERN int rbdPdep(double *reliabilities, double *output, unsigned char numComponents, unsigned int numTimes, double prob)
{
    int res;
    double *rTrigger;
    double *rDep;
    double *tmp;
    struct rbdUnreliabilityData unrelData;
    struct rbdReliabilityScaleData scaleData;
    struct rbdReliabilityData mulData;

    /* Validate input parameters */
    if ((numComponents != RBD_PDEP_COMPONENTS) || (numTimes > (SIZE_MAX / sizeof(double))) ||
        !((prob >= 0.0) && (prob <= 1.0))) {
        return -1;
    }

    /* Early return if T is equal to 0 */
    if (numTimes == 0U) {
        return 0;
    }

    rTrigger = &reliabilities[0U];
    rDep = &reliabilities[numTimes];

    /* Fast path: prob == 0.0 -> no dependency, output = R_D */
    if (prob == 0.0) {
        RBD_MEMCPY(output, rDep, sizeof(double) * numTimes);
        return 0;
    }

    /* Fast path: prob == 1.0 (F-DEP) -> output = R_T * R_D (zero allocations) */
    if (prob == 1.0) {
        mulData.r1 = rTrigger;
        mulData.r2 = rDep;
        mulData.output = output;
        mulData.numTimes = numTimes;
        return rbdReliabilityMulWorker(&mulData);
    }

    /* Allocate single scratch buffer */
    tmp = (double *)malloc(sizeof(double) * numTimes);
    if (tmp == NULL) {
        return -1;
    }

    /* Step 1: tmp = 1 - R_T */
    unrelData.reliability = rTrigger;
    unrelData.unreliability = tmp;
    unrelData.numTimes = numTimes;
    res = rbdUnreliabilityWorker(&unrelData);

    /* Step 2: output = prob * (1 - R_T) */
    if (res == 0) {
        scaleData.reliability = tmp;
        scaleData.factor = prob;
        scaleData.output = output;
        scaleData.numTimes = numTimes;
        res = rbdReliabilityScaleWorker(&scaleData);
    }

    /* Step 3: tmp = 1 - prob * (1 - R_T) */
    if (res == 0) {
        unrelData.reliability = output;
        unrelData.unreliability = tmp;
        unrelData.numTimes = numTimes;
        res = rbdUnreliabilityWorker(&unrelData);
    }

    /* Step 4: output = R_D * (1 - prob * (1 - R_T)) */
    if (res == 0) {
        mulData.r1 = rDep;
        mulData.r2 = tmp;
        mulData.output = output;
        mulData.numTimes = numTimes;
        res = rbdReliabilityMulWorker(&mulData);
    }

    free(tmp);

    return res;
}
