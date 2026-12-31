/*
 *  Component: load_sharing.c
 *  Load Sharing (LSH) RBD management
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

#include "load_sharing.h"

#include "failure_density.h"
#include "integral.h"
#include "reliability.h"


/**
 * rbdLoadSharingGeneric
 *
 * Compute reliability of a generic 2-component Load Sharing (LSH) RBD system
 *
 * Input:
 *      double *reliabilities
 *      unsigned char numComponents
 *      unsigned int numTimes
 *      double *singleRelA
 *      unsigned int numTimesSingleA
 *      double *singleRelB
 *      unsigned int numTimesSingleB
 *      double deltaT
 *
 * Output:
 *      double *output
 *
 * Description:
 *  This function computes the reliabilities over time of a generic 2-component Load Sharing
 *  RBD system under the Cumulative Exposure Model:
 *  - R_{LSH}(t) = R_A^{(2)}(t) * R_B^{(2)}(t)
 *                 + \int_0^t f_A^{(2)}(\tau) * R_B^{(1)}(t - \tau + u_B(\tau)) d\tau
 *                 + \int_0^t f_B^{(2)}(\tau) * R_A^{(1)}(t - \tau + u_A(\tau)) d\tau
 *
 * Parameters:
 *      reliabilities: 2xT matrix of shared-load reliability curves (row 0 = A, row 1 = B)
 *      output: array of length T filled with computed Load Sharing RBD reliabilities
 *      numComponents: number of components in Load Sharing RBD system (N). Must be equal to 2
 *      numTimes: number of time instants over which Load Sharing RBD shall be computed (T)
 *      singleRelA: reliability curve of component A under full load R_A^{(1)}
 *      numTimesSingleA: length of singleRelA (\tilde{T}_A >= T)
 *      singleRelB: reliability curve of component B under full load R_B^{(1)}
 *      numTimesSingleB: length of singleRelB (\tilde{T}_B >= T)
 *      deltaT: time difference between two consecutive time instants
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
EXTERN int rbdLoadSharingGeneric(double *reliabilities, double *output, unsigned char numComponents, unsigned int numTimes,
        double *singleRelA, unsigned int numTimesSingleA, double *singleRelB, unsigned int numTimesSingleB, double deltaT)
{
    int res;
    double *pdf;
    double *tmp;
    unsigned int *ageOffsets;
    double *ageFracs;
    const double *forwardFactors[1];
    const double *convolvedFactors[1];
    struct rbdIntegralConfig integralCfg;
    struct rbdReliabilityData relData;

    /* Validate input parameters */
    if ((numComponents != RBD_LOAD_SHARING_COMPONENTS) || !(deltaT > 0.0) ||
        (numTimesSingleA < numTimes) || (numTimesSingleB < numTimes) ||
        (numTimes > (SIZE_MAX / sizeof(double)))) {
        return -1;
    }

    /* Early return if T is equal to 0 */
    if (numTimes == 0U) {
        return 0;
    }

    /* Allocate temporary buffers */
    pdf = (double *)malloc(sizeof(double) * numTimes);
    tmp = (double *)malloc(sizeof(double) * numTimes);
    ageOffsets = (unsigned int *)malloc(sizeof(unsigned int) * numTimes);
    ageFracs = (double *)malloc(sizeof(double) * numTimes);
    if ((pdf == NULL) || (tmp == NULL) || (ageOffsets == NULL) || (ageFracs == NULL)) {
        free(pdf);
        free(tmp);
        free(ageOffsets);
        free(ageFracs);
        return -1;
    }

    /* Validate component A equivalent-age mapping upfront (fast-fail before heavy integrals) */
    if (rbdIntegralComputeEquivalentAge(&reliabilities[0U], numTimes,
                                        singleRelA, numTimesSingleA, ageOffsets, ageFracs) < 0) {
        free(pdf);
        free(tmp);
        free(ageOffsets);
        free(ageFracs);
        return -1;
    }

    /* Validate and compute component B equivalent-age mapping (used first in Integral 1) */
    if (rbdIntegralComputeEquivalentAge(&reliabilities[numTimes], numTimes,
                                        singleRelB, numTimesSingleB, ageOffsets, ageFracs) < 0) {
        free(pdf);
        free(tmp);
        free(ageOffsets);
        free(ageFracs);
        return -1;
    }

    /* Common integral configuration (M == 1, K == 1, EQUIVALENT_AGE) */
    RBD_MEMSET(&integralCfg, 0, sizeof(struct rbdIntegralConfig));
    integralCfg.forwardFactors = forwardFactors;
    integralCfg.numForward = 1U;
    integralCfg.convolvedFactors = convolvedFactors;
    integralCfg.numConvolved = 1U;
    integralCfg.ageOffsets = ageOffsets;
    integralCfg.ageFracs = ageFracs;
    integralCfg.numTimes = numTimes;
    integralCfg.deltaT = deltaT;
    integralCfg.flags = RBD_INTEGRAL_FLAG_EQUIVALENT_AGE;

    /* Integral 1: A fails first at tau, B survives under full load -> output */
    if (rbdFailureDensityWorker(&reliabilities[0U], pdf, numTimes, deltaT) < 0) {
        free(pdf);
        free(tmp);
        free(ageOffsets);
        free(ageFracs);
        return -1;
    }
    forwardFactors[0U] = pdf;
    convolvedFactors[0U] = singleRelB;
    res = rbdIntegral(&integralCfg, output);
    if (res != 0) {
        free(pdf);
        free(tmp);
        free(ageOffsets);
        free(ageFracs);
        return -1;
    }

    /* Integral 2: B fails first at tau, A survives under full load -> tmp */
    if (rbdIntegralComputeEquivalentAge(&reliabilities[0U], numTimes,
                                        singleRelA, numTimesSingleA, ageOffsets, ageFracs) < 0) {
        free(pdf);
        free(tmp);
        free(ageOffsets);
        free(ageFracs);
        return -1;
    }
    if (rbdFailureDensityWorker(&reliabilities[numTimes], pdf, numTimes, deltaT) < 0) {
        free(pdf);
        free(tmp);
        free(ageOffsets);
        free(ageFracs);
        return -1;
    }
    forwardFactors[0U] = pdf;
    convolvedFactors[0U] = singleRelA;
    res = rbdIntegral(&integralCfg, tmp);

    /* Free buffers no longer needed */
    free(pdf);
    free(ageOffsets);
    free(ageFracs);

    if (res != 0) {
        free(tmp);
        return -1;
    }

    /* Accumulate both integrals in-place: output = cap(integral1 + integral2) */
    relData.r1 = output;
    relData.r2 = tmp;
    relData.output = output;
    relData.numTimes = numTimes;
    if (rbdReliabilitySumWorker(&relData) < 0) {
        free(tmp);
        return -1;
    }

    /* Reuse tmp to compute no-failure term: tmp = R_A^{(2)} * R_B^{(2)} */
    relData.r1 = &reliabilities[0U];
    relData.r2 = &reliabilities[numTimes];
    relData.output = tmp;
    relData.numTimes = numTimes;
    if (rbdReliabilityMulWorker(&relData) < 0) {
        free(tmp);
        return -1;
    }

    /* Finalize in-place: output = cap(R_A^{(2)} * R_B^{(2)} + integral1 + integral2) */
    relData.r1 = tmp;
    relData.r2 = output;
    relData.output = output;
    relData.numTimes = numTimes;
    res = rbdReliabilitySumWorker(&relData);

    free(tmp);
    return res;
}

/**
 * rbdLoadSharingIdentical
 *
 * Compute reliability of an identical 2-component Load Sharing (LSH) RBD system
 *
 * Input:
 *      double *reliabilities
 *      unsigned char numComponents
 *      unsigned int numTimes
 *      double *singleRel
 *      unsigned int numTimesSingle
 *      double deltaT
 *
 * Output:
 *      double *output
 *
 * Description:
 *  This function computes the reliabilities over time of an identical 2-component Load Sharing
 *  RBD system under the Cumulative Exposure Model:
 *  - R_{LSH}(t) = (R^{(2)}(t))^2 + 2 * \int_0^t f^{(2)}(\tau) * R^{(1)}(t - \tau + u(\tau)) d\tau
 *
 * Parameters:
 *      reliabilities: array of length T containing the shared-load reliability curve R^{(2)}
 *      output: array of length T filled with computed Load Sharing RBD reliabilities
 *      numComponents: number of components in Load Sharing RBD system (N). Must be equal to 2
 *      numTimes: number of time instants over which Load Sharing RBD shall be computed (T)
 *      singleRel: reliability curve under full (single-component) load R^{(1)}
 *      numTimesSingle: length of singleRel (\tilde{T} >= T)
 *      deltaT: time difference between two consecutive time instants
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
EXTERN int rbdLoadSharingIdentical(double *reliabilities, double *output, unsigned char numComponents, unsigned int numTimes,
        double *singleRel, unsigned int numTimesSingle, double deltaT)
{
    int res;
    double *pdf;
    unsigned int *ageOffsets;
    double *ageFracs;
    const double *forwardFactors[1];
    const double *convolvedFactors[1];
    struct rbdIntegralConfig integralCfg;
    struct rbdReliabilityData relData;

    /* Validate input parameters */
    if ((numComponents != RBD_LOAD_SHARING_COMPONENTS) || !(deltaT > 0.0) ||
        (numTimesSingle < numTimes) || (numTimes > (SIZE_MAX / sizeof(double)))) {
        return -1;
    }

    /* Early return if T is equal to 0 */
    if (numTimes == 0U) {
        return 0;
    }

    /* Allocate temporary buffers */
    pdf = (double *)malloc(sizeof(double) * numTimes);
    ageOffsets = (unsigned int *)malloc(sizeof(unsigned int) * numTimes);
    ageFracs = (double *)malloc(sizeof(double) * numTimes);
    if ((pdf == NULL) || (ageOffsets == NULL) || (ageFracs == NULL)) {
        free(pdf);
        free(ageOffsets);
        free(ageFracs);
        return -1;
    }

    /* Validate and compute equivalent-age mapping offline */
    if (rbdIntegralComputeEquivalentAge(reliabilities, numTimes,
                                        singleRel, numTimesSingle, ageOffsets, ageFracs) < 0) {
        free(pdf);
        free(ageOffsets);
        free(ageFracs);
        return -1;
    }

    /* Compute Failure Density f^{(2)}(t) */
    if (rbdFailureDensityWorker(reliabilities, pdf, numTimes, deltaT) < 0) {
        free(pdf);
        free(ageOffsets);
        free(ageFracs);
        return -1;
    }

    /* Compute 2 * \int_0^t f^{(2)}(\tau) * R^{(1)}(t - \tau + u(\tau)) d\tau directly via 2.0 * deltaT */
    forwardFactors[0U] = pdf;
    convolvedFactors[0U] = singleRel;

    RBD_MEMSET(&integralCfg, 0, sizeof(struct rbdIntegralConfig));
    integralCfg.forwardFactors = forwardFactors;
    integralCfg.numForward = 1U;
    integralCfg.convolvedFactors = convolvedFactors;
    integralCfg.numConvolved = 1U;
    integralCfg.ageOffsets = ageOffsets;
    integralCfg.ageFracs = ageFracs;
    integralCfg.numTimes = numTimes;
    integralCfg.deltaT = 2.0 * deltaT;
    integralCfg.flags = RBD_INTEGRAL_FLAG_EQUIVALENT_AGE;

    res = rbdIntegral(&integralCfg, output);

    free(ageOffsets);
    free(ageFracs);

    if (res != 0) {
        free(pdf);
        return -1;
    }

    /* Reuse pdf buffer to compute (R^{(2)})^2 */
    relData.r1 = reliabilities;
    relData.r2 = reliabilities;
    relData.output = pdf;
    relData.numTimes = numTimes;
    if (rbdReliabilityMulWorker(&relData) < 0) {
        free(pdf);
        return -1;
    }

    /* Finalize in-place: output = cap((R^{(2)})^2 + 2 * integral) */
    relData.r1 = pdf;
    relData.r2 = output;
    relData.output = output;
    relData.numTimes = numTimes;
    res = rbdReliabilitySumWorker(&relData);

    free(pdf);
    return res;
}
