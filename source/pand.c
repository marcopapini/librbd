/*
 *  Component: pand.c
 *  Priority-AND (P-AND) RBD management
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

#include "pand.h"

#include "failure_density.h"
#include "integral.h"
#include "reliability.h"


/**
 * rbdPand
 *
 * Compute reliability of a Priority-AND (P-AND) RBD system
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
 *  This function computes the reliabilities over time of a Priority-AND (P-AND) RBD system.
 *  The system fails if and only if all components fail in the exact order
 *  C_0 < C_1 < ... < C_{N-1}:
 *  - F^{(1)}(t) = 1 - R_0(t)
 *  - F^{(i+1)}(t) = \int_0^t f_i(\tau) * F^{(i)}(\tau) d\tau   for i = 1 .. N - 1
 *  - R_PAND(t) = 1 - F^{(N)}(t)
 *
 * Parameters:
 *      reliabilities: this matrix contains the input reliabilities of all components
 *                      at the provided time instants. The matrix shall be provided as
 *                      a NxT one, where N is the number of components of P-AND RBD
 *                      system and T is the number of time instants, ordered according
 *                      to the failure priority sequence
 *      output: this array contains the reliabilities of P-AND RBD system computed at
 *                      the provided time instants
 *      numComponents: number of components in P-AND RBD system (N)
 *      numTimes: number of time instants over which P-AND RBD shall be computed (T)
 *      deltaT: time difference between two consecutive time instants
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
EXTERN int rbdPand(double *reliabilities, double *output, unsigned char numComponents, unsigned int numTimes, double deltaT)
{
    int res;
    unsigned int idx;
    double *pdf;
    double *tmp;
    double *src;
    double *dst;
    double *swap;
    const double *forwardFactors[2];
    struct rbdIntegralConfig integralCfg;
    struct rbdIntegralData integralData;
    struct rbdUnreliabilityData unrelData;

    /* Validate input parameters */
    if ((numComponents == 0U) || (numTimes > (SIZE_MAX / sizeof(double))) ||
        !(deltaT > 0.0)) {
        return -1;
    }

    /* Early return if T is equal to 0 */
    if (numTimes == 0U) {
        return 0;
    }

    /* Allocate temporary buffers for component PDF and ping-pong unreliability */
    pdf = (double *)malloc(sizeof(double) * numTimes);
    tmp = (double *)malloc(sizeof(double) * numTimes);
    if ((pdf == NULL) || (tmp == NULL)) {
        free(pdf);
        free(tmp);
        return -1;
    }

    /* Choose ping-pong endpoints so that the final unreliability F^{(N)} always lands in tmp */
    if ((numComponents & 1U) == 0U) {
        src = output;
        dst = tmp;
    }
    else {
        src = tmp;
        dst = output;
    }

    /* Initialize F^{(1)}(t) = 1 - R_0(t) into src */
    unrelData.reliability = &reliabilities[0U];
    unrelData.unreliability = src;
    unrelData.numTimes = numTimes;
    if (rbdUnreliabilityWorker(&unrelData) < 0) {
        free(pdf);
        free(tmp);
        return -1;
    }
    res = 0;

    /* Configure forward-only integral (K == 0): \int_0^t f_i(\tau) * F^{(i)}(\tau) d\tau */
    RBD_MEMSET(&integralCfg, 0, sizeof(struct rbdIntegralConfig));
    integralCfg.forwardFactors = forwardFactors;
    integralCfg.numForward = 2U;
    integralCfg.convolvedFactors = NULL;
    integralCfg.numConvolved = 0U;
    integralCfg.numTimes = numTimes;
    integralCfg.deltaT = deltaT;
    integralCfg.flags = RBD_INTEGRAL_FLAG_NONE;

    RBD_MEMSET(&integralData, 0, sizeof(struct rbdIntegralData));
    integralData.batchIdx = 0U;
    integralData.config = &integralCfg;
    integralData.rangeStart = 0U;
    integralData.rangeEnd = numTimes;

    /* Iteratively compute F^{(i+1)}(t) for i = 1 .. N - 1 */
    for (idx = 1U; (res == 0) && (idx < (unsigned int)numComponents); ++idx) {
        /* Compute failure density f_i(t) of current component */
        if (rbdFailureDensityWorker(&reliabilities[(size_t)idx * numTimes], pdf, numTimes, deltaT) < 0) {
            res = -1;
            break;
        }

        /* Reset carry and compute forward-only integral directly via SIMD range worker */
        rbdIntegralCarryInit(&integralData.carry);
        integralData.output = dst;
        forwardFactors[0U] = pdf;
        forwardFactors[1U] = src;
        if (rbdIntegralRange(&integralData) < 0) {
            res = -1;
            break;
        }

        /* Swap ping-pong buffers */
        swap = src;
        src = dst;
        dst = swap;
    }

    /* Convert final unreliability F^{(N)}(t) in tmp to reliability R_PAND(t) = 1 - F^{(N)}(t) in output */
    if (res == 0) {
        unrelData.reliability = tmp;
        unrelData.unreliability = output;
        unrelData.numTimes = numTimes;
        res = rbdUnreliabilityWorker(&unrelData);
    }

    free(pdf);
    free(tmp);

    return res;
}
