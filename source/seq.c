/*
 *  Component: seq.c
 *  Sequence Enforcing (SEQ) RBD management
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

#include "seq.h"

#include "failure_density.h"
#include "integral.h"
#include "reliability.h"


/**
 * rbdSeq
 *
 * Compute reliability of a Sequence Enforcing (SEQ) RBD system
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
 *  This function computes the reliabilities over time of a Sequence Enforcing (SEQ) RBD system,
 *  where components activate and can fail strictly in sequence C_0, C_1, ..., C_{N-1}:
 *  - R^{(1)}(t) = R_0(t)
 *  - R^{(i+1)}(t) = R^{(i)}(t) + \int_0^t f^{(i)}(\tau) * R_i(t - \tau) d\tau   for i = 1 .. N - 1
 *
 * Parameters:
 *      reliabilities: this matrix contains the input reliabilities of all components
 *                      at the provided time instants. The matrix shall be provided as
 *                      a NxT one, where N is the number of components of SEQ RBD
 *                      system and T is the number of time instants, ordered according
 *                      to the activation sequence
 *      output: this array contains the reliabilities of SEQ RBD system computed at
 *                      the provided time instants
 *      numComponents: number of components in SEQ RBD system (N)
 *      numTimes: number of time instants over which SEQ RBD shall be computed (T)
 *      deltaT: time difference between two consecutive time instants
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
EXTERN int rbdSeq(double *reliabilities, double *output, unsigned char numComponents, unsigned int numTimes, double deltaT)
{
    int res;
    unsigned int idx;
    double *pdf;
    double *conv;
    const double *forwardFactors[1];
    const double *convolvedFactors[1];
    struct rbdIntegralConfig integralCfg;
    struct rbdReliabilityData sumData;

    /* Validate input parameters */
    if ((numComponents == 0U) || !(deltaT > 0.0) || (numTimes > (SIZE_MAX / sizeof(double)))) {
        return -1;
    }

    /* Early return if T is equal to 0 */
    if (numTimes == 0U) {
        return 0;
    }

    /* Initialize R^{(1)}(t) = R_0(t) */
    RBD_MEMCPY(output, &reliabilities[0U], sizeof(double) * numTimes);
    if (numComponents == 1U) {
        return 0;
    }

    /* Allocate temporary buffers for stage PDF and convolution integral */
    pdf = (double *)malloc(sizeof(double) * numTimes);
    conv = (double *)malloc(sizeof(double) * numTimes);
    if ((pdf == NULL) || (conv == NULL)) {
        free(pdf);
        free(conv);
        return -1;
    }

    /* Configure convolved integral (M == 1, K == 1): \int_0^t f^{(i)}(\tau) * R_i(t - \tau) d\tau */
    RBD_MEMSET(&integralCfg, 0, sizeof(struct rbdIntegralConfig));
    integralCfg.forwardFactors = forwardFactors;
    integralCfg.numForward = 1U;
    integralCfg.convolvedFactors = convolvedFactors;
    integralCfg.numConvolved = 1U;
    integralCfg.numTimes = numTimes;
    integralCfg.deltaT = deltaT;
    integralCfg.flags = RBD_INTEGRAL_FLAG_NONE;

    /* Configure in-place reliability sum: output = cap(output + conv) */
    sumData.r1 = output;
    sumData.r2 = conv;
    sumData.output = output;
    sumData.numTimes = numTimes;

    /* Iteratively convolve each subsequent stage C_1 .. C_{N-1} */
    res = 0;
    for (idx = 1U; idx < (unsigned int)numComponents; ++idx) {
        /* Compute failure density f^{(i)}(t) of current cumulative stage */
        if (rbdFailureDensityWorker(output, pdf, numTimes, deltaT) < 0) {
            res = -1;
            break;
        }

        forwardFactors[0U] = pdf;
        convolvedFactors[0U] = &reliabilities[(size_t)idx * numTimes];

        /* Compute convolution integral into conv (uses FFT SIMD automatically when beneficial) */
        if (rbdIntegral(&integralCfg, conv) < 0) {
            res = -1;
            break;
        }

        /* Accumulate R^{(i+1)}(t) = cap(R^{(i)}(t) + conv(t)) */
        if (rbdReliabilitySumWorker(&sumData) < 0) {
            res = -1;
            break;
        }
    }

    free(pdf);
    free(conv);

    return res;
}
