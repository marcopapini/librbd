/*
 *  Component: integral.h
 *  Compute integral for RBD management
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

#ifndef INTEGRAL_H_
#define INTEGRAL_H_


#include "compiler/compiler.h"

#include <stddef.h>
#include <float.h>


/* Integration flags */
#define RBD_INTEGRAL_FLAG_NONE                  0x00U   /* Default behavior */
#define RBD_INTEGRAL_FLAG_CONVOLVED_REVERSED    0x01U   /* Convolved arrays are reversed */
#define RBD_INTEGRAL_FLAG_SLICE_LOCAL           0x02U   /* Forward and output arrays are slice-local (only for K == 0) */
#define RBD_INTEGRAL_FLAG_EQUIVALENT_AGE        0x04U   /* Convolved factor uses equivalent-age offsets */

#define RBD_INTEGRAL_KAHAN_BLOCK                16U     /* Size of each Blocked Kahan */


/**
 * Configuration of a trapezoidal numerical integral:
 * - When RBD_INTEGRAL_FLAG_EQUIVALENT_AGE flag is not set
 *   I(t) = \int_{0}^{t} (\prod_{i=0}^{M-1} f_i(\tau)) \cdot (\prod_{j=0}^{K-1} h_j(t - \tau)) d\tau
 * - When RBD_INTEGRAL_FLAG_EQUIVALENT_AGE flag is set
 *   I(t) = \int_{0}^{t} (\prod_{i=0}^{M-1} f_i(\tau)) \cdot h_0((t - \tau) + u(\tau) + \epsilon(\tau)) d\tau
 */
struct rbdIntegralConfig
{
    const double * const *forwardFactors;   /* Array of M pointers to tau-dependent curves */
    unsigned int numForward;                /* Number of forward factors (M) */
    const double * const *convolvedFactors; /* Array of K pointers to (t - tau)-dependent curves */
    unsigned int numConvolved;              /* Number of convolved factors (K) */
    const unsigned int *ageOffsets;         /* Array of integer equivalent-age offsets u(tau) */
    const double *ageFracs;                 /* Array of fractional interpolation weights eps(tau) in [0, 1] */
    unsigned int numTimes;                  /* Total number of time instants (T) */
    double deltaT;                          /* Time difference between two consecutive time instants */
    unsigned int flags;                     /* Bitmask of RBD integral flags */
};

/**
 * Reusable scratch workspace for O(T) pre-reduction of multi-factor integrands
 */
struct rbdIntegralWorkspace
{
    double *forwardScratch;                 /* Reduced single forward array, size >= capacity */
    double *reversedScratch;                /* Reduced & reversed single convolved array, size >= capacity */
    unsigned int capacity;                  /* Capacity in number of double elements */
};

/**
 * Thread-safe, read-only prepared configuration produced before SMP execution
 */
struct rbdIntegralPrepared
{
    struct rbdIntegralConfig config;        /* Effective configuration (1+1 reduced if workspace was provided) */
    const double *forwardPtr;               /* Stable pointer slot for reduced forwardScratch */
    const double *convolvedPtr;             /* Stable pointer slot for reduced reversedScratch */
};

/**
 * Architecture-independent scalar (1d) compensated carry register
 * Used across sequential DBDD chunks and for 2-pass SMP parallel prefix-scan
 */
struct rbdIntegralCarry
{
    double sum;                             /* Accumulated compensated carry sum (unscaled) */
    double c;                               /* Kahan compensation error term */
};

/**
 * Data used during SMP RBD Integral computation
 */
struct rbdIntegralData
{
    unsigned int batchIdx;                  /* Index of work batch */
    const struct rbdIntegralConfig *config; /* Read-only integral configuration */
    struct rbdIntegralCarry carry;          /* Pass 1 block total (out) / Pass 2 prefix offset (in) */
    unsigned int rangeStart;                /* Left-most (included) time instant of this batch */
    unsigned int rangeEnd;                  /* Right-most (excluded) time instant of this batch */
    double *output;                         /* Output buffer (global length numTimes, or slice-local if SLICE_LOCAL is set) */
};


/**
 * rbdIntegralValidateConfig
 *
 * Validate common invariants of an RBD integral configuration
 *
 * Input:
 *      const struct rbdIntegralConfig *config
 *
 * Output:
 *      None
 *
 * Description:
 *  This function validates common invariants of an RBD integral configuration
 *
 * Parameters:
 *      config: RBD integral configuration
 *
 * Return (int):
 *  0 if the provided RBD integral configuration is valid, -1 otherwise
 */
static inline ALWAYS_INLINE int rbdIntegralValidateConfig(const struct rbdIntegralConfig *config)
{
    if (!(config->deltaT > 0.0)) {
        return -1;
    }
    if ((config->flags & RBD_INTEGRAL_FLAG_EQUIVALENT_AGE) != 0U) {
        if ((config->numConvolved != 1U) ||
            ((config->flags & (RBD_INTEGRAL_FLAG_CONVOLVED_REVERSED | RBD_INTEGRAL_FLAG_SLICE_LOCAL)) != 0U)) {
            return -1;
        }
    }
    return 0;
}


/* Platform-independent functions */
int rbdIntegralWorkspaceInit(struct rbdIntegralWorkspace *ws, unsigned int capacity);
void rbdIntegralWorkspaceFree(struct rbdIntegralWorkspace *ws);
int rbdIntegralComputeSmpRange(unsigned int numTimes, unsigned int numConvolved, unsigned int batchIdx, unsigned int numCores, unsigned int *rangeStart, unsigned int *rangeEnd);
void rbdIntegralCarryInit(struct rbdIntegralCarry *carry);
void rbdIntegralCarryMerge(struct rbdIntegralCarry *dst, const struct rbdIntegralCarry *src);
double rbdIntegralCarryFinalize(const struct rbdIntegralCarry *carry);
int rbdIntegralWorker(void *arg);
int rbdIntegralOffsetWorker(void *arg);
int rbdIntegral(const struct rbdIntegralConfig *config, double *output);
int rbdIntegralComputeEquivalentAge(const double *sourceCurve, unsigned int numTimes, const double *targetCurve,
                unsigned int numTimesTarget, unsigned int *ageOffsets, double *ageFracs);

/* Platform-generic and platform-specific functions */
int rbdIntegralPrepare(const struct rbdIntegralConfig *srcConfig, struct rbdIntegralWorkspace *ws, struct rbdIntegralPrepared *prepared);
int rbdIntegralRange(struct rbdIntegralData *data);
int rbdIntegralApplyOffset(const struct rbdIntegralData *data);
int rbdIntegralFft(const struct rbdIntegralData *data);

/* Platform-generic functions */
int rbdIntegralPrepareS1dNoarch(const struct rbdIntegralConfig *srcConfig, struct rbdIntegralWorkspace *ws, struct rbdIntegralPrepared *prepared);
int rbdIntegralRangeS1dNoarch(struct rbdIntegralData *data);
int rbdIntegralApplyOffsetS1dNoarch(const struct rbdIntegralData *data);
int rbdIntegralFftS1dNoarch(const struct rbdIntegralData *data);


#endif /* INTEGRAL_H_ */
