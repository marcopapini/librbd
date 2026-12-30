/*
 *  Component: integral_noarch.c
 *  Compute integral for RBD management - Platform-independent implementation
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

#include "../integral.h"
#include "../fft.h"


/* Internal scalar (1-double) Kahan accumulator aliases the scalar carry register */
typedef struct rbdIntegralCarry rbdIntegralKahanAccS1d;


static int rbdIntegralReduceForwardS1d(const double * const *factors, unsigned int numFactors, unsigned int numTimes, double *output);
static int rbdIntegralPrepareReversedS1d(const double * const *factors, unsigned int numFactors, unsigned int numTimes, unsigned char alreadyReversed, double *output);
static double rbdIntegralStepS1d(const struct rbdIntegralConfig *config, unsigned int time);
static double rbdIntegralStepAgeS1d(const struct rbdIntegralConfig *config, unsigned int time);


/**
 * rbdIntegralKahanInitS1d
 *
 * Initialize internal Kahan summation accumulator
 *
 * Input:
 *      None
 *
 * Output:
 *      rbdIntegralKahanAccS1d *acc
 *
 * Description:
 *  This function initializes the internal Kahan summation accumulator
 *
 * Parameters:
 *      acc: Kahan summation accumulator to be initialized
 */
static inline ALWAYS_INLINE void rbdIntegralKahanInitS1d(rbdIntegralKahanAccS1d *acc)
{
    /* Initialize the Kahan summation accumulator */
    acc->sum = 0.0;
    acc->c = 0.0;
}

/**
 * rbdIntegralKahanAddS1d
 *
 * Accumulate a value using Kahan's method
 *
 * Input:
 *      rbdIntegralKahanAccS1d *acc
 *      double val
 *
 * Output:
 *      rbdIntegralKahanAccS1d *acc
 *
 * Description:
 *  This function accumulates a value using Kahan's method
 *
 * Parameters:
 *      acc: Kahan summation accumulator
 *      val: value to be added
 */
static inline ALWAYS_INLINE void rbdIntegralKahanAddS1d(rbdIntegralKahanAccS1d *acc, double val)
{
    double y;
    double tSum;

    /* Accumulate the value using Kahan's method */
    y = val - acc->c;
    tSum = acc->sum + y;
    acc->c = (tSum - acc->sum) - y;
    acc->sum = tSum;
}

/**
 * rbdIntegralKahanFinalizeS1d
 *
 * Finalize the compensated accumulated sum using Kahan's method
 *
 * Input:
 *      const rbdIntegralKahanAccS1d *acc
 *
 * Output:
 *      None
 *
 * Description:
 *  This function finalizes the computation of the compensated accumulated sum
 *
 * Parameters:
 *      acc: Kahan summation accumulator
 *
 * Return (double):
 *  The compensated accumulated sum
 */
static inline ALWAYS_INLINE double rbdIntegralKahanFinalizeS1d(const rbdIntegralKahanAccS1d *acc)
{
    /* Return the accumulated sum compensated using Kahan's method */
    return acc->sum - acc->c;
}

/**
 * rbdIntegralKahanPeekAddS1d
 *
 * Add a value to a Kahan accumulator without mutating it
 *
 * Input:
 *      const rbdIntegralKahanAccS1d *acc
 *      double val
 *
 * Output:
 *      None
 *
 * Description:
 *  This function adds a value to a Kahan accumulator using Kahan's method
 *  without updating the accumulator
 *
 * Parameters:
 *      acc: Kahan summation accumulator
 *      val: value to be added
 *
 * Return (double):
 *  The compensated accumulated sum
 */
static inline ALWAYS_INLINE double rbdIntegralKahanPeekAddS1d(const rbdIntegralKahanAccS1d *acc, double val)
{
    rbdIntegralKahanAccS1d tmp;

    /* Create a copy of the Kahan summation accumulator */
    tmp = *acc;
    /* Add the value to the temporary Kahan accumulator and finalize the result */
    rbdIntegralKahanAddS1d(&tmp, val);
    return rbdIntegralKahanFinalizeS1d(&tmp);
}

/**
 * rbdIntegralKahanMergeS1d
 *
 * Merge two Kahan accumulators preserving compensated precision
 *
 * Input:
 *      rbdIntegralKahanAccS1d *dst
 *      const rbdIntegralKahanAccS1d *src
 *
 * Output:
 *      rbdIntegralKahanAccS1d *dst
 *
 * Description:
 *  This function merges the source Kahan accumulator into the
 *  destination Kahan accumulator preserving compensated precision
 *
 * Parameters:
 *      dst: destination Kahan accumulator
 *      src: source Kahan accumulator
 */
static inline ALWAYS_INLINE void rbdIntegralKahanMergeS1d(
        rbdIntegralKahanAccS1d *dst,
        const rbdIntegralKahanAccS1d *src)
{
    /* Merge the source Kahan accumulator into the destination accumulator */
    rbdIntegralKahanAddS1d(dst, src->sum);
    rbdIntegralKahanAddS1d(dst, -src->c);
}

/**
 * rbdIntegralEvalForwardS1d
 *
 * Evaluate product of forward factors at the current time instant
 *
 * Input:
 *      const struct rbdIntegralConfig *config
 *      unsigned int time
 *
 * Output:
 *      None
 *
 * Description:
 *  This function evaluates the product of M forward factors included in the provided
 *  RBD integral configuration at the provided current time instant
 *
 * Parameters:
 *      config: RBD integral configuration
 *      time: current time instant
 *
 * Return (double):
 *  The product of forward factors at the current time instant
 */
static inline ALWAYS_INLINE double rbdIntegralEvalForwardS1d(
        const struct rbdIntegralConfig *config,
        unsigned int time)
{
    double prod;
    unsigned int idx;

    /* The product of M forward factors is 1 when M is 0 */
    if (config->numForward == 0U) {
        return 1.0;
    }

    /* Perform the product of the M forward factors */
    prod = config->forwardFactors[0][time];
    for (idx = 1U; idx < config->numForward; ++idx) {
        prod *= config->forwardFactors[idx][time];
    }

    return prod;
}

/**
 * rbdIntegralEvalConvolvedS1d
 *
 * Evaluate product of convolved factors at the current shifted time instant (time - tau)
 *
 * Input:
 *      const struct rbdIntegralConfig *config
 *      unsigned int time
 *      unsigned int tau
 *
 * Output:
 *      None
 *
 * Description:
 *  This function evaluates the product of K convolved factors included in the provided
 *  RBD integral configuration at the provided current shifted time instant (time - tau)
 *
 * Parameters:
 *      config: RBD integral configuration
 *      time: current time instant
 *      tau: current shift time instant
 *
 * Return (double):
 *  The product of convolved factors at the current shifted time instant
 */
static inline ALWAYS_INLINE double rbdIntegralEvalConvolvedS1d(
        const struct rbdIntegralConfig *config,
        unsigned int time,
        unsigned int tau)
{
    double prod;
    unsigned int idx;
    unsigned int cIdx;

    /* The product of K convolved factors is 1 when K is 0 */
    if (config->numConvolved == 0U) {
        return 1.0;
    }

    /* Compute the index of the shifted time instant */
    cIdx = ((config->flags & RBD_INTEGRAL_FLAG_CONVOLVED_REVERSED) != 0U)
         ? ((config->numTimes - 1U - time) + tau)
         : (time - tau);

    /* Perform the product of the K convolved factors */
    prod = config->convolvedFactors[0][cIdx];
    for (idx = 1U; idx < config->numConvolved; ++idx) {
        prod *= config->convolvedFactors[idx][cIdx];
    }

    return prod;
}


#if defined(ARCH_UNKNOWN) || (CPU_ENABLE_SIMD == 0)
/**
 * rbdIntegralPrepare
 *
 * Prepare RBD Integral configuration
 *
 * Input:
 *      const struct rbdIntegralConfig *srcConfig
 *      struct rbdIntegralWorkspace *ws
 *
 * Output:
 *      struct rbdIntegralPrepared *prepared
 *
 * Description:
 *  This function implements the preparation of the RBD Integral.
 *  It is responsible to prepare a thread-safe read-only integral
 *  configuration before SMP execution
 *
 * Parameters:
 *      srcConfig: the RBD Integral configuration
 *      ws: the RBD Integral workspace
 *      prepared: the prepared thread-safe RBD Integral data structure
 *
 * Return (int):
 *  0 if the thread-safe RBD Integral data structure has been successfully prepared, -1 otherwise
 */
HIDDEN int rbdIntegralPrepare(
        const struct rbdIntegralConfig *srcConfig,
        struct rbdIntegralWorkspace *ws,
        struct rbdIntegralPrepared *prepared)
{
    return rbdIntegralPrepareS1dNoarch(srcConfig, ws, prepared);
}

/**
 * rbdIntegralRange
 *
 * Compute trapezoidal integral over the half-open time range
 * [data->rangeStart, data->rangeEnd)
 *
 * Input:
 *      struct rbdIntegralData *data
 *
 * Output:
 *      struct rbdIntegralData *data
 *
 * Description:
 *  This function dispatches computation of the trapezoidal integral over the half-open
 *  time range [data->rangeStart, data->rangeEnd)
 *
 * Parameters:
 *      data: RBD Integral batch data structure
 *
 * Return (int):
 *  0 in case of successful computation, -1 otherwise
 */
HIDDEN int rbdIntegralRange(struct rbdIntegralData *data)
{
    return rbdIntegralRangeS1dNoarch(data);
}

/**
 * rbdIntegralApplyOffset
 *
 * Add scaled carry prefix offset to an integral range
 *
 * Input:
 *      const struct rbdIntegralData *data
 *
 * Output:
 *      None
 *
 * Description:
 *  This function dispatches Pass 2 of the SMP parallel prefix-scan, adding the
 *  scaled carry prefix offset to every element in [data->rangeStart, data->rangeEnd)
 *
 * Parameters:
 *      data: RBD Integral batch data structure
 *
 * Return (int):
 *  0 in case of successful computation, -1 otherwise
 */
HIDDEN int rbdIntegralApplyOffset(const struct rbdIntegralData *data)
{
    return rbdIntegralApplyOffsetS1dNoarch(data);
}

/**
 * rbdIntegralFft
 *
 * Compute trapezoidal integral through FFT convolution
 *
 * Input:
 *      const struct rbdIntegralData *data
 *
 * Output:
 *      None
 *
 * Description:
 *  This function computes the trapezoidal integral over the full
 *  time range [0, data->config->numTimes) through the FFT convolution
 *
 * Parameters:
 *      data: RBD integral batch data structure
 *
 * Return (int):
 *  0 in case of successful computation, -1 otherwise
 */
HIDDEN int rbdIntegralFft(const struct rbdIntegralData *data)
{
    return rbdIntegralFftS1dNoarch(data);
}
#endif  /* defined(ARCH_UNKNOWN) || (CPU_ENABLE_SIMD == 0) */

/**
 * rbdIntegralCarryInit
 *
 * Initialize scalar carry register
 *
 * Input:
 *      None
 *
 * Output:
 *      struct rbdIntegralCarry *carry
 *
 * Description:
 *  This function initializes the scalar carry register
 *
 * Parameters:
 *      carry: scalar carry register to be initialized
 */
HIDDEN void rbdIntegralCarryInit(struct rbdIntegralCarry *carry)
{
    rbdIntegralKahanInitS1d(carry);
}

/**
 * rbdIntegralCarryMerge
 *
 * Merge two scalar carry registers preserving compensated precision
 *
 * Input:
 *      struct rbdIntegralCarry *dst
 *      const struct rbdIntegralCarry *src
 *
 * Output:
 *      struct rbdIntegralCarry *dst
 *
 * Description:
 *  This function merges the source scalar carry register into the
 *  destination scalar carry register preserving compensated precision
 *
 * Parameters:
 *      dst: destination scalar carry register
 *      src: source scalar carry register
 */
HIDDEN void rbdIntegralCarryMerge(struct rbdIntegralCarry *dst, const struct rbdIntegralCarry *src)
{
    rbdIntegralKahanMergeS1d(dst, src);
}

/**
 * rbdIntegralCarryFinalize
 *
 * Finalize the compensated value stored in a scalar carry register
 *
 * Input:
 *      const struct rbdIntegralCarry *carry
 *
 * Output:
 *      None
 *
 * Description:
 *  This function finalizes the computation of the compensated scalar carry register
 *
 * Parameters:
 *      carry: scalar carry register
 *
 * Return (double):
 *  The compensated accumulated sum
 */
HIDDEN double rbdIntegralCarryFinalize(const struct rbdIntegralCarry *carry)
{
    return rbdIntegralKahanFinalizeS1d(carry);
}

/**
 * rbdIntegralPrepareS1dNoarch
 *
 * Prepare a thread-safe read-only integral configuration before SMP execution
 *
 * Input:
 *      const struct rbdIntegralConfig *srcConfig
 *      struct rbdIntegralWorkspace *ws
 *
 * Output:
 *      struct rbdIntegralPrepared *prepared
 *
 * Description:
 *  For convolved integrals (K > 0) when a workspace with capacity >= numTimes is supplied,
 *  pre-reduces M forward factors (if M > 1) and K convolved factors (if K > 1 or not yet
 *  reversed) into ws once in O(T)
 *
 * Parameters:
 *      srcConfig: source RBD integral configuration
 *      ws: optional reusable scratch workspace
 *      prepared: prepared thread-safe RBD integral data structure
 *
 * Return (int):
 *  0 if the thread-safe integral configuration has been successfully created, -1 otherwise
 */
HIDDEN int rbdIntegralPrepareS1dNoarch(
        const struct rbdIntegralConfig *srcConfig,
        struct rbdIntegralWorkspace *ws,
        struct rbdIntegralPrepared *prepared)
{
    unsigned char alreadyRev;

    /* Validate input parameters */
    if (rbdIntegralValidateConfig(srcConfig) != 0) {
        return -1;
    }

    /* Initialize the thread-safe integral configuration */
    prepared->config = *srcConfig;
    prepared->forwardPtr = NULL;
    prepared->convolvedPtr = NULL;

    /* If K == 0, single-pass O(T) scan is faster without extra scratch round-trips */
    if (srcConfig->numConvolved == 0U) {
        return 0;
    }

    /* Pre-reduce multi-factor or unreversed integrands if a suitable workspace is supplied */
    if ((ws != NULL) && (ws->capacity >= srcConfig->numTimes)) {
        /* Reduce forward multi-factors */
        if ((srcConfig->numForward > 1U) && (ws->forwardScratch != NULL)) {
            if (rbdIntegralReduceForwardS1d(
                    srcConfig->forwardFactors, srcConfig->numForward,
                    srcConfig->numTimes, ws->forwardScratch) == 0) {
                prepared->forwardPtr = ws->forwardScratch;
                prepared->config.forwardFactors = &prepared->forwardPtr;
                prepared->config.numForward = 1U;
            }
        }

        /* Reduce convolved multi-factors or convolved unreversed single-factor */
        if (((srcConfig->flags & RBD_INTEGRAL_FLAG_EQUIVALENT_AGE) == 0U) &&
            ((srcConfig->numConvolved > 1U) ||
             ((srcConfig->flags & RBD_INTEGRAL_FLAG_CONVOLVED_REVERSED) == 0U)) &&
            (ws->reversedScratch != NULL)) {
            alreadyRev = !!(srcConfig->flags & RBD_INTEGRAL_FLAG_CONVOLVED_REVERSED);
            if (rbdIntegralPrepareReversedS1d(
                    srcConfig->convolvedFactors, srcConfig->numConvolved,
                    srcConfig->numTimes, alreadyRev, ws->reversedScratch) == 0) {
                prepared->convolvedPtr = ws->reversedScratch;
                prepared->config.convolvedFactors = &prepared->convolvedPtr;
                prepared->config.numConvolved = 1U;
                prepared->config.flags |= RBD_INTEGRAL_FLAG_CONVOLVED_REVERSED;
            }
        }
    }

    return 0;
}

/**
 * rbdIntegralRangeS1dNoarch
 *
 * Compute trapezoidal integral over the half-open time range
 * [data->rangeStart, data->rangeEnd)
 *
 * Input:
 *      struct rbdIntegralData *data
 *
 * Output:
 *      struct rbdIntegralData *data
 *
 * Description:
 *  This function computes the trapezoidal integral over the half-open
 *  time range [data->rangeStart, data->rangeEnd)
 *
 * Parameters:
 *      data: RBD integral batch data structure
 *
 * Return (int):
 *  0 if the RBD Integral has been successfully computed, -1 otherwise
 */
HIDDEN int rbdIntegralRangeS1dNoarch(struct rbdIntegralData *data)
{
    const struct rbdIntegralConfig *config;
    double *output;
    unsigned int rangeStart;
    unsigned int rangeEnd;
    rbdIntegralKahanAccS1d acc;
    unsigned char isLocal;
    unsigned int idxStart;
    unsigned int idxEnd;
    unsigned int idx;
    double s1dCurr;
    double s1dDelta;

    /* Validate input parameters */
    if ((rbdIntegralValidateConfig(data->config) != 0) ||
        (data->rangeEnd > data->config->numTimes)) {
        return -1;
    }

    config = data->config;
    output = data->output;
    rangeStart = data->rangeStart;
    rangeEnd = data->rangeEnd;

    if (rangeStart >= rangeEnd) {
        return 0;
    }

    isLocal = !!(config->flags & RBD_INTEGRAL_FLAG_SLICE_LOCAL);

    /* Forward-only path (K == 0): O(rangeEnd - rangeStart) scan */
    if (config->numConvolved == 0U) {
        /* Set the accumulator with the carry register */
        acc = data->carry;

        /* Compute left-most and right-most bounds */
        if (isLocal != 0U) {
            idxStart = 0U;
            idxEnd = rangeEnd - rangeStart;
        }
        else {
            idxStart = rangeStart;
            idxEnd = rangeEnd;
        }

        /* Is the left-most bound to be evaluated equal to 0? */
        if (rangeStart == 0U) {
            output[0] = 0.0;
            /* Seed accumulator with left boundary at 0 (trapezoidal weight 0.5) */
            rbdIntegralKahanAddS1d(&acc, 0.5 * rbdIntegralEvalForwardS1d(config, 0U));
            idx = 1U;
        }
        else {
            /* Resume directly from the accumulator */
            idx = idxStart;
        }

        /* Incremental O(rangeEnd - rangeStart) trapezoidal scan */
        for (; idx < idxEnd; ++idx) {
            /* Load f0 */
            s1dCurr = rbdIntegralEvalForwardS1d(config, idx);
            /* Compute trapezoidal delta: 0.5*f0 */
            s1dDelta = 0.5 * s1dCurr;
            /* Compute and store output[idx] */
            output[idx] = rbdIntegralKahanPeekAddS1d(&acc, s1dDelta) * config->deltaT;
            /* Advance running Kahan state by f0 */
            rbdIntegralKahanAddS1d(&acc, s1dCurr);
        }

        /* Store Kahan summation accumulator back to scalar carry register */
        data->carry = acc;

        return 0;
    }

    /* Convolution path (K > 0) requires global indexing [0 .. rangeEnd) */
    if (isLocal != 0U) {
        return -1;
    }

    /* Skip time instant 0 */
    idx = rangeStart;
    if (idx == 0U) {
        output[0] = 0.0;
        idx = 1U;
    }

    /* Is the convolution integral with equivalent age evaluation? */
    if ((config->flags & RBD_INTEGRAL_FLAG_EQUIVALENT_AGE) != 0U) {
        /* Compute the equivalent-age integral */
        for (; idx < rangeEnd; ++idx) {
            output[idx] = rbdIntegralStepAgeS1d(config, idx);
        }
    }
    else {
        /* Compute the convolution integral */
        for (; idx < rangeEnd; ++idx) {
            output[idx] = rbdIntegralStepS1d(config, idx);
        }
    }

    return 0;
}

/**
 * rbdIntegralApplyOffsetS1dNoarch
 *
 * Add scaled carry prefix offset to an integral range
 *
 * Input:
 *      const struct rbdIntegralData *data
 *
 * Output:
 *      None
 *
 * Description:
 *  This function finalizes Pass 2 of the SMP parallel prefix-scan, adding the
 *  scaled carry prefix offset to every element in [data->rangeStart, data->rangeEnd)
 *
 * Parameters:
 *      data: RBD integral batch data structure
 *
 * Return (int):
 *  0 in case of successful computation, -1 otherwise
 */
HIDDEN int rbdIntegralApplyOffsetS1dNoarch(const struct rbdIntegralData *data)
{
    const struct rbdIntegralConfig *config;
    double *output;
    unsigned int rangeStart;
    unsigned int rangeEnd;
    unsigned char isLocal;
    unsigned int idxStart;
    unsigned int idxEnd;
    unsigned int idx;
    double s1dOffset;

    /* Validate input parameters */
    if ((rbdIntegralValidateConfig(data->config) != 0) ||
        (data->rangeEnd > data->config->numTimes)) {
        return -1;
    }

    config = data->config;
    output = data->output;
    rangeStart = data->rangeStart;
    rangeEnd = data->rangeEnd;

    if (rangeStart >= rangeEnd) {
        return 0;
    }

    /* Compute left-most and right-most bounds */
    isLocal = !!(config->flags & RBD_INTEGRAL_FLAG_SLICE_LOCAL);
    if (isLocal != 0U) {
        idxStart = 0U;
        idxEnd = rangeEnd - rangeStart;
    }
    else {
        idxStart = rangeStart;
        idxEnd = rangeEnd;
    }

    /* Finalize and scale scalar prefix carry offset */
    s1dOffset = rbdIntegralKahanFinalizeS1d(&data->carry) * config->deltaT;

    /* Add constant offset to every element in range */
    for (idx = idxStart; idx < idxEnd; ++idx) {
        output[idx] += s1dOffset;
    }

    return 0;
}

/**
 * rbdIntegralFftS1dNoarch
 *
 * Compute trapezoidal integral through FFT convolution
 *
 * Input:
 *      const struct rbdIntegralData *data
 *
 * Output:
 *      None
 *
 * Description:
 *  This function computes the trapezoidal integral over the full time range
 *  [0, data->config->numTimes) through FFT convolution
 *
 * Parameters:
 *      data: RBD integral batch data structure
 *
 * Return (int):
 *  0 in case of successful computation, -1 otherwise
 */
HIDDEN int rbdIntegralFftS1dNoarch(const struct rbdIntegralData *data)
{
    unsigned int numTimes;
    unsigned int numSamples;
    unsigned int ii;
    unsigned int log2NumSamples;
    unsigned char isRev;
    double s1dValF;
    double s1dValG;
    double s1dSumF;
    double s1dSumG;
    double s1dScaleF;
    double s1dScaleG;
    double s1dInvScaleF;
    double s1dInvScaleG;
    double s1dRe;
    double s1dIm;
    double s1dOutScale;
    double s1dTolNorm;
    struct rbdComplexCurve buf;
    struct rbdComplexCurve tw;
    const double *f;
    const double *g;
    double *out;

    buf.re = NULL;
    buf.im = NULL;
    tw.re = NULL;
    tw.im = NULL;

    /* Retrieve parameters from RBD Integral Data */
    numTimes = data->config->numTimes;
    f = (data->config->numForward > 0U) ? data->config->forwardFactors[0U] : NULL;
    g = data->config->convolvedFactors[0U];
    out = data->output;

    /* Check validity of time instants */
    if ((numTimes == 0U) || (numTimes > (1U << 30U))) {
        return -1;
    }
    /* Early return for a single time instant */
    if (numTimes == 1U) {
        out[0U] = 0.0;
        return 0;
    }

    /* Compute the size of complex curves for FFT */
    numSamples = nextPow2((numTimes << 1U) - 1U);
    if ((numSamples == 0U) || ((size_t)numSamples > (SIZE_MAX / sizeof(double)))) {
        return -1;
    }
    log2NumSamples = log2_u32(numSamples);
    buf.len = numSamples;
    tw.len = numSamples;

    /* Pass 1 (read-only): compute L2 norms of F and G using both endpoints + interior [1 .. numTimes - 1) */
    isRev = !!(data->config->flags & RBD_INTEGRAL_FLAG_CONVOLVED_REVERSED);
    if (isRev != 0U) {
        s1dValG = 0.5 * g[numTimes - 1U];
        s1dSumG = (s1dValG * s1dValG) + (g[0U] * g[0U]);
    }
    else {
        s1dValG = 0.5 * g[0U];
        s1dSumG = (s1dValG * s1dValG) + (g[numTimes - 1U] * g[numTimes - 1U]);
    }

    if (f != NULL) {
        s1dValF = 0.5 * f[0U];
        s1dSumF = (s1dValF * s1dValF) + (f[numTimes - 1U] * f[numTimes - 1U]);
        for (ii = 1U; ii < (numTimes - 1U); ++ii) {
            s1dValF = f[ii];
            s1dValG = g[ii];
            s1dSumF += s1dValF * s1dValF;
            s1dSumG += s1dValG * s1dValG;
        }
    }
    else {
        s1dSumF = 0.25 + (double)(numTimes - 1U);
        for (ii = 1U; ii < (numTimes - 1U); ++ii) {
            s1dValG = g[ii];
            s1dSumG += s1dValG * s1dValG;
        }
    }

    /* Trivial zero-factor exit: skips buffer allocation, twiddles, and both FFTs */
    if ((s1dSumF == 0.0) || (s1dSumG == 0.0)) {
        RBD_MEMSET(out, 0, (size_t)numTimes * sizeof(double));
        return 0;
    }

    /* Allocate memory for the complex curve and zero-pad causal tail [numTimes .. numSamples) */
    buf.re = (double *)malloc((size_t)numSamples * sizeof(double));
    buf.im = (double *)malloc((size_t)numSamples * sizeof(double));
    if ((buf.re == NULL) || (buf.im == NULL)) {
        free(buf.re);
        free(buf.im);
        return -1;
    }
    RBD_MEMSET(&buf.re[numTimes], 0, (size_t)(numSamples - numTimes) * sizeof(double));
    RBD_MEMSET(&buf.im[numTimes], 0, (size_t)(numSamples - numTimes) * sizeof(double));

    /* Pass 2: single write to buf with L2-balanced scaling and optional reverse of G */
    s1dScaleF = sqrt(s1dSumF);
    s1dScaleG = sqrt(s1dSumG);
    s1dInvScaleF = 1.0 / s1dScaleF;
    s1dInvScaleG = 1.0 / s1dScaleG;
    if (isRev != 0U) {
        if (f != NULL) {
            buf.re[0U] = 0.5 * f[0U] * s1dInvScaleF;
            buf.im[0U] = 0.5 * g[numTimes - 1U] * s1dInvScaleG;
            for (ii = 1U; ii < numTimes; ++ii) {
                buf.re[ii] = f[ii] * s1dInvScaleF;
                buf.im[ii] = g[numTimes - 1U - ii] * s1dInvScaleG;
            }
        }
        else {
            buf.re[0U] = 0.5 * s1dInvScaleF;
            buf.im[0U] = 0.5 * g[numTimes - 1U] * s1dInvScaleG;
            for (ii = 1U; ii < numTimes; ++ii) {
                buf.re[ii] = s1dInvScaleF;
                buf.im[ii] = g[numTimes - 1U - ii] * s1dInvScaleG;
            }
        }
    }
    else {
        if (f != NULL) {
            buf.re[0U] = 0.5 * f[0U] * s1dInvScaleF;
            buf.im[0U] = 0.5 * g[0U] * s1dInvScaleG;
            for (ii = 1U; ii < numTimes; ++ii) {
                buf.re[ii] = f[ii] * s1dInvScaleF;
                buf.im[ii] = g[ii] * s1dInvScaleG;
            }
        }
        else {
            buf.re[0U] = 0.5 * s1dInvScaleF;
            buf.im[0U] = 0.5 * g[0U] * s1dInvScaleG;
            for (ii = 1U; ii < numTimes; ++ii) {
                buf.re[ii] = s1dInvScaleF;
                buf.im[ii] = g[ii] * s1dInvScaleG;
            }
        }
    }

    /* Build forward twiddle factors LUT */
    tw.re = (double *)malloc((size_t)numSamples * sizeof(double));
    tw.im = (double *)malloc((size_t)numSamples * sizeof(double));
    if ((tw.re == NULL) || (tw.im == NULL)) {
        free(buf.re);
        free(buf.im);
        free(tw.re);
        free(tw.im);
        return -1;
    }
    if (rbdFftTwiddles(numSamples, &tw) != 0) {
        free(buf.re);
        free(buf.im);
        free(tw.re);
        free(tw.im);
        return -1;
    }

    /* Forward in-place FFT: $Z = FFT(\tilde{F} / s_f + i \cdot \tilde{G} / s_g)$ */
    if (rbdFft(&buf, &buf, &tw, 0U) != 0) {
        free(buf.re);
        free(buf.im);
        free(tw.re);
        free(tw.im);
        return -1;
    }

    /* Pointwise square: $Z^2$ */
    for (ii = 0U; ii < numSamples; ++ii) {
        s1dRe = buf.re[ii];
        s1dIm = buf.im[ii];
        buf.re[ii] = (s1dRe * s1dRe) - (s1dIm * s1dIm);
        buf.im[ii] = 2.0 * s1dRe * s1dIm;
    }

    /* Inverse in-place FFT. Imaginary part holds $2 \cdot (\tilde{F} \ast \tilde{G})$ */
    if (rbdFft(&buf, &buf, &tw, 1U) != 0) {
        free(buf.re);
        free(buf.im);
        free(tw.re);
        free(tw.im);
        return -1;
    }

    /* Validate in normalized domain before writing out */
    s1dTolNorm = 128.0 * DBL_EPSILON * (double)log2NumSamples;
    for (ii = 1U; ii < numTimes; ++ii) {
        if (buf.im[ii] < -s1dTolNorm) {
            free(buf.re);
            free(buf.im);
            free(tw.re);
            free(tw.im);
            return -1;
        }
    }

    /* Extract causal linear convolution with trapezoidal scaling */
    s1dOutScale = 0.5 * data->config->deltaT * s1dScaleF * s1dScaleG;
    out[0U] = 0.0;
    for (ii = 1U; ii < numTimes; ++ii) {
        out[ii] = fmax(s1dOutScale * buf.im[ii], 0.0);
    }

    free(buf.re);
    free(buf.im);
    free(tw.re);
    free(tw.im);
    return 0;
}


/**
 * rbdIntegralReduceForwardS1d
 *
 * Pre-multiply M forward factors into a single array in O(T * M)
 *
 * Input:
 *      const double * const *factors
 *      unsigned int numFactors
 *      unsigned int numTimes
 *
 * Output:
 *      double *output
 *
 * Description:
 *  This function pre-multiplies M forward factor curves into a single output array
 *
 * Parameters:
 *      factors: array of M pointers to forward curves
 *      numFactors: number of forward curves (M)
 *      numTimes: total number of time instants (T)
 *      output: output buffer of size numTimes
 *
 * Return (int):
 *  0 in case of success, -1 otherwise
 */
static int rbdIntegralReduceForwardS1d(
        const double * const *factors,
        unsigned int numFactors,
        unsigned int numTimes,
        double *output)
{
    unsigned int time;
    unsigned int ii;
    double s1dProd;

    /* Early exit if a single forward factor is provided */
    if (numFactors == 1U) {
        RBD_MEMCPY(output, factors[0], sizeof(double) * numTimes);
        return 0;
    }

    /* For each time instant... */
    for (time = 0U; time < numTimes; ++time) {
        /* Compute the product of all forward factors */
        s1dProd = factors[0][time];
        for (ii = 1U; ii < numFactors; ++ii) {
            s1dProd *= factors[ii][time];
        }
        output[time] = s1dProd;
    }

    return 0;
}

/**
 * rbdIntegralPrepareReversedS1d
 *
 * Pre-multiply K convolved factors and optionally flip them into reversed order
 *
 * Input:
 *      const double * const *factors
 *      unsigned int numFactors
 *      unsigned int numTimes
 *      unsigned char alreadyReversed
 *
 * Output:
 *      double *output
 *
 * Description:
 *  This function pre-multiplies K convolved factor curves into a single reversed output array
 *
 * Parameters:
 *      factors: array of K pointers to convolved curves
 *      numFactors: number of convolved curves (K)
 *      numTimes: total number of time instants (T)
 *      alreadyReversed: non-zero if input factors are already in reversed order
 *      output: output buffer of size numTimes
 *
 * Return (int):
 *  0 in case of success, -1 otherwise
 */
static int rbdIntegralPrepareReversedS1d(
        const double * const *factors,
        unsigned int numFactors,
        unsigned int numTimes,
        unsigned char alreadyReversed,
        double *output)
{
    unsigned int time;
    unsigned int ii;
    double s1dProd;

    /* Are convolved factors already reversed? */
    if (alreadyReversed != 0U) {
        /* Reuse forward reduction directly */
        return rbdIntegralReduceForwardS1d(factors, numFactors, numTimes, output);
    }

    /* For each time instant... */
    for (time = 0U; time < numTimes; ++time) {
        /* Compute the product of all convolved factors and reverse the array */
        s1dProd = factors[0][time];
        for (ii = 1U; ii < numFactors; ++ii) {
            s1dProd *= factors[ii][time];
        }
        output[numTimes - 1U - time] = s1dProd;
    }

    return 0;
}

/**
 * rbdIntegralStepS1d
 *
 * Compute trapezoidal integral at a time instant
 *
 * Input:
 *      const struct rbdIntegralConfig *config
 *      unsigned int time
 *
 * Output:
 *      None
 *
 * Description:
 *  This function computes the trapezoidal integral:
 *  - I(t) = \int_0^t{\prod_{i=0}^{M-1}{f_i(\tau)} \cdot \prod_{j=0}^{K-1}{h_j(t - \tau)} d\tau}
 *  using internal Kahan compensated summation
 *
 * Parameters:
 *      config: RBD integral configuration
 *      time: current time instant
 *
 * Return (double):
 *  Computed integral value
 */
static double rbdIntegralStepS1d(const struct rbdIntegralConfig *config, unsigned int time)
{
    rbdIntegralKahanAccS1d acc;
    unsigned int tau;
    unsigned int base;
    unsigned int ii;
    double s1dProd;
    double s1dBlk;
    const double *fwd;
    const double *conv;

    rbdIntegralKahanInitS1d(&acc);

    /**
     * Is the number of forward factors equal to 1, and is the number of convolved factors
     * equal to 1 with the sole factor already reversed?
     */
    if ((config->numForward == 1U) && (config->numConvolved == 1U) &&
        ((config->flags & RBD_INTEGRAL_FLAG_CONVOLVED_REVERSED) != 0U)) {
        /* Retrieve forward and convolved factor */
        fwd = config->forwardFactors[0];
        conv = config->convolvedFactors[0];
        /* Compute base index */
        base = config->numTimes - 1U - time;

        /* Perform Blocked Kahan accumulation */
        tau = 1U;
        /* For each internal time instant inside a full Kahan Block... */
        while ((tau + RBD_INTEGRAL_KAHAN_BLOCK) <= time) {
            /* Initialize Blocked Kahan value */
            s1dBlk = 0.0;
            /* For each time instant inside the current Kahan Block... */
            for (ii = 0U; ii < RBD_INTEGRAL_KAHAN_BLOCK; ++ii) {
                /* Accumulate the product of forward and convolved factors */
                s1dBlk += fwd[tau + ii] * conv[base + tau + ii];
            }
            /* Add the block accumulation to the Blocked Kahan accumulator, with weight 1 (internal node) */
            rbdIntegralKahanAddS1d(&acc, s1dBlk);
            tau += RBD_INTEGRAL_KAHAN_BLOCK;
        }
        /* Are there internal time instants remaining? */
        if (tau < time) {
            /* Initialize Blocked Kahan value */
            s1dBlk = 0.0;
            /* For each remaining time instant inside the current Kahan Block... */
            for (; tau < time; ++tau) {
                /* Accumulate the product of forward and convolved factors */
                s1dBlk += fwd[tau] * conv[base + tau];
            }
            /* Add the block accumulation to the Blocked Kahan accumulator, with weight 1 (internal node) */
            rbdIntegralKahanAddS1d(&acc, s1dBlk);
        }

        /* Compute the product of forward and convolved factors for the left-most bound */
        s1dBlk = fwd[0] * conv[base];
        /* Accumulate the product of forward and convolved factors for the right-most bound */
        s1dBlk += fwd[time] * conv[base + time];
        /* Add the block accumulation to the Blocked Kahan accumulator, with weight 0.5 (external nodes) */
        rbdIntegralKahanAddS1d(&acc, 0.5 * s1dBlk);
    }
    else {
        /* For each internal node tau... */
        for (tau = 1U; tau < time; ++tau) {
            /* Compute the product of all forward and convolved factors */
            s1dProd = rbdIntegralEvalForwardS1d(config, tau) *
                      rbdIntegralEvalConvolvedS1d(config, time, tau);
            /* Add the product to the scalar Kahan accumulator, with weight 1 (internal node) */
            rbdIntegralKahanAddS1d(&acc, s1dProd);
        }

        /* Compute the product of all forward and convolved factors for the left-most bound */
        s1dProd = rbdIntegralEvalForwardS1d(config, 0U) *
                  rbdIntegralEvalConvolvedS1d(config, time, 0U);
        /* Add the product to the scalar Kahan accumulator, with weight 0.5 (external node) */
        rbdIntegralKahanAddS1d(&acc, 0.5 * s1dProd);

        /* Compute the product of all forward and convolved factors for the right-most bound */
        s1dProd = rbdIntegralEvalForwardS1d(config, time) *
                  rbdIntegralEvalConvolvedS1d(config, time, time);
        /* Add the product to the scalar Kahan accumulator, with weight 0.5 (external node) */
        rbdIntegralKahanAddS1d(&acc, 0.5 * s1dProd);
    }

    return rbdIntegralKahanFinalizeS1d(&acc) * config->deltaT;
}

/**
 * rbdIntegralStepAgeS1d
 *
 * Compute trapezoidal integral with equivalent-age offset and linear interpolation
 * at a time instant
 *
 * Input:
 *      const struct rbdIntegralConfig *config
 *      unsigned int time
 *
 * Output:
 *      None
 *
 * Description:
 *  This function computes the trapezoidal integral:
 *  - I(t) = \int_0^t{\prod_{i=0}^{M-1}{f_i(\tau)} \cdot h_0((t - \tau) + u(\tau) + \epsilon(\tau)) d\tau}
 *  using linear interpolation on h_0 and internal Kahan compensated summation
 *
 * Parameters:
 *      config: RBD integral configuration (with RBD_INTEGRAL_FLAG_EQUIVALENT_AGE set)
 *      time: current time instant (must be >= 1)
 *
 * Return (double):
 *  Computed integral value
 */
static double rbdIntegralStepAgeS1d(const struct rbdIntegralConfig *config, unsigned int time)
{
    rbdIntegralKahanAccS1d acc;
    unsigned int tau;
    unsigned int ii;
    size_t cIdx;
    double s1dC0;
    double s1dConv;
    double s1dProd;
    double s1dBlk;
    const double *fwd;
    const double *conv;
    const unsigned int *ageOffsets;
    const double *ageFracs;

    rbdIntegralKahanInitS1d(&acc);

    conv = config->convolvedFactors[0];
    ageOffsets = config->ageOffsets;
    ageFracs = config->ageFracs;

    /* Fast path: single (or pre-reduced) forward factor with Blocked Kahan */
    if (config->numForward == 1U) {
        fwd = config->forwardFactors[0];

        /* Perform Blocked Kahan accumulation over internal nodes tau in [1 .. time - 1] */
        tau = 1U;
        while ((tau + RBD_INTEGRAL_KAHAN_BLOCK) <= time) {
            s1dBlk = 0.0;
            for (ii = 0U; ii < RBD_INTEGRAL_KAHAN_BLOCK; ++ii) {
                cIdx = (size_t)(time - (tau + ii)) + (size_t)ageOffsets[tau + ii];
                s1dC0 = conv[cIdx];
                s1dConv = s1dC0 + (ageFracs[tau + ii] * (conv[cIdx + 1U] - s1dC0));
                s1dBlk += fwd[tau + ii] * s1dConv;
            }
            rbdIntegralKahanAddS1d(&acc, s1dBlk);
            tau += RBD_INTEGRAL_KAHAN_BLOCK;
        }
        if (tau < time) {
            s1dBlk = 0.0;
            for (; tau < time; ++tau) {
                cIdx = (size_t)(time - tau) + (size_t)ageOffsets[tau];
                s1dC0 = conv[cIdx];
                s1dConv = s1dC0 + (ageFracs[tau] * (conv[cIdx + 1U] - s1dC0));
                s1dBlk += fwd[tau] * s1dConv;
            }
            rbdIntegralKahanAddS1d(&acc, s1dBlk);
        }

        /* Left boundary node: tau = 0 */
        cIdx = (size_t)time + (size_t)ageOffsets[0];
        s1dC0 = conv[cIdx];
        s1dConv = (ageFracs[0] != 0.0) ? (s1dC0 + (ageFracs[0] * (conv[cIdx + 1U] - s1dC0))) : s1dC0;
        s1dBlk = fwd[0] * s1dConv;

        /* Right boundary node: tau = time */
        cIdx = (size_t)ageOffsets[time];
        s1dC0 = conv[cIdx];
        s1dConv = s1dC0 + (ageFracs[time] * (conv[cIdx + 1U] - s1dC0));
        s1dBlk += fwd[time] * s1dConv;

        /* Add external nodes with trapezoidal weight 0.5 */
        rbdIntegralKahanAddS1d(&acc, 0.5 * s1dBlk);
    }
    else {
        /* Generic fallback for M == 0 or unreduced M > 1 */
        for (tau = 1U; tau < time; ++tau) {
            cIdx = (size_t)(time - tau) + (size_t)ageOffsets[tau];
            s1dC0 = conv[cIdx];
            s1dConv = s1dC0 + (ageFracs[tau] * (conv[cIdx + 1U] - s1dC0));
            s1dProd = rbdIntegralEvalForwardS1d(config, tau) * s1dConv;
            rbdIntegralKahanAddS1d(&acc, s1dProd);
        }

        /* Left boundary node: tau = 0 */
        cIdx = (size_t)time + (size_t)ageOffsets[0];
        s1dC0 = conv[cIdx];
        s1dConv = (ageFracs[0] != 0.0) ? (s1dC0 + (ageFracs[0] * (conv[cIdx + 1U] - s1dC0))) : s1dC0;
        s1dProd = rbdIntegralEvalForwardS1d(config, 0U) * s1dConv;
        rbdIntegralKahanAddS1d(&acc, 0.5 * s1dProd);

        /* Right boundary node: tau = time */
        cIdx = (size_t)ageOffsets[time];
        s1dC0 = conv[cIdx];
        s1dConv = s1dC0 + (ageFracs[time] * (conv[cIdx + 1U] - s1dC0));
        s1dProd = rbdIntegralEvalForwardS1d(config, time) * s1dConv;
        rbdIntegralKahanAddS1d(&acc, 0.5 * s1dProd);
    }

    return rbdIntegralKahanFinalizeS1d(&acc) * config->deltaT;
}
