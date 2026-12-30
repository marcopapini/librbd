/*
 *  Component: integral.c
 *  Integral computation and SMP orchestration for RBD management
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

#include "integral.h"


#define RBD_FFT_K_FFT   40.0        /* Cost ratio of FFT w.r.t. integral */
#define RBD_FFT_K_LIN   0.0         /* Linear overhead of FFT */


static int rbdIntegralWithFft(const unsigned int numCores, const unsigned int numTimes);


/**
 * rbdIntegralWorkspaceInit
 *
 * Initialize the RBD integral workspace
 *
 * Input:
 *      unsigned int capacity
 *
 * Output:
 *      struct rbdIntegralWorkspace *ws
 *
 * Description:
 *  This function initializes the RBD integral workspace by allocating
 *  reusable scratch buffers for integral pre-reduction
 *
 * Parameters:
 *      ws: RBD integral workspace
 *      capacity: requested capacity of reusable scratch buffers
 *
 * Return (int):
 *  0 if the RBD integral workspace has been successfully initialized, -1 otherwise
 */
HIDDEN int rbdIntegralWorkspaceInit(struct rbdIntegralWorkspace *ws, unsigned int capacity)
{
    /* Check validity of input parameters */
    if (capacity == 0U) {
        return -1;
    }

    /* Initialize the RBD integral workspace */
    RBD_MEMSET(ws, 0, sizeof(struct rbdIntegralWorkspace));

    /* Allocate both forward and reversed scratch buffers */
    if (capacity > (SIZE_MAX / sizeof(double))) {
        return -1;
    }
    ws->forwardScratch = (double *)malloc(capacity * sizeof(double));
    if (ws->forwardScratch == NULL) {
        return -1;
    }
    ws->reversedScratch = (double *)malloc(capacity * sizeof(double));
    if (ws->reversedScratch == NULL) {
        free(ws->forwardScratch);
        ws->forwardScratch = NULL;
        return -1;
    }

    /* Set the capacity */
    ws->capacity = capacity;
    return 0;
}

/**
 * rbdIntegralWorkspaceFree
 *
 * Free the RBD integral workspace
 *
 * Input:
 *      None
 *
 * Output:
 *      struct rbdIntegralWorkspace *ws
 *
 * Description:
 *  This function frees the RBD integral workspace by deallocating
 *  reusable scratch buffers for integral pre-reduction
 *
 * Parameters:
 *      ws: RBD integral workspace
 */
HIDDEN void rbdIntegralWorkspaceFree(struct rbdIntegralWorkspace *ws)
{
    /* Free forward and reversed scratch buffers */
    if (ws->forwardScratch != NULL) {
        free(ws->forwardScratch);
        ws->forwardScratch = NULL;
    }
    if (ws->reversedScratch != NULL) {
        free(ws->reversedScratch);
        ws->reversedScratch = NULL;
    }

    /* Reset the capacity */
    ws->capacity = 0U;
}

/**
 * rbdIntegralWorker
 *
 * Integral RBD Worker function
 *
 * Input:
 *      void *arg
 *
 * Output:
 *      None
 *
 * Description:
 *  This function implements the Integral RBD Worker.
 *  It is responsible to compute the integral over a given batch of a generic function
 *
 * Parameters:
 *      arg: pointer to an Integral RBD data structure provided as void *
 *           to be compliant with the SMP computation of the RBD Integral
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
HIDDEN int rbdIntegralWorker(void *arg)
{
    /* Compute integral over assigned batch */
    return rbdIntegralRange((struct rbdIntegralData *)arg);
}

/**
 * rbdIntegralOffsetWorker
 *
 * Integral Offset RBD Worker function
 *
 * Input:
 *      void *arg
 *
 * Output:
 *      None
 *
 * Description:
 *  This function implements the Integral Offset RBD Worker.
 *  It is responsible to finalize the computation of the integral over a given batch
 *  of a generic forward-only (i.e., without convolved terms) function
 *
 * Parameters:
 *      arg: pointer to an Integral RBD data structure provided as void *
 *           to be compliant with the SMP computation of the RBD Integral
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
HIDDEN int rbdIntegralOffsetWorker(void *arg)
{
    /* Apply prefix carry offset over assigned batch */
    return rbdIntegralApplyOffset((const struct rbdIntegralData *)arg);
}

/**
 * rbdIntegralComputeSmpRange
 *
 * Compute ranges for the SMP integral computation
 *
 * Input:
 *      unsigned int numTimes
 *      unsigned int numConvolved
 *      unsigned int batchIdx
 *      unsigned int numCores
 *
 * Output:
 *      unsigned int *rangeStart
 *      unsigned int *rangeEnd
 *
 * Description:
 *  This function computes the ranges for the integral computation with SMP.
 *  It partitions [0, numTimes) into disjoint contiguous ranges for SMP threads:
 *  - Linear equal-length split when numConvolved == 0 (O(1) cost per instant)
 *  - Equal-area sqrt split when numConvolved > 0 (O(t) cost per instant)
 *
 * Parameters:
 *      numTimes: total number of time instants
 *      numConvolved: number of convolved factors
 *      batchIdx: index of current batch for SMP computation
 *      numCores: number of cores in SMP computation
 *      rangeStart: filled with the left-most (included) bound
 *      rangeEnd: filled with the right-most (excluded) bound
 *
 * Return (int):
 *  0 if the ranges for RBD integral computation were successfully computed, -1 otherwise
 */
HIDDEN int rbdIntegralComputeSmpRange(
        unsigned int numTimes,
        unsigned int numConvolved,
        unsigned int batchIdx,
        unsigned int numCores,
        unsigned int *rangeStart,
        unsigned int *rangeEnd)
{
    unsigned int chunk;
    unsigned int start;
    unsigned int end;

    /* Check validity of input parameters */
    if ((rangeStart == NULL) || (rangeEnd == NULL) ||
        (numTimes == 0U) || (numCores == 0U) || (batchIdx >= numCores)) {
        return -1;
    }

    /* Early return if SMP computation is performed over a single core */
    if (numCores == 1U) {
        *rangeStart = 0U;
        *rangeEnd = numTimes;
        return 0;
    }

    /* Is the number of convolved factors equal to 0? */
    if (numConvolved == 0U) {
        /* Compute the size of each chunk */
        chunk = (unsigned int)ceilDivision((int)numTimes, (int)numCores);
        /* Compute the start index (left-most bound) */
        start = batchIdx * chunk;
        if (start > numTimes) {
            start = numTimes;
        }
        /* Compute the end index (right-most bound) */
        end = start + chunk;
        if (end > numTimes) {
            end = numTimes;
        }
    }
    else {
        /* Compute the start index (left-most bound) */
        if (batchIdx == 0U) {
            start = 0U;
        }
        else {
            start = (unsigned int)((double)numTimes * sqrt((double)batchIdx / (double)numCores));
        }
        /* Compute the end index (right-most bound) */
        if ((batchIdx + 1U) == numCores) {
            end = numTimes;
        }
        else {
            end = (unsigned int)((double)numTimes * sqrt((double)(batchIdx + 1U) / (double)numCores));
        }
    }

    /* Set left-most and right-most bounds */
    *rangeStart = start;
    *rangeEnd = end;
    return 0;
}

/**
 * rbdIntegral
 *
 * Compute trapezoidal numerical integral over [0, numTimes) exploiting SMP and SIMD
 *
 * Input:
 *      const struct rbdIntegralConfig *config
 *
 * Output:
 *      double *output
 *
 * Description:
 *  This function orchestrates the full-curve trapezoidal integral computation over [0, numTimes).
 *  - When numConvolved == 0, runs an O(T / P) 2-pass parallel prefix-scan when SMP uses > 1 core.
 *  - When numConvolved > 0, pre-reduces factors once in O(T) via rbdIntegralPrepare and runs
 *    equal-area SMP convolution across available cores
 *
 * Parameters:
 *      config: RBD integral configuration (must use global indexing, i.e., without slice-local)
 *      output: array of size numTimes filled with computed integral values
 *
 * Return (int):
 *  0 in case of successful computation, -1 otherwise
 */
HIDDEN int rbdIntegral(const struct rbdIntegralConfig *config, double *output)
{
#if CPU_SMP != 0                                /* Under SMP conditional compiling */
    struct rbdIntegralData *data;
    void *threadHandles;
    unsigned int numCores;
    unsigned int idx;
    struct rbdIntegralCarry runningCarry;
    struct rbdIntegralCarry blockCarry;
#else                                           /* Under single processor-single thread conditional compiling */
    struct rbdIntegralData data[1];
#endif /* CPU_SMP */
    struct rbdIntegralWorkspace localWs;
    struct rbdIntegralPrepared prepared;
    const struct rbdIntegralConfig *effectiveCfg;
    unsigned char localWsInitialized;
    int res;

    /* Validate input parameters */
    if ((rbdIntegralValidateConfig(config) != 0) || (output == NULL)) {
        return -1;
    }
    if ((config->flags & RBD_INTEGRAL_FLAG_SLICE_LOCAL) != 0U) {
        return -1;
    }

    /* Early return if T is equal to 0 */
    if (config->numTimes == 0U) {
        return 0;
    }

    res = 0;
    localWsInitialized = 0U;

    RBD_MEMSET(&localWs, 0, sizeof(struct rbdIntegralWorkspace));
    /* Allocate a temporary workspace on demand if pre-reduction is beneficial */
    if (config->numConvolved > 0U) {
        if ((config->numForward > 1U) ||
            (((config->flags & RBD_INTEGRAL_FLAG_EQUIVALENT_AGE) == 0U) &&
             ((config->numConvolved > 1U) ||
              ((config->flags & RBD_INTEGRAL_FLAG_CONVOLVED_REVERSED) == 0U)))) {
            if (rbdIntegralWorkspaceInit(&localWs, config->numTimes) == 0) {
                localWsInitialized = 1U;
            }
        }
    }
    /* Prepare read-only thread-safe configuration (O(T) pre-reduction for K > 0) */
    if (rbdIntegralPrepare(config, (localWsInitialized != 0U) ? &localWs : NULL, &prepared) != 0) {
        if (localWsInitialized != 0U) {
            rbdIntegralWorkspaceFree(&localWs);
        }
        return -1;
    }
    effectiveCfg = &prepared.config;

#if CPU_SMP != 0                                /* Under SMP conditional compiling */
    /* Compute the number of used cores given the number of times */
    numCores = (unsigned int)computeNumCores((int)effectiveCfg->numTimes);
    if (numCores > (SIZE_MAX / sizeof(struct rbdIntegralData))) {
        if (localWsInitialized != 0U) {
            rbdIntegralWorkspaceFree(&localWs);
        }
        return -1;
    }

    /* Allocate Integral RBD data array, return -1 in case of allocation failure */
    data = (struct rbdIntegralData *)malloc(sizeof(struct rbdIntegralData) * numCores);
    if (data == NULL) {
        if (localWsInitialized != 0U) {
            rbdIntegralWorkspaceFree(&localWs);
        }
        return -1;
    }

    /**
     * Is the number of convolved factors equal to 1, is the number of forward factors
     * less than or equal to 1, and is equivalent-age interpolation not requested?
     */
    if ((prepared.config.numConvolved == 1U) && (prepared.config.numForward <= 1U) &&
        ((prepared.config.flags & RBD_INTEGRAL_FLAG_EQUIVALENT_AGE) == 0U)) {
        /* Is FFT the algorithm chosen to solve this integral? */
        if (rbdIntegralWithFft(numCores, config->numTimes) != 0) {
            /* Prepare single-core Integral RBD data structure */
            data[0].batchIdx = 0U;
            data[0].config = effectiveCfg;
            rbdIntegralCarryInit(&data[0].carry);
            data[0].rangeStart = 0U;
            data[0].rangeEnd = effectiveCfg->numTimes;
            data[0].output = output;

            /* Try to solve the integral with FFT */
            if (rbdIntegralFft(&data[0]) == 0) {
                /* Free temporary local workspace if allocated */
                if (localWsInitialized != 0U) {
                    rbdIntegralWorkspaceFree(&localWs);
                }
                /* Free Integral RBD data array */
                free(data);

                return res;
            }
        }
    }

    /* Is number of used cores greater than 1? */
    if (numCores > 1U) {
        /* Allocate Thread ID array, return -1 in case of allocation failure */
        threadHandles = allocateThreadHandles(numCores - 1U);
        if (threadHandles == NULL) {
            free(data);
            if (localWsInitialized != 0U) {
                rbdIntegralWorkspaceFree(&localWs);
            }
            return -1;
        }

        /* Prepare per-core Integral RBD data structures */
        for (idx = 0U; idx < numCores; ++idx) {
            data[idx].batchIdx = idx;
            data[idx].config = effectiveCfg;
            rbdIntegralCarryInit(&data[idx].carry);
            (void)rbdIntegralComputeSmpRange(effectiveCfg->numTimes, effectiveCfg->numConvolved,
                                             idx, numCores, &data[idx].rangeStart, &data[idx].rangeEnd);
            data[idx].output = output;
        }

        /* Pass 1: Launch Integral Workers for cores 1 .. numCores - 1 */
        for (idx = 1U; idx < numCores; ++idx) {
            if (createThread(threadHandles, idx - 1U, &rbdIntegralWorker, &data[idx]) < 0) {
                res = -1;
                break;
            }
        }

        if (res == 0) {
            /* Directly invoke the Integral Worker for core 0 */
            res = rbdIntegralWorker(&data[0]);
        }

        /* Wait for Pass 1 threads completion */
        for (idx = 1U; idx < numCores; ++idx) {
            if (waitThread(threadHandles, idx - 1U) < 0) {
                res = -1;
            }
        }

        /* For non-convolved integrals (K == 0), merge block totals and apply prefix offsets (Pass 2) */
        if ((res == 0) && (effectiveCfg->numConvolved == 0U)) {
            /* Exclusive prefix-scan over the numCores block totals (in-place) */
            rbdIntegralCarryInit(&runningCarry);
            for (idx = 0U; idx < numCores; ++idx) {
                blockCarry = data[idx].carry;
                data[idx].carry = runningCarry;
                rbdIntegralCarryMerge(&runningCarry, &blockCarry);
            }

            /* Core 0 has zero offset; run Pass 2 on cores 1 .. numCores - 1 */
            for (idx = 2U; idx < numCores; ++idx) {
                if (createThread(threadHandles, idx - 2U, &rbdIntegralOffsetWorker, &data[idx]) < 0) {
                    res = -1;
                    break;
                }
            }

            if (res == 0) {
                /* Directly invoke the Offset Worker for core 1 on the main thread */
                res = rbdIntegralOffsetWorker(&data[1]);
            }

            /* Wait for Pass 2 threads completion */
            for (idx = 2U; idx < numCores; ++idx) {
                if (waitThread(threadHandles, idx - 2U) < 0) {
                    res = -1;
                }
            }
        }

        /* Free Thread ID array */
        free(threadHandles);
    }
    else {
        /* Prepare single-core Integral RBD data structure */
        data[0].batchIdx = 0U;
        data[0].config = effectiveCfg;
        rbdIntegralCarryInit(&data[0].carry);
        data[0].rangeStart = 0U;
        data[0].rangeEnd = effectiveCfg->numTimes;
        data[0].output = output;

        /* Directly invoke the Integral Worker */
        res = rbdIntegralWorker(&data[0]);
    }

    /* Free Integral RBD data array */
    free(data);
#else
    /* Prepare single-core Integral RBD data structure */
    data[0].batchIdx = 0U;
    data[0].config = effectiveCfg;
    rbdIntegralCarryInit(&data[0].carry);
    data[0].rangeStart = 0U;
    data[0].rangeEnd = effectiveCfg->numTimes;
    data[0].output = output;

    /**
     * Is the number of convolved factors equal to 1, is the number of forward factors
     * less than or equal to 1, and is equivalent-age interpolation not requested?
     */
    if ((prepared.config.numConvolved == 1U) && (prepared.config.numForward <= 1U) &&
        ((prepared.config.flags & RBD_INTEGRAL_FLAG_EQUIVALENT_AGE) == 0U)) {
        /* Is FFT the algorithm chosen to solve this integral? */
        if (rbdIntegralWithFft(1, config->numTimes) != 0) {
            /* Try to solve the integral with FFT */
            if (rbdIntegralFft(&data[0]) == 0) {
                /* Free temporary local workspace if allocated */
                if (localWsInitialized != 0U) {
                    rbdIntegralWorkspaceFree(&localWs);
                }

                return res;
            }
        }
    }

    /* Directly invoke the Integral Worker */
    res = rbdIntegralWorker(&data[0]);
#endif /* CPU_SMP != 0 */

    /* Free temporary local workspace if allocated */
    if (localWsInitialized != 0U) {
        rbdIntegralWorkspaceFree(&localWs);
    }

    return res;
}

/**
 * rbdIntegralComputeEquivalentAge
 *
 * Compute equivalent-age offsets and linear interpolation weights
 *
 * Input:
 *      const double *sourceCurve
 *      unsigned int numTimes
 *      const double *targetCurve
 *      unsigned int numTimesTarget
 *
 * Output:
 *      unsigned int *ageOffsets
 *      double *ageFracs
 *
 * Description:
 *  For each time instant tau in [0, numTimes), finds the integer equivalent-age index u(tau)
 *  and normalized fractional interpolation weight $\epsilon(\tau)$ in [0, 1] on the monotonically
 *  non-increasing targetCurve such that linear interpolation of targetCurve at $u(\tau) + \epsilon(\tau)$
 *  matches sourceCurve[tau]
 *
 * Parameters:
 *      sourceCurve: source reliability curve of length numTimes
 *      numTimes: length of sourceCurve (T)
 *      targetCurve: monotonically non-increasing target reliability curve of length numTimesTarget
 *      numTimesTarget: length of targetCurve $\tilde{T} >= T$
 *      ageOffsets: output array of length numTimes filled with integer offsets $u(\tau)$
 *      ageFracs: output array of length numTimes filled with weights $\epsilon(\tau)$ in [0.0, 1.0]
 *
 * Return (int):
 *  0 if validation and computation succeeded, -1 otherwise
 */
HIDDEN int rbdIntegralComputeEquivalentAge(const double *sourceCurve, unsigned int numTimes, const double *targetCurve,
        unsigned int numTimesTarget, unsigned int *ageOffsets, double *ageFracs)
{
    unsigned int ii;
    unsigned int tau;
    unsigned int lo;
    unsigned int hi;
    unsigned int mid;
    unsigned int prevLo;
    unsigned int u;
    size_t maxIdx;
    double val;
    double prevVal;
    double denom;
    double eps;

    /* Validate dimensions */
    if (numTimesTarget < numTimes) {
        return -1;
    }
    /* Validate targetCurve is finite, within [0.0, 1.0], and monotonically non-increasing */
    if (!((targetCurve[0U] >= 0.0) && (targetCurve[0U] <= 1.0))) {
        return -1;
    }
    for (ii = 1U; ii < numTimesTarget; ++ii) {
        if (!((targetCurve[ii] >= 0.0) && (targetCurve[ii] <= targetCurve[ii - 1U]))) {
            return -1;
        }
    }

    /* Early return if T is equal to 0 */
    if (numTimes == 0U) {
        return 0;
    }

    prevLo = 0U;
    prevVal = targetCurve[0U];

    /* For each failure instant tau, find equivalent age u(tau) + eps(tau) */
    for (tau = 0U; tau < numTimes; ++tau) {
        val = sourceCurve[tau];

        /* Validate domain coverage (NaN-safe) */
        if (!((val >= targetCurve[numTimesTarget - 1U]) && (val <= targetCurve[0U]))) {
            return -1;
        }

        /* Fast O(1) incremental step when sourceCurve is locally non-increasing, else narrow binary search */
        if (val <= prevVal) {
            if (targetCurve[prevLo] <= val) {
                lo = prevLo;
            }
            else if (((prevLo + 1U) < numTimesTarget) && (targetCurve[prevLo + 1U] <= val)) {
                lo = prevLo + 1U;
            }
            else {
                lo = prevLo + 1U;
                hi = numTimesTarget - 1U;
                while (lo < hi) {
                    mid = lo + ((hi - lo) >> 1U);
                    if (targetCurve[mid] > val) {
                        lo = mid + 1U;
                    }
                    else {
                        hi = mid;
                    }
                }
            }
        }
        else {
            lo = 0U;
            hi = prevLo;
            while (lo < hi) {
                mid = lo + ((hi - lo) >> 1U);
                if (targetCurve[mid] > val) {
                    lo = mid + 1U;
                }
                else {
                    hi = mid;
                }
            }
        }

        prevLo = lo;
        prevVal = val;

        if (targetCurve[lo] == val) {
            u = lo;
            eps = 0.0;
        }
        else {
            /* targetCurve[lo] < val <= targetCurve[0] guarantees lo >= 1 and denom > 0.0 */
            u = lo - 1U;
            denom = targetCurve[u] - targetCurve[lo];
            eps = (targetCurve[u] - val) / denom;
            if (eps < 0.0) {
                eps = 0.0;
            }
            else if (eps > 1.0) {
                eps = 1.0;
            }
        }

        /* Validate residual horizon at t = numTimes - 1 */
        maxIdx = (size_t)(numTimes - 1U - tau) + (size_t)u;
        if (maxIdx >= (size_t)numTimesTarget) {
            return -1;
        }
        if (eps > 0.0) {
            if ((maxIdx + 1U) >= (size_t)numTimesTarget) {
                return -1;
            }
        }
        else {
            /* Normalize right-edge exact hits for tau >= 1 so targetCurve[cIdx + 1] is always in bounds */
            if ((tau > 0U) && ((maxIdx + 1U) == (size_t)numTimesTarget)) {
                u -= 1U;
                eps = 1.0;
            }
        }

        ageOffsets[tau] = u;
        ageFracs[tau] = eps;
    }

    return 0;
}


/**
 * rbdIntegralWithFft
 *
 * Evaluate if the integral is better solved through the FFT usage
 *
 * Input:
 *      const unsigned int numCores
 *      const unsigned int numTimes
 *
 * Output:
 *      None
 *
 * Description:
 *  This function evaluates if a convolution integral is better solved
 *  using the FFT instead of the numerical integration
 *
 * Parameters:
 *      numCores: number of threads that would be launched by the numerical integral
 *      numTimes: number of time instants T to evaluate
 *
 * Return (int):
 *  1 if FFT should be used, 0 for numerical integration
 */
static int rbdIntegralWithFft(const unsigned int numCores, const unsigned int numTimes)
{
    unsigned int len;
    unsigned int log2_len;
    double numTimesD;

    /* Trivial case or FFT overflow */
    if ((numTimes <= 1U) || (numTimes > (1U << 30U))) {
        return 0;
    }

    /* Compute the next power of 2 of the number of time instants */
    len = nextPow2((2U * numTimes) - 1U);
    if (len == 0U) {
        return 0;
    }

    /* Compute log2(len) */
    log2_len = log2_u32(len);

    numTimesD = (double)numTimes;

    /* FFT is better when: T^2 > numCores * L * (K_FFT * log2(L) + K_LIN) */
    if ((numTimesD * numTimesD) > ((double)numCores * (double)len * ((RBD_FFT_K_FFT * (double)log2_len) + RBD_FFT_K_LIN))) {
        return 1;
    }

    return 0;
}
