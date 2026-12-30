/*
 *  Component: integral_amd64_avx512f.c
 *  Compute integral for RBD management - Optimized using amd64 AVX512F instruction set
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


#include "../../generic/rbd_internal_generic.h"

#if defined(ARCH_AMD64) && (CPU_ENABLE_SIMD != 0)
#include "../rbd_internal_amd64.h"
#include "../integral_amd64.h"
#include "../../fft.h"


/**
 * Vector of Kahan compensated accumulator for amd64 AVX512F 512bit
 */
struct rbdIntegralKahanAccVNdAvx512f
{
    __m512d sum;                            /* Accumulated compensated sum */
    __m512d c;                              /* Kahan compensation error term */
};


static int rbdIntegralReduceForwardVNdAvx512f(const double * const *factors, unsigned int numFactors, unsigned int numTimes, double *output);
static int rbdIntegralPrepareReversedVNdAvx512f(const double * const *factors, unsigned int numFactors, unsigned int numTimes, unsigned char alreadyReversed, double *output);
static __m512d rbdIntegralStepVNdAvx512f(__mmask8 mask, const struct rbdIntegralConfig *config, unsigned int time);
static __m512d rbdIntegralStepAgeVNdAvx512f(__mmask8 mask, const struct rbdIntegralConfig *config, unsigned int time);


/**
 * cntto
 *
 * Count Trailing Ones (CTO)
 *
 * Input:
 *      unsigned int val
 *
 * Output:
 *      None
 *
 * Description:
 *  This function counts the trailing ones of the given value.
 *  If the given value is 0xFFFFFFFF, then the CTO operation is undefined
 *  and this function returns -1.
 *
 * Parameters:
 *      val: value used for CTO operation
 *
 * Return (int):
 *  The number of trailing ones, -1 if the given value is 0xFFFFFFFF
 */
static inline ALWAYS_INLINE int cntto(unsigned int val) {
    int bit;

    /* If the value is 0xFFFFFFFF, then the count trailing ones is undefined, return -1 */
    if (val == 0xFFFFFFFFU) {
        return -1;
    }

    /* Test each bit of value, from lsb, until the first one set to 0 is found */
    bit = 31;
    /* Isolate the lowest bit (closest to lsb) set to 0 */
    val = ~val & (val + 1);
    /* Count trailing zeroes through binary search */
    bit -= (!!(val & 0x0000FFFF)) << 4;
    bit -= (!!(val & 0x00FF00FF)) << 3;
    bit -= (!!(val & 0x0F0F0F0F)) << 2;
    bit -= (!!(val & 0x33333333)) << 1;
    bit -= !!(val & 0x55555555);

    return bit;
}

/**
 * rbdIntegralKahanInitVNdAvx512f
 *
 * Initialize internal Kahan summation accumulator with amd64 AVX512F 512bit
 *
 * Input:
 *      None
 *
 * Output:
 *      struct rbdIntegralKahanAccVNdAvx512f *acc
 *
 * Description:
 *  This function initializes the internal Kahan summation accumulator
 *  exploiting amd64 AVX512F 512bit
 *
 * Parameters:
 *      acc: Kahan summation accumulator to be initialized
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("avx512f") void rbdIntegralKahanInitVNdAvx512f(
        struct rbdIntegralKahanAccVNdAvx512f *acc)
{
    /* Initialize the Kahan summation accumulator */
    acc->sum = v8dZeros;
    acc->c = v8dZeros;
}

/**
 * rbdIntegralKahanAddVNdAvx512f
 *
 * Accumulate a value using Kahan's method with amd64 AVX512F 512bit
 *
 * Input:
 *      __mmask8 mask
 *      struct rbdIntegralKahanAccVNdAvx512f *acc
 *      __m512d val
 *
 * Output:
 *      struct rbdIntegralKahanAccVNdAvx512f *acc
 *
 * Description:
 *  This function accumulates a value on active lanes using Kahan's method
 *  preserving inactive lanes exploiting amd64 AVX512F 512bit
 *
 * Parameters:
 *      mask: AVX512F 8-bit mask used during current step
 *      acc: Kahan summation accumulator
 *      val: value to be added
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("avx512f") void rbdIntegralKahanAddVNdAvx512f(
        __mmask8 mask,
        struct rbdIntegralKahanAccVNdAvx512f *acc,
        __m512d val)
{
    __m512d vNdY;
    __m512d vNdTSum;

    /* Accumulate the value using Kahan's method preserving inactive lanes */
    vNdY = _mm512_maskz_sub_pd(mask, val, acc->c);
    vNdTSum = _mm512_mask_add_pd(acc->sum, mask, acc->sum, vNdY);
    acc->c = _mm512_mask_sub_pd(acc->c, mask, _mm512_maskz_sub_pd(mask, vNdTSum, acc->sum), vNdY);
    acc->sum = vNdTSum;
}

/**
 * rbdIntegralKahanAddMulVNdAvx512f
 *
 * Accumulate a product of two values using Kahan's method with amd64 AVX512F 512bit
 *
 * Input:
 *      __mmask8 mask
 *      struct rbdIntegralKahanAccVNdAvx512f *acc
 *      __m512d valA
 *      __m512d valB
 *
 * Output:
 *      struct rbdIntegralKahanAccVNdAvx512f *acc
 *
 * Description:
 *  This function accumulates the product (valA * valB) on active lanes using Kahan's method
 *  with fused multiply-subtract preserving inactive lanes exploiting amd64 AVX512F 512bit
 *
 * Parameters:
 *      mask: AVX512F 8-bit mask used during current step
 *      acc: Kahan summation accumulator
 *      valA: first factor to be multiplied
 *      valB: second factor to be multiplied
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("avx512f") void rbdIntegralKahanAddMulVNdAvx512f(
        __mmask8 mask,
        struct rbdIntegralKahanAccVNdAvx512f *acc,
        __m512d valA,
        __m512d valB)
{
    __m512d vNdY;
    __m512d vNdTSum;

    /* Accumulate the product (valA * valB) using Kahan's method preserving inactive lanes */
    vNdY = _mm512_maskz_fmsub_pd(mask, valA, valB, acc->c);
    vNdTSum = _mm512_mask_add_pd(acc->sum, mask, acc->sum, vNdY);
    acc->c = _mm512_mask_sub_pd(acc->c, mask, _mm512_maskz_sub_pd(mask, vNdTSum, acc->sum), vNdY);
    acc->sum = vNdTSum;
}

/**
 * rbdIntegralKahanFinalizeVNdAvx512f
 *
 * Finalize the compensated accumulated sum using Kahan's method with amd64 AVX512F 512bit
 *
 * Input:
 *      __mmask8 mask
 *      const struct rbdIntegralKahanAccVNdAvx512f *acc
 *
 * Output:
 *      None
 *
 * Description:
 *  This function finalizes the computation of the compensated accumulated sum
 *  exploiting amd64 AVX512F 512bit
 *
 * Parameters:
 *      mask: AVX512F 8-bit mask used during current step
 *      acc: Kahan summation accumulator
 *
 * Return (__m512d):
 *  The compensated accumulated sum
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("avx512f") __m512d rbdIntegralKahanFinalizeVNdAvx512f(
        __mmask8 mask,
        const struct rbdIntegralKahanAccVNdAvx512f *acc)
{
    /* Return the accumulated sum compensated using Kahan's method */
    return _mm512_maskz_sub_pd(mask, acc->sum, acc->c);
}

/**
 * rbdIntegralKahanPeekAddVNdAvx512f
 *
 * Add a value to a Kahan accumulator without mutating it with amd64 AVX512F 512bit
 *
 * Input:
 *      __mmask8 mask
 *      const struct rbdIntegralKahanAccVNdAvx512f *acc
 *      __m512d val
 *
 * Output:
 *      None
 *
 * Description:
 *  This function adds a value to a Kahan accumulator using Kahan's method
 *  without updating the accumulator exploiting amd64 AVX512F 512bit
 *
 * Parameters:
 *      mask: AVX512F 8-bit mask used during current step
 *      acc: Kahan summation accumulator
 *      val: value to be added
 *
 * Return (__m512d):
 *  The compensated accumulated sum
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("avx512f") __m512d rbdIntegralKahanPeekAddVNdAvx512f(
        __mmask8 mask,
        const struct rbdIntegralKahanAccVNdAvx512f *acc,
        __m512d val)
{
    struct rbdIntegralKahanAccVNdAvx512f tmp;

    /* Create a copy of the Kahan summation accumulator */
    tmp = *acc;
    /* Add the value to the temporary Kahan accumulator and finalize the result */
    rbdIntegralKahanAddVNdAvx512f(mask, &tmp, val);
    return rbdIntegralKahanFinalizeVNdAvx512f(mask, &tmp);
}

/**
 * rbdIntegralEvalForwardBroadcastVNdAvx512f
 *
 * Evaluate product of forward factors at the current time instant with amd64 AVX512F 512bit
 *
 * Input:
 *      __mmask8 mask
 *      const struct rbdIntegralConfig *config
 *      unsigned int time
 *
 * Output:
 *      None
 *
 * Description:
 *  This function evaluates the product of M forward factors included in the provided
 *  RBD integral configuration at the provided current time instant
 *  exploiting amd64 AVX512F 512bit
 *
 * Parameters:
 *      mask: AVX512F 8-bit mask used during current step
 *      config: RBD integral configuration
 *      time: current time instant
 *
 * Return (__m512d):
 *  The product of forward factors at the current time instant
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("avx512f") __m512d rbdIntegralEvalForwardBroadcastVNdAvx512f(
        __mmask8 mask,
        const struct rbdIntegralConfig *config,
        unsigned int time)
{
    __m512d vNdProd;
    unsigned int idx;

    /* The product of M forward factors is 1 when M is 0 */
    if (config->numForward == 0U) {
        return _mm512_mask_blend_pd(mask, v8dZeros, v8dOnes);
    }

    /* Perform the product of the M forward factors */
    vNdProd = _mm512_maskz_broadcastsd_pd(mask, _mm_load_sd(&config->forwardFactors[0][time]));
    for (idx = 1U; idx < config->numForward; ++idx) {
        vNdProd = _mm512_maskz_mul_pd(mask, vNdProd,
                _mm512_maskz_broadcastsd_pd(mask, _mm_load_sd(&config->forwardFactors[idx][time])));
    }

    return vNdProd;
}

/**
 * rbdIntegralEvalForwardVNdAvx512f
 *
 * Evaluate product of forward factors at (at most) 8 consecutive time instants
 * [time, ..., time + N - 1] with amd64 AVX512F 512bit
 *
 * Input:
 *      __mmask8 mask
 *      const struct rbdIntegralConfig *config
 *      unsigned int time
 *
 * Output:
 *      None
 *
 * Description:
 *  This function evaluates the product of M forward factors included in the
 *  provided RBD integral configuration at (at most) 8 consecutive time instants
 *  [time, ..., time + N - 1] exploiting amd64 AVX512F 512bit
 *
 * Parameters:
 *      mask: AVX512F 8-bit mask used during current step
 *      config: RBD integral configuration
 *      time: current time instant
 *
 * Return (__m512d):
 *  The product of forward factors at the current time instants
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("avx512f") __m512d rbdIntegralEvalForwardVNdAvx512f(
        __mmask8 mask,
        const struct rbdIntegralConfig *config,
        unsigned int time)
{
    __m512d vNdProd;
    unsigned int idx;

    /* The product of M forward factors is 1 when M is 0 */
    if (config->numForward == 0U) {
        return _mm512_mask_blend_pd(mask, v8dZeros, v8dOnes);
    }

    /* Perform the product of the M forward factors */
    vNdProd = _mm512_maskz_loadu_pd(mask, &config->forwardFactors[0][time]);
    for (idx = 1U; idx < config->numForward; ++idx) {
        vNdProd = _mm512_maskz_mul_pd(mask, vNdProd, _mm512_maskz_loadu_pd(mask, &config->forwardFactors[idx][time]));
    }

    return vNdProd;
}

/**
 * rbdIntegralEvalConvolvedBroadcastVNdAvx512f
 *
 * Evaluate product of convolved factors at the current shifted time instant (time - tau)
 * with amd64 AVX512F 512bit
 *
 * Input:
 *      __mmask8 mask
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
 *  exploiting amd64 AVX512F 512bit
 *
 * Parameters:
 *      mask: AVX512F 8-bit mask used during current step
 *      config: RBD integral configuration
 *      time: current time instant
 *      tau: current shift time instant
 *
 * Return (__m512d):
 *  The product of convolved factors at the current shifted time instant
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("avx512f") __m512d rbdIntegralEvalConvolvedBroadcastVNdAvx512f(
        __mmask8 mask,
        const struct rbdIntegralConfig *config,
        unsigned int time,
        unsigned int tau)
{
    __m512d vNdProd;
    unsigned int idx;
    unsigned int cIdx;

    /* The product of K convolved factors is 1 when K is 0 */
    if (config->numConvolved == 0U) {
        return _mm512_mask_blend_pd(mask, v8dZeros, v8dOnes);
    }

    /* Compute the index of the shifted time instant */
    cIdx = ((config->flags & RBD_INTEGRAL_FLAG_CONVOLVED_REVERSED) != 0U)
         ? ((config->numTimes - 1U - time) + tau)
         : (time - tau);

    /* Perform the product of the K convolved factors */
    vNdProd = _mm512_maskz_broadcastsd_pd(mask, _mm_load_sd(&config->convolvedFactors[0][cIdx]));
    for (idx = 1U; idx < config->numConvolved; ++idx) {
        vNdProd = _mm512_maskz_mul_pd(mask, vNdProd,
                _mm512_maskz_broadcastsd_pd(mask, _mm_load_sd(&config->convolvedFactors[idx][cIdx])));
    }

    return vNdProd;
}

/**
 * rbdIntegralEvalConvolvedBlockVNdAvx512f
 *
 * Evaluate product of convolved factors for (at most) 8 consecutive target instants
 * [time + count - 1, ..., time] at shift tau with amd64 AVX512F 512bit
 *
 * Input:
 *      __mmask8 mask
 *      unsigned int count
 *      __m512i vNiRevIdx
 *      const struct rbdIntegralConfig *config
 *      unsigned int time
 *      unsigned int tau
 *
 * Output:
 *      None
 *
 * Description:
 *  This function evaluates the product of K convolved factors included in the
 *  provided RBD integral configuration for count consecutive target instants
 *  [time + count - 1, ..., time] at shift tau exploiting amd64 AVX512F 512bit.
 *  Lane k (0 <= k < count) receives G(time + count - 1 - k - tau).
 *
 * Parameters:
 *      mask: AVX512F 8-bit mask used during current step
 *      count: number of active lanes (1 <= count <= 8)
 *      vNiRevIdx: lane-reversal permutation vector for count active lanes
 *      config: RBD integral configuration
 *      time: current time instant
 *      tau: current shift time instant
 *
 * Return (__m512d):
 *  The product of convolved factors at the current shifted time instants
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("avx512f") __m512d rbdIntegralEvalConvolvedBlockVNdAvx512f(
        __mmask8 mask,
        unsigned int count,
        __m512i vNiRevIdx,
        const struct rbdIntegralConfig *config,
        unsigned int time,
        unsigned int tau)
{
    __m512d vNdProd;
    unsigned int idx;
    unsigned int baseIdx;

    /* The product of K convolved factors is 1 when K is 0 */
    if (config->numConvolved == 0U) {
        return _mm512_mask_blend_pd(mask, v8dZeros, v8dOnes);
    }

    /* Are the convolved factors already reversed? */
    if ((config->flags & RBD_INTEGRAL_FLAG_CONVOLVED_REVERSED) != 0U) {
        /* Base time (time + count - 1 - \tau) corresponds to index (numTimes - count - time + \tau) */
        baseIdx = (config->numTimes - count - time) + tau;
        /* Perform the product of the K convolved factors */
        vNdProd = _mm512_maskz_loadu_pd(mask, &config->convolvedFactors[0][baseIdx]);
        for (idx = 1U; idx < config->numConvolved; ++idx) {
            vNdProd = _mm512_maskz_mul_pd(mask, vNdProd, _mm512_maskz_loadu_pd(mask, &config->convolvedFactors[idx][baseIdx]));
        }
        return vNdProd;
    }

    /* Base time (time + count - 1 - \tau) corresponds to index (time - \tau) */
    baseIdx = time - tau;
    /* Perform the product of the K convolved factors */
    vNdProd = _mm512_maskz_loadu_pd(mask, &config->convolvedFactors[0][baseIdx]);
    for (idx = 1U; idx < config->numConvolved; ++idx) {
        vNdProd = _mm512_maskz_mul_pd(mask, vNdProd, _mm512_maskz_loadu_pd(mask, &config->convolvedFactors[idx][baseIdx]));
    }
    /* Reverse active lanes to get K convolved factors at [time + count - 1 - \tau, ..., time - \tau] */
    return _mm512_maskz_permutexvar_pd(mask, vNiRevIdx, vNdProd);
}

/**
 * rbdIntegralForwardStepVNdAvx512f
 *
 * Process (at most) 8 consecutive forward-only (K == 0) trapezoidal integral instants
 * with amd64 AVX512F 512bit
 *
 * Input:
 *      __mmask8 mask
 *      const struct rbdIntegralConfig *config
 *      struct rbdIntegralKahanAccVNdAvx512f *acc
 *      __m512d vNdDeltaT
 *      unsigned int idx
 *
 * Output:
 *      struct rbdIntegralKahanAccVNdAvx512f *acc
 *      double *output
 *
 * Description:
 *  This function performs an 8-lane masked Hillis-Steele prefix-scan over forward factors
 *  for (at most) 8 consecutive time instants, writes the scaled trapezoidal integral outputs
 *  for active lanes, and advances the running Kahan accumulator by the sum of all active lanes
 *  exploiting amd64 AVX512F 512bit
 *
 * Parameters:
 *      mask: AVX512F 8-bit mask used during current step
 *      config: RBD integral configuration
 *      acc: running Kahan summation accumulator (all lanes synchronized)
 *      vNdDeltaT: broadcasted deltaT vector
 *      idx: starting index in forward/output arrays
 *      output: output buffer
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("avx512f") void rbdIntegralForwardStepVNdAvx512f(
        __mmask8 mask,
        const struct rbdIntegralConfig *config,
        struct rbdIntegralKahanAccVNdAvx512f *acc,
        __m512d vNdDeltaT,
        unsigned int idx,
        double *output)
{
    __m512i vNiShift1;
    __m512i vNiShift2;
    __m512i vNiShift4;
    __m512i vNiLane7;
    __m512d vNdCurr;
    __m512d vNdInc;
    __m512d vNdExc;
    __m512d vNdDelta;
    __m512d vNdBlockSum;
    __m512d vNdOut;

    vNiShift1 = _mm512_set_epi64(6, 5, 4, 3, 2, 1, 0, 0);
    vNiShift2 = _mm512_set_epi64(5, 4, 3, 2, 1, 0, 0, 0);
    vNiShift4 = _mm512_set_epi64(3, 2, 1, 0, 0, 0, 0, 0);
    vNiLane7 = _mm512_set1_epi64(7);

    /* Load [f0, ..., f7] (zero-padded on inactive lanes) */
    vNdCurr = rbdIntegralEvalForwardVNdAvx512f(mask, config, idx);
    /* Compute inclusive prefix [f0, f0+f1, ..., f0+...+f7] via 3-stage Hillis-Steele scan */
    vNdInc = _mm512_add_pd(vNdCurr, _mm512_maskz_permutexvar_pd((__mmask8)0xFEU, vNiShift1, vNdCurr));
    vNdInc = _mm512_add_pd(vNdInc, _mm512_maskz_permutexvar_pd((__mmask8)0xFCU, vNiShift2, vNdInc));
    vNdInc = _mm512_add_pd(vNdInc, _mm512_maskz_permutexvar_pd((__mmask8)0xF0U, vNiShift4, vNdInc));

    /* Derive exclusive prefix [0, f0, f0+f1, ..., f0+...+f6] and trapezoidal deltas */
    vNdExc = _mm512_maskz_permutexvar_pd((__mmask8)0xFEU, vNiShift1, vNdInc);
    vNdDelta = _mm512_maskz_fmadd_pd(mask, vNdCurr, v8dHalfs, vNdExc);

    /* Compute and store output[idx .. idx + N - 1] */
    vNdOut = _mm512_maskz_mul_pd(mask, rbdIntegralKahanPeekAddVNdAvx512f(mask, acc, vNdDelta), vNdDeltaT);
    _mm512_mask_storeu_pd(&output[idx], mask, vNdOut);

    /* Broadcast total active sum (Lane 7 of vNdInc) and advance running Kahan state */
    vNdBlockSum = _mm512_permutexvar_pd(vNiLane7, vNdInc);
    rbdIntegralKahanAddVNdAvx512f((__mmask8)0xFFU, acc, vNdBlockSum);
}

/**
 * rbdIntegralApplyOffsetStepVNdAvx512f
 *
 * Add constant offset to (at most) 8 consecutive output elements with amd64 AVX512F 512bit
 *
 * Input:
 *      __mmask8 mask
 *      __m512d vNdOffset
 *      unsigned int idx
 *
 * Output:
 *      double *output
 *
 * Description:
 *  This function adds the constant offset vNdOffset to active lanes of output[idx .. idx + N - 1]
 *  exploiting amd64 AVX512F 512bit
 *
 * Parameters:
 *      mask: AVX512F 8-bit mask used during current step
 *      vNdOffset: broadcasted constant offset
 *      idx: starting index in output buffer
 *      output: output buffer
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("avx512f") void rbdIntegralApplyOffsetStepVNdAvx512f(
        __mmask8 mask,
        __m512d vNdOffset,
        unsigned int idx,
        double *output)
{
    __m512d vNdVal;

    /* Add constant offset to active time instants */
    vNdVal = _mm512_maskz_loadu_pd(mask, &output[idx]);
    vNdVal = _mm512_maskz_add_pd(mask, vNdVal, vNdOffset);
    _mm512_mask_storeu_pd(&output[idx], mask, vNdVal);
}

/**
 * rbdIntegralReduceForwardStepVNdAvx512f
 *
 * Pre-multiply M forward factors at (at most) 8 consecutive time instants with amd64 AVX512F 512bit
 *
 * Input:
 *      __mmask8 mask
 *      const double * const *factors
 *      unsigned int numFactors
 *      unsigned int idx
 *
 * Output:
 *      double *output
 *
 * Description:
 *  This function pre-multiplies M forward factors at active lanes [idx .. idx + N - 1]
 *  exploiting amd64 AVX512F 512bit
 *
 * Parameters:
 *      mask: AVX512F 8-bit mask used during current step
 *      factors: array of M pointers to forward curves
 *      numFactors: number of forward curves (M)
 *      idx: starting time index
 *      output: output buffer
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("avx512f") void rbdIntegralReduceForwardStepVNdAvx512f(
        __mmask8 mask,
        const double * const *factors,
        unsigned int numFactors,
        unsigned int idx,
        double *output)
{
    __m512d vNdProd;
    unsigned int ii;

    /* Compute the product of all forward factors */
    vNdProd = _mm512_maskz_loadu_pd(mask, &factors[0][idx]);
    for (ii = 1U; ii < numFactors; ++ii) {
        vNdProd = _mm512_maskz_mul_pd(mask, vNdProd, _mm512_maskz_loadu_pd(mask, &factors[ii][idx]));
    }
    _mm512_mask_storeu_pd(&output[idx], mask, vNdProd);
}

/**
 * rbdIntegralPrepareReversedStepVNdAvx512f
 *
 * Pre-multiply K convolved factors and store in reversed order at (at most) 8 consecutive
 * time instants with amd64 AVX512F 512bit
 *
 * Input:
 *      __mmask8 mask
 *      unsigned int count
 *      __m512i vNiRevIdx
 *      const double * const *factors
 *      unsigned int numFactors
 *      unsigned int numTimes
 *      unsigned int idx
 *
 * Output:
 *      double *output
 *
 * Description:
 *  This function pre-multiplies K convolved factors at active lanes [idx .. idx + count - 1],
 *  reverses their lane order, and stores them in reversed position in output
 *  exploiting amd64 AVX512F 512bit
 *
 * Parameters:
 *      mask: AVX512F 8-bit mask used during current step
 *      count: number of active lanes (1 <= count <= 8)
 *      vNiRevIdx: lane-reversal permutation vector for count active lanes
 *      factors: array of K pointers to convolved curves
 *      numFactors: number of convolved curves (K)
 *      numTimes: total number of time instants (T)
 *      idx: starting time index
 *      output: reversed output buffer
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("avx512f") void rbdIntegralPrepareReversedStepVNdAvx512f(
        __mmask8 mask,
        unsigned int count,
        __m512i vNiRevIdx,
        const double * const *factors,
        unsigned int numFactors,
        unsigned int numTimes,
        unsigned int idx,
        double *output)
{
    __m512d vNdProd;
    unsigned int ii;

    /* Compute the product of all convolved factors and reverse the array */
    vNdProd = _mm512_maskz_loadu_pd(mask, &factors[0][idx]);
    for (ii = 1U; ii < numFactors; ++ii) {
        vNdProd = _mm512_maskz_mul_pd(mask, vNdProd, _mm512_maskz_loadu_pd(mask, &factors[ii][idx]));
    }
    vNdProd = _mm512_maskz_permutexvar_pd(mask, vNiRevIdx, vNdProd);
    _mm512_mask_storeu_pd(&output[numTimes - count - idx], mask, vNdProd);
}


/**
 * rbdIntegralPrepareV8dAvx512f
 *
 * Prepare a thread-safe read-only integral configuration before SMP execution with amd64 AVX512F 512bit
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
 *  reversed) into ws once in O(T) exploiting amd64 AVX512F 512bit.
 *
 * Parameters:
 *      srcConfig: source RBD integral configuration
 *      ws: optional reusable scratch workspace
 *      prepared: prepared thread-safe RBD integral data structure
 *
 * Return (int):
 *  0 if the thread-safe integral configuration has been successfully created, -1 otherwise
 */
HIDDEN FUNCTION_TARGET("avx512f") int rbdIntegralPrepareV8dAvx512f(
        const struct rbdIntegralConfig *srcConfig,
        struct rbdIntegralWorkspace *ws,
        struct rbdIntegralPrepared *prepared)
{
    unsigned char alreadyRev;

    /* Validate input parameters */
    if ((rbdIntegralValidateConfig(srcConfig) != 0) || (prepared == NULL)) {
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
            if (rbdIntegralReduceForwardVNdAvx512f(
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
            if (rbdIntegralPrepareReversedVNdAvx512f(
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
 * rbdIntegralRangeV8dAvx512f
 *
 * Compute trapezoidal integral over the half-open time range
 * [data->rangeStart, data->rangeEnd) with amd64 AVX512F 512bit
 *
 * Input:
 *      struct rbdIntegralData *data
 *
 * Output:
 *      struct rbdIntegralData *data
 *
 * Description:
 *  This function computes the trapezoidal integral over the half-open
 *  time range [data->rangeStart, data->rangeEnd) exploiting amd64 AVX512F 512bit
 *
 * Parameters:
 *      data: RBD integral batch data structure
 *
 * Return (int):
 *  0 if the RBD Integral has been successfully computed, -1 otherwise
 */
HIDDEN FUNCTION_TARGET("avx512f") int rbdIntegralRangeV8dAvx512f(struct rbdIntegralData *data)
{
    const struct rbdIntegralConfig *config;
    double *output;
    unsigned int rangeStart;
    unsigned int rangeEnd;
    struct rbdIntegralKahanAccVNdAvx512f acc;
    unsigned char isLocal;
    unsigned int idxStart;
    unsigned int idxEnd;
    unsigned int idx;
    __mmask8 mask;
    __m512d vNdDeltaT;

    /* Validate input parameters */
    if ((data == NULL) || (rbdIntegralValidateConfig(data->config) != 0) ||
        (data->output == NULL) || (data->rangeEnd > data->config->numTimes)) {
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
        acc.sum = _mm512_broadcastsd_pd(_mm_load_sd(&data->carry.sum));
        acc.c = _mm512_broadcastsd_pd(_mm_load_sd(&data->carry.c));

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
            rbdIntegralKahanAddMulVNdAvx512f((__mmask8)0xFFU, &acc,
                    rbdIntegralEvalForwardBroadcastVNdAvx512f((__mmask8)0xFFU, config, 0U), v8dHalfs);
            idx = 1U;
        }
        else {
            /* Resume directly from the accumulator */
            idx = idxStart;
        }

        vNdDeltaT = _mm512_broadcastsd_pd(_mm_load_sd(&config->deltaT));

        /* For each time instant to be processed (blocks of 8 time instants)... */
        while ((idx + V8D) <= idxEnd) {
            rbdIntegralForwardStepVNdAvx512f((__mmask8)0xFFU, config, &acc, vNdDeltaT, idx, output);
            idx += V8D;
        }

        /* Is (at least) 1 time instant remaining? */
        if (idx < idxEnd) {
            /* Compute mask for the management of the tail */
            mask = (__mmask8)_cvtu32_mask16((1U << (idxEnd - idx)) - 1U);
            rbdIntegralForwardStepVNdAvx512f(mask, config, &acc, vNdDeltaT, idx, output);
        }

        /* Store low lane back to scalar carry register */
        _mm_store_sd(&data->carry.sum, _mm512_castpd512_pd128(acc.sum));
        _mm_store_sd(&data->carry.c, _mm512_castpd512_pd128(acc.c));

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

    /* Equivalent-age path (EQUIVALENT_AGE flag set) */
    if ((config->flags & RBD_INTEGRAL_FLAG_EQUIVALENT_AGE) != 0U) {
        /* For each time instant to be processed (blocks of 8 time instants)... */
        while ((idx + V8D) <= rangeEnd) {
            /* Compute 8 consecutive equivalent-age integrals at once */
            _mm512_mask_storeu_pd(&output[idx], (__mmask8)0xFFU, rbdIntegralStepAgeVNdAvx512f((__mmask8)0xFFU, config, idx));
            idx += V8D;
        }
        /* Is (at least) 1 time instant remaining? */
        if (idx < rangeEnd) {
            /* Compute mask for the management of the tail */
            mask = (__mmask8)_cvtu32_mask16((1U << (rangeEnd - idx)) - 1U);
            /* Compute remaining equivalent-age integrals */
            _mm512_mask_storeu_pd(&output[idx], mask, rbdIntegralStepAgeVNdAvx512f(mask, config, idx));
        }
    }
    else {
        /* For each time instant to be processed (blocks of 8 time instants)... */
        while ((idx + V8D) <= rangeEnd) {
            /* Compute 8 consecutive convolution integrals at once */
            _mm512_mask_storeu_pd(&output[idx], (__mmask8)0xFFU, rbdIntegralStepVNdAvx512f((__mmask8)0xFFU, config, idx));
            idx += V8D;
        }
        /* Is (at least) 1 time instant remaining? */
        if (idx < rangeEnd) {
            /* Compute mask for the management of the tail */
            mask = (__mmask8)_cvtu32_mask16((1U << (rangeEnd - idx)) - 1U);
            /* Compute remaining convolution integrals */
            _mm512_mask_storeu_pd(&output[idx], mask, rbdIntegralStepVNdAvx512f(mask, config, idx));
        }
    }

    return 0;
}

/**
 * rbdIntegralApplyOffsetV8dAvx512f
 *
 * Add scaled carry prefix offset to an integral range with amd64 AVX512F 512bit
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
 *  exploiting amd64 AVX512F 512bit
 *
 * Parameters:
 *      data: RBD integral batch data structure
 *
 * Return (int):
 *  0 in case of successful computation, -1 otherwise
 */
HIDDEN FUNCTION_TARGET("avx512f") int rbdIntegralApplyOffsetV8dAvx512f(const struct rbdIntegralData *data)
{
    const struct rbdIntegralConfig *config;
    double *output;
    unsigned int rangeStart;
    unsigned int rangeEnd;
    unsigned int idxStart;
    unsigned int idxEnd;
    unsigned int idx;
    __mmask8 mask;
    __m128d v2dOffset;
    __m512d vNdOffset;

    /* Validate input parameters */
    if ((data == NULL) || (rbdIntegralValidateConfig(data->config) != 0) ||
        (data->output == NULL) || (data->rangeEnd > data->config->numTimes)) {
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
    if ((config->flags & RBD_INTEGRAL_FLAG_SLICE_LOCAL) != 0U) {
        idxStart = 0U;
        idxEnd = rangeEnd - rangeStart;
    }
    else {
        idxStart = rangeStart;
        idxEnd = rangeEnd;
    }

    /* Finalize and scale scalar prefix carry offset */
    v2dOffset = _mm_sub_sd(_mm_load_sd(&data->carry.sum), _mm_load_sd(&data->carry.c));
    v2dOffset = _mm_mul_sd(v2dOffset, _mm_load_sd(&config->deltaT));
    vNdOffset = _mm512_broadcastsd_pd(v2dOffset);

    /* For each time instant to be processed (blocks of 8 time instants)... */
    idx = idxStart;
    while ((idx + V8D) <= idxEnd) {
        rbdIntegralApplyOffsetStepVNdAvx512f((__mmask8)0xFFU, vNdOffset, idx, output);
        idx += V8D;
    }

    /* Is (at least) 1 time instant remaining? */
    if (idx < idxEnd) {
        /* Compute mask for the management of the tail */
        mask = (__mmask8)_cvtu32_mask16((1U << (idxEnd - idx)) - 1U);
        rbdIntegralApplyOffsetStepVNdAvx512f(mask, vNdOffset, idx, output);
    }

    return 0;
}

/**
 * rbdIntegralFftV8dAvx512f
 *
 * Compute trapezoidal integral through FFT convolution with amd64 AVX512F 512bit
 *
 * Input:
 *      const struct rbdIntegralData *data
 *
 * Output:
 *      None
 *
 * Description:
 *  This function computes the trapezoidal integral over the full time range
 *  [0, data->config->numTimes) through FFT convolution exploiting amd64 AVX512F 512bit
 *
 * Parameters:
 *      data: RBD integral batch data structure
 *
 * Return (int):
 *  0 in case of successful computation, -1 otherwise
 */
HIDDEN FUNCTION_TARGET("avx512f") int rbdIntegralFftV8dAvx512f(const struct rbdIntegralData *data)
{
    unsigned int numTimes;
    unsigned int numSamples;
    unsigned int ii;
    unsigned int rem;
    unsigned int log2NumSamples;
    unsigned char isRev;
    struct rbdComplexCurve buf;
    struct rbdComplexCurve tw;
    const double *f;
    const double *g;
    double *out;
    __mmask8 mask;
    __mmask8 anyBad;
    __m512i v8iRevIdx;
    __m512i v8iRevTail;
    __m512d v8dValF;
    __m512d v8dValG;
    __m512d v8dSumF;
    __m512d v8dSumG;
    __m512d v8dScaleF;
    __m512d v8dScaleG;
    __m512d v8dInvScaleF;
    __m512d v8dInvScaleG;
    __m512d v8dRe;
    __m512d v8dIm;
    __m512d v8dNegTol;
    __m512d v8dOutScale;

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
        v8dValG = _mm512_set_pd(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, g[0U], 0.5 * g[numTimes - 1U]);
    }
    else {
        v8dValG = _mm512_set_pd(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, g[numTimes - 1U], 0.5 * g[0U]);
    }
    v8dSumG = _mm512_mul_pd(v8dValG, v8dValG);

    if (f != NULL) {
        v8dValF = _mm512_set_pd(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, f[numTimes - 1U], 0.5 * f[0U]);
        v8dSumF = _mm512_mul_pd(v8dValF, v8dValF);
        for (ii = 1U; (ii + V8D) <= (numTimes - 1U); ii += V8D) {
            v8dValF = _mm512_loadu_pd(&f[ii]);
            v8dValG = _mm512_loadu_pd(&g[ii]);
            v8dSumF = _mm512_fmadd_pd(v8dValF, v8dValF, v8dSumF);
            v8dSumG = _mm512_fmadd_pd(v8dValG, v8dValG, v8dSumG);
        }
        if (ii < (numTimes - 1U)) {
            mask = (__mmask8)((1U << ((numTimes - 1U) - ii)) - 1U);
            v8dValF = _mm512_maskz_loadu_pd(mask, &f[ii]);
            v8dValG = _mm512_maskz_loadu_pd(mask, &g[ii]);
            v8dSumF = _mm512_fmadd_pd(v8dValF, v8dValF, v8dSumF);
            v8dSumG = _mm512_fmadd_pd(v8dValG, v8dValG, v8dSumG);
        }
        v8dSumF = _mm512_set1_pd(_mm512_reduce_add_pd(v8dSumF));
    }
    else {
        v8dSumF = _mm512_set1_pd(0.25 + (double)(numTimes - 1U));
        for (ii = 1U; (ii + V8D) <= (numTimes - 1U); ii += V8D) {
            v8dValG = _mm512_loadu_pd(&g[ii]);
            v8dSumG = _mm512_fmadd_pd(v8dValG, v8dValG, v8dSumG);
        }
        if (ii < (numTimes - 1U)) {
            mask = (__mmask8)((1U << ((numTimes - 1U) - ii)) - 1U);
            v8dValG = _mm512_maskz_loadu_pd(mask, &g[ii]);
            v8dSumG = _mm512_fmadd_pd(v8dValG, v8dValG, v8dSumG);
        }
    }
    v8dSumG = _mm512_set1_pd(_mm512_reduce_add_pd(v8dSumG));

    /* Trivial zero-factor exit: skips buffer allocation, twiddles, and both FFTs */
    if ((_mm512_cvtsd_f64(v8dSumF) == 0.0) || (_mm512_cvtsd_f64(v8dSumG) == 0.0)) {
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
    v8dScaleF = _mm512_sqrt_pd(v8dSumF);
    v8dScaleG = _mm512_sqrt_pd(v8dSumG);
    v8dInvScaleF = _mm512_div_pd(v8dOnes, v8dScaleF);
    v8dInvScaleG = _mm512_div_pd(v8dOnes, v8dScaleG);
    if (isRev != 0U) {
        v8iRevIdx = _mm512_set_epi64(0LL, 1LL, 2LL, 3LL, 4LL, 5LL, 6LL, 7LL);
        if (f != NULL) {
            _mm_store_sd(&buf.re[0U], _mm_mul_sd(_mm_mul_sd(_mm_load_sd(&f[0U]), v2dHalfs), _mm512_castpd512_pd128(v8dInvScaleF)));
            _mm_store_sd(&buf.im[0U], _mm_mul_sd(_mm_mul_sd(_mm_load_sd(&g[numTimes - 1U]), v2dHalfs), _mm512_castpd512_pd128(v8dInvScaleG)));
            for (ii = 1U; (ii + V8D) <= numTimes; ii += V8D) {
                v8dValG = _mm512_loadu_pd(&g[numTimes - 8U - ii]);
                v8dValG = _mm512_permutexvar_pd(v8iRevIdx, v8dValG);
                _mm512_storeu_pd(&buf.re[ii], _mm512_mul_pd(_mm512_loadu_pd(&f[ii]), v8dInvScaleF));
                _mm512_storeu_pd(&buf.im[ii], _mm512_mul_pd(v8dValG, v8dInvScaleG));
            }
            if (ii < numTimes) {
                rem = numTimes - ii;
                mask = (__mmask8)((1U << rem) - 1U);
                v8iRevTail = _mm512_sub_epi64(_mm512_set1_epi64((long long)(rem - 1U)), _mm512_set_epi64(7LL, 6LL, 5LL, 4LL, 3LL, 2LL, 1LL, 0LL));
                v8dValG = _mm512_maskz_loadu_pd(mask, &g[0U]);
                v8dValG = _mm512_maskz_permutexvar_pd(mask, v8iRevTail, v8dValG);
                _mm512_mask_storeu_pd(&buf.re[ii], mask, _mm512_mul_pd(_mm512_maskz_loadu_pd(mask, &f[ii]), v8dInvScaleF));
                _mm512_mask_storeu_pd(&buf.im[ii], mask, _mm512_mul_pd(v8dValG, v8dInvScaleG));
            }
        }
        else {
            _mm_store_sd(&buf.re[0U], _mm_mul_sd(v2dHalfs, _mm512_castpd512_pd128(v8dInvScaleF)));
            _mm_store_sd(&buf.im[0U], _mm_mul_sd(_mm_mul_sd(_mm_load_sd(&g[numTimes - 1U]), v2dHalfs), _mm512_castpd512_pd128(v8dInvScaleG)));
            for (ii = 1U; (ii + V8D) <= numTimes; ii += V8D) {
                v8dValG = _mm512_loadu_pd(&g[numTimes - 8U - ii]);
                v8dValG = _mm512_permutexvar_pd(v8iRevIdx, v8dValG);
                _mm512_storeu_pd(&buf.re[ii], v8dInvScaleF);
                _mm512_storeu_pd(&buf.im[ii], _mm512_mul_pd(v8dValG, v8dInvScaleG));
            }
            if (ii < numTimes) {
                rem = numTimes - ii;
                mask = (__mmask8)((1U << rem) - 1U);
                v8iRevTail = _mm512_sub_epi64(_mm512_set1_epi64((long long)(rem - 1U)), _mm512_set_epi64(7LL, 6LL, 5LL, 4LL, 3LL, 2LL, 1LL, 0LL));
                v8dValG = _mm512_maskz_loadu_pd(mask, &g[0U]);
                v8dValG = _mm512_maskz_permutexvar_pd(mask, v8iRevTail, v8dValG);
                _mm512_mask_storeu_pd(&buf.re[ii], mask, v8dInvScaleF);
                _mm512_mask_storeu_pd(&buf.im[ii], mask, _mm512_mul_pd(v8dValG, v8dInvScaleG));
            }
        }
    }
    else {
        if (f != NULL) {
            _mm_store_sd(&buf.re[0U], _mm_mul_sd(_mm_mul_sd(_mm_load_sd(&f[0U]), v2dHalfs), _mm512_castpd512_pd128(v8dInvScaleF)));
            _mm_store_sd(&buf.im[0U], _mm_mul_sd(_mm_mul_sd(_mm_load_sd(&g[0U]), v2dHalfs), _mm512_castpd512_pd128(v8dInvScaleG)));
            for (ii = 1U; (ii + V8D) <= numTimes; ii += V8D) {
                _mm512_storeu_pd(&buf.re[ii], _mm512_mul_pd(_mm512_loadu_pd(&f[ii]), v8dInvScaleF));
                _mm512_storeu_pd(&buf.im[ii], _mm512_mul_pd(_mm512_loadu_pd(&g[ii]), v8dInvScaleG));
            }
            if (ii < numTimes) {
                mask = (__mmask8)((1U << (numTimes - ii)) - 1U);
                _mm512_mask_storeu_pd(&buf.re[ii], mask, _mm512_mul_pd(_mm512_maskz_loadu_pd(mask, &f[ii]), v8dInvScaleF));
                _mm512_mask_storeu_pd(&buf.im[ii], mask, _mm512_mul_pd(_mm512_maskz_loadu_pd(mask, &g[ii]), v8dInvScaleG));
            }
        }
        else {
            _mm_store_sd(&buf.re[0U], _mm_mul_sd(v2dHalfs, _mm512_castpd512_pd128(v8dInvScaleF)));
            _mm_store_sd(&buf.im[0U], _mm_mul_sd(_mm_mul_sd(_mm_load_sd(&g[0U]), v2dHalfs), _mm512_castpd512_pd128(v8dInvScaleG)));
            for (ii = 1U; (ii + V8D) <= numTimes; ii += V8D) {
                _mm512_storeu_pd(&buf.re[ii], v8dInvScaleF);
                _mm512_storeu_pd(&buf.im[ii], _mm512_mul_pd(_mm512_loadu_pd(&g[ii]), v8dInvScaleG));
            }
            if (ii < numTimes) {
                mask = (__mmask8)((1U << (numTimes - ii)) - 1U);
                _mm512_mask_storeu_pd(&buf.re[ii], mask, v8dInvScaleF);
                _mm512_mask_storeu_pd(&buf.im[ii], mask, _mm512_mul_pd(_mm512_maskz_loadu_pd(mask, &g[ii]), v8dInvScaleG));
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

    /* Pointwise square: $Z^2$ (tail handles numSamples == 4 when numTimes == 2) */
    for (ii = 0U; (ii + V8D) <= numSamples; ii += V8D) {
        v8dRe = _mm512_loadu_pd(&buf.re[ii]);
        v8dIm = _mm512_loadu_pd(&buf.im[ii]);
        _mm512_storeu_pd(&buf.re[ii], _mm512_fmsub_pd(v8dRe, v8dRe, _mm512_mul_pd(v8dIm, v8dIm)));
        _mm512_storeu_pd(&buf.im[ii], _mm512_mul_pd(v8dTwos, _mm512_mul_pd(v8dRe, v8dIm)));
    }
    if (ii < numSamples) {
        mask = (__mmask8)((1U << (numSamples - ii)) - 1U);
        v8dRe = _mm512_maskz_loadu_pd(mask, &buf.re[ii]);
        v8dIm = _mm512_maskz_loadu_pd(mask, &buf.im[ii]);
        _mm512_mask_storeu_pd(&buf.re[ii], mask, _mm512_fmsub_pd(v8dRe, v8dRe, _mm512_mul_pd(v8dIm, v8dIm)));
        _mm512_mask_storeu_pd(&buf.im[ii], mask, _mm512_mul_pd(v8dTwos, _mm512_mul_pd(v8dRe, v8dIm)));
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
    v8dNegTol = _mm512_set1_pd(-128.0 * DBL_EPSILON * (double)log2NumSamples);
    anyBad = (__mmask8)0U;
    for (ii = 1U; (ii + V8D) <= numTimes; ii += V8D) {
        anyBad = (__mmask8)(anyBad | _mm512_cmp_pd_mask(_mm512_loadu_pd(&buf.im[ii]), v8dNegTol, _CMP_LT_OQ));
    }
    if (ii < numTimes) {
        mask = (__mmask8)((1U << (numTimes - ii)) - 1U);
        anyBad = (__mmask8)(anyBad | _mm512_mask_cmp_pd_mask(mask, _mm512_maskz_loadu_pd(mask, &buf.im[ii]), v8dNegTol, _CMP_LT_OQ));
    }
    if (anyBad != (__mmask8)0U) {
        free(buf.re);
        free(buf.im);
        free(tw.re);
        free(tw.im);
        return -1;
    }

    /* Extract causal linear convolution with trapezoidal scaling */
    v8dOutScale = _mm512_mul_pd(_mm512_set1_pd(0.5 * data->config->deltaT), _mm512_mul_pd(v8dScaleF, v8dScaleG));
    out[0U] = 0.0;
    for (ii = 1U; (ii + V8D) <= numTimes; ii += V8D) {
        _mm512_storeu_pd(&out[ii], _mm512_max_pd(_mm512_mul_pd(v8dOutScale, _mm512_loadu_pd(&buf.im[ii])), v8dZeros));
    }
    if (ii < numTimes) {
        mask = (__mmask8)((1U << (numTimes - ii)) - 1U);
        _mm512_mask_storeu_pd(&out[ii], mask, _mm512_max_pd(_mm512_mul_pd(v8dOutScale, _mm512_maskz_loadu_pd(mask, &buf.im[ii])), v8dZeros));
    }

    free(buf.re);
    free(buf.im);
    free(tw.re);
    free(tw.im);
    return 0;
}


/**
 * rbdIntegralReduceForwardVNdAvx512f
 *
 * Pre-multiply M forward factors into a single array in O(T * M) with amd64 AVX512F 512bit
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
 *  exploiting amd64 AVX512F 512bit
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
static FUNCTION_TARGET("avx512f") int rbdIntegralReduceForwardVNdAvx512f(
        const double * const *factors,
        unsigned int numFactors,
        unsigned int numTimes,
        double *output)
{
    unsigned int idx;
    __mmask8 mask;

    /* Early exit if a single forward factor is provided */
    if (numFactors == 1U) {
        RBD_MEMCPY(output, factors[0], sizeof(double) * numTimes);
        return 0;
    }

    /* For each time instant to be processed (blocks of 8 time instants)... */
    idx = 0U;
    while ((idx + V8D) <= numTimes) {
        rbdIntegralReduceForwardStepVNdAvx512f((__mmask8)0xFFU, factors, numFactors, idx, output);
        idx += V8D;
    }

    /* Is (at least) 1 time instant remaining? */
    if (idx < numTimes) {
        /* Compute mask for the management of the tail */
        mask = (__mmask8)_cvtu32_mask16((1U << (numTimes - idx)) - 1U);
        rbdIntegralReduceForwardStepVNdAvx512f(mask, factors, numFactors, idx, output);
    }

    return 0;
}

/**
 * rbdIntegralPrepareReversedVNdAvx512f
 *
 * Pre-multiply K convolved factors and optionally flip them into reversed order
 * with amd64 AVX512F 512bit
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
 *  exploiting amd64 AVX512F 512bit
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
static FUNCTION_TARGET("avx512f") int rbdIntegralPrepareReversedVNdAvx512f(
        const double * const *factors,
        unsigned int numFactors,
        unsigned int numTimes,
        unsigned char alreadyReversed,
        double *output)
{
    unsigned int idx;
    unsigned int rem;
    __mmask8 mask;
    __m512i vNiIdentity;
    __m512i vNiRevFull;
    __m512i vNiRevTail;

    /* If already reversed, reuse forward reduction directly */
    if (alreadyReversed != 0U) {
        return rbdIntegralReduceForwardVNdAvx512f(factors, numFactors, numTimes, output);
    }

    vNiIdentity = _mm512_set_epi64(7, 6, 5, 4, 3, 2, 1, 0);
    vNiRevFull = _mm512_set_epi64(0, 1, 2, 3, 4, 5, 6, 7);

    /* For each time instant to be processed (blocks of 8 time instants)... */
    idx = 0U;
    while ((idx + V8D) <= numTimes) {
        rbdIntegralPrepareReversedStepVNdAvx512f((__mmask8)0xFFU, V8D, vNiRevFull, factors, numFactors, numTimes, idx, output);
        idx += V8D;
    }

    /* Is (at least) 1 time instant remaining? */
    if (idx < numTimes) {
        /* Compute mask and reversal index vector for the management of the tail */
        rem = numTimes - idx;
        mask = (__mmask8)_cvtu32_mask16((1U << rem) - 1U);
        vNiRevTail = _mm512_maskz_sub_epi64(mask, _mm512_set1_epi64((long long)rem - 1), vNiIdentity);
        rbdIntegralPrepareReversedStepVNdAvx512f(mask, rem, vNiRevTail, factors, numFactors, numTimes, idx, output);
    }

    return 0;
}

/**
 * rbdIntegralStepVNdAvx512f
 *
 * Compute trapezoidal integral at (at most) eight consecutive time instants with amd64 AVX512F 512bit
 *
 * Input:
 *      __mmask8 mask
 *      const struct rbdIntegralConfig *config
 *      unsigned int time
 *
 * Output:
 *      None
 *
 * Description:
 *  This function computes (at most) eight trapezoidal integrals:
 *  - I(t) = \int_0^t{\prod_{i=0}^{M-1}{f_i(\tau)} \cdot \prod_{j=0}^{K-1}{h_j(t-\tau)} d\tau}
 *  - I(t+1) = \int_0^{t+1}{\prod_{i=0}^{M-1}{f_i(\tau)} \cdot \prod_{j=0}^{K-1}{h_j(t+1-\tau)} d\tau}
 *  - ...
 *  - I(t+7) = \int_0^{t+7}{\prod_{i=0}^{M-1}{f_i(\tau)} \cdot \prod_{j=0}^{K-1}{h_j(t+7-\tau)} d\tau}
 *  using internal Kahan compensated summation exploiting amd64 AVX512F 512bit
 *
 * Parameters:
 *      mask: AVX512F 8-bit mask used during current step
 *      config: RBD integral configuration
 *      time: current time instant
 *
 * Return (__m512d):
 *  Computed integral values
 */
static FUNCTION_TARGET("avx512f") __m512d rbdIntegralStepVNdAvx512f(
        __mmask8 mask,
        const struct rbdIntegralConfig *config,
        unsigned int time)
{
    struct rbdIntegralKahanAccVNdAvx512f acc;
    unsigned int L;
    unsigned int tau;
    unsigned int step;
    unsigned int stepCount;
    unsigned int base;
    unsigned int ii;
    const double *fwd;
    const double *conv;
    __mmask8 stepMask;
    __m512i vNiIdentity;
    __m512i vNiRevIdx;
    __m512i vNiStepRev;
    __m512d vNdFwd;
    __m512d vNdConv;
    __m512d vNdBlk;
    __m512d vNdRes;

    /* Count active contiguous lanes L (1 <= L <= 8) and build reversal permutation [L-1, ..., 0] */
    L = (unsigned int)cntto((unsigned int)mask);
    vNiIdentity = _mm512_set_epi64(7, 6, 5, 4, 3, 2, 1, 0);
    vNiRevIdx = _mm512_maskz_sub_epi64(mask, _mm512_set1_epi64((long long)L - 1), vNiIdentity);

    /* Initialize the Kahan summation accumulator (Lane k accumulates I(t + L - 1 - k)) */
    rbdIntegralKahanInitVNdAvx512f(&acc);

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
        base = config->numTimes - L - time;

        /* Perform Blocked Kahan accumulation */
        tau = 1U;
        /* For each internal time instant inside a full Kahan Block... */
        while ((tau + RBD_INTEGRAL_KAHAN_BLOCK) <= time) {
            /* Initialize Blocked Kahan value */
            vNdBlk = v8dZeros;
            /* For each time instant inside the current Kahan Block... */
            for (ii = 0U; ii < RBD_INTEGRAL_KAHAN_BLOCK; ++ii) {
                /* Retrieve the forward and convolved factors */
                vNdFwd = _mm512_maskz_broadcastsd_pd(mask, _mm_load_sd(&fwd[tau + ii]));
                vNdConv = _mm512_maskz_loadu_pd(mask, &conv[base + tau + ii]);
                /* Accumulate the product of forward and convolved factors */
                vNdBlk = _mm512_maskz_fmadd_pd(mask, vNdFwd, vNdConv, vNdBlk);
            }
            /* Add the block accumulation to the Blocked Kahan accumulator, with weight 1 (internal node) */
            rbdIntegralKahanAddVNdAvx512f(mask, &acc, vNdBlk);
            tau += RBD_INTEGRAL_KAHAN_BLOCK;
        }
        /* Are there internal time instants remaining? */
        if (tau < time) {
            /* Initialize Blocked Kahan value */
            vNdBlk = v8dZeros;
            /* For each remaining time instant inside the current Kahan Block... */
            for (; tau < time; ++tau) {
                /* Retrieve the forward and convolved factors */
                vNdFwd = _mm512_maskz_broadcastsd_pd(mask, _mm_load_sd(&fwd[tau]));
                vNdConv = _mm512_maskz_loadu_pd(mask, &conv[base + tau]);
                /* Accumulate the product of forward and convolved factors */
                vNdBlk = _mm512_maskz_fmadd_pd(mask, vNdFwd, vNdConv, vNdBlk);
            }
            /* Add the block accumulation to the Blocked Kahan accumulator, with weight 1 (internal node) */
            rbdIntegralKahanAddVNdAvx512f(mask, &acc, vNdBlk);
        }

        /* Left boundary node: tau = 0, weight is 0.5 for all active lanes */
        /* Retrieve the forward and convolved factors */
        vNdFwd = _mm512_maskz_broadcastsd_pd(mask, _mm_load_sd(&fwd[0]));
        vNdConv = _mm512_maskz_loadu_pd(mask, &conv[base]);
        /* Compute the product of forward and convolved factors for the left-most bound */
        vNdBlk = _mm512_maskz_mul_pd(mask, vNdFwd, vNdConv);

        /* Right boundary node: [0.5*F(t+L-1)*G(0), ..., 0.5*F(t)*G(0)] */
        /* Retrieve the forward and convolved factors */
        vNdFwd = _mm512_maskz_permutexvar_pd(mask, vNiRevIdx, _mm512_maskz_loadu_pd(mask, &fwd[time]));
        vNdConv = _mm512_maskz_broadcastsd_pd(mask, _mm_load_sd(&conv[base + time + L - 1U]));
        /* Accumulate the product of forward and convolved factors */
        vNdBlk = _mm512_maskz_fmadd_pd(mask, vNdFwd, vNdConv, vNdBlk);

        /* Multiply the block accumulation for 0.5 (external nodes) */
        vNdBlk = _mm512_maskz_mul_pd(mask, vNdBlk, v8dHalfs);

        /* Extra internal triangular nodes at tau = t + step (step = 0 .. L - 2), weight is 1.0 */
        for (step = 0U; (step + 1U) < L; ++step) {
            /* Active lanes 0 .. (L - 2 - step) receive F(t + step) * G(stepCount - k) */
            stepCount = L - 1U - step;
            stepMask = (__mmask8)_cvtu32_mask16((1U << stepCount) - 1U);

            /* Retrieve the forward and convolved factors */
            vNdFwd = _mm512_maskz_broadcastsd_pd(stepMask, _mm_load_sd(&fwd[time + step]));
            vNdConv = _mm512_maskz_loadu_pd(stepMask, &conv[base + time + step]);
            /* Accumulate the product of forward and convolved factors */
            vNdBlk = _mm512_mask3_fmadd_pd(vNdFwd, vNdConv, vNdBlk, stepMask);
        }

        /* Add the block accumulation to the Blocked Kahan accumulator */
        rbdIntegralKahanAddVNdAvx512f(mask, &acc, vNdBlk);
    }
    else {
        /* For each common internal time instant \tau... */
        for (tau = 1U; tau < time; ++tau) {
            /* Compute [\prod_{i=0}^{M-1}{f_i(\tau)}, ..., \prod_{i=0}^{M-1}{f_i(\tau)}] */
            vNdFwd = rbdIntegralEvalForwardBroadcastVNdAvx512f(mask, config, tau);
            /* Compute [\prod_{j=0}^{K-1}{h_j(t+L-1-\tau)}, ..., \prod_{j=0}^{K-1}{h_j(t-\tau)}] */
            vNdConv = rbdIntegralEvalConvolvedBlockVNdAvx512f(mask, L, vNiRevIdx, config, time, tau);
            /* Accumulate the product of products using Kahan summation */
            rbdIntegralKahanAddMulVNdAvx512f(mask, &acc, vNdFwd, vNdConv);
        }

        /* Left boundary node: tau = 0, weight is 0.5 for all active lanes */
        /* Compute [0.5 \cdot \prod_{i=0}^{M-1}{f_i(0)}, ..., 0.5 \cdot \prod_{i=0}^{M-1}{f_i(0)}] */
        vNdFwd = _mm512_maskz_mul_pd(mask, rbdIntegralEvalForwardBroadcastVNdAvx512f(mask, config, 0U), v8dHalfs);
        /* Compute [\prod_{j=0}^{K-1}{h_j(t+L-1)}, ..., \prod_{j=0}^{K-1}{h_j(t)}] */
        vNdConv = rbdIntegralEvalConvolvedBlockVNdAvx512f(mask, L, vNiRevIdx, config, time, 0U);
        /* Accumulate the product of products using Kahan summation */
        rbdIntegralKahanAddMulVNdAvx512f(mask, &acc, vNdFwd, vNdConv);

        /* Extra internal triangular nodes at tau = t + step (step = 0 .. L - 2), weight is 1.0 */
        for (step = 0U; (step + 1U) < L; ++step) {
            /* Active lanes 0 .. (L - 2 - step) receive F(t + step) * G(stepCount - k) */
            stepCount = L - 1U - step;
            stepMask = (__mmask8)_cvtu32_mask16((1U << stepCount) - 1U);
            vNiStepRev = _mm512_maskz_sub_epi64(stepMask, _mm512_set1_epi64((long long)stepCount - 1), vNiIdentity);

            /* Compute [\prod_{i=0}^{M-1}{f_i(t+step)}, ..., \prod_{i=0}^{M-1}{f_i(t+step)}] */
            vNdFwd = rbdIntegralEvalForwardBroadcastVNdAvx512f(stepMask, config, time + step);
            /* Compute [\prod_{j=0}^{K-1}{h_j(stepCount)}, ..., \prod_{j=0}^{K-1}{h_j(1)}] */
            vNdConv = rbdIntegralEvalConvolvedBlockVNdAvx512f(stepMask, stepCount, vNiStepRev, config, time + step + 1U, time + step);
            /* Accumulate the product of products using Kahan summation preserving inactive lanes */
            rbdIntegralKahanAddMulVNdAvx512f(stepMask, &acc, vNdFwd, vNdConv);
        }

        /* Right boundary node: [0.5*F(t+L-1)*G(0), ..., 0.5*F(t)*G(0)] */
        /* Compute [\prod_{i=0}^{M-1}{f_i(t+L-1)}, ..., \prod_{i=0}^{M-1}{f_i(t)}] */
        vNdFwd = _mm512_maskz_permutexvar_pd(mask, vNiRevIdx, rbdIntegralEvalForwardVNdAvx512f(mask, config, time));
        /* Compute [0.5 \cdot \prod_{j=0}^{K-1}{h_j(0)}, ..., 0.5 \cdot \prod_{j=0}^{K-1}{h_j(0)}] */
        vNdConv = _mm512_maskz_mul_pd(mask, rbdIntegralEvalConvolvedBroadcastVNdAvx512f(mask, config, time, time), v8dHalfs);
        /* Accumulate the product of products using Kahan summation */
        rbdIntegralKahanAddMulVNdAvx512f(mask, &acc, vNdFwd, vNdConv);
    }

    /* Finalize, scale by deltaT, and reverse active lanes to return [I(t), ..., I(t+L-1)] */
    vNdRes = _mm512_maskz_mul_pd(mask, rbdIntegralKahanFinalizeVNdAvx512f(mask, &acc),
            _mm512_broadcastsd_pd(_mm_load_sd(&config->deltaT)));
    return _mm512_maskz_permutexvar_pd(mask, vNiRevIdx, vNdRes);
}

/**
 * rbdIntegralStepAgeVNdAvx512f
 *
 * Compute trapezoidal integral with equivalent-age offset and linear interpolation
 * at up to 8 consecutive time instants [time .. time + L - 1] with amd64 AVX512F 512bit
 *
 * Input:
 *      __mmask8 mask
 *      const struct rbdIntegralConfig *config
 *      unsigned int time
 *
 * Output:
 *      None
 *
 * Description:
 *  This function computes the trapezoidal integral:
 *  - I(t) = \int_0^t{\prod_{i=0}^{M-1}{f_i(\tau)} \cdot h_0((t - \tau) + u(\tau) + \epsilon(\tau)) d\tau}
 *  at up to 8 consecutive time instants [time .. time + L - 1] using linear interpolation on h_0
 *  and internal Kahan compensated summation exploiting amd64 AVX512F 512bit
 *
 * Parameters:
 *      mask: AVX512F 8-bit mask of active contiguous lanes (1 <= L <= 8)
 *      config: RBD integral configuration (with RBD_INTEGRAL_FLAG_EQUIVALENT_AGE set)
 *      time: base time instant (must be >= 1)
 *
 * Return (__m512d):
 *  Computed integral values [I(time) .. I(time + L - 1)]
 */
static FUNCTION_TARGET("avx512f") __m512d rbdIntegralStepAgeVNdAvx512f(
        __mmask8 mask,
        const struct rbdIntegralConfig *config,
        unsigned int time)
{
    struct rbdIntegralKahanAccVNdAvx512f acc;
    unsigned int L;
    unsigned int tau;
    unsigned int step;
    unsigned int stepCount;
    unsigned int ii;
    size_t cIdx;
    const double *fwd;
    const double *conv;
    const unsigned int *ageOffsets;
    const double *ageFracs;
    __mmask8 stepMask;
    __m512i vNiIdentity32;
    __m512i vNiStepIdx;
    __m256i vIdx;
    __m512d vNdFwd;
    __m512d vNdC0;
    __m512d vNdC1;
    __m512d vNdEps;
    __m512d vNdConv;
    __m512d vNdBlk;

    /* Count active contiguous lanes L (1 <= L <= 8) */
    L = (unsigned int)cntto((unsigned int)mask);
    vNiIdentity32 = _mm512_set_epi32(0, 0, 0, 0, 0, 0, 0, 0, 7, 6, 5, 4, 3, 2, 1, 0);

    /* Initialize the Kahan summation accumulator (Lane k accumulates I(time + k)) */
    rbdIntegralKahanInitVNdAvx512f(&acc);

    conv = config->convolvedFactors[0];
    ageOffsets = config->ageOffsets;
    ageFracs = config->ageFracs;

    /* Fast path: single (or pre-reduced) forward factor with Blocked Kahan */
    if (config->numForward == 1U) {
        fwd = config->forwardFactors[0];

        /* Perform Blocked Kahan accumulation over common internal nodes tau in [1 .. time - 1] */
        tau = 1U;
        while ((tau + RBD_INTEGRAL_KAHAN_BLOCK) <= time) {
            vNdBlk = v8dZeros;
            for (ii = 0U; ii < RBD_INTEGRAL_KAHAN_BLOCK; ++ii) {
                cIdx = (size_t)(time - (tau + ii)) + (size_t)ageOffsets[tau + ii];
                vNdFwd = _mm512_maskz_broadcastsd_pd(mask, _mm_load_sd(&fwd[tau + ii]));
                vNdC0 = _mm512_maskz_loadu_pd(mask, &conv[cIdx]);
                vNdC1 = _mm512_maskz_loadu_pd(mask, &conv[cIdx + 1U]);
                vNdEps = _mm512_maskz_broadcastsd_pd(mask, _mm_load_sd(&ageFracs[tau + ii]));
                vNdConv = _mm512_maskz_fmadd_pd(mask, vNdEps, _mm512_maskz_sub_pd(mask, vNdC1, vNdC0), vNdC0);
                vNdBlk = _mm512_maskz_fmadd_pd(mask, vNdFwd, vNdConv, vNdBlk);
            }
            rbdIntegralKahanAddVNdAvx512f(mask, &acc, vNdBlk);
            tau += RBD_INTEGRAL_KAHAN_BLOCK;
        }
        if (tau < time) {
            vNdBlk = v8dZeros;
            for (; tau < time; ++tau) {
                cIdx = (size_t)(time - tau) + (size_t)ageOffsets[tau];
                vNdFwd = _mm512_maskz_broadcastsd_pd(mask, _mm_load_sd(&fwd[tau]));
                vNdC0 = _mm512_maskz_loadu_pd(mask, &conv[cIdx]);
                vNdC1 = _mm512_maskz_loadu_pd(mask, &conv[cIdx + 1U]);
                vNdEps = _mm512_maskz_broadcastsd_pd(mask, _mm_load_sd(&ageFracs[tau]));
                vNdConv = _mm512_maskz_fmadd_pd(mask, vNdEps, _mm512_maskz_sub_pd(mask, vNdC1, vNdC0), vNdC0);
                vNdBlk = _mm512_maskz_fmadd_pd(mask, vNdFwd, vNdConv, vNdBlk);
            }
            rbdIntegralKahanAddVNdAvx512f(mask, &acc, vNdBlk);
        }

        /* Left boundary node: tau = 0, weight 0.5 on all active lanes */
        cIdx = (size_t)time + (size_t)ageOffsets[0];
        vNdC0 = _mm512_maskz_loadu_pd(mask, &conv[cIdx]);
        if (ageFracs[0] != 0.0) {
            vNdC1 = _mm512_maskz_loadu_pd(mask, &conv[cIdx + 1U]);
            vNdEps = _mm512_maskz_broadcastsd_pd(mask, _mm_load_sd(&ageFracs[0]));
            vNdConv = _mm512_maskz_fmadd_pd(mask, vNdEps, _mm512_maskz_sub_pd(mask, vNdC1, vNdC0), vNdC0);
        }
        else {
            vNdConv = vNdC0;
        }
        vNdFwd = _mm512_maskz_broadcastsd_pd(mask, _mm_load_sd(&fwd[0]));
        vNdBlk = _mm512_maskz_mul_pd(mask, vNdFwd, vNdConv);

        /* Right boundary node: Lane k at tau = time + k, weight 0.5 (HW masked gather) */
        vIdx = _mm512_castsi512_si256(_mm512_maskz_loadu_epi32((__mmask16)mask, &ageOffsets[time]));
        vNdC0 = _mm512_mask_i32gather_pd(v8dZeros, mask, vIdx, conv, 8);
        vNdC1 = _mm512_mask_i32gather_pd(v8dZeros, mask, vIdx, &conv[1U], 8);
        vNdEps = _mm512_maskz_loadu_pd(mask, &ageFracs[time]);
        vNdConv = _mm512_maskz_fmadd_pd(mask, vNdEps, _mm512_maskz_sub_pd(mask, vNdC1, vNdC0), vNdC0);
        vNdFwd = _mm512_maskz_loadu_pd(mask, &fwd[time]);
        vNdBlk = _mm512_maskz_fmadd_pd(mask, vNdFwd, vNdConv, vNdBlk);

        /* Scale external nodes by trapezoidal weight 0.5 */
        vNdBlk = _mm512_maskz_mul_pd(mask, vNdBlk, v8dHalfs);

        /* Extra internal triangular nodes at tau = time + step (step = 0 .. L - 2), weight 1.0 */
        for (step = 0U; (step + 1U) < L; ++step) {
            /* Active lanes (step + 1) .. (L - 1) receive F(time + step) * H(u[time + step] + k - step) */
            stepCount = L - 1U - step;
            stepMask = (__mmask8)_cvtu32_mask16(((1U << stepCount) - 1U) << (step + 1U));
            cIdx = (size_t)ageOffsets[time + step];
            vNiStepIdx = _mm512_maskz_sub_epi32((__mmask16)stepMask, vNiIdentity32, _mm512_set1_epi32((int)step));
            vIdx = _mm512_castsi512_si256(vNiStepIdx);

            vNdFwd = _mm512_maskz_broadcastsd_pd(stepMask, _mm_load_sd(&fwd[time + step]));
            vNdC0 = _mm512_mask_i32gather_pd(v8dZeros, stepMask, vIdx, &conv[cIdx], 8);
            vNdC1 = _mm512_mask_i32gather_pd(v8dZeros, stepMask, vIdx, &conv[cIdx + 1U], 8);
            vNdEps = _mm512_maskz_broadcastsd_pd(stepMask, _mm_load_sd(&ageFracs[time + step]));
            vNdConv = _mm512_maskz_fmadd_pd(stepMask, vNdEps, _mm512_maskz_sub_pd(stepMask, vNdC1, vNdC0), vNdC0);
            vNdBlk = _mm512_mask3_fmadd_pd(vNdFwd, vNdConv, vNdBlk, stepMask);
        }

        rbdIntegralKahanAddVNdAvx512f(mask, &acc, vNdBlk);
    }
    else {
        /* Generic fallback for M == 0 or unreduced M > 1 */
        for (tau = 1U; tau < time; ++tau) {
            cIdx = (size_t)(time - tau) + (size_t)ageOffsets[tau];
            vNdFwd = rbdIntegralEvalForwardBroadcastVNdAvx512f(mask, config, tau);
            vNdC0 = _mm512_maskz_loadu_pd(mask, &conv[cIdx]);
            vNdC1 = _mm512_maskz_loadu_pd(mask, &conv[cIdx + 1U]);
            vNdEps = _mm512_maskz_broadcastsd_pd(mask, _mm_load_sd(&ageFracs[tau]));
            vNdConv = _mm512_maskz_fmadd_pd(mask, vNdEps, _mm512_maskz_sub_pd(mask, vNdC1, vNdC0), vNdC0);
            rbdIntegralKahanAddMulVNdAvx512f(mask, &acc, vNdFwd, vNdConv);
        }

        /* Left boundary node: tau = 0 */
        cIdx = (size_t)time + (size_t)ageOffsets[0];
        vNdC0 = _mm512_maskz_loadu_pd(mask, &conv[cIdx]);
        if (ageFracs[0] != 0.0) {
            vNdC1 = _mm512_maskz_loadu_pd(mask, &conv[cIdx + 1U]);
            vNdEps = _mm512_maskz_broadcastsd_pd(mask, _mm_load_sd(&ageFracs[0]));
            vNdConv = _mm512_maskz_fmadd_pd(mask, vNdEps, _mm512_maskz_sub_pd(mask, vNdC1, vNdC0), vNdC0);
        }
        else {
            vNdConv = vNdC0;
        }
        vNdFwd = _mm512_maskz_mul_pd(mask, rbdIntegralEvalForwardBroadcastVNdAvx512f(mask, config, 0U), v8dHalfs);
        rbdIntegralKahanAddMulVNdAvx512f(mask, &acc, vNdFwd, vNdConv);

        /* Right boundary node: Lane k at tau = time + k */
        vIdx = _mm512_castsi512_si256(_mm512_maskz_loadu_epi32((__mmask16)mask, &ageOffsets[time]));
        vNdC0 = _mm512_mask_i32gather_pd(v8dZeros, mask, vIdx, conv, 8);
        vNdC1 = _mm512_mask_i32gather_pd(v8dZeros, mask, vIdx, &conv[1U], 8);
        vNdEps = _mm512_maskz_loadu_pd(mask, &ageFracs[time]);
        vNdConv = _mm512_maskz_fmadd_pd(mask, vNdEps, _mm512_maskz_sub_pd(mask, vNdC1, vNdC0), vNdC0);
        vNdFwd = _mm512_maskz_mul_pd(mask, rbdIntegralEvalForwardVNdAvx512f(mask, config, time), v8dHalfs);
        rbdIntegralKahanAddMulVNdAvx512f(mask, &acc, vNdFwd, vNdConv);

        /* Extra internal triangular nodes at tau = time + step (step = 0 .. L - 2), weight 1.0 */
        for (step = 0U; (step + 1U) < L; ++step) {
            stepCount = L - 1U - step;
            stepMask = (__mmask8)_cvtu32_mask16(((1U << stepCount) - 1U) << (step + 1U));
            cIdx = (size_t)ageOffsets[time + step];
            vNiStepIdx = _mm512_maskz_sub_epi32((__mmask16)stepMask, vNiIdentity32, _mm512_set1_epi32((int)step));
            vIdx = _mm512_castsi512_si256(vNiStepIdx);

            vNdFwd = rbdIntegralEvalForwardBroadcastVNdAvx512f(stepMask, config, time + step);
            vNdC0 = _mm512_mask_i32gather_pd(v8dZeros, stepMask, vIdx, &conv[cIdx], 8);
            vNdC1 = _mm512_mask_i32gather_pd(v8dZeros, stepMask, vIdx, &conv[cIdx + 1U], 8);
            vNdEps = _mm512_maskz_broadcastsd_pd(stepMask, _mm_load_sd(&ageFracs[time + step]));
            vNdConv = _mm512_maskz_fmadd_pd(stepMask, vNdEps, _mm512_maskz_sub_pd(stepMask, vNdC1, vNdC0), vNdC0);
            rbdIntegralKahanAddMulVNdAvx512f(stepMask, &acc, vNdFwd, vNdConv);
        }
    }

    /* Finalize and scale by deltaT: lanes are already [I(time) .. I(time + L - 1)] */
    return _mm512_maskz_mul_pd(mask, rbdIntegralKahanFinalizeVNdAvx512f(mask, &acc), _mm512_maskz_broadcastsd_pd(mask, _mm_load_sd(&config->deltaT)));
}


#endif /* defined(ARCH_AMD64) && (CPU_ENABLE_SIMD != 0) */
