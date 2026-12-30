/*
 *  Component: integral_riscv64_rvv.c
 *  Compute integral for RBD management - Optimized using RISC-V 64bit RVV instruction set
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

#if defined(ARCH_RISCV64) && (CPU_ENABLE_SIMD != 0)
#include "rbd_internal_riscv64_rvv.h"
#include "../rbd_internal_riscv64.h"
#include "../integral_riscv64.h"
#include "../../fft.h"


static int rbdIntegralReduceForwardVNdRvv(const double * const *factors, unsigned int numFactors, unsigned int numTimes, double *output);
static int rbdIntegralPrepareReversedVNdRvv(const double * const *factors, unsigned int numFactors, unsigned int numTimes, unsigned char alreadyReversed, double *output);
static vfloat64m1_t rbdIntegralStepVNdRvv(const struct rbdIntegralConfig *config, unsigned int time, unsigned long int vl);
static vfloat64m1_t rbdIntegralStepAgeVNdRvv(const struct rbdIntegralConfig *config, unsigned int time, unsigned long int vl);


/**
 * rbdIntegralValidateConfigRvv
 *
 * Validate common invariants of an RBD integral configuration with RISC-V 64bit RVV
 *
 * Input:
 *      const struct rbdIntegralConfig *config
 *
 * Output:
 *      None
 *
 * Description:
 *  This function validates common invariants of an RBD integral configuration
 *  for RISC-V 64bit RVV functions
 *
 * Parameters:
 *      config: RBD integral configuration
 *
 * Return (int):
 *  0 if the provided RBD integral configuration is valid, -1 otherwise
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("arch=+v") int rbdIntegralValidateConfigRvv(
        const struct rbdIntegralConfig *config)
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

/**
 * rbdIntegralKahanInitVNdRvv
 *
 * Initialize internal Kahan summation accumulator with RISC-V 64bit RVV
 *
 * Input:
 *      unsigned long int vl
 *
 * Output:
 *      vfloat64m1_t *vNdSum
 *      vfloat64m1_t *vNdC
 *
 * Description:
 *  This function initializes the internal Kahan summation accumulator
 *  exploiting RISC-V 64bit RVV
 *
 * Parameters:
 *      vNdSum: Kahan accumulated sum vector to be initialized
 *      vNdC: Kahan compensation error vector to be initialized
 *      vl: Vector Length
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("arch=+v") void rbdIntegralKahanInitVNdRvv(
        vfloat64m1_t *vNdSum,
        vfloat64m1_t *vNdC,
        unsigned long int vl)
{
    /* Initialize the Kahan summation accumulator */
    *vNdSum = __riscv_vfmv_v_f_f64m1(0.0, vl);
    *vNdC = __riscv_vfmv_v_f_f64m1(0.0, vl);
}

/**
 * rbdIntegralKahanAddVNdRvv
 *
 * Accumulate a value using Kahan's method with RISC-V 64bit RVV
 *
 * Input:
 *      vfloat64m1_t *vNdSum
 *      vfloat64m1_t *vNdC
 *      vfloat64m1_t vNdVal
 *      unsigned long int vl
 *
 * Output:
 *      vfloat64m1_t *vNdSum
 *      vfloat64m1_t *vNdC
 *
 * Description:
 *  This function accumulates a value using Kahan's method
 *  exploiting RISC-V 64bit RVV
 *
 * Parameters:
 *      vNdSum: Kahan accumulated sum vector
 *      vNdC: Kahan compensation error vector
 *      vNdVal: value to be added
 *      vl: Vector Length
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("arch=+v") void rbdIntegralKahanAddVNdRvv(
        vfloat64m1_t *vNdSum,
        vfloat64m1_t *vNdC,
        vfloat64m1_t vNdVal,
        unsigned long int vl)
{
    vfloat64m1_t vNdY;
    vfloat64m1_t vNdTSum;

    /* Accumulate the value using Kahan's method */
    vNdY = __riscv_vfsub_vv_f64m1(vNdVal, *vNdC, vl);
    vNdTSum = __riscv_vfadd_vv_f64m1(*vNdSum, vNdY, vl);
    *vNdC = __riscv_vfsub_vv_f64m1(__riscv_vfsub_vv_f64m1(vNdTSum, *vNdSum, vl), vNdY, vl);
    *vNdSum = vNdTSum;
}

/**
 * rbdIntegralKahanAddMulVNdRvv
 *
 * Accumulate a product of two values using Kahan's method with RISC-V 64bit RVV
 *
 * Input:
 *      vfloat64m1_t *vNdSum
 *      vfloat64m1_t *vNdC
 *      vfloat64m1_t vNdValA
 *      vfloat64m1_t vNdValB
 *      unsigned long int vl
 *
 * Output:
 *      vfloat64m1_t *vNdSum
 *      vfloat64m1_t *vNdC
 *
 * Description:
 *  This function accumulates the product (vNdValA * vNdValB) using Kahan's method
 *  with fused multiply-subtract exploiting RISC-V 64bit RVV
 *
 * Parameters:
 *      vNdSum: Kahan accumulated sum vector
 *      vNdC: Kahan compensation error vector
 *      vNdValA: first factor to be multiplied
 *      vNdValB: second factor to be multiplied
 *      vl: Vector Length
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("arch=+v") void rbdIntegralKahanAddMulVNdRvv(
        vfloat64m1_t *vNdSum,
        vfloat64m1_t *vNdC,
        vfloat64m1_t vNdValA,
        vfloat64m1_t vNdValB,
        unsigned long int vl)
{
    vfloat64m1_t vNdY;
    vfloat64m1_t vNdTSum;

    /**
     * Accumulate the product (vNdValA * vNdValB) using Kahan's method.
     * RVV vfmsac(vd, vs1, vs2) computes +(vs1 * vs2) - vd, yielding y = (vNdValA * vNdValB) - c
     */
    vNdY = __riscv_vfmsac_vv_f64m1(*vNdC, vNdValA, vNdValB, vl);
    vNdTSum = __riscv_vfadd_vv_f64m1(*vNdSum, vNdY, vl);
    *vNdC = __riscv_vfsub_vv_f64m1(__riscv_vfsub_vv_f64m1(vNdTSum, *vNdSum, vl), vNdY, vl);
    *vNdSum = vNdTSum;
}

/**
 * rbdIntegralKahanAddMulTuVNdRvv
 *
 * Accumulate a product of two values on active lanes preserving tail lanes with RISC-V 64bit RVV
 *
 * Input:
 *      vfloat64m1_t *vNdSum
 *      vfloat64m1_t *vNdC
 *      vfloat64m1_t vNdValA
 *      vfloat64m1_t vNdValB
 *      unsigned long int vl
 *
 * Output:
 *      vfloat64m1_t *vNdSum
 *      vfloat64m1_t *vNdC
 *
 * Description:
 *  This function accumulates the product (vNdValA * vNdValB) on lanes [0, vl) using Kahan's method
 *  with fused multiply-subtract and tail-undisturbed policy preserving lanes >= vl
 *  exploiting RISC-V 64bit RVV
 *
 * Parameters:
 *      vNdSum: Kahan accumulated sum vector
 *      vNdC: Kahan compensation error vector
 *      vNdValA: first factor to be multiplied
 *      vNdValB: second factor to be multiplied
 *      vl: Vector Length of active prefix lanes
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("arch=+v") void rbdIntegralKahanAddMulTuVNdRvv(
        vfloat64m1_t *vNdSum,
        vfloat64m1_t *vNdC,
        vfloat64m1_t vNdValA,
        vfloat64m1_t vNdValB,
        unsigned long int vl)
{
    vfloat64m1_t vNdY;
    vfloat64m1_t vNdTSum;

    /* Accumulate the product (vNdValA * vNdValB) preserving tail lanes undisturbed */
    vNdY = __riscv_vfmsac_vv_f64m1(*vNdC, vNdValA, vNdValB, vl);
    vNdTSum = __riscv_vfadd_vv_f64m1_tu(*vNdSum, *vNdSum, vNdY, vl);
    *vNdC = __riscv_vfsub_vv_f64m1_tu(*vNdC, __riscv_vfsub_vv_f64m1(vNdTSum, *vNdSum, vl), vNdY, vl);
    *vNdSum = vNdTSum;
}

/**
 * rbdIntegralKahanFinalizeVNdRvv
 *
 * Finalize the compensated accumulated sum using Kahan's method with RISC-V 64bit RVV
 *
 * Input:
 *      vfloat64m1_t vNdSum
 *      vfloat64m1_t vNdC
 *      unsigned long int vl
 *
 * Output:
 *      None
 *
 * Description:
 *  This function finalizes the computation of the compensated accumulated sum
 *  exploiting RISC-V 64bit RVV
 *
 * Parameters:
 *      vNdSum: Kahan accumulated sum vector
 *      vNdC: Kahan compensation error vector
 *      vl: Vector Length
 *
 * Return (vfloat64m1_t):
 *  The compensated accumulated sum
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("arch=+v") vfloat64m1_t rbdIntegralKahanFinalizeVNdRvv(
        vfloat64m1_t vNdSum,
        vfloat64m1_t vNdC,
        unsigned long int vl)
{
    /* Return the accumulated sum compensated using Kahan's method */
    return __riscv_vfsub_vv_f64m1(vNdSum, vNdC, vl);
}

/**
 * rbdIntegralKahanPeekAddVNdRvv
 *
 * Add a value to a Kahan accumulator without mutating it with RISC-V 64bit RVV
 *
 * Input:
 *      vfloat64m1_t vNdSum
 *      vfloat64m1_t vNdC
 *      vfloat64m1_t vNdVal
 *      unsigned long int vl
 *
 * Output:
 *      None
 *
 * Description:
 *  This function adds a value to a Kahan accumulator using Kahan's method
 *  without updating the accumulator exploiting RISC-V 64bit RVV
 *
 * Parameters:
 *      vNdSum: Kahan accumulated sum vector
 *      vNdC: Kahan compensation error vector
 *      vNdVal: value to be added
 *      vl: Vector Length
 *
 * Return (vfloat64m1_t):
 *  The compensated accumulated sum
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("arch=+v") vfloat64m1_t rbdIntegralKahanPeekAddVNdRvv(
        vfloat64m1_t vNdSum,
        vfloat64m1_t vNdC,
        vfloat64m1_t vNdVal,
        unsigned long int vl)
{
    vfloat64m1_t vNdTmpSum;
    vfloat64m1_t vNdTmpC;

    /* Create a copy of the Kahan summation accumulator */
    vNdTmpSum = vNdSum;
    vNdTmpC = vNdC;
    /* Add the value to the temporary Kahan accumulator and finalize the result */
    rbdIntegralKahanAddVNdRvv(&vNdTmpSum, &vNdTmpC, vNdVal, vl);
    return rbdIntegralKahanFinalizeVNdRvv(vNdTmpSum, vNdTmpC, vl);
}

/**
 * rbdIntegralEvalForwardBroadcastVNdRvv
 *
 * Evaluate product of forward factors at the current time instant with RISC-V 64bit RVV
 *
 * Input:
 *      const struct rbdIntegralConfig *config
 *      unsigned int time
 *      unsigned long int vl
 *
 * Output:
 *      None
 *
 * Description:
 *  This function evaluates the product of M forward factors included in the provided
 *  RBD integral configuration at the provided current time instant
 *  exploiting RISC-V 64bit RVV
 *
 * Parameters:
 *      config: RBD integral configuration
 *      time: current time instant
 *      vl: Vector Length
 *
 * Return (vfloat64m1_t):
 *  The product of forward factors at the current time instant
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("arch=+v") vfloat64m1_t rbdIntegralEvalForwardBroadcastVNdRvv(
        const struct rbdIntegralConfig *config,
        unsigned int time,
        unsigned long int vl)
{
    vfloat64m1_t vNdProd;
    unsigned int idx;

    /* The product of M forward factors is 1 when M is 0 */
    if (config->numForward == 0U) {
        return __riscv_vfmv_v_f_f64m1(1.0, vl);
    }

    /* Perform the product of the M forward factors */
    vNdProd = __riscv_vfmv_v_f_f64m1(config->forwardFactors[0][time], vl);
    for (idx = 1U; idx < config->numForward; ++idx) {
        vNdProd = __riscv_vfmul_vf_f64m1(vNdProd, config->forwardFactors[idx][time], vl);
    }

    return vNdProd;
}

/**
 * rbdIntegralEvalForwardVNdRvv
 *
 * Evaluate product of forward factors at (at most) N consecutive time instants
 * [time, ..., time + N - 1] with RISC-V 64bit RVV
 *
 * Input:
 *      const struct rbdIntegralConfig *config
 *      unsigned int time
 *      unsigned long int vl
 *
 * Output:
 *      None
 *
 * Description:
 *  This function evaluates the product of M forward factors included in the
 *  provided RBD integral configuration at (at most) N consecutive time instants
 *  [time, ..., time + N - 1] exploiting RISC-V 64bit RVV
 *
 * Parameters:
 *      config: RBD integral configuration
 *      time: current time instant
 *      vl: Vector Length
 *
 * Return (vfloat64m1_t):
 *  The product of forward factors at the current time instants
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("arch=+v") vfloat64m1_t rbdIntegralEvalForwardVNdRvv(
        const struct rbdIntegralConfig *config,
        unsigned int time,
        unsigned long int vl)
{
    vfloat64m1_t vNdProd;
    unsigned int idx;

    /* The product of M forward factors is 1 when M is 0 */
    if (config->numForward == 0U) {
        return __riscv_vfmv_v_f_f64m1(1.0, vl);
    }

    /* Perform the product of the M forward factors */
    vNdProd = __riscv_vle64_v_f64m1(&config->forwardFactors[0][time], vl);
    for (idx = 1U; idx < config->numForward; ++idx) {
        vNdProd = __riscv_vfmul_vv_f64m1(vNdProd, __riscv_vle64_v_f64m1(&config->forwardFactors[idx][time], vl), vl);
    }

    return vNdProd;
}

/**
 * rbdIntegralEvalConvolvedBroadcastVNdRvv
 *
 * Evaluate product of convolved factors at the current shifted time instant (time - tau)
 * with RISC-V 64bit RVV
 *
 * Input:
 *      const struct rbdIntegralConfig *config
 *      unsigned int time
 *      unsigned int tau
 *      unsigned long int vl
 *
 * Output:
 *      None
 *
 * Description:
 *  This function evaluates the product of K convolved factors included in the provided
 *  RBD integral configuration at the provided current shifted time instant (time - tau)
 *  exploiting RISC-V 64bit RVV
 *
 * Parameters:
 *      config: RBD integral configuration
 *      time: current time instant
 *      tau: current shift time instant
 *      vl: Vector Length
 *
 * Return (vfloat64m1_t):
 *  The product of convolved factors at the current shifted time instant
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("arch=+v") vfloat64m1_t rbdIntegralEvalConvolvedBroadcastVNdRvv(
        const struct rbdIntegralConfig *config,
        unsigned int time,
        unsigned int tau,
        unsigned long int vl)
{
    vfloat64m1_t vNdProd;
    unsigned int idx;
    unsigned int cIdx;

    /* The product of K convolved factors is 1 when K is 0 */
    if (config->numConvolved == 0U) {
        return __riscv_vfmv_v_f_f64m1(1.0, vl);
    }

    /* Compute the index of the shifted time instant */
    cIdx = ((config->flags & RBD_INTEGRAL_FLAG_CONVOLVED_REVERSED) != 0U)
         ? ((config->numTimes - 1U - time) + tau)
         : (time - tau);

    /* Perform the product of the K convolved factors */
    vNdProd = __riscv_vfmv_v_f_f64m1(config->convolvedFactors[0][cIdx], vl);
    for (idx = 1U; idx < config->numConvolved; ++idx) {
        vNdProd = __riscv_vfmul_vf_f64m1(vNdProd, config->convolvedFactors[idx][cIdx], vl);
    }

    return vNdProd;
}

/**
 * rbdIntegralEvalConvolvedBlockVNdRvv
 *
 * Evaluate product of convolved factors for (at most) N consecutive target instants
 * [time + vl - 1, ..., time] at shift tau with RISC-V 64bit RVV
 *
 * Input:
 *      vuint64m1_t vNuRevIdx
 *      const struct rbdIntegralConfig *config
 *      unsigned int time
 *      unsigned int tau
 *      unsigned long int vl
 *
 * Output:
 *      None
 *
 * Description:
 *  This function evaluates the product of K convolved factors included in the
 *  provided RBD integral configuration for vl consecutive target instants
 *  [time + vl - 1, ..., time] at shift tau exploiting RISC-V 64bit RVV.
 *  Lane k (0 <= k < vl) receives G(time + vl - 1 - k - tau).
 *
 * Parameters:
 *      vNuRevIdx: lane-reversal permutation vector for vl active lanes
 *      config: RBD integral configuration
 *      time: current time instant
 *      tau: current shift time instant
 *      vl: Vector Length
 *
 * Return (vfloat64m1_t):
 *  The product of convolved factors at the current shifted time instants
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("arch=+v") vfloat64m1_t rbdIntegralEvalConvolvedBlockVNdRvv(
        vuint64m1_t vNuRevIdx,
        const struct rbdIntegralConfig *config,
        unsigned int time,
        unsigned int tau,
        unsigned long int vl)
{
    vfloat64m1_t vNdProd;
    unsigned int idx;
    unsigned int baseIdx;

    /* The product of K convolved factors is 1 when K is 0 */
    if (config->numConvolved == 0U) {
        return __riscv_vfmv_v_f_f64m1(1.0, vl);
    }

    /* Are the convolved factors already reversed? */
    if ((config->flags & RBD_INTEGRAL_FLAG_CONVOLVED_REVERSED) != 0U) {
        /* Base time (time + vl - 1 - \tau) corresponds to index (numTimes - vl - time + \tau) */
        baseIdx = (config->numTimes - (unsigned int)vl - time) + tau;
        /* Perform the product of the K convolved factors */
        vNdProd = __riscv_vle64_v_f64m1(&config->convolvedFactors[0][baseIdx], vl);
        for (idx = 1U; idx < config->numConvolved; ++idx) {
            vNdProd = __riscv_vfmul_vv_f64m1(vNdProd, __riscv_vle64_v_f64m1(&config->convolvedFactors[idx][baseIdx], vl), vl);
        }
        return vNdProd;
    }

    /* Base time (time + vl - 1 - \tau) corresponds to index (time - \tau) */
    baseIdx = time - tau;
    /* Perform the product of the K convolved factors */
    vNdProd = __riscv_vle64_v_f64m1(&config->convolvedFactors[0][baseIdx], vl);
    for (idx = 1U; idx < config->numConvolved; ++idx) {
        vNdProd = __riscv_vfmul_vv_f64m1(vNdProd, __riscv_vle64_v_f64m1(&config->convolvedFactors[idx][baseIdx], vl), vl);
    }
    /* Reverse active lanes to get K convolved factors at [time + vl - 1 - \tau, ..., time - \tau] */
    return __riscv_vrgather_vv_f64m1(vNdProd, vNuRevIdx, vl);
}

/**
 * rbdIntegralForwardStepVNdRvv
 *
 * Process (at most) N consecutive forward-only (K == 0) trapezoidal integral instants
 * with RISC-V 64bit RVV
 *
 * Input:
 *      const struct rbdIntegralConfig *config
 *      vfloat64m1_t *vNdSum
 *      vfloat64m1_t *vNdC
 *      vfloat64m1_t vNdZeros
 *      unsigned int idx
 *      unsigned long int vl
 *      unsigned long int vlMax
 *
 * Output:
 *      vfloat64m1_t *vNdSum
 *      vfloat64m1_t *vNdC
 *      double *output
 *
 * Description:
 *  This function performs a vector-length agnostic Hillis-Steele prefix-scan over forward factors
 *  for vl consecutive time instants, writes the scaled trapezoidal integral outputs
 *  for active lanes, and advances the running Kahan accumulator by the sum of all active lanes
 *  exploiting RISC-V 64bit RVV
 *
 * Parameters:
 *      config: RBD integral configuration
 *      vNdSum: running Kahan accumulated sum vector (all lanes synchronized)
 *      vNdC: running Kahan compensation error vector (all lanes synchronized)
 *      vNdZeros: zero vector of length vlMax
 *      idx: starting index in forward/output arrays
 *      vl: Vector Length for current step
 *      vlMax: maximum Vector Length (vsetvlmax_e64m1)
 *      output: output buffer
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("arch=+v") void rbdIntegralForwardStepVNdRvv(
        const struct rbdIntegralConfig *config,
        vfloat64m1_t *vNdSum,
        vfloat64m1_t *vNdC,
        vfloat64m1_t vNdZeros,
        unsigned int idx,
        unsigned long int vl,
        unsigned long int vlMax,
        double *output)
{
    vfloat64m1_t vNdCurr;
    vfloat64m1_t vNdInc;
    vfloat64m1_t vNdExc;
    vfloat64m1_t vNdDelta;
    vfloat64m1_t vNdOut;
    double s1dBlockSum;
    unsigned long int dist;

    /* Load [f0, ..., f_{vl-1}] */
    vNdCurr = rbdIntegralEvalForwardVNdRvv(config, idx, vl);

    /* Compute inclusive prefix [f0, f0+f1, ..., f0+...+f_{vl-1}] via Hillis-Steele scan */
    vNdInc = vNdCurr;
    for (dist = 1UL; dist < vl; dist <<= 1UL) {
        vNdInc = __riscv_vfadd_vv_f64m1(vNdInc, __riscv_vslideup_vx_f64m1(vNdZeros, vNdInc, dist, vl), vl);
    }

    /* Derive exclusive prefix [0, f0, f0+f1, ..., f0+...+f_{vl-2}] and trapezoidal deltas */
    vNdExc = __riscv_vslideup_vx_f64m1(vNdZeros, vNdInc, 1UL, vl);
    vNdDelta = __riscv_vfmacc_vf_f64m1(vNdExc, 0.5, vNdCurr, vl);

    /* Compute and store output[idx .. idx + vl - 1] */
    vNdOut = __riscv_vfmul_vf_f64m1(rbdIntegralKahanPeekAddVNdRvv(*vNdSum, *vNdC, vNdDelta, vl), config->deltaT, vl);
    __riscv_vse64_v_f64m1(&output[idx], vNdOut, vl);

    /* Broadcast total active sum (lane vl - 1 of vNdInc) and advance running Kahan state */
    s1dBlockSum = __riscv_vfmv_f_s_f64m1_f64(__riscv_vslidedown_vx_f64m1(vNdInc, vl - 1UL, 1UL));
    rbdIntegralKahanAddVNdRvv(vNdSum, vNdC, __riscv_vfmv_v_f_f64m1(s1dBlockSum, vlMax), vlMax);
}


/**
 * rbdIntegralPrepareVNdRvv
 *
 * Prepare a thread-safe read-only integral configuration before SMP execution with RISC-V 64bit RVV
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
 *  reversed) into ws once in O(T) exploiting RISC-V 64bit RVV
 *
 * Parameters:
 *      srcConfig: source RBD integral configuration
 *      ws: optional reusable scratch workspace
 *      prepared: prepared thread-safe RBD integral data structure
 *
 * Return (int):
 *  0 if the thread-safe integral configuration has been successfully created, -1 otherwise
 */
HIDDEN FUNCTION_TARGET("arch=+v") int rbdIntegralPrepareVNdRvv(
        const struct rbdIntegralConfig *srcConfig,
        struct rbdIntegralWorkspace *ws,
        struct rbdIntegralPrepared *prepared)
{
    unsigned char alreadyRev;

    /* Validate input parameters */
    if ((rbdIntegralValidateConfigRvv(srcConfig) != 0) || (prepared == NULL)) {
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
        /* Set CPU affinity */
        setRiscv64ThreadAffinityRvv(0U);

        /* Reduce forward multi-factors */
        if ((srcConfig->numForward > 1U) && (ws->forwardScratch != NULL)) {
            if (rbdIntegralReduceForwardVNdRvv(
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
            if (rbdIntegralPrepareReversedVNdRvv(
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
 * rbdIntegralRangeVNdRvv
 *
 * Compute trapezoidal integral over the half-open time range
 * [data->rangeStart, data->rangeEnd) with RISC-V 64bit RVV
 *
 * Input:
 *      struct rbdIntegralData *data
 *
 * Output:
 *      struct rbdIntegralData *data
 *
 * Description:
 *  This function computes the trapezoidal integral over the half-open
 *  time range [data->rangeStart, data->rangeEnd) exploiting RISC-V 64bit RVV
 *
 * Parameters:
 *      data: RBD integral batch data structure
 *
 * Return (int):
 *  0 if the RBD Integral has been successfully computed, -1 otherwise
 */
HIDDEN FUNCTION_TARGET("arch=+v") int rbdIntegralRangeVNdRvv(struct rbdIntegralData *data)
{
    const struct rbdIntegralConfig *config;
    double *output;
    unsigned int rangeStart;
    unsigned int rangeEnd;
    unsigned char isLocal;
    unsigned int idxStart;
    unsigned int idxEnd;
    unsigned int idx;
    unsigned long int vl;
    unsigned long int vlMax;
    vfloat64m1_t vNdSum;
    vfloat64m1_t vNdC;
    vfloat64m1_t vNdZeros;

    /* Validate input parameters */
    if ((data == NULL) || (rbdIntegralValidateConfigRvv(data->config) != 0) ||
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

    /* Set CPU affinity */
    setRiscv64ThreadAffinityRvv(data->batchIdx);

    isLocal = !!(config->flags & RBD_INTEGRAL_FLAG_SLICE_LOCAL);

    /* Forward-only path (K == 0): O(rangeEnd - rangeStart) scan */
    if (config->numConvolved == 0U) {
        vlMax = __riscv_vsetvlmax_e64m1();
        vNdZeros = __riscv_vfmv_v_f_f64m1(0.0, vlMax);

        /* Set the accumulator with the carry register */
        vNdSum = __riscv_vfmv_v_f_f64m1(data->carry.sum, vlMax);
        vNdC = __riscv_vfmv_v_f_f64m1(data->carry.c, vlMax);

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
            rbdIntegralKahanAddMulVNdRvv(&vNdSum, &vNdC,
                    rbdIntegralEvalForwardBroadcastVNdRvv(config, 0U, vlMax),
                    __riscv_vfmv_v_f_f64m1(0.5, vlMax), vlMax);
            idx = 1U;
        }
        else {
            /* Resume directly from the accumulator */
            idx = idxStart;
        }

        /* For each time instant to be processed (blocks of N time instants)... */
        while (idx < idxEnd) {
            vl = __riscv_vsetvl_e64m1(idxEnd - idx);
            rbdIntegralForwardStepVNdRvv(config, &vNdSum, &vNdC, vNdZeros, idx, vl, vlMax, output);
            idx += (unsigned int)vl;
        }

        /* Store low lane back to scalar carry register */
        data->carry.sum = __riscv_vfmv_f_s_f64m1_f64(vNdSum);
        data->carry.c = __riscv_vfmv_f_s_f64m1_f64(vNdC);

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
        /* For each time instant to be processed (blocks of N time instants)... */
        while (idx < rangeEnd) {
            vl = __riscv_vsetvl_e64m1((size_t)(rangeEnd - idx));
            /* Compute N consecutive equivalent-age integrals at once */
            __riscv_vse64_v_f64m1(&output[idx], rbdIntegralStepAgeVNdRvv(config, idx, vl), vl);
            idx += (unsigned int)vl;
        }
    }
    else {
        /* For each time instant to be processed (blocks of N time instants)... */
        while (idx < rangeEnd) {
            vl = __riscv_vsetvl_e64m1((size_t)(rangeEnd - idx));
            /* Compute N consecutive convolution integrals at once */
            __riscv_vse64_v_f64m1(&output[idx], rbdIntegralStepVNdRvv(config, idx, vl), vl);
            idx += (unsigned int)vl;
        }
    }

    return 0;
}

/**
 * rbdIntegralApplyOffsetVNdRvv
 *
 * Add scaled carry prefix offset to an integral range with RISC-V 64bit RVV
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
 *  exploiting RISC-V 64bit RVV
 *
 * Parameters:
 *      data: RBD integral batch data structure
 *
 * Return (int):
 *  0 in case of successful computation, -1 otherwise
 */
HIDDEN FUNCTION_TARGET("arch=+v") int rbdIntegralApplyOffsetVNdRvv(const struct rbdIntegralData *data)
{
    const struct rbdIntegralConfig *config;
    double *output;
    unsigned int rangeStart;
    unsigned int rangeEnd;
    unsigned int idxStart;
    unsigned int idxEnd;
    unsigned int idx;
    unsigned long int vl;
    double s1dOffset;
    vfloat64m1_t vNdVal;

    /* Validate input parameters */
    if ((data == NULL) || (rbdIntegralValidateConfigRvv(data->config) != 0) ||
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

    /* Set CPU affinity */
    setRiscv64ThreadAffinityRvv(data->batchIdx);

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
    s1dOffset = (data->carry.sum - data->carry.c) * config->deltaT;

    /* For each time instant to be processed (blocks of N time instants)... */
    idx = idxStart;
    while (idx < idxEnd) {
        vl = __riscv_vsetvl_e64m1(idxEnd - idx);
        /* Add constant offset to active time instants */
        vNdVal = __riscv_vle64_v_f64m1(&output[idx], vl);
        vNdVal = __riscv_vfadd_vf_f64m1(vNdVal, s1dOffset, vl);
        __riscv_vse64_v_f64m1(&output[idx], vNdVal, vl);
        idx += (unsigned int)vl;
    }

    return 0;
}

/**
 * rbdIntegralFftVNdRvv
 *
 * Compute trapezoidal integral through FFT convolution with RISC-V 64bit RVV
 *
 * Input:
 *      const struct rbdIntegralData *data
 *
 * Output:
 *      None
 *
 * Description:
 *  This function computes the trapezoidal integral over the full time range
 *  [0, data->config->numTimes) through FFT convolution exploiting RISC-V 64bit RVV
 *
 * Parameters:
 *      data: RBD integral batch data structure
 *
 * Return (int):
 *  0 in case of successful computation, -1 otherwise
 */
HIDDEN FUNCTION_TARGET("arch=+v") int rbdIntegralFftVNdRvv(const struct rbdIntegralData *data)
{
    unsigned int numTimes;
    unsigned int numSamples;
    unsigned int ii;
    unsigned int log2NumSamples;
    unsigned char isRev;
    size_t vlMax;
    size_t vl;
    size_t anyBad;
    double s1dEndF;
    double s1dEndG;
    double s1dSumF;
    double s1dSumG;
    double s1dScaleF;
    double s1dScaleG;
    double s1dInvScaleF;
    double s1dInvScaleG;
    double s1dNegTol;
    double s1dOutScale;
    struct rbdComplexCurve buf;
    struct rbdComplexCurve tw;
    const double *f;
    const double *g;
    double *out;
    vfloat64m1_t vNdValF;
    vfloat64m1_t vNdValG;
    vfloat64m1_t vNdSumF;
    vfloat64m1_t vNdSumG;
    vfloat64m1_t vNdScale;
    vfloat64m1_t vNdInvScale;
    vfloat64m1_t vNdInvScaleF;
    vfloat64m1_t vNdRe;
    vfloat64m1_t vNdIm;
    vbool64_t mBad;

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

    /* Pin thread to core 0 compatible cpuset before querying VLEN (big.LITTLE safety) */
    setRiscv64ThreadAffinityRvv(0U);
    vlMax = __riscv_vsetvlmax_e64m1();

    /* Pass 1 (read-only): compute L2 norms of F and G using both endpoints + interior [1 .. numTimes - 1) */
    isRev = !!(data->config->flags & RBD_INTEGRAL_FLAG_CONVOLVED_REVERSED);
    vNdSumG = __riscv_vfmv_v_f_f64m1(0.0, vlMax);
    if (f != NULL) {
        vNdSumF = __riscv_vfmv_v_f_f64m1(0.0, vlMax);
        for (ii = 1U; ii < (numTimes - 1U); ii += (unsigned int)vl) {
            vl = __riscv_vsetvl_e64m1((size_t)((numTimes - 1U) - ii));
            vNdValF = __riscv_vle64_v_f64m1(&f[ii], vl);
            vNdValG = __riscv_vle64_v_f64m1(&g[ii], vl);
            vNdSumF = __riscv_vfmacc_vv_f64m1_tu(vNdSumF, vNdValF, vNdValF, vl);
            vNdSumG = __riscv_vfmacc_vv_f64m1_tu(vNdSumG, vNdValG, vNdValG, vl);
        }
        s1dEndF = (0.25 * f[0U] * f[0U]) + (f[numTimes - 1U] * f[numTimes - 1U]);
        s1dSumF = __riscv_vfmv_f_s_f64m1_f64(__riscv_vfredusum_vs_f64m1_f64m1(vNdSumF, __riscv_vfmv_s_f_f64m1(s1dEndF, 1U), vlMax));
    }
    else {
        s1dSumF = 0.25 + (double)(numTimes - 1U);
        for (ii = 1U; ii < (numTimes - 1U); ii += (unsigned int)vl) {
            vl = __riscv_vsetvl_e64m1((size_t)((numTimes - 1U) - ii));
            vNdValG = __riscv_vle64_v_f64m1(&g[ii], vl);
            vNdSumG = __riscv_vfmacc_vv_f64m1_tu(vNdSumG, vNdValG, vNdValG, vl);
        }
    }
    if (isRev != 0U) {
        s1dEndG = (0.25 * g[numTimes - 1U] * g[numTimes - 1U]) + (g[0U] * g[0U]);
    }
    else {
        s1dEndG = (0.25 * g[0U] * g[0U]) + (g[numTimes - 1U] * g[numTimes - 1U]);
    }
    s1dSumG = __riscv_vfmv_f_s_f64m1_f64(__riscv_vfredusum_vs_f64m1_f64m1(vNdSumG, __riscv_vfmv_s_f_f64m1(s1dEndG, 1U), vlMax));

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
    vNdScale = __riscv_vfslide1up_vf_f64m1(__riscv_vfmv_s_f_f64m1(s1dSumG, 2U), s1dSumF, 2U);
    vNdScale = __riscv_vfsqrt_v_f64m1(vNdScale, 2U);
    vNdInvScale = __riscv_vfrdiv_vf_f64m1(vNdScale, 1.0, 2U);
    s1dScaleF = __riscv_vfmv_f_s_f64m1_f64(vNdScale);
    s1dScaleG = __riscv_vfmv_f_s_f64m1_f64(__riscv_vslidedown_vx_f64m1(vNdScale, 1U, 1U));
    s1dInvScaleF = __riscv_vfmv_f_s_f64m1_f64(vNdInvScale);
    s1dInvScaleG = __riscv_vfmv_f_s_f64m1_f64(__riscv_vslidedown_vx_f64m1(vNdInvScale, 1U, 1U));
    if (isRev != 0U) {
        if (f != NULL) {
            buf.re[0U] = 0.5 * f[0U] * s1dInvScaleF;
            buf.im[0U] = 0.5 * g[numTimes - 1U] * s1dInvScaleG;
            for (ii = 1U; ii < numTimes; ii += (unsigned int)vl) {
                vl = __riscv_vsetvl_e64m1((size_t)(numTimes - ii));
                vNdValG = __riscv_vlse64_v_f64m1(&g[numTimes - 1U - ii], -(ptrdiff_t)sizeof(double), vl);
                __riscv_vse64_v_f64m1(&buf.re[ii], __riscv_vfmul_vf_f64m1(__riscv_vle64_v_f64m1(&f[ii], vl), s1dInvScaleF, vl), vl);
                __riscv_vse64_v_f64m1(&buf.im[ii], __riscv_vfmul_vf_f64m1(vNdValG, s1dInvScaleG, vl), vl);
            }
        }
        else {
            vNdInvScaleF = __riscv_vfmv_v_f_f64m1(s1dInvScaleF, vlMax);
            buf.re[0U] = 0.5 * s1dInvScaleF;
            buf.im[0U] = 0.5 * g[numTimes - 1U] * s1dInvScaleG;
            for (ii = 1U; ii < numTimes; ii += (unsigned int)vl) {
                vl = __riscv_vsetvl_e64m1((size_t)(numTimes - ii));
                vNdValG = __riscv_vlse64_v_f64m1(&g[numTimes - 1U - ii], -(ptrdiff_t)sizeof(double), vl);
                __riscv_vse64_v_f64m1(&buf.re[ii], vNdInvScaleF, vl);
                __riscv_vse64_v_f64m1(&buf.im[ii], __riscv_vfmul_vf_f64m1(vNdValG, s1dInvScaleG, vl), vl);
            }
        }
    }
    else {
        if (f != NULL) {
            buf.re[0U] = 0.5 * f[0U] * s1dInvScaleF;
            buf.im[0U] = 0.5 * g[0U] * s1dInvScaleG;
            for (ii = 1U; ii < numTimes; ii += (unsigned int)vl) {
                vl = __riscv_vsetvl_e64m1((size_t)(numTimes - ii));
                __riscv_vse64_v_f64m1(&buf.re[ii], __riscv_vfmul_vf_f64m1(__riscv_vle64_v_f64m1(&f[ii], vl), s1dInvScaleF, vl), vl);
                __riscv_vse64_v_f64m1(&buf.im[ii], __riscv_vfmul_vf_f64m1(__riscv_vle64_v_f64m1(&g[ii], vl), s1dInvScaleG, vl), vl);
            }
        }
        else {
            vNdInvScaleF = __riscv_vfmv_v_f_f64m1(s1dInvScaleF, vlMax);
            buf.re[0U] = 0.5 * s1dInvScaleF;
            buf.im[0U] = 0.5 * g[0U] * s1dInvScaleG;
            for (ii = 1U; ii < numTimes; ii += (unsigned int)vl) {
                vl = __riscv_vsetvl_e64m1((size_t)(numTimes - ii));
                __riscv_vse64_v_f64m1(&buf.re[ii], vNdInvScaleF, vl);
                __riscv_vse64_v_f64m1(&buf.im[ii], __riscv_vfmul_vf_f64m1(__riscv_vle64_v_f64m1(&g[ii], vl), s1dInvScaleG, vl), vl);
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
    for (ii = 0U; ii < numSamples; ii += (unsigned int)vl) {
        vl = __riscv_vsetvl_e64m1((size_t)(numSamples - ii));
        vNdRe = __riscv_vle64_v_f64m1(&buf.re[ii], vl);
        vNdIm = __riscv_vle64_v_f64m1(&buf.im[ii], vl);
        __riscv_vse64_v_f64m1(&buf.re[ii], __riscv_vfnmsac_vv_f64m1(__riscv_vfmul_vv_f64m1(vNdRe, vNdRe, vl), vNdIm, vNdIm, vl), vl);
        __riscv_vse64_v_f64m1(&buf.im[ii], __riscv_vfmul_vf_f64m1(__riscv_vfmul_vv_f64m1(vNdRe, vNdIm, vl), 2.0, vl), vl);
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
    s1dNegTol = -128.0 * DBL_EPSILON * (double)log2NumSamples;
    anyBad = 0U;
    for (ii = 1U; ii < numTimes; ii += (unsigned int)vl) {
        vl = __riscv_vsetvl_e64m1((size_t)(numTimes - ii));
        mBad = __riscv_vmflt_vf_f64m1_b64(__riscv_vle64_v_f64m1(&buf.im[ii], vl), s1dNegTol, vl);
        anyBad |= __riscv_vcpop_m_b64(mBad, vl);
    }
    if (anyBad != 0U) {
        free(buf.re);
        free(buf.im);
        free(tw.re);
        free(tw.im);
        return -1;
    }

    /* Extract causal linear convolution with trapezoidal scaling */
    s1dOutScale = 0.5 * data->config->deltaT * s1dScaleF * s1dScaleG;
    out[0U] = 0.0;
    for (ii = 1U; ii < numTimes; ii += (unsigned int)vl) {
        vl = __riscv_vsetvl_e64m1((size_t)(numTimes - ii));
        __riscv_vse64_v_f64m1(&out[ii], __riscv_vfmax_vf_f64m1(__riscv_vfmul_vf_f64m1(__riscv_vle64_v_f64m1(&buf.im[ii], vl), s1dOutScale, vl), 0.0, vl), vl);
    }

    free(buf.re);
    free(buf.im);
    free(tw.re);
    free(tw.im);
    return 0;
}


/**
 * rbdIntegralReduceForwardVNdRvv
 *
 * Pre-multiply M forward factors into a single array in O(T * M) with RISC-V 64bit RVV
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
 *  exploiting RISC-V 64bit RVV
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
static FUNCTION_TARGET("arch=+v") int rbdIntegralReduceForwardVNdRvv(
        const double * const *factors,
        unsigned int numFactors,
        unsigned int numTimes,
        double *output)
{
    unsigned int idx;
    unsigned int ii;
    unsigned long int vl;
    vfloat64m1_t vNdProd;

    /* Early exit if a single forward factor is provided */
    if (numFactors == 1U) {
        RBD_MEMCPY(output, factors[0], sizeof(double) * numTimes);
        return 0;
    }

    /* For each time instant to be processed (blocks of N time instants)... */
    idx = 0U;
    while (idx < numTimes) {
        vl = __riscv_vsetvl_e64m1(numTimes - idx);
        /* Compute the product of all forward factors */
        vNdProd = __riscv_vle64_v_f64m1(&factors[0][idx], vl);
        for (ii = 1U; ii < numFactors; ++ii) {
            vNdProd = __riscv_vfmul_vv_f64m1(vNdProd, __riscv_vle64_v_f64m1(&factors[ii][idx], vl), vl);
        }
        __riscv_vse64_v_f64m1(&output[idx], vNdProd, vl);
        idx += (unsigned int)vl;
    }

    return 0;
}

/**
 * rbdIntegralPrepareReversedVNdRvv
 *
 * Pre-multiply K convolved factors and optionally flip them into reversed order
 * with RISC-V 64bit RVV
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
 *  exploiting RISC-V 64bit RVV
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
static FUNCTION_TARGET("arch=+v") int rbdIntegralPrepareReversedVNdRvv(
        const double * const *factors,
        unsigned int numFactors,
        unsigned int numTimes,
        unsigned char alreadyReversed,
        double *output)
{
    unsigned int idx;
    unsigned int ii;
    unsigned long int vl;
    vuint64m1_t vNuBaseIdx;
    vuint64m1_t vNuRevIdx;
    vfloat64m1_t vNdProd;

    /* If already reversed, reuse forward reduction directly */
    if (alreadyReversed != 0U) {
        return rbdIntegralReduceForwardVNdRvv(factors, numFactors, numTimes, output);
    }

    vNuBaseIdx = __riscv_vid_v_u64m1(__riscv_vsetvlmax_e64m1());

    /* For each time instant to be processed (blocks of N time instants)... */
    idx = 0U;
    while (idx < numTimes) {
        vl = __riscv_vsetvl_e64m1(numTimes - idx);
        vNuRevIdx = __riscv_vrsub_vx_u64m1(vNuBaseIdx, vl - 1UL, vl);

        /* Compute the product of all convolved factors and reverse the array */
        vNdProd = __riscv_vle64_v_f64m1(&factors[0][idx], vl);
        for (ii = 1U; ii < numFactors; ++ii) {
            vNdProd = __riscv_vfmul_vv_f64m1(vNdProd, __riscv_vle64_v_f64m1(&factors[ii][idx], vl), vl);
        }
        vNdProd = __riscv_vrgather_vv_f64m1(vNdProd, vNuRevIdx, vl);
        __riscv_vse64_v_f64m1(&output[numTimes - (unsigned int)vl - idx], vNdProd, vl);
        idx += (unsigned int)vl;
    }

    return 0;
}

/**
 * rbdIntegralStepVNdRvv
 *
 * Compute trapezoidal integral at (at most) N consecutive time instants with RISC-V 64bit RVV
 *
 * Input:
 *      const struct rbdIntegralConfig *config
 *      unsigned int time
 *      unsigned long int vl
 *
 * Output:
 *      None
 *
 * Description:
 *  This function computes (at most) N trapezoidal integrals:
 *  - I(t) = \int_0^t{\prod_{i=0}^{M-1}{f_i(\tau)} \cdot \prod_{j=0}^{K-1}{h_j(t-\tau)} d\tau}
 *  - I(t+1) = \int_0^{t+1}{\prod_{i=0}^{M-1}{f_i(\tau)} \cdot \prod_{j=0}^{K-1}{h_j(t+1-\tau)} d\tau}
 *  - ...
 *  - I(t+N-1) = \int_0^{t+N-1}{\prod_{i=0}^{M-1}{f_i(\tau)} \cdot \prod_{j=0}^{K-1}{h_j(t+N-1-\tau)} d\tau}
 *  using internal Kahan compensated summation exploiting RISC-V 64bit RVV
 *
 * Parameters:
 *      config: RBD integral configuration
 *      time: current time instant
 *      vl: Vector Length
 *
 * Return (vfloat64m1_t):
 *  Computed integral values
 */
static FUNCTION_TARGET("arch=+v") vfloat64m1_t rbdIntegralStepVNdRvv(
        const struct rbdIntegralConfig *config,
        unsigned int time,
        unsigned long int vl)
{
    vfloat64m1_t vNdSum;
    vfloat64m1_t vNdC;
    vfloat64m1_t vNdFwd;
    vfloat64m1_t vNdConv;
    vfloat64m1_t vNdBlk;
    vfloat64m1_t vNdRes;
    vuint64m1_t vNuBaseIdx;
    vuint64m1_t vNuRevIdx;
    vuint64m1_t vNuStepRev;
    unsigned int tau;
    unsigned int step;
    unsigned long int stepVl;
    unsigned int base;
    unsigned int ii;
    const double *fwd;
    const double *conv;

    /* Build reversal permutation [vl-1, ..., 0] for active lanes */
    vNuBaseIdx = __riscv_vid_v_u64m1(vl);
    vNuRevIdx = __riscv_vrsub_vx_u64m1(vNuBaseIdx, vl - 1UL, vl);

    /* Initialize the Kahan summation accumulator (Lane k accumulates I(t + vl - 1 - k)) */
    rbdIntegralKahanInitVNdRvv(&vNdSum, &vNdC, vl);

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
        base = config->numTimes - (unsigned int)vl - time;

        /* Perform Blocked Kahan accumulation */
        tau = 1U;
        /* For each internal time instant inside a full Kahan Block... */
        while ((tau + RBD_INTEGRAL_KAHAN_BLOCK) <= time) {
            /* Initialize Blocked Kahan value */
            vNdBlk = __riscv_vfmv_v_f_f64m1(0.0, vl);
            /* For each time instant inside the current Kahan Block... */
            for (ii = 0U; ii < RBD_INTEGRAL_KAHAN_BLOCK; ++ii) {
                /* Retrieve the forward and convolved factors */
                vNdFwd = __riscv_vfmv_v_f_f64m1(fwd[tau + ii], vl);
                vNdConv = __riscv_vle64_v_f64m1(&conv[base + tau + ii], vl);
                /* Accumulate the product of forward and convolved factors */
                vNdBlk = __riscv_vfmacc_vv_f64m1(vNdBlk, vNdFwd, vNdConv, vl);
            }
            /* Add the block accumulation to the Blocked Kahan accumulator, with weight 1 (internal node) */
            rbdIntegralKahanAddVNdRvv(&vNdSum, &vNdC, vNdBlk, vl);
            tau += RBD_INTEGRAL_KAHAN_BLOCK;
        }
        /* Are there internal time instants remaining? */
        if (tau < time) {
            /* Initialize Blocked Kahan value */
            vNdBlk = __riscv_vfmv_v_f_f64m1(0.0, vl);
            /* For each remaining time instant inside the current Kahan Block... */
            for (; tau < time; ++tau) {
                /* Retrieve the forward and convolved factors */
                vNdFwd = __riscv_vfmv_v_f_f64m1(fwd[tau], vl);
                vNdConv = __riscv_vle64_v_f64m1(&conv[base + tau], vl);
                /* Accumulate the product of forward and convolved factors */
                vNdBlk = __riscv_vfmacc_vv_f64m1(vNdBlk, vNdFwd, vNdConv, vl);
            }
            /* Add the block accumulation to the Blocked Kahan accumulator, with weight 1 (internal node) */
            rbdIntegralKahanAddVNdRvv(&vNdSum, &vNdC, vNdBlk, vl);
        }

        /* Left boundary node: tau = 0, weight is 0.5 for all active lanes */
        /* Retrieve the forward and convolved factors */
        vNdFwd = __riscv_vfmv_v_f_f64m1(fwd[0], vl);
        vNdConv = __riscv_vle64_v_f64m1(&conv[base], vl);
        /* Compute the product of forward and convolved factors for the left-most bound */
        vNdBlk = __riscv_vfmul_vv_f64m1(vNdFwd, vNdConv, vl);

        /* Right boundary node: [0.5*F(t+L-1)*G(0), ..., 0.5*F(t)*G(0)] */
        /* Retrieve the forward and convolved factors */
        vNdFwd = __riscv_vrgather_vv_f64m1(__riscv_vle64_v_f64m1(&fwd[time], vl), vNuRevIdx, vl);
        vNdConv = __riscv_vfmv_v_f_f64m1(conv[base + time + (unsigned int)vl - 1U], vl);
        /* Accumulate the product of forward and convolved factors */
        vNdBlk = __riscv_vfmacc_vv_f64m1(vNdBlk, vNdFwd, vNdConv, vl);

        /* Multiply the block accumulation for 0.5 (external nodes) */
        vNdBlk = __riscv_vfmul_vf_f64m1(vNdBlk, 0.5, vl);

        /* Extra internal triangular nodes at tau = t + step (step = 0 .. L - 2), weight is 1.0 */
        for (step = 0U; (step + 1U) < (unsigned int)vl; ++step) {
            /* Active lanes 0 .. (L - 2 - step) receive F(t + step) * G(stepCount - k) */
            stepVl = vl - 1UL - (unsigned long int)step;

            /* Retrieve the forward and convolved factors */
            vNdFwd = __riscv_vfmv_v_f_f64m1(fwd[time + step], stepVl);
            vNdConv = __riscv_vle64_v_f64m1(&conv[base + time + step], stepVl);
            /* Accumulate the product of forward and convolved factors */
            vNdBlk = __riscv_vfmacc_vv_f64m1_tu(vNdBlk, vNdFwd, vNdConv, stepVl);
        }

        /* Add the block accumulation to the Blocked Kahan accumulator */
        rbdIntegralKahanAddVNdRvv(&vNdSum, &vNdC, vNdBlk, vl);
    }
    else {
        /* For each common internal time instant \tau... */
        for (tau = 1U; tau < time; ++tau) {
            /* Compute [\prod_{i=0}^{M-1}{f_i(\tau)}, ..., \prod_{i=0}^{M-1}{f_i(\tau)}] */
            vNdFwd = rbdIntegralEvalForwardBroadcastVNdRvv(config, tau, vl);
            /* Compute [\prod_{j=0}^{K-1}{h_j(t+vl-1-\tau)}, ..., \prod_{j=0}^{K-1}{h_j(t-\tau)}] */
            vNdConv = rbdIntegralEvalConvolvedBlockVNdRvv(vNuRevIdx, config, time, tau, vl);
            /* Accumulate the product of products using Kahan summation */
            rbdIntegralKahanAddMulVNdRvv(&vNdSum, &vNdC, vNdFwd, vNdConv, vl);
        }

        /* Left boundary node: tau = 0, weight is 0.5 for all active lanes */
        /* Compute [0.5 \cdot \prod_{i=0}^{M-1}{f_i(0)}, ..., 0.5 \cdot \prod_{i=0}^{M-1}{f_i(0)}] */
        vNdFwd = __riscv_vfmul_vf_f64m1(rbdIntegralEvalForwardBroadcastVNdRvv(config, 0U, vl), 0.5, vl);
        /* Compute [\prod_{j=0}^{K-1}{h_j(t+vl-1)}, ..., \prod_{j=0}^{K-1}{h_j(t)}] */
        vNdConv = rbdIntegralEvalConvolvedBlockVNdRvv(vNuRevIdx, config, time, 0U, vl);
        /* Accumulate the product of products using Kahan summation */
        rbdIntegralKahanAddMulVNdRvv(&vNdSum, &vNdC, vNdFwd, vNdConv, vl);

        /* Extra internal triangular nodes at tau = t + step (step = 0 .. vl - 2), weight is 1.0 */
        for (step = 0U; (step + 1U) < (unsigned int)vl; ++step) {
            /* Active lanes 0 .. (vl - 2 - step) receive F(t + step) * G(stepVl - k) */
            stepVl = vl - 1UL - (unsigned long int)step;
            vNuStepRev = __riscv_vrsub_vx_u64m1(vNuBaseIdx, stepVl - 1UL, stepVl);

            /* Compute [\prod_{i=0}^{M-1}{f_i(t+step)}, ..., \prod_{i=0}^{M-1}{f_i(t+step)}] */
            vNdFwd = rbdIntegralEvalForwardBroadcastVNdRvv(config, time + step, stepVl);
            /* Compute [\prod_{j=0}^{K-1}{h_j(stepVl)}, ..., \prod_{j=0}^{K-1}{h_j(1)}] */
            vNdConv = rbdIntegralEvalConvolvedBlockVNdRvv(vNuStepRev, config, time + step + 1U, time + step, stepVl);
            /* Accumulate the product of products using Kahan summation preserving tail lanes */
            rbdIntegralKahanAddMulTuVNdRvv(&vNdSum, &vNdC, vNdFwd, vNdConv, stepVl);
        }

        /* Right boundary node: [0.5*F(t+vl-1)*G(0), ..., 0.5*F(t)*G(0)] */
        /* Compute [\prod_{i=0}^{M-1}{f_i(t+vl-1)}, ..., \prod_{i=0}^{M-1}{f_i(t)}] */
        vNdFwd = __riscv_vrgather_vv_f64m1(rbdIntegralEvalForwardVNdRvv(config, time, vl), vNuRevIdx, vl);
        /* Compute [0.5 \cdot \prod_{j=0}^{K-1}{h_j(0)}, ..., 0.5 \cdot \prod_{j=0}^{K-1}{h_j(0)}] */
        vNdConv = __riscv_vfmul_vf_f64m1(rbdIntegralEvalConvolvedBroadcastVNdRvv(config, time, time, vl), 0.5, vl);
        /* Accumulate the product of products using Kahan summation */
        rbdIntegralKahanAddMulVNdRvv(&vNdSum, &vNdC, vNdFwd, vNdConv, vl);
    }

    /* Finalize, scale by deltaT, and reverse active lanes to return [I(t), ..., I(t+vl-1)] */
    vNdRes = __riscv_vfmul_vf_f64m1(rbdIntegralKahanFinalizeVNdRvv(vNdSum, vNdC, vl), config->deltaT, vl);
    return __riscv_vrgather_vv_f64m1(vNdRes, vNuRevIdx, vl);
}

/**
 * rbdIntegralStepAgeVNdRvv
 *
 * Compute trapezoidal integral with equivalent-age offset and linear interpolation
 * at N consecutive time instants [time .. time + vl - 1] with RISC-V 64bit RVV
 *
 * Input:
 *      const struct rbdIntegralConfig *config
 *      unsigned int time
 *      unsigned long int vl
 *
 * Output:
 *      None
 *
 * Description:
 *  This function computes the trapezoidal integral:
 *  - I(t) = \int_0^t{\prod_{i=0}^{M-1}{f_i(\tau)} \cdot h_0((t - \tau) + u(\tau) + \epsilon(\tau)) d\tau}
 *  at N consecutive time instants [time .. time + vl - 1] using linear interpolation on h_0
 *  and internal Kahan compensated summation exploiting RISC-V 64bit RVV
 *
 * Parameters:
 *      config: RBD integral configuration (with RBD_INTEGRAL_FLAG_EQUIVALENT_AGE set)
 *      time: base time instant (must be >= 1)
 *      vl: active RVV vector length (1 <= vl <= vlen_e64m1)
 *
 * Return (vfloat64m1_t):
 *  Computed integral values [I(time) .. I(time + vl - 1)]
 */
static FUNCTION_TARGET("arch=+v") vfloat64m1_t rbdIntegralStepAgeVNdRvv(
        const struct rbdIntegralConfig *config,
        unsigned int time,
        unsigned long int vl)
{
    vfloat64m1_t vNdSum;
    vfloat64m1_t vNdC;
    vfloat64m1_t vNdZeros;
    vfloat64m1_t vNdFwd;
    vfloat64m1_t vNdC0;
    vfloat64m1_t vNdC1;
    vfloat64m1_t vNdEps;
    vfloat64m1_t vNdConv;
    vfloat64m1_t vNdBlk;
    vfloat64m1_t vNdExtra;
    vuint32mf2_t vNuAge32;
    vuint64m1_t vNuBaseIdx;
    vuint64m1_t vNuAgeBytes;
    vuint64m1_t vNuStepBytes;
    vbool64_t stepMask;
    unsigned int tau;
    unsigned int step;
    unsigned int ii;
    size_t cIdx;
    const double *fwd;
    const double *conv;
    const unsigned int *ageOffsets;
    const double *ageFracs;

    vNuBaseIdx = __riscv_vid_v_u64m1(vl);
    vNdZeros = __riscv_vfmv_v_f_f64m1(0.0, vl);

    /* Initialize the Kahan summation accumulator (Lane k accumulates I(time + k)) */
    rbdIntegralKahanInitVNdRvv(&vNdSum, &vNdC, vl);

    conv = config->convolvedFactors[0];
    ageOffsets = config->ageOffsets;
    ageFracs = config->ageFracs;

    /* Fast path: single (or pre-reduced) forward factor with Blocked Kahan */
    if (config->numForward == 1U) {
        fwd = config->forwardFactors[0];

        /* Perform Blocked Kahan accumulation over common internal nodes tau in [1 .. time - 1] */
        tau = 1U;
        while ((tau + RBD_INTEGRAL_KAHAN_BLOCK) <= time) {
            vNdBlk = vNdZeros;
            for (ii = 0U; ii < RBD_INTEGRAL_KAHAN_BLOCK; ++ii) {
                cIdx = (size_t)(time - (tau + ii)) + (size_t)ageOffsets[tau + ii];
                vNdC0 = __riscv_vle64_v_f64m1(&conv[cIdx], vl);
                vNdC1 = __riscv_vle64_v_f64m1(&conv[cIdx + 1U], vl);
                vNdConv = __riscv_vfmacc_vf_f64m1(vNdC0, ageFracs[tau + ii], __riscv_vfsub_vv_f64m1(vNdC1, vNdC0, vl), vl);
                vNdBlk = __riscv_vfmacc_vf_f64m1(vNdBlk, fwd[tau + ii], vNdConv, vl);
            }
            rbdIntegralKahanAddVNdRvv(&vNdSum, &vNdC, vNdBlk, vl);
            tau += RBD_INTEGRAL_KAHAN_BLOCK;
        }
        if (tau < time) {
            vNdBlk = vNdZeros;
            for (; tau < time; ++tau) {
                cIdx = (size_t)(time - tau) + (size_t)ageOffsets[tau];
                vNdC0 = __riscv_vle64_v_f64m1(&conv[cIdx], vl);
                vNdC1 = __riscv_vle64_v_f64m1(&conv[cIdx + 1U], vl);
                vNdConv = __riscv_vfmacc_vf_f64m1(vNdC0, ageFracs[tau], __riscv_vfsub_vv_f64m1(vNdC1, vNdC0, vl), vl);
                vNdBlk = __riscv_vfmacc_vf_f64m1(vNdBlk, fwd[tau], vNdConv, vl);
            }
            rbdIntegralKahanAddVNdRvv(&vNdSum, &vNdC, vNdBlk, vl);
        }

        /* Left boundary node: tau = 0, weight 0.5 on all active lanes */
        cIdx = (size_t)time + (size_t)ageOffsets[0];
        vNdC0 = __riscv_vle64_v_f64m1(&conv[cIdx], vl);
        if (ageFracs[0] != 0.0) {
            vNdC1 = __riscv_vle64_v_f64m1(&conv[cIdx + 1U], vl);
            vNdConv = __riscv_vfmacc_vf_f64m1(vNdC0, ageFracs[0], __riscv_vfsub_vv_f64m1(vNdC1, vNdC0, vl), vl);
        }
        else {
            vNdConv = vNdC0;
        }
        vNdBlk = __riscv_vfmul_vf_f64m1(vNdConv, fwd[0], vl);

        /* Right boundary node: Lane k at tau = time + k, weight 0.5 (HW indexed gather) */
        vNuAge32 = __riscv_vle32_v_u32mf2(&ageOffsets[time], vl);
        vNuAgeBytes = __riscv_vsll_vx_u64m1(__riscv_vzext_vf2_u64m1(vNuAge32, vl), 3U, vl);
        vNdC0 = __riscv_vluxei64_v_f64m1(conv, vNuAgeBytes, vl);
        vNdC1 = __riscv_vluxei64_v_f64m1(&conv[1U], vNuAgeBytes, vl);
        vNdEps = __riscv_vle64_v_f64m1(&ageFracs[time], vl);
        vNdConv = __riscv_vfmacc_vv_f64m1(vNdC0, vNdEps, __riscv_vfsub_vv_f64m1(vNdC1, vNdC0, vl), vl);
        vNdFwd = __riscv_vle64_v_f64m1(&fwd[time], vl);
        vNdBlk = __riscv_vfmacc_vv_f64m1(vNdBlk, vNdFwd, vNdConv, vl);

        /* Scale external nodes by trapezoidal weight 0.5 */
        vNdBlk = __riscv_vfmul_vf_f64m1(vNdBlk, 0.5, vl);

        /* Extra internal triangular nodes at tau = time + step (step = 0 .. vl - 2), weight 1.0 */
        for (step = 0U; (step + 1U) < (unsigned int)vl; ++step) {
            /* Active lanes (step + 1) .. (vl - 1) receive F(time + step) * H(u[time + step] + k - step) */
            stepMask = __riscv_vmsgtu_vx_u64m1_b64(vNuBaseIdx, (uint64_t)step, vl);
            cIdx = (size_t)ageOffsets[time + step];
            vNuStepBytes = __riscv_vsll_vx_u64m1_m(stepMask, __riscv_vsub_vx_u64m1_m(stepMask, vNuBaseIdx, (uint64_t)step, vl), 3U, vl);

            vNdC0 = __riscv_vluxei64_v_f64m1_m(stepMask, &conv[cIdx], vNuStepBytes, vl);
            vNdC1 = __riscv_vluxei64_v_f64m1_m(stepMask, &conv[cIdx + 1U], vNuStepBytes, vl);
            vNdConv = __riscv_vfmacc_vf_f64m1_m(stepMask, vNdC0, ageFracs[time + step], __riscv_vfsub_vv_f64m1_m(stepMask, vNdC1, vNdC0, vl), vl);
            vNdBlk = __riscv_vfmacc_vf_f64m1_mu(stepMask, vNdBlk, fwd[time + step], vNdConv, vl);
        }

        rbdIntegralKahanAddVNdRvv(&vNdSum, &vNdC, vNdBlk, vl);
    }
    else {
        /* Generic fallback for M == 0 or unreduced M > 1 */
        for (tau = 1U; tau < time; ++tau) {
            cIdx = (size_t)(time - tau) + (size_t)ageOffsets[tau];
            vNdFwd = rbdIntegralEvalForwardBroadcastVNdRvv(config, tau, vl);
            vNdC0 = __riscv_vle64_v_f64m1(&conv[cIdx], vl);
            vNdC1 = __riscv_vle64_v_f64m1(&conv[cIdx + 1U], vl);
            vNdConv = __riscv_vfmacc_vf_f64m1(vNdC0, ageFracs[tau], __riscv_vfsub_vv_f64m1(vNdC1, vNdC0, vl), vl);
            rbdIntegralKahanAddMulVNdRvv(&vNdSum, &vNdC, vNdFwd, vNdConv, vl);
        }

        /* Left boundary node: tau = 0 */
        cIdx = (size_t)time + (size_t)ageOffsets[0];
        vNdC0 = __riscv_vle64_v_f64m1(&conv[cIdx], vl);
        if (ageFracs[0] != 0.0) {
            vNdC1 = __riscv_vle64_v_f64m1(&conv[cIdx + 1U], vl);
            vNdConv = __riscv_vfmacc_vf_f64m1(vNdC0, ageFracs[0], __riscv_vfsub_vv_f64m1(vNdC1, vNdC0, vl), vl);
        }
        else {
            vNdConv = vNdC0;
        }
        vNdFwd = __riscv_vfmul_vf_f64m1(rbdIntegralEvalForwardBroadcastVNdRvv(config, 0U, vl), 0.5, vl);
        rbdIntegralKahanAddMulVNdRvv(&vNdSum, &vNdC, vNdFwd, vNdConv, vl);

        /* Right boundary node: Lane k at tau = time + k */
        vNuAge32 = __riscv_vle32_v_u32mf2(&ageOffsets[time], vl);
        vNuAgeBytes = __riscv_vsll_vx_u64m1(__riscv_vzext_vf2_u64m1(vNuAge32, vl), 3U, vl);
        vNdC0 = __riscv_vluxei64_v_f64m1(conv, vNuAgeBytes, vl);
        vNdC1 = __riscv_vluxei64_v_f64m1(&conv[1U], vNuAgeBytes, vl);
        vNdEps = __riscv_vle64_v_f64m1(&ageFracs[time], vl);
        vNdConv = __riscv_vfmacc_vv_f64m1(vNdC0, vNdEps, __riscv_vfsub_vv_f64m1(vNdC1, vNdC0, vl), vl);
        vNdFwd = __riscv_vfmul_vf_f64m1(rbdIntegralEvalForwardVNdRvv(config, time, vl), 0.5, vl);
        rbdIntegralKahanAddMulVNdRvv(&vNdSum, &vNdC, vNdFwd, vNdConv, vl);

        /* Extra internal triangular nodes at tau = time + step (step = 0 .. vl - 2), weight 1.0 */
        for (step = 0U; (step + 1U) < (unsigned int)vl; ++step) {
            stepMask = __riscv_vmsgtu_vx_u64m1_b64(vNuBaseIdx, (uint64_t)step, vl);
            cIdx = (size_t)ageOffsets[time + step];
            vNuStepBytes = __riscv_vsll_vx_u64m1_m(stepMask, __riscv_vsub_vx_u64m1_m(stepMask, vNuBaseIdx, (uint64_t)step, vl), 3U, vl);

            vNdFwd = rbdIntegralEvalForwardBroadcastVNdRvv(config, time + step, vl);
            vNdC0 = __riscv_vluxei64_v_f64m1_m(stepMask, &conv[cIdx], vNuStepBytes, vl);
            vNdC1 = __riscv_vluxei64_v_f64m1_m(stepMask, &conv[cIdx + 1U], vNuStepBytes, vl);
            vNdConv = __riscv_vfmacc_vf_f64m1_m(stepMask, vNdC0, ageFracs[time + step], __riscv_vfsub_vv_f64m1_m(stepMask, vNdC1, vNdC0, vl), vl);
            vNdExtra = __riscv_vfmul_vv_f64m1_mu(stepMask, vNdZeros, vNdFwd, vNdConv, vl);
            rbdIntegralKahanAddVNdRvv(&vNdSum, &vNdC, vNdExtra, vl);
        }
    }

    /* Finalize and scale by deltaT: lanes are already [I(time) .. I(time + vl - 1)] */
    return __riscv_vfmul_vf_f64m1(rbdIntegralKahanFinalizeVNdRvv(vNdSum, vNdC, vl), config->deltaT, vl);
}


#endif /* defined(ARCH_RISCV64) && (CPU_ENABLE_SIMD != 0) */
