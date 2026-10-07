/*
 *  Component: rbd_internal_aarch64.h
 *  Internal APIs used by RBD library - Optimized using AArch64 platform-specific instruction sets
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

#ifndef RBD_INTERNAL_AARCH64_H_
#define RBD_INTERNAL_AARCH64_H_


#if defined(ARCH_AARCH64) && (CPU_ENABLE_SIMD != 0)


#include "../compiler/compiler.h"
#include "../os/os.h"

#include <arm_neon.h>
#if !defined(COMPILER_VS)
#include <arm_sve.h>
#endif /* !defined(COMPILER_VS) */
#include <limits.h>
#include <string.h>


#define V2D                     (2)         /* Vector of 2 doubles (128bit)                         */
#if !defined(COMPILER_VS)
#define SVE_MAX_VECTOR_SIZE     (256)       /* AArch64 SVE supports vectors of 256 bytes (2048bit)  */
#endif /* !defined(COMPILER_VS) */


struct rbdKooNGenericShannonRecursionData
{
    unsigned char comb[SCHAR_MAX + 1];      /* Array for the computation of KooN combinations */
#if !defined(COMPILER_VS)
    unsigned char buff[(UCHAR_MAX + 1) * SVE_MAX_VECTOR_SIZE];  /* Temporary buffer */
#else
    unsigned char buff[(UCHAR_MAX + 1) * sizeof(float64x2_t)];  /* Temporary buffer */
#endif
    double      *s1dR;                      /* Pointer to array of reliabilities - Scalar 1 double */
    float64x1_t *v1dR;                      /* Pointer to array of reliabilities - Vector 1 double */
    float64x2_t *v2dR;                      /* Pointer to array of reliabilities - Vector 2 double */
};


extern const float64x2_t v2dZeros;
extern const float64x2_t v2dOnes;
extern const float64x2_t v2dTwos;
extern const float64x2_t v2dMinusTwos;
extern const float64x2_t v2dHalfs;
extern const float64x1_t v1dZeros;
extern const float64x1_t v1dOnes;
extern const float64x1_t v1dTwos;
extern const float64x1_t v1dMinusTwos;
extern const float64x1_t v1dHalfs;


/**
 * initKooNRecursionData
 *
 * Initialize the provided RBD KooN Recursive Data
 *
 * Input:
 *      None
 *
 * Output:
 *      struct rbdKooNGenericShannonRecursionData *data
 *
 * Description:
 *  This function initializes the provided RBD KooN Recursive Data
 *
 * Parameters:
 *      data: RBD KooN Recursive Data to be initialized
 */
static inline ALWAYS_INLINE void initKooNRecursionData(struct rbdKooNGenericShannonRecursionData *data)
{
    unsigned long long alignAddr;
    RBD_MEMSET(data, 0, sizeof(struct rbdKooNGenericShannonRecursionData));
    alignAddr = ((unsigned long long)(&data->buff) + sizeof(float64x2_t) - 1) & ~(sizeof(float64x2_t) - 1);
    data->s1dR = (double *)alignAddr;
    data->v1dR = (float64x1_t *)alignAddr;
    data->v2dR = (float64x2_t *)alignAddr;
}

/**
 * capReliabilityV2dNeon
 *
 * Cap reliability to accepted bounds [0.0, 1.0] with AArch64 NEON 128bit
 *
 * Input:
 *      float64x2_t v2dR
 *
 * Output:
 *      None
 *
 * Description:
 *  This function caps the provided reliability (vector of 2 values, double-precision FP)
 *      to the accepted bounds exploiting AArch64 NEON 128bit
 *
 * Parameters:
 *      v2dR: Reliability
 *
 * Return (float64x2_t):
 *  Reliability within accepted bounds
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("+simd") float64x2_t capReliabilityV2dNeon(float64x2_t v2dR)
{
    /* Cap computed reliability to accepted bounds [0, 1] */
    return vminnmq_f64(vmaxnmq_f64(v2dZeros, v2dR), v2dOnes);
}

/**
 * capReliabilityV1dNeon
 *
 * Cap reliability to accepted bounds [0.0, 1.0] with AArch64 NEON 64bit
 *
 * Input:
 *      float64_t v2dR
 *
 * Output:
 *      None
 *
 * Description:
 *  This function caps the provided reliability (vector of 1 value, double-precision FP)
 *      to the accepted bounds exploiting AArch64 NEON 64bit
 *
 * Parameters:
 *      v1dR: Reliability
 *
 * Return (float64_t):
 *  Reliability within accepted bounds
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("+simd") float64x1_t capReliabilityV1dNeon(float64x1_t v1dR)
{
    /* Cap computed reliability to accepted bounds [0, 1] */
    return vminnm_f64(vmaxnm_f64(v1dZeros, v1dR), v1dOnes);
}

#if !defined(COMPILER_VS)

/**
 * capReliabilityVNdSve
 *
 * Cap reliability to accepted bounds [0.0, 1.0] with AArch64 SVE
 *
 * Input:
 *      svbool_t pg
 *      svfloat64_t vNdR
 *
 * Output:
 *      None
 *
 * Description:
 *  This function caps the provided reliability (vector of N values, double-precision FP)
 *      to the accepted bounds exploiting AArch64 SVE
 *
 * Parameters:
 *      pg: SVE Predicate for lane access
 *      vNdR: Reliability
 *
 * Return (svfloat64_t):
 *  Reliability within accepted bounds
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("+sve") svfloat64_t capReliabilityVNdSve(svbool_t pg, svfloat64_t vNdR)
{
    /* Cap computed reliability to accepted bounds [0, 1] */
    return svminnm_f64_x(pg, svmaxnm_f64_x(pg, vNdR, svdup_f64(0.0)), svdup_f64(1.0));
}


/**
 * aarch64SveSupported
 *
 * SVE instruction set supported by the AArch64 system
 *
 * Input:
 *      None
 *
 * Output:
 *      None
 *
 * Description:
 *  This function retrieves the availability of SVE instruction set
 *
 * Parameters:
 *      None
 *
 * Return (unsigned int):
 *  1 if SVE instruction set is available, 0 otherwise
 */
unsigned int aarch64SveSupported(void);

#endif /* !defined(COMPILER_VS) */

/**
 * retrieveAarch64CpuInfo
 *
 * Retrieve AArch64-specific CPU info (supported instruction sets)
 *
 * Input:
 *      unsigned int numCores
 *
 * Output:
 *      None
 *
 * Description:
 *  This function retrieves the following information:
 *  - If SVE instruction set is supported
 *
 * Parameters:
 *      numCores: number of cores in SMP system
 *
 * Return (unsigned int):
 *      Number of cores in SMP system
 */
unsigned int retrieveAarch64CpuInfo(unsigned int numCores);

/**
 * setAArch64ThreadAffinitySve
 *
 * Set the CPU affinity for the current thread
 *
 * Input:
 *      unsigned int coreId
 *
 * Output:
 *      None
 *
 * Description:
 *  This function sets the CPU affinity for the current thread to the set of cores compatible with
 *  the requested one
 *
 * Parameters:
 *      coreId: requested core identifier
 * *
 * Return:
 *      None
 */
void setAArch64ThreadAffinitySve(unsigned int coreId);


/**
 * retrieveAArch64CompatibleCpusetSve
 *
 * Retrieve all the CPU sets associated with the pool of available cores
 *
 * Input:
 *      unsigned int numCores
 *
 * Output:
 *      None
 *
 * Description:
 *  This function retrieves, for each core in the pool of available cores, the CPU set
 *  of compatible cores
 *
 * Parameters:
 *      numCores: number of cores belonging to the core pool
 *
 * Return (int):
 *      0 in case of success, -1 otherwise
 */
int retrieveAArch64CompatibleCpusetSve(unsigned int numCores);


#endif /* defined(ARCH_AARCH64) && (CPU_ENABLE_SIMD != 0) */


#endif /* RBD_INTERNAL_AARCH64_H_ */
