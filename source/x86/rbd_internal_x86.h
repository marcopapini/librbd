/*
 *  Component: rbd_internal_x86.h
 *  Internal APIs used by RBD library - Optimized using x86 platform-specific instruction sets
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

#ifndef RBD_INTERNAL_X86_H_
#define RBD_INTERNAL_X86_H_


#if (defined(ARCH_X86) || defined(ARCH_AMD64)) && (CPU_ENABLE_SIMD != 0)


#include <immintrin.h>
#include <limits.h>
#include <string.h>


#if defined(ARCH_X86)

#define V2D                     (2)         /* Vector of 2 doubles (128bit)                         */


struct rbdKooNGenericShannonRecursionData
{
    unsigned char comb[SCHAR_MAX + 1];      /* Array for the computation of KooN combinations */
    unsigned char buff[(UCHAR_MAX + 1) * sizeof(__m128d)];      /* Temporary buffer */
    double      *s1dR;                      /* Pointer to array of reliabilities - Scalar 1 double */
    __m128d     *v2dR;                      /* Pointer to array of reliabilities - Vector 2 double */
};

#endif /* defined(ARCH_X86) */


extern const __m128d v2dZeros;
extern const __m128d v2dMinusZeros;
extern const __m128d v2dOnes;
extern const __m128d v2dTwos;
extern const __m128d v2dHalfs;


#endif /* (defined(ARCH_X86) || defined(ARCH_AMD64)) && (CPU_ENABLE_SIMD != 0) */


#if defined(ARCH_X86) && (CPU_ENABLE_SIMD != 0)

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
    uintptr_t alignAddr;
    RBD_MEMSET(data, 0, sizeof(struct rbdKooNGenericShannonRecursionData));
    alignAddr = ((uintptr_t)(&data->buff) + sizeof(__m128d) - 1U) & ~(uintptr_t)(sizeof(__m128d) - 1U);
    data->s1dR = (double *)alignAddr;
    data->v2dR = (__m128d *)alignAddr;
}

#endif /* defined(ARCH_X86) && (CPU_ENABLE_SIMD != 0) */


#if (defined(ARCH_X86) || defined(ARCH_AMD64)) && (CPU_ENABLE_SIMD != 0)

/**
 * capReliabilityV2dSse2
 *
 * Cap reliability to accepted bounds [0.0, 1.0] with x86 SSE2 128bit
 *
 * Input:
 *      __m128d v2dR
 *
 * Output:
 *      None
 *
 * Description:
 *  This function caps the provided reliability (vector of 2 values, double-precision FP)
 *      to the accepted bounds exploiting x86 SSE2 128bit
 *
 * Parameters:
 *      v2dR: Reliability
 *
 * Return (__m128d):
 *  Reliability within accepted bounds
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("sse2") __m128d capReliabilityV2dSse2(__m128d v2dR)
{
    /* Cap computed reliability to accepted bounds [0, 1] */
    return _mm_max_pd(_mm_min_pd(v2dOnes, v2dR), v2dZeros);
}

#endif /* (defined(ARCH_X86) || defined(ARCH_AMD64)) && (CPU_ENABLE_SIMD != 0) */


#if defined(ARCH_X86) && (CPU_ENABLE_SIMD != 0)

/**
 * x86Sse2Supported
 *
 * SSE2 instruction set supported by the x86 system
 *
 * Input:
 *      None
 *
 * Output:
 *      None
 *
 * Description:
 *  This function retrieves the availability of SSE2 instruction set
 *
 * Parameters:
 *      None
 *
 * Return (unsigned int):
 *  1 if SSE2 instruction set is available, 0 otherwise
 */
unsigned int x86Sse2Supported(void);

/**
 * retrieveX86CpuInfo
 *
 * Retrieve x86-specific CPU info (supported instruction sets)
 *
 * Input:
 *      unsigned int numCores
 *
 * Output:
 *      None
 *
 * Description:
 *  This function retrieves the following information:
 *  - If SSE2 instruction set is supported
 *
 * Parameters:
 *      numCores: number of cores in SMP system
 *
 * Return (unsigned int):
 *      Number of cores in SMP system
 */
unsigned int retrieveX86CpuInfo(unsigned int numCores);

#endif /* defined(ARCH_X86) && (CPU_ENABLE_SIMD != 0) */


#endif /* RBD_INTERNAL_X86_H_ */
