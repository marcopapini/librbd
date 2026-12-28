/*
 *  Component: rbd_internal_generic.h
 *  Internal APIs used by RBD library - Generic implementation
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

#ifndef RBD_INTERNAL_GENERIC_H_
#define RBD_INTERNAL_GENERIC_H_


#include <math.h>
#include <stdlib.h>
#include <stdint.h>
#include <limits.h>
#include <string.h>

#include "../compiler/compiler.h"
#include "architecture.h"


/*< Limit number of threads in SMP to 256 */
#define MAX_NUM_THREADS                 256

/*< If CPU_SMP flag has not been provided, disable SMP */
#if !defined(CPU_SMP)
#define CPU_SMP                         0
#endif /* !defined(CPU_SMP) */

/*< If CPU_ENABLE_SIMD flag has not been provided, disable SIMD */
#if !defined(CPU_ENABLE_SIMD)
#define CPU_ENABLE_SIMD                 0
#endif /* !defined(CPU_ENABLE_SIMD) */

#if defined(COMPILER_GCC) || defined(COMPILER_CLANG)
#define RBD_MEMCPY(dst, src, size)      __builtin_memcpy((dst), (src), (size))
#define RBD_MEMMOVE(dst, val, size)     __builtin_memmove((dst), (val), (size))
#define RBD_MEMSET(dst, val, size)      __builtin_memset((dst), (val), (size))
#define RBD_STRDUP(str)                 __builtin_strdup((str))
#else
#define RBD_MEMCPY(dst, src, size)      memcpy((dst), (src), (size))
#define RBD_MEMMOVE(dst, val, size)     memmove((dst), (val), (size))
#define RBD_MEMSET(dst, val, size)      memset((dst), (val), (size))
#if defined(COMPILER_VS)
#define RBD_STRDUP(str)                 _strdup((str))
#else
#define RBD_STRDUP(str)                 strdup((str))
#endif
#endif

/* Include architecture-independent RBD Internal header */
#include "../noarch/rbd_internal_noarch.h"
/*< Include architecture-specific RBD Internal header */
#if defined(ARCH_X86)
#include "../x86/rbd_internal_x86.h"
#elif defined(ARCH_AMD64)
#include  "../amd64/rbd_internal_amd64.h"
#elif defined(ARCH_AARCH64)
#include "../aarch64/rbd_internal_aarch64.h"
#elif defined(ARCH_POWER8)
#include "../power8/rbd_internal_power8.h"
#elif defined(ARCH_RISCV64)
#include "../riscv64/rbd_internal_riscv64.h"
#endif

#if CPU_SMP != 0                                /* Under SMP conditional compiling */
#define MIN_BATCH_SIZE              (20000)     /* Minimum batch size in SMP RBD resolution */
#endif /* CPU_SMP != 0 */


#if defined(ARCH_UNKNOWN) || (CPU_ENABLE_SIMD == 0)
struct rbdKooNGenericShannonRecursionData
{
    unsigned char comb[SCHAR_MAX + 1];      /* Array for the computation of KooN combinations */
    unsigned char buff[(UCHAR_MAX + 1) * S1D * sizeof(double)];     /* Temporary buffer */
    double      *s1dR;                      /* Pointer to array of reliabilities - Scalar 1 double */
};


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
    alignAddr = ((uintptr_t)(&data->buff) + sizeof(double) - 1U) & ~(uintptr_t)(sizeof(double) - 1U);
    data->s1dR = (double *)alignAddr;
}
#endif /* defined(ARCH_UNKNOWN) || (CPU_ENABLE_SIMD == 0) */


/**
 * maximum
 *
 * Compute maximum between two numbers
 *
 * Input:
 *      int a
 *      int b
 *
 * Output:
 *      None
 *
 * Description:
 *  Computes the maximum between two numbers
 *
 * Parameters:
 *      a: first value for maximum computation
 *      b: second value for maximum computation
 *
 * Return (int):
 *  maximum value
 */
static inline ALWAYS_INLINE int maximum(int a, int b)
{
    return (a >= b) ? a : b;
}

/**
 * minimum
 *
 * Compute minimum between two numbers
 *
 * Input:
 *      int a
 *      int b
 *
 * Output:
 *      None
 *
 * Description:
 *  Computes the minimum between two numbers
 *
 * Parameters:
 *      a: first value for minimum computation
 *      b: second value for minimum computation
 *
 * Return (int):
 *  minimum value
 */
static inline ALWAYS_INLINE int minimum(int a, int b)
{
    return (a <= b) ? a : b;
}

/**
 * u32min
 *
 * Compute minimum between two numbers
 *
 * Input:
 *      unsigned int a
 *      unsigned int b
 *
 * Output:
 *      None
 *
 * Description:
 *  Computes the minimum value of 32-bit unsigned integers
 *
 * Parameters:
 *      a: first unsigned integer
 *      b: second unsigned integer
 *
 * Return (int):
 *  minimum value
 */
static inline unsigned int u32min(unsigned int a, unsigned int b)
{
    return (a <= b) ? a : b;
}

/**
 * floorDivision
 *
 * Compute floor value of division
 *
 * Input:
 *      int dividend
 *      int divisor
 *
 * Output:
 *      None
 *
 * Description:
 *  Computes the floor value of the requested division
 *
 * Parameters:
 *      dividend: dividend of division
 *      divisor: divisor of division
 *
 * Return (int):
 *  Floor value of division
 */
static inline ALWAYS_INLINE int floorDivision(int dividend, int divisor)
{
    return (dividend / divisor);
}

/**
 * ceilDivision
 *
 * Compute ceil value of division
 *
 * Input:
 *      int dividend
 *      int divisor
 *
 * Output:
 *      None
 *
 * Description:
 *  Computes the ceil value of the requested division
 *
 * Parameters:
 *      dividend: dividend of division
 *      divisor: divisor of division
 *
 * Return (int):
 *  Ceil value of division
 */
static inline ALWAYS_INLINE int ceilDivision(int dividend, int divisor)
{
    return floorDivision(dividend + divisor - 1, divisor);
}

/**
 * nextPow2
 *
 * Compute the next power of 2
 *
 * Input:
 *      unsigned int n
 *
 * Output:
 *      None
 *
 * Description:
 *  This function computes the next power of 2 of the given number
 *
 * Parameters:
 *      n: number to compute the next power of 2
 *
 * Return (unsigned int):
 *  next power of 2 of n
 */
static inline ALWAYS_INLINE unsigned int nextPow2(unsigned int n)
{
    if (n == 0U) {
        return 1U;
    }
    if (n > (1U << 31U)) {
        return 0U;
    }
    n--;
    n |= n >> 1U;
    n |= n >> 2U;
    n |= n >> 4U;
    n |= n >> 8U;
    n |= n >> 16U;
    return n + 1U;
}

static inline ALWAYS_INLINE unsigned int log2_u32(unsigned int n)
{
    const unsigned int log2_lut[] = {0xAAAAAAAAU, 0xCCCCCCCCU, 0xF0F0F0F0U, 0xFF00FF00U, 0xFFFF0000U};
    unsigned int log2_n;

    /* Compute log2(n) */
    log2_n = (n & log2_lut[0U]) != 0U;
    log2_n |= ((n & log2_lut[4U]) != 0U) << 4U;
    log2_n |= ((n & log2_lut[3U]) != 0U) << 3U;
    log2_n |= ((n & log2_lut[2U]) != 0U) << 2U;
    log2_n |= ((n & log2_lut[1U]) != 0U) << 1U;

    return log2_n;
}


/**
 * prefetchRead
 *
 * Prefetch reliability for read
 *
 * Input:
 *      double *reliability
 *      unsigned char numComponents
 *      unsigned int numTimes
 *      unsigned int time
 *
 * Output:
 *      None
 *
 * Description:
 *  This function prefetch reliability for read operations
 *
 * Parameters:
 *      reliability: reliability to be fetched
 *      numComponents: number of components in reliability matrix
 *      numTimes: number of times in reliability matrix
 *      time: current time to prefetch
 */
void prefetchRead(double *reliability, unsigned char numComponents, unsigned int numTimes, unsigned int time);

/**
 * prefetchWrite
 *
 * Prefetch reliability for write
 *
 * Input:
 *      double *reliability
 *      unsigned char numComponents
 *      unsigned int numTimes
 *      unsigned int time
 *
 * Output:
 *      None
 *
 * Description:
 *  This function prefetch reliability for write operations
 *
 * Parameters:
 *      reliability: reliability to be fetched
 *      numComponents: number of components in reliability matrix
 *      numTimes: number of times in reliability matrix
 *      time: current time to prefetch
 */
void prefetchWrite(double *reliability, unsigned char numComponents, unsigned int numTimes, unsigned int time);

/**
 * getCpuInfo
 *
 * Get CPU-specific information
 *
 * Input:
 *      None
 *
 * Output:
 *      None
 *
 * Description:
 *  This function retrieves CPU-specific information from the OS
 *
 * Parameters:
 *      None
 *
 * Return:
 *      None
 */
void getCpuInfo(void);

/**
 * getNumberOfCores
 *
 * Number of cores retrieval in an SMP system
 *
 * Input:
 *      None
 *
 * Output:
 *      None
 *
 * Description:
 *  This function retrieves the number of cores in an SMP system
 *
 * Parameters:
 *      None
 *
 * Return (unsigned int):
 *  Number of cores in SMP system
 */
unsigned int getNumberOfCores(void);

#if CPU_SMP != 0
/**
 * computeNumCores
 *
 * Compute the number of cores in SMP system used to analyze RBD block
 *
 * Input:
 *      unsigned int numTimes
 *
 * Output:
 *      None
 *
 * Description:
 *  Computes the number of cores when SMP is used
 *
 * Parameters:
 *      numTimes: total number of time instants
 *
 * Return (unsigned int):
 *  Batch size
 */
unsigned int computeNumCores(unsigned int numTimes);
#endif /* CPU_SMP != 0 */


#endif /* RBD_INTERNAL_GENERIC_H_ */
