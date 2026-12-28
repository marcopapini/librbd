/*
 *  Component: rbd_internal_amd64.h
 *  Internal APIs used by RBD library - Optimized using amd64 platform-specific instruction sets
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

#ifndef RBD_INTERNAL_AMD64_H_
#define RBD_INTERNAL_AMD64_H_


#if defined(ARCH_AMD64) && (CPU_ENABLE_SIMD != 0)


#include <immintrin.h>
#include <limits.h>
#include <string.h>

#include "../x86/rbd_internal_x86.h"


#define V2D                     (2)         /* Vector of 2 doubles (128bit)                         */
#define V4D                     (4)         /* Vector of 4 doubles (256bit)                         */
#define V8D                     (8)         /* Vector of 8 doubles (512bit)                         */


struct rbdKooNGenericShannonRecursionData
{
    unsigned char comb[SCHAR_MAX + 1];      /* Array for the computation of KooN combinations */
    unsigned char buff[(UCHAR_MAX + 1) * sizeof(__m512d)];      /* Temporary buffer */
    double      *s1dR;                      /* Pointer to array of reliabilities - Scalar 1 double */
    __m128d     *v2dR;                      /* Pointer to array of reliabilities - Vector 2 double */
    __m256d     *v4dR;                      /* Pointer to array of reliabilities - Vector 4 double */
    __m512d     *v8dR;                      /* Pointer to array of reliabilities - Vector 8 double */
};


extern const __m256d v4dZeros;
extern const __m256d v4dMinusZeros;
extern const __m256d v4dOnes;
extern const __m256d v4dTwos;
extern const __m256d v4dHalfs;
extern const __m512d v8dZeros;
extern const __m512d v8dMinusZeros;
extern const __m512d v8dOnes;
extern const __m512d v8dTwos;
extern const __m512d v8dHalfs;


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
    alignAddr = ((uintptr_t)(&data->buff) + sizeof(__m512d) - 1U) & ~(uintptr_t)(sizeof(__m512d) - 1U);
    data->s1dR = (double *)alignAddr;
    data->v2dR = (__m128d *)alignAddr;
    data->v4dR = (__m256d *)alignAddr;
    data->v8dR = (__m512d *)alignAddr;
}

/**
 * capReliabilityV4dAvx
 *
 * Cap reliability to accepted bounds [0.0, 1.0] with amd64 AVX 256bit
 *
 * Input:
 *      __m256d v4dR
 *
 * Output:
 *      None
 *
 * Description:
 *  This function caps the provided reliability (vector of 4 values, double-precision FP)
 *      to the accepted bounds exploiting amd64 AVX 256bit
 *
 * Parameters:
 *      v4dR: Reliability
 *
 * Return (__m256d):
 *  Reliability within accepted bounds
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("avx") __m256d capReliabilityV4dAvx(__m256d v4dR)
{
    /* Cap computed reliability to accepted bounds [0, 1] */
    return _mm256_max_pd(_mm256_min_pd(v4dOnes, v4dR), v4dZeros);
}

/**
 * capReliabilityV2dAvx
 *
 * Cap reliability to accepted bounds [0.0, 1.0] with amd64 AVX 128bit
 *
 * Input:
 *      __m128d v2dR
 *
 * Output:
 *      None
 *
 * Description:
 *  This function caps the provided reliability (vector of 2 values, double-precision FP)
 *      to the accepted bounds exploiting amd64 AVX 128bit
 *
 * Parameters:
 *      v2dR: Reliability
 *
 * Return (__m128d):
 *  Reliability within accepted bounds
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("avx") __m128d capReliabilityV2dAvx(__m128d v2dR)
{
    /* Cap computed reliability to accepted bounds [0, 1] */
    return _mm_max_pd(_mm_min_pd(v2dOnes, v2dR), v2dZeros);
}

/**
 * capReliabilityVNdAvx512f
 *
 * Cap reliability to accepted bounds [0.0, 1.0] with amd64 AVX512F 512bit
 *
 * Input:
 *      __mmask8 mask
 *      __m512d vNdR
 *
 * Output:
 *      None
 *
 * Description:
 *  This function caps the provided reliability (vector of N masked values, double-precision FP)
 *      to the accepted bounds exploiting amd64 AVX512F 512bit
 *
 * Parameters:
 *      mask: AVX512F 8-bit mask used during current step
 *      v8dR: Reliability
 *
 * Return (__m512d):
 *  Reliability within accepted bounds
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("avx512f") __m512d capReliabilityVNdAvx512f(__mmask8 mask, __m512d vNdR)
{
    /* Cap computed reliability to accepted bounds [0, 1] */
    return _mm512_maskz_max_pd(mask, _mm512_maskz_min_pd(mask, v8dOnes, vNdR), v8dZeros);
}


/**
 * amd64AvxSupported
 *
 * AVX instruction set supported by the amd64 system
 *
 * Input:
 *      None
 *
 * Output:
 *      None
 *
 * Description:
 *  This function retrieves the availability of AVX instruction set
 *
 * Parameters:
 *      None
 *
 * Return (unsigned int):
 *  1 if AVX instruction set is available, 0 otherwise
 */
unsigned int amd64AvxSupported(void);

/**
 * amd64Fma3Supported
 *
 * FMA3 instruction set supported by the amd64 system
 *
 * Input:
 *      None
 *
 * Output:
 *      None
 *
 * Description:
 *  This function retrieves the availability of FMA3 instruction set
 *
 * Parameters:
 *      None
 *
 * Return (unsigned int):
 *  1 if FMA3 instruction set is available, 0 otherwise
 */
unsigned int amd64Fma3Supported(void);

/**
 * amd64Avx512fSupported
 *
 * AVX512F instruction set supported by the amd64 system
 *
 * Input:
 *      None
 *
 * Output:
 *      None
 *
 * Description:
 *  This function retrieves the availability of AVX512F instruction set
 *
 * Parameters:
 *      None
 *
 * Return (unsigned int):
 *  1 if AVX512F instruction set is available, 0 otherwise
 */
unsigned int amd64Avx512fSupported(void);

/**
 * retrieveAmd64CpuInfo
 *
 * Retrieve amd64-specific CPU info (supported instruction sets)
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
 *  - If AVX instruction set is supported
 *  - If FMA3 instruction set is supported
 *  - If AVX512F instruction set is supported
 *
 * Parameters:
 *      numCores: number of cores in SMP system
 *
 * Return (unsigned int):
 *      Number of cores in SMP system
 */
unsigned int retrieveAmd64CpuInfo(unsigned int numCores);


#endif /* defined(ARCH_AMD64) && (CPU_ENABLE_SIMD != 0) */


#endif /* RBD_INTERNAL_AMD64_H_ */
