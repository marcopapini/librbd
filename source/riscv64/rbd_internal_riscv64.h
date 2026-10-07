/*
 *  Component: rbd_internal_riscv64.h
 *  Internal APIs used by RBD library - Optimized using RISC-V 64bit platform-specific instruction sets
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

#ifndef RBD_INTERNAL_RISCV_H_
#define RBD_INTERNAL_RISCV_H_


#if defined(ARCH_RISCV64) && (CPU_ENABLE_SIMD != 0)


#include "../os/os.h"

#include <riscv_vector.h>
#include <limits.h>
#include <string.h>


#define RVV_MAX_VECTOR_SIZE     8192        /* RISC-V 64bit RVV supports vectors of 8192 bytes (65536bit)   */


struct rbdKooNGenericShannonRecursionData
{
    unsigned char comb[SCHAR_MAX + 1];      /* Array for the computation of KooN combinations */
    unsigned char buff[(UCHAR_MAX + 1) * RVV_MAX_VECTOR_SIZE];  /* Temporary buffer */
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
static inline ALWAYS_INLINE void initKooNRecursionData(struct rbdKooNGenericShannonRecursionData *data) {
    unsigned long long alignAddr;
    RBD_MEMSET(data, 0, sizeof(struct rbdKooNGenericShannonRecursionData));
    alignAddr = ((unsigned long long)(&data->buff) + sizeof(double) - 1) & ~(sizeof(double) - 1);
    data->s1dR = (double *)alignAddr;
}

/**
 * capReliabilityVNdRvv
 *
 * Cap reliability to accepted bounds [0.0, 1.0] with RISC-V 64bit RVV
 *
 * Input:
 *      vfloat64m1_t vNdR
 *      unsigned long int vl
 *
 * Output:
 *      None
 *
 * Description:
 *  This function caps the provided reliability (vector of N values, double-precision FP)
 *      to the accepted bounds exploiting RISC-V 64bit RVV
 *
 * Parameters:
 *      vNdR: Reliability
 *      vl: Vector Length
 *
 * Return (vfloat64m1_t):
 *  Reliability within accepted bounds
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("arch=+v") vfloat64m1_t capReliabilityVNdRvv(vfloat64m1_t vR, unsigned long int vl)
{
    /* Cap computed reliability to accepted bounds [0, 1] */
    return __riscv_vfmin_vf_f64m1(__riscv_vfmax_vf_f64m1(vR, 0.0, vl), 1.0, vl);
}


/**
 * riscv64RvvSupported
 *
 * RVV instruction set supported by the RISC-V 64bit system
 *
 * Input:
 *      None
 *
 * Output:
 *      None
 *
 * Description:
 *  This function retrieves the availability of RVV instruction set
 *
 * Parameters:
 *      None
 *
 * Return (unsigned int):
 *  1 if RVV instruction set is available, 0 otherwise
 */
unsigned int riscv64RvvSupported(void);

/**
 * retrieveRiscv64CpuInfo
 *
 * Retrieve RISC-V 64bit-specific CPU info (supported instruction sets)
 *
 * Input:
 *      unsigned int numCores
 *
 * Output:
 *      None
 *
 * Description:
 *  This function retrieves the following information:
 *  - If RVV instruction set is supported
 *
 * Parameters:
 *      numCores: number of cores in SMP system
 *
 * Return (unsigned int):
 *      Number of cores in SMP system
 */
unsigned int retrieveRiscv64CpuInfo(unsigned int numCores);

/**
 * setRiscv64ThreadAffinityRvv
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
 *
 * Return:
 *      None
 */
void setRiscv64ThreadAffinityRvv(unsigned int coreId);


/**
 * retrieveRiscv64CompatibleCpusetRvv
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
int retrieveRiscv64CompatibleCpusetRvv(unsigned int numCores);


#endif /* defined(ARCH_RISCV64) && (CPU_ENABLE_SIMD != 0) */


#endif /* RBD_INTERNAL_RISCV_H_ */
