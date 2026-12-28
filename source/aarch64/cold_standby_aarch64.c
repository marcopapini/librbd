/*
 *  Component: cold_standby_aarch64.c
 *  Cold Stand-by RBD management - AArch64 platform-specific implementation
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

#if defined(ARCH_AARCH64) && CPU_ENABLE_SIMD != 0
#include "rbd_internal_aarch64.h"
#include "cold_standby_aarch64.h"
#include "../cold_standby.h"


/**
 * rbdColdStandbyWorker
 *
 * Cold Stand-by RBD Worker function with AArch64 platform-specific instruction sets
 *
 * Input:
 *      void *arg
 *
 * Output:
 *      None
 *
 * Description:
 *  This function implements the Cold Stand-by RBD Worker exploiting AArch64 platform-specific instruction sets.
 *  It is responsible to compute the reliabilities over a given batch of a Cold Stand-by RBD system
 *
 * Parameters:
 *      arg: this parameter shall be the pointer to a Cold Stand-by RBD data. It is provided as a void *
 *                      to be compliant with the SMP computation of the Cold Stand-by RBD
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
HIDDEN int rbdColdStandbyWorker(void *arg)
{
    struct rbdColdStandbyData *data;

    /* Retrieve Cold Stand-by RBD data */
    data = (struct rbdColdStandbyData *)arg;

#if !defined(COMPILER_VS)
    if (aarch64SveSupported()) {
        return rbdColdStandbyWorkerSve(data);
    }
#endif /* !defined(COMPILER_VS) */

    return rbdColdStandbyWorkerNeon(data);
}


#endif /* defined(ARCH_AARCH64) && CPU_ENABLE_SIMD != 0 */
