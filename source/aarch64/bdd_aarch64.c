/*
 *  Component: bdd_aarch64.c
 *  Binary Decision Diagram (BDD) RBD management - AArch64 platform-specific implementation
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
#include "bdd_aarch64.h"
#include "../bdd.h"


/**
 * rbdBddWorker
 *
 * RBD Worker function exploiting BDD Evaluation with
 * AArch64 platform-specific instruction sets
 *
 * Input:
 *      void *arg
 *
 * Output:
 *      None
 *
 * Description:
 *  This function implements the RBD Worker exploiting BDD Evaluation with
 *  AArch64 platform-specific instruction sets.
 *  It is responsible to compute the reliabilities over a given batch of a RBD system
 *
 * Parameters:
 *      arg: this parameter shall be the pointer to a RBD BDD Data.
 *                      It is provided as a void * to be compliant with the SMP computation of the
 *                      RBD BDD Evaluation
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
HIDDEN int rbdBddWorker(void *arg)
{
    struct rbdBddData *data;

    /* Retrieve RBD BDD Data */
    data = (struct rbdBddData *)arg;

#if !defined(COMPILER_VS)
    if (aarch64SveSupported()) {
        return rbdBddWorkerSve(data);
    }
#endif /* !defined(COMPILER_VS) */

    return rbdBddWorkerNeon(data);
}


#endif /* defined(ARCH_AARCH64) && CPU_ENABLE_SIMD != 0 */
