/*
 *  Component: bdd.h
 *  Binary Decision Diagram (BDD) management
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

#ifndef BDD_H
#define BDD_H


#include "../include/rbdbdd.h"
#include "compiler/compiler.h"

#include <stdint.h>
#include <stdlib.h>


#define BDD_WINDOW_SIZE     2048            /* Elements in reliability curve cache */


struct rbdBddData
{
    unsigned char batchIdx;                             /* Index of work batch */
    unsigned int numCores;                              /* Number of threads in SMP system */
    double *output;                                     /* Array of computed reliabilities */
    unsigned int numTimes;                              /* Number of time instants to compute T */
    double *valuePool;                                  /* Pool of all values for BDD Evaluation */
    unsigned char *computedPool;                        /* Pool of BDD Nodes already computed */
    struct bdd *bdd;                                    /* The BDD Manager */
};


/**
 * bddGetValues
 *
 * Get values array from pool
 *
 * Input:
 *      const struct rbdBddData *const data
 *      int nodeIdx
 *
 * Output:
 *      None
 *
 * Description:
 *  This function gets the values array associated with the provided BDD Node
 *
 * Parameters:
 *      data: the RBD BDD Data
 *      nodeIdx: the index of the BDD Node
 *
 * Return (double *):
 *  the values array if successful, NULL otherwise
 */
static inline ALWAYS_INLINE double *bddGetValues(const struct rbdBddData *const data, int nodeIdx)
{
    return &(data->valuePool[nodeIdx * BDD_WINDOW_SIZE]);
}


/* Platform-generic and platform-specific functions */
void *rbdBddWorker(void *arg);

/* Platform-generic functions */
void *rbdBddWorkerNoarch(struct rbdBddData *data);


#endif /* BDD_H */
