/*
 *  Component: bdd_aarch64_sve.c
 *  Binary Decision Diagram (BDD) RBD management - Optimized using AArch64 SVE instruction set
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

#if defined(ARCH_AARCH64) && (CPU_ENABLE_SIMD != 0)
#if !defined(COMPILER_VS)
#include "../rbd_internal_aarch64.h"
#include "../bdd_aarch64.h"


static double *rbdBddSve(struct rbdBddData *data, int nodeIdx, unsigned int timeStart, unsigned int numSteps);


/**
 * rbdBddStepVNdSve
 *
 * Compute the Reliability value for a BDD Node with AArch64 SVE
 *
 * Input:
 *      svbool_t pg
 *      double *r
 *      double *h
 *      double *l
 *
 * Output:
 *      double *o
 *
 * Description:
 *  This function computes the reliability value of a RBD system through BDD Evaluation
 *  using AArch64 SVE
 *
 * Parameters:
 *      pg: SVE Predicate for lane access
 *      r: reliability value of BDD Variable under analysis
 *      h: reliability value of BDD High Node, i.e., the BDD Variable is working
 *      l: reliability value of BDD Low Node, i.e., the BDD Variable is failed
 *      o: output reliability value
 *
 * Return:
 *  None
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("+sve") void rbdBddStepVNdSve(svbool_t pg, double *r, double *h, double *l, double *o)
{
    svfloat64_t vNdR;
    svfloat64_t vNdH;
    svfloat64_t vNdL;
    svfloat64_t vNdRes;

    /* Compute the reliability of the BDD Node NODE = R * H + (1 - R) * L */
    vNdR = svld1(pg, r);
    vNdL = svld1(pg, l);
    vNdRes = svmls_f64_x(pg, vNdL, vNdR, vNdL);
    vNdH = svld1(pg, h);
    vNdRes = svmla_f64_x(pg, vNdRes, vNdR, vNdH);
    svst1(pg, o, capReliabilityVNdSve(pg, vNdRes));
}


/**
 * rbdBddWorkerSve
 *
 * RBD Worker function exploiting BDD Evaluation with AArch64 SVE instruction set
 *
 * Input:
 *      struct rbdBddData *data
 *
 * Output:
 *      None
 *
 * Description:
 *  This function implements RBD Worker exploiting BDD Evaluation using
 *  AArch64 SVE instruction set.
 *  It is responsible to compute the reliabilities over a given batch of a RBD system
 *
 * Parameters:
 *      data: RBD BDD data structure
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
HIDDEN FUNCTION_TARGET("+sve") int rbdBddWorkerSve(struct rbdBddData *data)
{
    unsigned int time;
    unsigned int steps;
    double *reliability;

    /* Set CPU affinity */
    setAArch64ThreadAffinitySve(data->batchIdx);

    /* Retrieve first time instant to be processed by worker */
    time = data->batchIdx * BDD_WINDOW_SIZE;

    /* For each time batch to be processed... */
    while (time < data->numTimes) {
        /* Compute the number of time instants processed during current batch */
        steps = u32min(data->numTimes - time, BDD_WINDOW_SIZE);
        /* Reset that all BDD Nodes (excluding the terminal nodes) are already evaluated */
        RBD_MEMSET(&data->computedPool[BDD_NUM_TERMINAL], 0,
               (data->bdd->numNodes - BDD_NUM_TERMINAL) * sizeof(unsigned char));
        /* Recursively compute reliability of the RBD system using the BDD at current batch */
        if (rbdBddSve(data, data->bdd->root, time, steps) == NULL) {
            return -1;
        }
        /* Copy reliability computed with BDD to output */
        reliability = bddGetValues(data, data->bdd->root);
        RBD_MEMCPY(&data->output[time], reliability, steps * sizeof(double));
        /* Increment current time batch */
        time += (data->numCores * BDD_WINDOW_SIZE);
    }

    return 0;
}


/**
 * rbdBddSve
 *
 * Recursively compute the Reliability curve of a BDD Node with AArch64 SVE instruction set
 *
 * Input:
 *      struct rbdBddData *data
 *      int nodeIdx
 *      unsigned int timeStart
 *      unsigned int numSteps
 *
 * Output:
 *      None
 *
 * Description:
 *  This recursive function computes the Reliability curve of the provided BDD Node
 *  using AArch64 SVE instruction set
 *
 * Parameters:
 *      data: The RBD BDD Data
 *      nodeIdx: The BDD Node identified
 *      timeStart: The first time instant for which the reliability curve is computed
 *      numSteps: The number of time instants for which the reliability curve is computed
 *
 * Return (double *):
 *  The cached reliability curve of this BDD Node is successful, NULL otherwise
 */
static FUNCTION_TARGET("+sve") double *rbdBddSve(struct rbdBddData *data, int nodeIdx, unsigned int timeStart, unsigned int numSteps)
{
    double *nodeValues;
    double *high;
    double *low;
    double *rel;
    struct bddnode *node;
    unsigned int tIdx;
    unsigned int vectorSize;
    svbool_t pg;

    /* Retrieve the values array associated with the current BDD Node */
    nodeValues = bddGetValues(data, nodeIdx);

    /* If the BDD Node has been already evaluated, then immediately return its reliability */
    if (data->computedPool[nodeIdx]) {
        return nodeValues;
    }

    /* Retrieve the BDD Node */
    node = &data->bdd->nodes[nodeIdx];

    /* Recursively evaluate the reliability of the high part of the current BDD Node */
    high = rbdBddSve(data, node->high, timeStart, numSteps);
    if (high == NULL) {
        return NULL;
    }
    /* Recursively evaluate the reliability of the low part of the current BDD Node */
    low  = rbdBddSve(data, node->low, timeStart, numSteps);
    if (low == NULL) {
        return NULL;
    }

    /* Retrieve the reliability curve associated with the variable */
    rel = &data->bdd->vars[node->var].reliability[timeStart];

    /* For each time instant to be evaluated (blocks of N time instants)... */
    tIdx = 0;
    while (tIdx < numSteps) {
        pg = svwhilelt_b64(tIdx, numSteps);
        vectorSize = svcntp_b64(svptrue_b64(), pg);
        /* Compute the (cached) reliability curve associated with the current BDD Node */
        rbdBddStepVNdSve(pg, &rel[tIdx], &high[tIdx], &low[tIdx], &nodeValues[tIdx]);
        /* Increment current time instant */
        tIdx += vectorSize;
    }

    /* Set the BDD Node as already evaluated */
    data->computedPool[nodeIdx] = 1;

    return nodeValues;
}


#endif /* !defined(COMPILER_VS) */
#endif /* defined(ARCH_AARCH64) && (CPU_ENABLE_SIMD != 0) */
