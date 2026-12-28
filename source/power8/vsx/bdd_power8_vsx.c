/*
 *  Component: bdd_power8_vsx.c
 *  Binary Decision Diagram (BDD) RBD management - Optimized using POWER8 VSX instruction set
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

#if defined(ARCH_POWER8) && (CPU_ENABLE_SIMD != 0)
#include "../rbd_internal_power8.h"
#include "../bdd_power8.h"


static double *rbdBddVsx(struct rbdBddData *data, int nodeIdx, unsigned int timeStart, unsigned int numSteps);


/**
 * rbdBddStepV2dVsx
 *
 * Compute the Reliability value for a BDD Node with POWER8 VSX 128bit
 *
 * Input:
 *      double *r
 *      double *h
 *      double *l
 *
 * Output:
 *      double *o
 *
 * Description:
 *  This function computes the reliability value of a RBD system through BDD Evaluation
 *  using POWER8 VSX 128bit
 *
 * Parameters:
 *      r: reliability value of BDD Variable under analysis
 *      h: reliability value of BDD High Node, i.e., the BDD Variable is working
 *      l: reliability value of BDD Low Node, i.e., the BDD Variable is failed
 *      o: output reliability value
 *
 * Return:
 *  None
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("vsx") void rbdBddStepV2dVsx(double *r, double *h, double *l, double *o)
{
    double64x2 v2dR;
    double64x2 v2dH;
    double64x2 v2dL;
    double64x2 v2dRes;

    /* Compute the reliability of the BDD Node NODE = R * H + (1 - R) * L */
    v2dR = vectorLoad(r);
    v2dL = vectorLoad(l);
    v2dRes = vec_nmsub(v2dR, v2dL, v2dL);
    v2dH = vectorLoad(h);
    v2dRes = vec_madd(v2dR, v2dH, v2dRes);
    vectorStore(o, capReliabilityV2dVsx(v2dRes));
}

/**
 * rbdBddStepV1dVsx
 *
 * Compute the Reliability value for a BDD Node with POWER8 VSX 64bit
 *
 * Input:
 *      double *r
 *      double *h
 *      double *l
 *
 * Output:
 *      double *o
 *
 * Description:
 *  This function computes the reliability value of a RBD system through BDD Evaluation
 *  using POWER8 VSX 64bit
 *
 * Parameters:
 *      r: reliability value of BDD Variable under analysis
 *      h: reliability value of BDD High Node, i.e., the BDD Variable is working
 *      l: reliability value of BDD Low Node, i.e., the BDD Variable is failed
 *      o: output reliability value
 *
 * Return:
 *  None
 */
static inline ALWAYS_INLINE FUNCTION_TARGET("vsx") void rbdBddStepV1dVsx(double *r, double *h, double *l, double *o)
{
    double64x2 v2dR;
    double64x2 v2dH;
    double64x2 v2dL;
    double64x2 v2dRes;

    /* Compute the reliability of the BDD Node NODE = R * H + (1 - R) * L */
    v2dR = vec_promote(*r, 0);
    v2dL = vec_promote(*l, 0);
    v2dRes = vec_nmsub(v2dR, v2dL, v2dL);
    v2dH = vec_promote(*h, 0);
    v2dRes = vec_madd(v2dR, v2dH, v2dRes);
    *o = vec_extract(capReliabilityV2dVsx(v2dRes), 0);
}


/**
 * rbdBddWorkerVsx
 *
 * RBD Worker function exploiting BDD Evaluation with POWER8 VSX instruction set
 *
 * Input:
 *      struct rbdBddData *data
 *
 * Output:
 *      None
 *
 * Description:
 *  This function implements RBD Worker exploiting BDD Evaluation using
 *  POWER8 VSX instruction set.
 *  It is responsible to compute the reliabilities over a given batch of a RBD system
 *
 * Parameters:
 *      data: RBD BDD data structure
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
HIDDEN int rbdBddWorkerVsx(struct rbdBddData *data)
{
    unsigned int time;
    unsigned int steps;
    double *reliability;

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
        if (rbdBddVsx(data, data->bdd->root, time, steps) == NULL) {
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
 * rbdBddVsx
 *
 * Recursively compute the Reliability curve of a BDD Node with POWER8 VSX instruction set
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
 *  using POWER8 VSX instruction set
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
static FUNCTION_TARGET("vsx") double *rbdBddVsx(struct rbdBddData *data, int nodeIdx, unsigned int timeStart, unsigned int numSteps)
{
    double *nodeValues;
    double *high;
    double *low;
    double *rel;
    struct bddnode *node;
    unsigned int tIdx;

    /* Retrieve the values array associated with the current BDD Node */
    nodeValues = bddGetValues(data, nodeIdx);

    /* If the BDD Node has been already evaluated, then immediately return its reliability */
    if (data->computedPool[nodeIdx]) {
        return nodeValues;
    }

    /* Retrieve the BDD Node */
    node = &data->bdd->nodes[nodeIdx];

    /* Recursively evaluate the reliability of the high part of the current BDD Node */
    high = rbdBddVsx(data, node->high, timeStart, numSteps);
    if (high == NULL) {
        return NULL;
    }
    /* Recursively evaluate the reliability of the low part of the current BDD Node */
    low  = rbdBddVsx(data, node->low, timeStart, numSteps);
    if (low == NULL) {
        return NULL;
    }

    /* Retrieve the reliability curve associated with the variable */
    rel = &data->bdd->vars[node->var].reliability[timeStart];

    /* For each time instant to be evaluated (blocks of 2 time instants)... */
    for (tIdx = 0; (tIdx + V2D) <= numSteps; tIdx += V2D) {
        /* Compute the (cached) reliability curve associated with the current BDD Node */
        rbdBddStepV2dVsx(&rel[tIdx], &high[tIdx], &low[tIdx], &nodeValues[tIdx]);
    }
    /* Is 1 time instant remaining? */
    if (tIdx < numSteps) {
        /* Compute the (cached) reliability curve associated with the current BDD Node */
        rbdBddStepV1dVsx(&rel[tIdx], &high[tIdx], &low[tIdx], &nodeValues[tIdx]);
    }

    /* Set the BDD Node as already evaluated */
    data->computedPool[nodeIdx] = 1;

    return nodeValues;
}


#endif /* defined(ARCH_POWER8) && (CPU_ENABLE_SIMD != 0) */
