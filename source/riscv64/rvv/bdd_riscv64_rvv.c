/*
 *  Component: bdd_riscv64_rvv.c
 *  Binary Decision Diagram (BDD) RBD management - Optimized using RISC-V 64bit RVV instruction set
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

#if defined(ARCH_RISCV64) && (CPU_ENABLE_SIMD != 0)
#include "rbd_internal_riscv64_rvv.h"
#include "../rbd_internal_riscv64.h"
#include "../bdd_riscv64.h"


static double *rbdBddRvv(struct rbdBddData *data, int nodeIdx, unsigned int timeStart, unsigned int numSteps);


/**
 * bddGetValuesRiscv64Rvv
 *
 * Get values array from pool with RISC-V 64bit RVV instruction set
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
 *  exploiting RISC-V 64bit RVV instruction set
 *
 * Parameters:
 *      data: the RBD BDD Data
 *      nodeIdx: the index of the BDD Node
 *
 * Return (double *):
 *  the values array if successful, NULL otherwise
 */
static FUNCTION_TARGET("arch=+v") inline ALWAYS_INLINE double *bddGetValuesRiscv64Rvv(const struct rbdBddData *const data, int nodeIdx)
{
    return &(data->valuePool[nodeIdx * BDD_WINDOW_SIZE]);
}

/**
 * rbdBddStepVNdRvv
 *
 * Compute the Reliability value for a BDD Node with RISC-V 64bit RVV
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
 *  using RISC-V 64bit RVV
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
static FUNCTION_TARGET("arch=+v") inline ALWAYS_INLINE void rbdBddStepVNdRvv(double *r, double *h, double *l, double *o, unsigned long int vl)
{
    vfloat64m1_t vNdR;
    vfloat64m1_t vNdH;
    vfloat64m1_t vNdL;
    vfloat64m1_t vNdRes;

    /* Compute the reliability of the BDD Node NODE = R * H + (1 - R) * L */
    vNdR = __riscv_vle64_v_f64m1(r, vl);
    vNdL = __riscv_vle64_v_f64m1(l, vl);
    vNdRes = __riscv_vfnmsac_vv_f64m1(vNdL, vNdR, vNdL, vl);
    vNdH = __riscv_vle64_v_f64m1(h, vl);
    vNdRes = __riscv_vfmacc_vv_f64m1(vNdRes, vNdR, vNdH, vl);
    __riscv_vse64_v_f64m1(o, capReliabilityVNdRvv(vNdRes, vl), vl);
}


/**
 * rbdBddWorkerRvv
 *
 * RBD Worker function exploiting BDD Evaluation with RISC-V 64bit RVV instruction set
 *
 * Input:
 *      struct rbdBddData *data
 *
 * Output:
 *      None
 *
 * Description:
 *  This function implements RBD Worker exploiting BDD Evaluation using
 *  RISC-V 64bit RVV instruction set.
 *  It is responsible to compute the reliabilities over a given batch of a RBD system
 *
 * Parameters:
 *      data: RBD BDD data structure
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
HIDDEN FUNCTION_TARGET("arch=+v") int rbdBddWorkerRvv(struct rbdBddData *data)
{
    unsigned int time;
    unsigned int steps;
    double *reliability;

    /* Set CPU affinity */
    setRiscv64ThreadAffinityRvv(data->batchIdx);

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
        if (rbdBddRvv(data, data->bdd->root, time, steps) == NULL) {
            return -1;
        }
        /* Copy reliability computed with BDD to output */
        reliability = bddGetValuesRiscv64Rvv(data, data->bdd->root);
        RBD_MEMCPY(&data->output[time], reliability, steps * sizeof(double));
        /* Increment current time batch */
        time += (data->numCores * BDD_WINDOW_SIZE);
    }

    return 0;
}


/**
 * rbdBddRvv
 *
 * Recursively compute the Reliability curve of a BDD Node with RISC-V 64bit RVV instruction set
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
 *  using RISC-V 64bit RVV instruction set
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
static FUNCTION_TARGET("arch=+v") double *rbdBddRvv(struct rbdBddData *data, int nodeIdx, unsigned int timeStart, unsigned int numSteps)
{
    double *nodeValues;
    double *high;
    double *low;
    double *rel;
    struct bddnode *node;
    unsigned int tIdx;
    unsigned long int vl;

    /* Retrieve the values array associated with the current BDD Node */
    nodeValues = bddGetValuesRiscv64Rvv(data, nodeIdx);

    /* If the BDD Node has been already evaluated, then immediately return its reliability */
    if (data->computedPool[nodeIdx]) {
        return nodeValues;
    }

    /* Retrieve the BDD Node */
    node = &data->bdd->nodes[nodeIdx];

    /* Recursively evaluate the reliability of the high part of the current BDD Node */
    high = rbdBddRvv(data, node->high, timeStart, numSteps);
    if (high == NULL) {
        return NULL;
    }
    /* Recursively evaluate the reliability of the low part of the current BDD Node */
    low  = rbdBddRvv(data, node->low, timeStart, numSteps);
    if (low == NULL) {
        return NULL;
    }

    /* Retrieve the reliability curve associated with the variable */
    rel = &data->bdd->vars[node->var].reliability[timeStart];

    /* For each time instant to be evaluated (blocks of N time instants)... */
    tIdx = 0;
    while (tIdx < numSteps) {
        vl = __riscv_vsetvl_e64m1(numSteps - tIdx);
        /* Compute the (cached) reliability curve associated with the current BDD Node */
        rbdBddStepVNdRvv(&rel[tIdx], &high[tIdx], &low[tIdx], &nodeValues[tIdx], vl);
        /* Increment current time instant */
        tIdx += vl;
    }

    /* Set the BDD Node as already evaluated */
    data->computedPool[nodeIdx] = 1;

    return nodeValues;
}


#endif /* defined(ARCH_RISCV64) && (CPU_ENABLE_SIMD != 0) */
