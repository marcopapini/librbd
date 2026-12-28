/*
 *  Component: bdd_amd64_avx.c
 *  Binary Decision Diagram (BDD) management - Optimized using amd64 AVX instruction set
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

#if defined(ARCH_AMD64) && (CPU_ENABLE_SIMD != 0)
#include "../rbd_internal_amd64.h"
#include "../bdd_amd64.h"


static double *rbdBddAvx(struct rbdBddData *data, int nodeIdx, unsigned int timeStart, unsigned int numSteps);


/**
 * rbdBddStepV4dAvx
 *
 * Compute the Reliability value for a BDD Node with amd64 AVX 256bit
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
 *  using amd64 AVX 256bit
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
static inline ALWAYS_INLINE FUNCTION_TARGET("avx") void rbdBddStepV4dAvx(double *r, double *h, double *l, double *o)
{
    __m256d v4dR;
    __m256d v4dRes;
    __m256d v4dTmp;

    /* Compute the reliability of the BDD Node NODE = R * H + (1 - R) * L */
    v4dR = _mm256_loadu_pd(r);
    v4dRes = _mm256_sub_pd(v4dOnes, v4dR);
    v4dTmp = _mm256_loadu_pd(l);
    v4dRes = _mm256_mul_pd(v4dRes, v4dTmp);
    v4dTmp = _mm256_loadu_pd(h);
    v4dTmp = _mm256_mul_pd(v4dR, v4dTmp);
    v4dRes = _mm256_add_pd(v4dRes, v4dTmp);
    _mm256_storeu_pd(o, capReliabilityV4dAvx(v4dRes));
}

/**
 * rbdBddStepV2dAvx
 *
 * Compute the Reliability value for a BDD Node with amd64 AVX 128bit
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
 *  using amd64 AVX 128bit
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
static inline ALWAYS_INLINE FUNCTION_TARGET("avx") void rbdBddStepV2dAvx(double *r, double *h, double *l, double *o)
{
    __m128d v2dR;
    __m128d v2dRes;
    __m128d v2dTmp;

    /* Compute the reliability of the BDD Node NODE = R * H + (1 - R) * L */
    v2dR = _mm_loadu_pd(r);
    v2dRes = _mm_sub_pd(v2dOnes, v2dR);
    v2dTmp = _mm_loadu_pd(l);
    v2dRes = _mm_mul_pd(v2dRes, v2dTmp);
    v2dTmp = _mm_loadu_pd(h);
    v2dTmp = _mm_mul_pd(v2dR, v2dTmp);
    v2dRes = _mm_add_pd(v2dRes, v2dTmp);
    _mm_storeu_pd(o, capReliabilityV2dAvx(v2dRes));
}

/**
 * rbdBddStepV1dAvx
 *
 * Compute the Reliability value for a BDD Node with amd64 AVX 64bit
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
 *  using amd64 AVX 64bit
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
static inline ALWAYS_INLINE FUNCTION_TARGET("avx") void rbdBddStepV1dAvx(double *r, double *h, double *l, double *o)
{
    __m128d v2dR;
    __m128d v2dRes;
    __m128d v2dTmp;

    /* Compute the reliability of the BDD Node NODE = R * H + (1 - R) * L */
    v2dR = _mm_load_sd(r);
    v2dRes = _mm_sub_sd(v2dOnes, v2dR);
    v2dTmp = _mm_load_sd(l);
    v2dRes = _mm_mul_sd(v2dRes, v2dTmp);
    v2dTmp = _mm_load_sd(h);
    v2dTmp = _mm_mul_sd(v2dR, v2dTmp);
    v2dRes = _mm_add_sd(v2dRes, v2dTmp);
    _mm_store_sd(o, capReliabilityV2dAvx(v2dRes));
}


/**
 * rbdBddWorkerAvx
 *
 * RBD Worker function exploiting BDD Evaluation with amd64 AVX instruction set
 *
 * Input:
 *      struct rbdBddData *data
 *
 * Output:
 *      None
 *
 * Description:
 *  This function implements RBD Worker exploiting BDD Evaluation using
 *  amd64 AVX instruction set.
 *  It is responsible to compute the reliabilities over a given batch of a RBD system
 *
 * Parameters:
 *      data: RBD BDD data structure
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
HIDDEN int rbdBddWorkerAvx(struct rbdBddData *data)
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
        if (rbdBddAvx(data, data->bdd->root, time, steps) == NULL) {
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
 * rbdBddAvx
 *
 * Recursively compute the Reliability curve of a BDD Node with amd64 AVX instruction set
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
 *  using amd64 AVX instruction set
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
static FUNCTION_TARGET("avx") double *rbdBddAvx(struct rbdBddData *data, int nodeIdx, unsigned int timeStart, unsigned int numSteps)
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
    high = rbdBddAvx(data, node->high, timeStart, numSteps);
    if (high == NULL) {
        return NULL;
    }
    /* Recursively evaluate the reliability of the low part of the current BDD Node */
    low  = rbdBddAvx(data, node->low, timeStart, numSteps);
    if (low == NULL) {
        return NULL;
    }

    /* Retrieve the reliability curve associated with the variable */
    rel = &data->bdd->vars[node->var].reliability[timeStart];

    /* For each time instant to be evaluated (blocks of 4 time instants)... */
    for (tIdx = 0; (tIdx + V4D) <= numSteps; tIdx += V4D) {
        /* Compute the (cached) reliability curve associated with the current BDD Node */
        rbdBddStepV4dAvx(&rel[tIdx], &high[tIdx], &low[tIdx], &nodeValues[tIdx]);
    }
    /* Are 2 time instants remaining? */
    if ((tIdx + V2D) <= numSteps) {
        /* Compute the (cached) reliability curve associated with the current BDD Node */
        rbdBddStepV2dAvx(&rel[tIdx], &high[tIdx], &low[tIdx], &nodeValues[tIdx]);
        tIdx += V2D;
    }
    /* Is 1 time instant remaining? */
    if (tIdx < numSteps) {
        /* Compute the (cached) reliability curve associated with the current BDD Node */
        rbdBddStepV1dAvx(&rel[tIdx], &high[tIdx], &low[tIdx], &nodeValues[tIdx]);
    }

    /* Set the BDD Node as already evaluated */
    data->computedPool[nodeIdx] = 1;

    return nodeValues;
}


#endif /* defined(ARCH_AMD64) && (CPU_ENABLE_SIMD != 0) */
