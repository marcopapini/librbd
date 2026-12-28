/*
 *  Component: clang.c
 *  Compiler management - clang compiler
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


#include "compiler.h"

#if defined(COMPILER_CLANG)

#if CPU_SMP != 0
#include <stdlib.h>
/* Include pthread for SMP */
#include <pthread.h>


/**
 * Data structure for POSIX thread handles
 */
struct pthreadHandle
{
    pthread_t thread;                       /* POSIX thread handle */
    fpWorker fpWorker;                      /* Worker function */
    void *args;                             /* Worker arguments */
    int result;                             /* Worker return code */
    unsigned char valid;                    /* POSIX thread handle validity flag */
};


/**
 * threadEntryPoint
 *
 * Entry point function of each thread
 *
 * Input:
 *      void *arg
 *
 * Output:
 *      None
 *
 * Description:
 *  This function implements the entry point of each created thread using the pthread model
 *
 * Parameters:
 *      arg: pointer to struct pthreadHandle provided as void *
 *
 * Return (void *):
 *  Always returns NULL
 */
static void *threadEntryPoint(void *arg)
{
    struct pthreadHandle *handle;

    /* Retrieve the thread handle */
    handle = (struct pthreadHandle *)arg;
    /* Invoke the thread function and store the result */
    handle->result = (*handle->fpWorker)(handle->args);
    return NULL;
}


/**
 * allocateThreadHandles
 *
 * Allocate memory for the requested thread handles
 *
 * Input:
 *      unsigned int numThreads
 *
 * Output:
 *      None
 *
 * Description:
 *  This function allocates memory for the requested thread handles using pthread model
 *
 * Parameters:
 *      numThreads: number of thread handles to allocate
 *
 * Return (void *):
 *  != NULL in case of successful thread handles allocation, NULL otherwise
 */
HIDDEN void *allocateThreadHandles(unsigned int numThreads)
{
    struct pthreadHandle *threadHandles;

    if (numThreads == 0U) {
        return NULL;
    }

    /* Allocate zero-initialized thread handles (pthread model) */
    threadHandles = (struct pthreadHandle *)calloc(numThreads, sizeof(struct pthreadHandle));

    return threadHandles;
}

/**
 * createThread
 *
 * Create RBD Worker thread
 *
 * Input:
 *      void *threadHandles
 *      unsigned int threadIdx
 *      fpWorker fpWorker
 *      void *args
 *
 * Output:
 *      None
 *
 * Description:
 *  This function creates the requested RBD Worker thread using pthread model
 *
 * Parameters:
 *      threadHandles: array of thread handles
 *      threadIdx: index of requested thread
 *      fpWorker: pointer to the RBD Worker function executed by thread
 *      args: arguments provided to thread
 *
 * Return (int):
 *  0 in case of successful thread creation, -1 otherwise
 */
HIDDEN int createThread(void *threadHandles, unsigned int threadIdx, fpWorker fpWorker, void *args)
{
    struct pthreadHandle *pHandles;

    pHandles = (struct pthreadHandle *)threadHandles;
    pHandles[threadIdx].fpWorker = fpWorker;
    pHandles[threadIdx].args = args;
    pHandles[threadIdx].result = -1;
    pHandles[threadIdx].valid = 0U;

    /* Create the RBD Worker thread (pthread model) */
    if (pthread_create(&pHandles[threadIdx].thread, NULL, &threadEntryPoint, &pHandles[threadIdx]) != 0) {
        return -1;
    }
    pHandles[threadIdx].valid = 1U;
    return 0;
}

/**
 * waitThread
 *
 * Wait for the RBD Worker thread completion
 *
 * Input:
 *      void *threadHandles
 *      unsigned int threadIdx
 *
 * Output:
 *      None
 *
 * Description:
 *  This function waits for the completion of the requested RBD Worker thread using pthread model
 *
 * Parameters:
 *      threadHandles: array of thread handles
 *      threadIdx: index of requested thread
 *
 * Return (int):
 *  0 if the worker thread succeeded, -1 otherwise
 */
HIDDEN int waitThread(void *threadHandles, unsigned int threadIdx)
{
    struct pthreadHandle *pHandles;
    int joinRes;

    pHandles = (struct pthreadHandle *)threadHandles;

    /* Wait only if the thread in this slot was actually created */
    if (pHandles[threadIdx].valid != 0U) {
        /* Wait for RBD Worker thread completion (pthread model) */
        joinRes = pthread_join(pHandles[threadIdx].thread, NULL);
        pHandles[threadIdx].valid = 0U;
        if (joinRes != 0) {
            return -1;
        }
        return pHandles[threadIdx].result;
    }

    return -1;
}

#endif /* CPU_SMP != 0 */

#endif /* defined(COMPILER_CLANG) */
