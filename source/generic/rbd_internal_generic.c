/*
 *  Component: rbd_internal_generic.h
 *  Internal APIs used by RBD library - Generic implementation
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


#include "rbd_internal_generic.h"


/**
 * prefetchRead
 *
 * Prefetch reliability for read
 *
 * Input:
 *      double *reliability
 *      unsigned char numComponents
 *      unsigned int numTimes
 *      unsigned int time
 *
 * Output:
 *      None
 *
 * Description:
 *  This function prefetch reliability for read operations
 *
 * Parameters:
 *      reliability: reliability to be fetched
 *      numComponents: number of components in reliability matrix
 *      numTimes: number of times in reliability matrix
 *      time: current time to prefetch
 */
HIDDEN void prefetchRead(double *reliability, unsigned char numComponents, unsigned int numTimes, unsigned int time)
{
    int component = (int)numComponents;

    while (--component >= 0) {
        compilerPrefetchRead(&reliability[(component * numTimes) + time]);
    }
}

/**
 * prefetchWrite
 *
 * Prefetch reliability for write
 *
 * Input:
 *      double *reliability
 *      unsigned char numComponents
 *      unsigned int numTimes
 *      unsigned int time
 *
 * Output:
 *      None
 *
 * Description:
 *  This function prefetch reliability for write operations
 *
 * Parameters:
 *      reliability: reliability to be fetched
 *      numComponents: number of components in reliability matrix
 *      numTimes: number of times in reliability matrix
 *      time: current time to prefetch
 */
HIDDEN void prefetchWrite(double *reliability, unsigned char numComponents, unsigned int numTimes, unsigned int time)
{
    int component = (int)numComponents;

    while (--component >= 0) {
        compilerPrefetchWrite(&reliability[(component * numTimes) + time]);
    }
}

#if CPU_SMP != 0
/**
 * computeNumCores
 *
 * Compute the number of cores in SMP system used to analyze RBD block
 *
 * Input:
 *      unsigned int numTimes
 *
 * Output:
 *      None
 *
 * Description:
 *  Computes the number of cores when SMP is used
 *
 * Parameters:
 *      numTimes: total number of time instants
 *
 * Return (unsigned int):
 *  Batch size
 */
HIDDEN unsigned int computeNumCores(unsigned int numTimes)
{
    unsigned int numCores;
    unsigned int batchSize;

    /* Retrieve number of cores available in SMP system */
    numCores = getNumberOfCores();
    /* Compute batch size */
    batchSize = (unsigned int)maximum(ceilDivision((int)numTimes, (int)numCores), MIN_BATCH_SIZE);
    /* Compute number of threads required */
    numCores = (unsigned int)ceilDivision((int)numTimes, (int)batchSize);
    /* Return number of threads required */
    return numCores;
}
#endif /* CPU_SMP != 0 */
