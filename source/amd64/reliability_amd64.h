/*
 *  Component: reliability_amd64.h
 *  Reliability RBD management - amd64 platform-specific implementation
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

#ifndef RELIABILITY_AMD64_H_
#define RELIABILITY_AMD64_H_


#include "../generic/rbd_internal_generic.h"
#include "../reliability.h"


#if defined(ARCH_AMD64) && (CPU_ENABLE_SIMD != 0)
/* Platform-specific functions for amd64 AVX instruction set */
int rbdUnreliabilityWorkerAvx(struct rbdUnreliabilityData *data);
int rbdReliabilitySumWorkerAvx(struct rbdReliabilityData *data);
int rbdReliabilityMulWorkerAvx(struct rbdReliabilityData *data);
int rbdReliabilityScaleWorkerAvx(struct rbdReliabilityScaleData *data);

/* Platform-specific functions for amd64 AVX512F instruction set */
int rbdUnreliabilityWorkerAvx512f(struct rbdUnreliabilityData *data);
int rbdReliabilitySumWorkerAvx512f(struct rbdReliabilityData *data);
int rbdReliabilityMulWorkerAvx512f(struct rbdReliabilityData *data);
int rbdReliabilityScaleWorkerAvx512f(struct rbdReliabilityScaleData *data);
#endif /* defined(ARCH_AMD64) && (CPU_ENABLE_SIMD != 0) */


#endif /* RELIABILITY_AMD64_H_ */
