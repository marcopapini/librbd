/*
 *  Component: integral_amd64.h
 *  Compute integral for RBD management - amd64 platform-specific implementation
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

#ifndef INTEGRAL_AMD64_H_
#define INTEGRAL_AMD64_H_


#include "../generic/rbd_internal_generic.h"
#include "../integral.h"


#if defined(ARCH_AMD64) && (CPU_ENABLE_SIMD != 0)
/* Platform-specific functions for amd64 AVX instruction set */
int rbdIntegralPrepareV4dAvx(const struct rbdIntegralConfig *srcConfig, struct rbdIntegralWorkspace *ws, struct rbdIntegralPrepared *prepared);
int rbdIntegralRangeV4dAvx(struct rbdIntegralData *data);
int rbdIntegralApplyOffsetV4dAvx(const struct rbdIntegralData *data);
int rbdIntegralFftV4dAvx(const struct rbdIntegralData *data);

/* Platform-specific functions for amd64 FMA3 instruction set */
int rbdIntegralRangeV4dFma3(struct rbdIntegralData *data);
int rbdIntegralFftV4dFma3(const struct rbdIntegralData *data);

/* Platform-specific functions for amd64 AVX512F instruction set */
int rbdIntegralPrepareV8dAvx512f(const struct rbdIntegralConfig *srcConfig, struct rbdIntegralWorkspace *ws, struct rbdIntegralPrepared *prepared);
int rbdIntegralRangeV8dAvx512f(struct rbdIntegralData *data);
int rbdIntegralApplyOffsetV8dAvx512f(const struct rbdIntegralData *data);
int rbdIntegralFftV8dAvx512f(const struct rbdIntegralData *data);
#endif /* defined(ARCH_AMD64) && (CPU_ENABLE_SIMD != 0) */


#endif /* INTEGRAL_AMD64_H_ */
