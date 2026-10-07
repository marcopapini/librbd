/*
 *  Component: rbd_internal_aarch64.c
 *  Internal APIs used by RBD library - Optimized using AArch64 platform-specific instruction sets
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


#if defined(ARCH_AARCH64) && (CPU_ENABLE_SIMD != 0)
#include "rbd_internal_aarch64.h"
#if !defined(COMPILER_VS)
#include <arm_acle.h>
#endif /* !defined(COMPILER_VS) */


VARIABLE_TARGET("+simd") const float64x2_t v2dZeros = {0.0, 0.0};
VARIABLE_TARGET("+simd") const float64x2_t v2dOnes = {1.0, 1.0};
VARIABLE_TARGET("+simd") const float64x2_t v2dTwos = {2.0, 2.0};
VARIABLE_TARGET("+simd") const float64x2_t v2dMinusTwos = {-2.0, -2.0};
VARIABLE_TARGET("+simd") const float64x2_t v2dHalfs = {0.5, 0.5};
VARIABLE_TARGET("+simd") const float64x1_t v1dZeros = {0.0};
VARIABLE_TARGET("+simd") const float64x1_t v1dOnes = {1.0};
VARIABLE_TARGET("+simd") const float64x1_t v1dTwos = {2.0};
VARIABLE_TARGET("+simd") const float64x1_t v1dMinusTwos = {-2.0};
VARIABLE_TARGET("+simd") const float64x1_t v1dHalfs = {0.5};


#endif /* defined(ARCH_AARCH64) && (CPU_ENABLE_SIMD != 0) */
