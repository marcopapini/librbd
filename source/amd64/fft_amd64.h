/*
 *  Component: fft_amd64.h
 *  Fast Fourier Transform for RBD management - amd64 platform-specific implementation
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

#ifndef FFT_AMD64_H_
#define FFT_AMD64_H_


#include "../generic/rbd_internal_generic.h"
#include "../fft.h"


#if defined(ARCH_AMD64) && (CPU_ENABLE_SIMD != 0)
/* Platform-specific functions for amd64 AVX instruction set */
void rbdFftTwiddlesV4dAvx(const unsigned int len, struct rbdComplexCurve *tw);
void rbdFftV4dAvx(struct rbdComplexCurve *in, struct rbdComplexCurve *out, const struct rbdComplexCurve *tw, const unsigned char inverse);
void rbdFftV2dAvx(struct rbdComplexCurve *in, struct rbdComplexCurve *out, const struct rbdComplexCurve *tw, const unsigned char inverse);

/* Platform-specific functions for amd64 FMA3 instruction set */
void rbdFftTwiddlesV4dFma3(const unsigned int len, struct rbdComplexCurve *tw);
void rbdFftV4dFma3(struct rbdComplexCurve *in, struct rbdComplexCurve *out, const struct rbdComplexCurve *tw, const unsigned char inverse);
void rbdFftV2dFma3(struct rbdComplexCurve *in, struct rbdComplexCurve *out, const struct rbdComplexCurve *tw, const unsigned char inverse);

/* Platform-specific functions for amd64 AVX512F instruction set */
void rbdFftTwiddlesV8dAvx512f(const unsigned int len, struct rbdComplexCurve *tw);
void rbdFftV8dAvx512f(struct rbdComplexCurve *in, struct rbdComplexCurve *out, const struct rbdComplexCurve *tw, const unsigned char inverse);
#endif /* defined(ARCH_AMD64) && (CPU_ENABLE_SIMD != 0) */


#endif /* FFT_AMD64_H_ */
