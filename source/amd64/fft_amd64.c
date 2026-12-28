/*
 *  Component: fft_amd64.c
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


#include "../generic/rbd_internal_generic.h"

#if defined(ARCH_AMD64) && (CPU_ENABLE_SIMD != 0)
#include "rbd_internal_amd64.h"
#include "fft_amd64.h"
#include "../x86/fft_x86.h"
#include "../fft.h"


/**
 * rbdFftTwiddles
 *
 * Compute the forward twiddle factor LUT for FFT/IFFT
 * with amd64 platform-specific instruction sets
 *
 * Input:
 *      const unsigned int len
 *
 * Output:
 *      struct rbdComplexCurve *tw
 *
 * Description:
 *  This function dispatches computation of the stage-contiguous forward twiddle
 *  factor LUT for the Fast Fourier Transform (FFT)/Inverse Fast Fourier Transform (IFFT)
 *  using amd64 platform-specific instruction sets
 *
 * Parameters:
 *      len: power-of-2 FFT length
 *      tw: output complex curve of length >= len filled with stage-contiguous forward
 *                      twiddle factors: for each stage half = 1, 2, 4, ..., len / 2,
 *                      tw[half + k] holds:
 *                      $re[half + k] = \cos(-2 \cdot \pi \cdot k / (2 \cdot half))$
 *                      $im[half + k] = \sin(-2 \cdot \pi \cdot k / (2 \cdot half))$
 *                      for $0 \leq k < half$
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
HIDDEN int rbdFftTwiddles(const unsigned int len, struct rbdComplexCurve *tw)
{
    /* Validate FFT length */
    if ((len == 0U) || ((len & (len - 1U)) != 0U)) {
        return -1;
    }
    /* Trivial 1-point FFT needs zero twiddle factors */
    if (len == 1U) {
        return 0;
    }
    /* Validate output LUT capacity for stage-contiguous layout (indices 1 .. len - 1) */
    if (tw->len < len) {
        return -1;
    }

    /* Compute forward twiddle factors */
    if (amd64Avx512fSupported()) {
        rbdFftTwiddlesV8dAvx512f(len, tw);
    }
    else if (amd64Fma3Supported()) {
        rbdFftTwiddlesV4dFma3(len, tw);
    }
    else if (amd64AvxSupported()) {
        rbdFftTwiddlesV4dAvx(len, tw);
    }
    else {
        rbdFftTwiddlesV2dSse2(len, tw);
    }

    return 0;
}

/**
 * rbdFft
 *
 * Compute the FFT/IFFT over a curve with amd64 platform-specific instruction sets
 *
 * Input:
 *      struct rbdComplexCurve *in
 *      const struct rbdComplexCurve *tw
 *      const unsigned char inverse
 *
 * Output:
 *      struct rbdComplexCurve *out
 *
 * Description:
 *  This function dispatches computation of the Fast Fourier Transform (FFT)/Inverse
 *  Fast Fourier Transform (IFFT) over a curve using amd64 platform-specific instruction sets
 *
 * Parameters:
 *      in: the input complex curve over which the FFT/IFFT is computed
 *      out: the output complex curve filled with the computed FFT/IFFT. If it is
 *                      equal to in, then the FFT/IFFT is computed in-place
 *      tw: the complex curve of length >= len containing the stage-contiguous forward
 *                      twiddle factors: for each stage half = 1, 2, 4, ..., len / 2,
 *                      tw[half + k] holds:
 *                      $re[half + k] = \cos(-2 \cdot \pi \cdot k / (2 \cdot half))$
 *                      $im[half + k] = \sin(-2 \cdot \pi \cdot k / (2 \cdot half))$
 *                      for $0 \leq k < half$
 *      inverse: 0 if the FFT has to be computed, 1 if the IFFT has to be computed
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
HIDDEN int rbdFft(struct rbdComplexCurve *in, struct rbdComplexCurve *out,
        const struct rbdComplexCurve *tw, const unsigned char inverse)
{
    /* Validate input parameters */
    if ((in->len == 0U) || ((in->len & (in->len - 1U)) != 0U) || (in->len != out->len)) {
        return -1;
    }
    /* Is the input curve composed of a single point? */
    if (in->len == 1U) {
        /* Manage this trivial case and return */
        if (in->re != out->re) {
            out->re[0U] = in->re[0U];
            out->im[0U] = in->im[0U];
        }
        return 0;
    }
    /* Validate twiddle LUT capacity */
    if (tw->len < in->len) {
        return -1;
    }

    /* Perform FFT/IFFT */
    if (amd64Avx512fSupported()) {
        if (in->len >= 64U) {
            rbdFftV8dAvx512f(in, out, tw, inverse);
        }
        else if (in->len >= 16U) {
            rbdFftV4dFma3(in, out, tw, inverse);
        }
        else {
            rbdFftV2dFma3(in, out, tw, inverse);
        }
    }
    else if (amd64Fma3Supported()) {
        if (in->len >= 16U) {
            rbdFftV4dFma3(in, out, tw, inverse);
        }
        else {
            rbdFftV2dFma3(in, out, tw, inverse);
        }
    }
    else if (amd64AvxSupported()) {
        if (in->len >= 16U) {
            rbdFftV4dAvx(in, out, tw, inverse);
        }
        else {
            rbdFftV2dAvx(in, out, tw, inverse);
        }
    }
    else {
        rbdFftV2dSse2(in, out, tw, inverse);
    }

    return 0;
}

#endif /* defined(ARCH_AMD64) && (CPU_ENABLE_SIMD != 0) */
