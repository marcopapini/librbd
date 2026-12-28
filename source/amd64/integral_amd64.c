/*
 *  Component: integral_amd64.c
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


#include "../generic/rbd_internal_generic.h"

#if defined(ARCH_AMD64) && (CPU_ENABLE_SIMD != 0)
#include "rbd_internal_amd64.h"
#include "integral_amd64.h"
#include "../x86/integral_x86.h"
#include "../integral.h"


/**
 * rbdIntegralPrepare
 *
 * Prepare RBD Integral configuration with amd64 platform-specific instruction sets
 *
 * Input:
 *      const struct rbdIntegralConfig *srcConfig
 *      struct rbdIntegralWorkspace *ws
 *
 * Output:
 *      struct rbdIntegralPrepared *prepared
 *
 * Description:
 *  This function dispatches preparation of a thread-safe read-only integral
 *  configuration before SMP execution using amd64 platform-specific instruction sets
 *
 * Parameters:
 *      srcConfig: source RBD integral configuration
 *      ws: optional reusable scratch workspace
 *      prepared: prepared thread-safe RBD integral data structure
 *
 * Return (int):
 *  0 if the configuration has been successfully prepared, -1 otherwise
 */
HIDDEN int rbdIntegralPrepare(
        const struct rbdIntegralConfig *srcConfig,
        struct rbdIntegralWorkspace *ws,
        struct rbdIntegralPrepared *prepared)
{
    if (amd64Avx512fSupported()) {
        return rbdIntegralPrepareV8dAvx512f(srcConfig, ws, prepared);
    }
    if (amd64AvxSupported()) {
        return rbdIntegralPrepareV4dAvx(srcConfig, ws, prepared);
    }

    return rbdIntegralPrepareV2dSse2(srcConfig, ws, prepared);
}

/**
 * rbdIntegralRange
 *
 * Compute trapezoidal integral over the half-open time range
 * [data->rangeStart, data->rangeEnd) with amd64 platform-specific instruction sets
 *
 * Input:
 *      struct rbdIntegralData *data
 *
 * Output:
 *      struct rbdIntegralData *data
 *
 * Description:
 *  This function dispatches computation of the trapezoidal integral over the half-open
 *  time range [data->rangeStart, data->rangeEnd) using amd64 platform-specific instruction sets
 *
 * Parameters:
 *      data: RBD integral batch data structure
 *
 * Return (int):
 *  0 in case of successful computation, -1 otherwise
 */
HIDDEN int rbdIntegralRange(struct rbdIntegralData *data)
{
    if (amd64Avx512fSupported()) {
        return rbdIntegralRangeV8dAvx512f(data);
    }
    if (amd64Fma3Supported()) {
        return rbdIntegralRangeV4dFma3(data);
    }
    if (amd64AvxSupported()) {
        return rbdIntegralRangeV4dAvx(data);
    }

    return rbdIntegralRangeV2dSse2(data);
}

/**
 * rbdIntegralApplyOffset
 *
 * Add scaled carry prefix offset to an integral range with amd64 platform-specific instruction sets
 *
 * Input:
 *      const struct rbdIntegralData *data
 *
 * Output:
 *      None
 *
 * Description:
 *  This function dispatches Pass 2 of the SMP parallel prefix-scan, adding the
 *  scaled carry prefix offset to every element in [data->rangeStart, data->rangeEnd)
 *  using amd64 platform-specific instruction sets
 *
 * Parameters:
 *      data: RBD integral batch data structure
 *
 * Return (int):
 *  0 in case of successful computation, -1 otherwise
 */
HIDDEN int rbdIntegralApplyOffset(const struct rbdIntegralData *data)
{
    if (amd64Avx512fSupported()) {
        return rbdIntegralApplyOffsetV8dAvx512f(data);
    }
    if (amd64AvxSupported()) {
        return rbdIntegralApplyOffsetV4dAvx(data);
    }

    return rbdIntegralApplyOffsetV2dSse2(data);
}

/**
 * rbdIntegralFft
 *
 * Compute trapezoidal integral through FFT convolution
 * with amd64 platform-specific instruction sets
 *
 * Input:
 *      const struct rbdIntegralData *data
 *
 * Output:
 *      None
 *
 * Description:
 *  This function computes the trapezoidal integral over the full
 *  time range [0, data->config->numTimes) through the FFT convolution
 *  using amd64 platform-specific instruction sets
 *
 * Parameters:
 *      data: RBD integral batch data structure
 *
 * Return (int):
 *  0 in case of successful computation, -1 otherwise
 */
HIDDEN int rbdIntegralFft(const struct rbdIntegralData *data)
{
    if (amd64Avx512fSupported()) {
        return rbdIntegralFftV8dAvx512f(data);
    }
    if (amd64Fma3Supported()) {
        return rbdIntegralFftV4dFma3(data);
    }
    if (amd64AvxSupported()) {
        return rbdIntegralFftV4dAvx(data);
    }

    return rbdIntegralFftV2dSse2(data);
}

#endif /* defined(ARCH_AMD64) && (CPU_ENABLE_SIMD != 0) */
