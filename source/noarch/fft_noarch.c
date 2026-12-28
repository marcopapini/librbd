/*
 *  Component: fft_noarch.c
 *  Fast Fourier Transform for RBD management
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

#include "../fft.h"


/**
 * rbdFftRadix2StageS1d
 *
 * Execute a single Radix-2 butterfly stage of half-length half over [start, end)
 *
 * Input:
 *      const struct rbdComplexCurve *tw
 *      unsigned int start
 *      unsigned int end
 *      unsigned int half
 *      double s1dSign
 *
 * Output:
 *      double *re
 *      double *im
 *
 * Description:
 *  Merges pairs of length-half sub-DFTs into length-(2*half) DFTs across [start, end)
 *  using stage-contiguous twiddles tw[half .. 2*half - 1]
 *
 * Parameters:
 *      re: real part array
 *      im: imaginary part array
 *      tw: stage-contiguous forward twiddle LUT
 *      start: start index (multiple of 2 * half)
 *      end: end index (multiple of 2 * half)
 *      half: butterfly half-length
 *      s1dSign: +1.0 for forward FFT, -1.0 for inverse FFT
 */
static inline ALWAYS_INLINE void rbdFftRadix2StageS1d(
        double *re,
        double *im,
        const struct rbdComplexCurve *tw,
        unsigned int start,
        unsigned int end,
        unsigned int half,
        double s1dSign)
{
    unsigned int len;
    unsigned int ii;
    unsigned int jj;
    double s1dWr;
    double s1dWi;
    double s1dVr;
    double s1dVi;
    double s1dUr;
    double s1dUi;
    double s1dTr;
    double s1dTi;
    double *uRe;
    double *uIm;
    double *vRe;
    double *vIm;
    const double *wRe;
    const double *wIm;

    len = half << 1U;
    wRe = tw->re + half;
    wIm = tw->im + half;

    for (ii = start; ii < end; ii += len) {
        uRe = re + ii;
        uIm = im + ii;
        vRe = uRe + half;
        vIm = uIm + half;
        for (jj = 0U; jj < half; ++jj) {
            s1dWr = wRe[jj];
            s1dWi = wIm[jj] * s1dSign;
            s1dVr = vRe[jj];
            s1dVi = vIm[jj];
            /* Complex multiply: $t = w \cdot v$ */
            s1dTr = (s1dVr * s1dWr) - (s1dVi * s1dWi);
            s1dTi = (s1dVr * s1dWi) + (s1dVi * s1dWr);
            s1dUr = uRe[jj];
            s1dUi = uIm[jj];
            /* Combine even and odd sub-DFTs in-place */
            uRe[jj] = s1dUr + s1dTr;
            uIm[jj] = s1dUi + s1dTi;
            vRe[jj] = s1dUr - s1dTr;
            vIm[jj] = s1dUi - s1dTi;
        }
    }
}

/**
 * rbdFftRadix4StageS1d
 *
 * Execute two fused Radix-2 butterfly stages (half and 2 * half) as a single
 * Radix-4 pass over [start, end)
 *
 * Input:
 *      const struct rbdComplexCurve *tw
 *      unsigned int start
 *      unsigned int end
 *      unsigned int half
 *      unsigned char inverse
 *
 * Output:
 *      double *re
 *      double *im
 *
 * Description:
 *  Fuses stage half (twiddles tw[half + jj]) and stage 2*half (twiddles tw[2*half + jj],
 *  exploiting W_{4*half}^{jj + half} = -/+ i * W_{4*half}^{jj}) in registers to halve
 *  memory traffic without modifying the stage-contiguous twiddle LUT
 *
 * Parameters:
 *      re: real part array
 *      im: imaginary part array
 *      tw: stage-contiguous forward twiddle LUT
 *      start: start index (multiple of 4 * half)
 *      end: end index (multiple of 4 * half)
 *      half: first-stage butterfly half-length
 *      inverse: 0 for forward FFT, non-zero for inverse FFT
 */
static inline ALWAYS_INLINE void rbdFftRadix4StageS1d(
        double *re,
        double *im,
        const struct rbdComplexCurve *tw,
        unsigned int start,
        unsigned int end,
        unsigned int half,
        unsigned char inverse)
{
    unsigned int len4;
    unsigned int ii;
    unsigned int jj;
    double s1dW1r;
    double s1dW1i;
    double s1dW2r;
    double s1dW2i;
    double s1dR0;
    double s1dI0;
    double s1dR1;
    double s1dI1;
    double s1dR2;
    double s1dI2;
    double s1dR3;
    double s1dI3;
    double s1dA0r;
    double s1dA0i;
    double s1dA1r;
    double s1dA1i;
    double s1dA2r;
    double s1dA2i;
    double s1dA3r;
    double s1dA3i;
    double s1dT1r;
    double s1dT1i;
    double s1dT2r;
    double s1dT2i;
    double s1dT3r;
    double s1dT3i;
    double s1dP3r;
    double s1dP3i;
    double *x0Re;
    double *x1Re;
    double *x2Re;
    double *x3Re;
    double *x0Im;
    double *x1Im;
    double *x2Im;
    double *x3Im;
    const double *w1Re;
    const double *w1Im;
    const double *w2Re;
    const double *w2Im;

    len4 = half << 2U;
    w1Re = tw->re + half;
    w1Im = tw->im + half;
    w2Re = tw->re + (half << 1U);
    w2Im = tw->im + (half << 1U);

    if (inverse == 0U) {
        for (ii = start; ii < end; ii += len4) {
            x0Re = re + ii;
            x1Re = x0Re + half;
            x2Re = x1Re + half;
            x3Re = x2Re + half;
            x0Im = im + ii;
            x1Im = x0Im + half;
            x2Im = x1Im + half;
            x3Im = x2Im + half;

            for (jj = 0U; jj < half; ++jj) {
                s1dW1r = w1Re[jj];
                s1dW1i = w1Im[jj];
                s1dW2r = w2Re[jj];
                s1dW2i = w2Im[jj];

                /* Stage half on (x0, x1) */
                s1dR1 = x1Re[jj];
                s1dI1 = x1Im[jj];
                s1dT1r = (s1dR1 * s1dW1r) - (s1dI1 * s1dW1i);
                s1dT1i = (s1dR1 * s1dW1i) + (s1dI1 * s1dW1r);
                s1dR0 = x0Re[jj];
                s1dI0 = x0Im[jj];
                s1dA0r = s1dR0 + s1dT1r;
                s1dA0i = s1dI0 + s1dT1i;
                s1dA1r = s1dR0 - s1dT1r;
                s1dA1i = s1dI0 - s1dT1i;

                /* Stage half on (x2, x3) */
                s1dR3 = x3Re[jj];
                s1dI3 = x3Im[jj];
                s1dT3r = (s1dR3 * s1dW1r) - (s1dI3 * s1dW1i);
                s1dT3i = (s1dR3 * s1dW1i) + (s1dI3 * s1dW1r);
                s1dR2 = x2Re[jj];
                s1dI2 = x2Im[jj];
                s1dA2r = s1dR2 + s1dT3r;
                s1dA2i = s1dI2 + s1dT3i;
                s1dA3r = s1dR2 - s1dT3r;
                s1dA3i = s1dI2 - s1dT3i;

                /* Stage 2*half forward: t2 = w2 * a2, t3 = (-i) * (w2 * a3) */
                s1dT2r = (s1dA2r * s1dW2r) - (s1dA2i * s1dW2i);
                s1dT2i = (s1dA2r * s1dW2i) + (s1dA2i * s1dW2r);
                s1dP3r = (s1dA3r * s1dW2r) - (s1dA3i * s1dW2i);
                s1dP3i = (s1dA3r * s1dW2i) + (s1dA3i * s1dW2r);

                x0Re[jj] = s1dA0r + s1dT2r;
                x0Im[jj] = s1dA0i + s1dT2i;
                x2Re[jj] = s1dA0r - s1dT2r;
                x2Im[jj] = s1dA0i - s1dT2i;
                x1Re[jj] = s1dA1r + s1dP3i;
                x1Im[jj] = s1dA1i - s1dP3r;
                x3Re[jj] = s1dA1r - s1dP3i;
                x3Im[jj] = s1dA1i + s1dP3r;
            }
        }
    }
    else {
        for (ii = start; ii < end; ii += len4) {
            x0Re = re + ii;
            x1Re = x0Re + half;
            x2Re = x1Re + half;
            x3Re = x2Re + half;
            x0Im = im + ii;
            x1Im = x0Im + half;
            x2Im = x1Im + half;
            x3Im = x2Im + half;

            for (jj = 0U; jj < half; ++jj) {
                s1dW1r = w1Re[jj];
                s1dW1i = w1Im[jj];
                s1dW2r = w2Re[jj];
                s1dW2i = w2Im[jj];

                /* Stage half inverse on (x0, x1): conjugate w1 */
                s1dR1 = x1Re[jj];
                s1dI1 = x1Im[jj];
                s1dT1r = (s1dR1 * s1dW1r) + (s1dI1 * s1dW1i);
                s1dT1i = (s1dI1 * s1dW1r) - (s1dR1 * s1dW1i);
                s1dR0 = x0Re[jj];
                s1dI0 = x0Im[jj];
                s1dA0r = s1dR0 + s1dT1r;
                s1dA0i = s1dI0 + s1dT1i;
                s1dA1r = s1dR0 - s1dT1r;
                s1dA1i = s1dI0 - s1dT1i;

                /* Stage half inverse on (x2, x3): conjugate w1 */
                s1dR3 = x3Re[jj];
                s1dI3 = x3Im[jj];
                s1dT3r = (s1dR3 * s1dW1r) + (s1dI3 * s1dW1i);
                s1dT3i = (s1dI3 * s1dW1r) - (s1dR3 * s1dW1i);
                s1dR2 = x2Re[jj];
                s1dI2 = x2Im[jj];
                s1dA2r = s1dR2 + s1dT3r;
                s1dA2i = s1dI2 + s1dT3i;
                s1dA3r = s1dR2 - s1dT3r;
                s1dA3i = s1dI2 - s1dT3i;

                /* Stage 2*half inverse: t2 = conj(w2) * a2, t3 = (+i) * (conj(w2) * a3) */
                s1dT2r = (s1dA2r * s1dW2r) + (s1dA2i * s1dW2i);
                s1dT2i = (s1dA2i * s1dW2r) - (s1dA2r * s1dW2i);
                s1dP3r = (s1dA3r * s1dW2r) + (s1dA3i * s1dW2i);
                s1dP3i = (s1dA3i * s1dW2r) - (s1dA3r * s1dW2i);

                x0Re[jj] = s1dA0r + s1dT2r;
                x0Im[jj] = s1dA0i + s1dT2i;
                x2Re[jj] = s1dA0r - s1dT2r;
                x2Im[jj] = s1dA0i - s1dT2i;
                x1Re[jj] = s1dA1r - s1dP3i;
                x1Im[jj] = s1dA1i + s1dP3r;
                x3Re[jj] = s1dA1r + s1dP3i;
                x3Im[jj] = s1dA1i - s1dP3r;
            }
        }
    }
}


#if defined(ARCH_UNKNOWN) || CPU_ENABLE_SIMD == 0
/**
 * rbdFftTwiddles
 *
 * Compute the forward twiddle factor LUT for FFT/IFFT
 *
 * Input:
 *      const unsigned int len
 *
 * Output:
 *      struct rbdComplexCurve *tw
 *
 * Description:
 *  This function computes the forward twiddle factor LUT for the
 *  Fast Fourier Transform (FFT)/Inverse Fast Fourier Transform (IFFT)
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
HIDDEN int rbdFftTwiddles(const unsigned int len, struct rbdComplexCurve *tw) {
    /* Validate FFT length, output capacity and non-aliasing real/imaginary lanes */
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
    rbdFftTwiddlesS1dNoarch(len, tw);

    return 0;
}

/**
 * rbdFft
 *
 * Compute the FFT/IFFT over a curve
 *
 * Input:
 *      struct rbdComplexCurve * in
 *      const struct rbdComplexCurve *tw
 *      const unsigned char inverse
 *
 * Output:
 *      struct rbdComplexCurve *out
 *
 * Description:
 *  This function computes the Fast Fourier Transform (FFT)/Inverse Fast
 *  Fourier Transform (IFFT) over a curve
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
        const struct rbdComplexCurve *tw, const unsigned char inverse) {
    /* Validate input parameters */
    if ((in->len == 0U) || ((in->len & (in->len - 1U)) != 0U) || (in->len != out->len)) {
        return -1;
    }
    /* Is the input curve composed of a single point? */
    if (in->len == 1U) {
        /* Manage this trivial case and return */
        if (in->re != out->re) {
            out->re[0] = in->re[0];
            out->im[0] = in->im[0];
        }
        return 0;
    }
    /* Validate twiddle LUT capacity */
    if (tw->len < in->len) {
        return -1;
    }

    /* Perform FFT/IFFT */
    rbdFftS1dNoarch(in, out, tw, inverse);

    return 0;
}
#endif /* defined(ARCH_UNKNOWN) || CPU_ENABLE_SIMD == 0 */

/**
 * rbdFftTwiddlesS1dNoarch
 *
 * Compute the forward twiddle factor LUT for FFT/IFFT
 *
 * Input:
 *      const unsigned int len
 *
 * Output:
 *      struct rbdComplexCurve *tw
 *
 * Description:
 *  This function computes the forward twiddle factor LUT for the
 *  Fast Fourier Transform (FFT)/Inverse Fast Fourier Transform (IFFT).
 *  NOTE: Never invoke this function directly; always call rbdFftTwiddles
 *
 * Parameters:
 *      len: power-of-2 FFT length
 *      tw: output complex curve of length >= len filled with stage-contiguous forward
 *                      twiddle factors: for each stage half = 1, 2, 4, ..., len / 2,
 *                      tw[half + k] holds:
 *                      $re[half + k] = \cos(-2 \cdot \pi \cdot k / (2 \cdot half))$
 *                      $im[half + k] = \sin(-2 \cdot \pi \cdot k / (2 \cdot half))$
 *                      for $0 \leq k < half$
 */
HIDDEN void rbdFftTwiddlesS1dNoarch(const unsigned int len, struct rbdComplexCurve *tw) {
    unsigned int half;
    unsigned int q;
    unsigned int oct;
    unsigned int stage;
    unsigned int ii;
    double s1dDTheta;
    double s1dAngle;
    double s1dCos;
    double s1dSin;
    double *wRe;
    double *wIm;
    const double *srcRe;
    const double *srcIm;
    double *dstRe;
    double *dstIm;

    /* Index 0 is unused in the 1-based stage-contiguous layout */
    tw->re[0] = 0.0;
    tw->im[0] = 0.0;

    /* Compute half of length and point to the finest stage [half .. len - 1] */
    half = len >> 1U;
    wRe = tw->re + half;
    wIm = tw->im + half;

    /* Set trivial values for angle $\theta = 0$ */
    wRe[0] = 1.0;
    wIm[0] = 0.0;

    /* Is half length greater than 1? */
    if (half > 1U) {
        /* Compute quarter of length */
        q = half >> 1U;
        /* Set trivial values for angle $\theta = -\pi / 2$ */
        wRe[q] = 0.0;
        wIm[q] = -1.0;

        /* Is half length greater than 2? */
        if (half > 2U) {
            /* k = len / 8 and 3 * len / 8: angles = -pi / 4 and -3 * pi / 4 */
            /* Compute eighth of length */
            oct = q >> 1U;
            /* Set trivial values for angles $\theta = -\pi / 4$ and $\theta = -3 \cdot \pi / 4$ */
            wRe[oct] = RBD_SQRT1_2;
            wIm[oct] = -RBD_SQRT1_2;
            wRe[q + oct] = -RBD_SQRT1_2;
            wIm[q + oct] = -RBD_SQRT1_2;

            /* Is half length greater than 4? */
            if (half > 4U) {
                /**
                 * Evaluate only $\phi = 2 \cdot \pi \cdot ii / len$ in $(0, \pi / 4)$.
                 * Since len is a power of 2, $1.0 / len$ is exact in IEEE 754 double, so
                 * $\delta\theta$ preserves all 53 significand bits of $2 * \pi$ without extra error.
                 */
                /* Compute $\delta\theta = 2 \cdot \pi / len$ */
                s1dDTheta = RBD_TWO_PI * (1.0 / (double)len);
                /* For each other angle in the eighth of length... */
                for (ii = 1U; ii < oct; ++ii) {
                    /* Compute the current angle $\phi$ */
                    s1dAngle = (double)ii * s1dDTheta;
                    /* Compute $\cos(\phi)$ and $\sin(\phi)$ */
                    s1dCos = cos(s1dAngle);
                    s1dSin = sin(s1dAngle);
                    /* Octant 0: $\alpha = -\phi$ */
                    wRe[ii] = s1dCos;
                    wIm[ii] = -s1dSin;
                    /* Octant 1: $\alpha = -(\pi / 2 - \phi)$ */
                    wRe[q - ii] = s1dSin;
                    wIm[q - ii] = -s1dCos;
                    /* Octant 2: $\alpha = -(\pi / 2 + \phi)$ */
                    wRe[q + ii] = -s1dSin;
                    wIm[q + ii] = -s1dCos;
                    /* Octant 3: $\alpha = -(\pi - \phi)$ */
                    wRe[half - ii] = -s1dCos;
                    wIm[half - ii] = -s1dSin;
                }
            }
        }
    }

    /**
     * Populate coarser stages top-down by decimation-by-2:
     * stage $s$ at $[s .. 2 \cdot s - 1]$ takes the even-indexed twiddles of stage $2 \cdot s$
     */
    for (stage = half >> 1U; stage >= 1U; stage >>= 1U) {
        srcRe = tw->re + (stage << 1U);
        srcIm = tw->im + (stage << 1U);
        dstRe = tw->re + stage;
        dstIm = tw->im + stage;
        for (ii = 0U; ii < stage; ++ii) {
            dstRe[ii] = srcRe[ii << 1U];
            dstIm[ii] = srcIm[ii << 1U];
        }
    }
}

/**
 * rbdFftS1dNoarch
 *
 * Compute the FFT/IFFT over a curve
 *
 * Input:
 *      struct rbdComplexCurve * in
 *      const struct rbdComplexCurve *tw
 *      const unsigned char inverse
 *
 * Output:
 *      struct rbdComplexCurve *out
 *
 * Description:
 *  This function computes the Fast Fourier Transform (FFT) or Inverse Fast Fourier
 *  Transform (IFFT) using a Structure-of-Arrays (SoA) over a curve using the
 *  iterative Radix-2 Cooley-Tukey algorithm.
 *  It uses the Decimation-In-Time (DIT) formulation: the input is first reordered
 *  into bit-reversed order so that each element starts as a valid 1-point DFT, then
 *  merged bottom-up across log2(n) butterfly stages.
 *  NOTE: Never invoke this function directly, but always use the rbdFft function call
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
 */
HIDDEN void rbdFftS1dNoarch(struct rbdComplexCurve *in, struct rbdComplexCurve *out,
        const struct rbdComplexCurve *tw, const unsigned char inverse) {
    unsigned int n;
    unsigned int ii;
    unsigned int jj;
    unsigned int bit;
    unsigned int blk;
    unsigned int blkSize;
    unsigned int blkEnd;
    unsigned int half;
    double s1dTr;
    double s1dTi;
    double s1dSign;
    double s1dInvN;
    double s1dVr;
    double s1dVi;
    double s1dUr;
    double s1dUi;

    /**
     * Phase 1: Bit-reversal permutation
     * Recursively splitting the input into even/odd indices down to length 1
     * places each original sample at the index obtained by reversing the bits
     * of its position across the log2(n)-bit index width
     */
    n = in->len;
    if ((in->re == out->re) && (in->im == out->im)) {
        /* In-place swap */
        for (ii = 1U, jj = 0U; ii < n; ++ii) {
            /* Start at the most significant bit of log2(n) */
            bit = n >> 1U;
            /* Propagate the carry downward: clear leading 1s until we hit a 0 */
            while (jj & bit) {
                jj ^= bit;
                bit >>= 1U;
            }
            /* Flip the first 0 bit to 1 */
            jj ^= bit;
            /**
             * Swap only when ii < jj so each pair is exchanged exactly once and
             * bit-palindromic indices are left untouched
             */
            if (ii < jj) {
                s1dTr = out->re[ii];
                s1dTi = out->im[ii];
                out->re[ii] = out->re[jj];
                out->im[ii] = out->im[jj];
                out->re[jj] = s1dTr;
                out->im[jj] = s1dTi;
            }
        }
    }
    else {
        /* Out-of-place copy */
        /* Copy the first sample from the input curve to the output curve */
        out->re[0U] = in->re[0U];
        out->im[0U] = in->im[0U];
        for (ii = 1U, jj = 0U; ii < n; ++ii) {
            /* Start at the most significant bit of log2(n) */
            bit = n >> 1U;
            /* Propagate the carry downward: clear leading 1s until we hit a 0 */
            while (jj & bit) {
                jj ^= bit;
                bit >>= 1U;
            }
            /* Flip the first 0 bit to 1 */
            jj ^= bit;
            /* Copy every sample from the input curve to the output curve */
            out->re[jj] = in->re[ii];
            out->im[jj] = in->im[ii];
        }
    }

    /**
     * Phase 2: Iterative butterfly stages (bottom-up DFT recombination)
     * Stage 1 (half = 1, len = 2): sole twiddle factor is $W_2^0 = 1$ (no multiplication)
     */
    s1dSign = (inverse != 0U) ? -1.0 : 1.0;
    for (ii = 0U; ii < n; ii += 2U) {
        s1dUr = out->re[ii];
        s1dUi = out->im[ii];
        s1dVr = out->re[ii + 1U];
        s1dVi = out->im[ii + 1U];
        out->re[ii]      = s1dUr + s1dVr;
        out->im[ii]      = s1dUi + s1dVi;
        out->re[ii + 1U] = s1dUr - s1dVr;
        out->im[ii + 1U] = s1dUi - s1dVi;
    }

    if (n >= 4U) {
        /* L2-blocking: complete Stage 2 + Radix-4/Radix-2 stages inside each blkSize window */
        blkSize = (n < RBD_FFT_BLOCK_SIZE) ? n : RBD_FFT_BLOCK_SIZE;
        for (blk = 0U; blk < n; blk += blkSize) {
            blkEnd = blk + blkSize;

            /* Stage 2 (half = 2, len = 4): twiddle factors are $W_4^0 = 1$ and $W_4^1 = \mp i$ */
            for (ii = blk; ii < blkEnd; ii += 4U) {
                /* $jj = 0$: $W_4^0 = 1$ */
                s1dUr = out->re[ii];
                s1dUi = out->im[ii];
                s1dVr = out->re[ii + 2U];
                s1dVi = out->im[ii + 2U];
                out->re[ii]      = s1dUr + s1dVr;
                out->im[ii]      = s1dUi + s1dVi;
                out->re[ii + 2U] = s1dUr - s1dVr;
                out->im[ii + 2U] = s1dUi - s1dVi;

                /* $jj = 1$: $W_4^1 = sign \cdot -i \implies t = (sign \cdot v_i, sign \cdot -v_r)$ */
                s1dUr = out->re[ii + 1U];
                s1dUi = out->im[ii + 1U];
                s1dTr = out->im[ii + 3U] * s1dSign;
                s1dTi = -(out->re[ii + 3U] * s1dSign);
                out->re[ii + 1U] = s1dUr + s1dTr;
                out->im[ii + 1U] = s1dUi + s1dTi;
                out->re[ii + 3U] = s1dUr - s1dTr;
                out->im[ii + 3U] = s1dUi - s1dTi;
            }

            /* Fused Radix-4 stages inside the L2 block */
            for (half = 4U; half < (blkSize >> 1U); half <<= 2U) {
                rbdFftRadix4StageS1d(out->re, out->im, tw, blk, blkEnd, half, inverse);
            }
            /* Remaining single Radix-2 stage inside the L2 block (if odd stage count) */
            if (half < blkSize) {
                rbdFftRadix2StageS1d(out->re, out->im, tw, blk, blkEnd, half, s1dSign);
            }
        }

        /* Outer stages (half >= blkSize): Radix-4 halves L3/RAM passes */
        for (half = blkSize; half < (n >> 1U); half <<= 2U) {
            rbdFftRadix4StageS1d(out->re, out->im, tw, 0U, n, half, inverse);
        }
        /* Final Radix-2 stage (if odd number of outer stages) */
        if (half < n) {
            rbdFftRadix2StageS1d(out->re, out->im, tw, 0U, n, half, s1dSign);
        }
    }

    /**
     * Phase 3: Final normalization for the inverse FFT
     * Applying $1/n$ once at the end avoids log2(n) intermediate scalings by 0.5,
     * cutting memory passes and minimizing rounding error accumulation
     */
    if (inverse != 0U) {
        s1dInvN = 1.0 / (double)n;
        for (ii = 0U; ii < n; ++ii) {
            out->re[ii] *= s1dInvN;
            out->im[ii] *= s1dInvN;
        }
    }
}

