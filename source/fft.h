/*
 *  Component: fft.h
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

#ifndef FFT_H_
#define FFT_H_


#include "../include/rbd.h"


#define RBD_TWO_PI          6.283185307179586476925286766559        /* $2 \cdot \pi$ */
#define RBD_SQRT1_2         0.70710678118654752440084436210485      /* $\frac{1}{\sqrt{2}}$ */

#define RBD_FFT_BLOCK_SIZE  4096U                                   /* L2-blocking window size (power of 2 >= 4) */

/* Taylor coefficients for sin(x) and cos(x) on [0, pi/4] (<= 1 ULP in IEEE 754 double) */
#define RBD_SIN_C3          (-1.0 / 6.0)                            /* $-1 / 3!$ */
#define RBD_SIN_C5          ( 1.0 / 120.0)                          /* $+1 / 5!$ */
#define RBD_SIN_C7          (-1.0 / 5040.0)                         /* $-1 / 7!$ */
#define RBD_SIN_C9          ( 1.0 / 362880.0)                       /* $+1 / 9!$ */
#define RBD_SIN_C11         (-1.0 / 39916800.0)                     /* $-1 / 11!$ */
#define RBD_SIN_C13         ( 1.0 / 6227020800.0)                   /* $+1 / 13!$ */
#define RBD_SIN_C15         (-1.0 / 1307674368000.0)                /* $-1 / 15!$ */

#define RBD_COS_C4          ( 1.0 / 24.0)                           /* $+1 / 4!$ */
#define RBD_COS_C6          (-1.0 / 720.0)                          /* $-1 / 6!$ */
#define RBD_COS_C8          ( 1.0 / 40320.0)                        /* $+1 / 8!$ */
#define RBD_COS_C10         (-1.0 / 3628800.0)                      /* $-1 / 10!$ */
#define RBD_COS_C12         ( 1.0 / 479001600.0)                    /* $+1 / 12!$ */
#define RBD_COS_C14         (-1.0 / 87178291200.0)                  /* $-1 / 14!$ */
#define RBD_COS_C16         ( 1.0 / 20922789888000.0)               /* $+1 / 16!$ */


/**
 * Data representation of a curve in the complex domain
 */
struct rbdComplexCurve
{
    double *re;                 /* Real part of the complex curve */
    double *im;                 /* Imaginary part of the complex curve */
    unsigned int len;           /* Length (number of samples) of the complex curve */
};


/* Platform-generic and platform-specific functions */
int rbdFftTwiddles(const unsigned int len, struct rbdComplexCurve *tw);
int rbdFft(struct rbdComplexCurve *in, struct rbdComplexCurve *out, const struct rbdComplexCurve *tw, const unsigned char inverse);

/* Platform-generic functions */
void rbdFftTwiddlesS1dNoarch(const unsigned int len, struct rbdComplexCurve *tw);
void rbdFftS1dNoarch(struct rbdComplexCurve *in, struct rbdComplexCurve *out, const struct rbdComplexCurve *tw, const unsigned char inverse);


#endif /* FFT_H_ */
