/*
 * The copyright in this software is being made available under the 2-clauses
 * BSD License, included below. This software may be subject to other third
 * party and contributor rights, including patent rights, and no such rights
 * are granted under this license.
 *
 * Copyright (c) 2026, Kyle Dent
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 * 1. Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS `AS IS'
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 */

#ifndef OPJ_DWT_SIMD_H
#define OPJ_DWT_SIMD_H

/** @file dwt_simd.h
 *  @brief Wavelet transforms compiled for an instruction set chosen at run
 *         time (dwt_avx2.c), and what they share with dwt.c
 *
 *  All of them give the same samples, bit for bit, as the code of dwt.c.
 *
 *  Vertical transforms work in place on strips of OPJ_DWT_STRIP_COLS columns,
 *  and go through the rows of a strip once, from top to bottom, doing all the
 *  lifting steps on the way: a row and its neighbours are only read from
 *  memory once, by whole cache lines. The band of which the rows cannot be
 *  written before others are read goes through the scratch buffer.
 */

/* From table F.4 from the standard */
static const OPJ_FLOAT32 opj_dwt_alpha =  -1.586134342f;
static const OPJ_FLOAT32 opj_dwt_beta  =  -0.052980118f;
static const OPJ_FLOAT32 opj_dwt_gamma = 0.882911075f;
static const OPJ_FLOAT32 opj_dwt_delta = 0.443506852f;

static const OPJ_FLOAT32 opj_K      = 1.230174105f;
static const OPJ_FLOAT32 opj_invK   = (OPJ_FLOAT32)(1.0 / 1.230174105);

/* BUG_WEIRD_TWO_INVK (look for this identifier in tcd.c) */
/* Historic value for 2 / opj_invK */
/* Normally, we should use invK, but if we do so, we have failures in the */
/* conformance test, due to MSE and peak errors significantly higher than */
/* accepted value */
/* Due to using two_invK instead of invK, we have to compensate in tcd.c */
/* the computation of the stepsize for the non LL subbands */
static const OPJ_FLOAT32 opj_dwt_two_invK = 1.625732422f;

/** Number of columns that a vertical transform processes at a time: a multiple
 * of 16 (a cache line). The scratch buffer of a strip has to fit in the L2
 * cache for the usual image heights. */
#ifndef OPJ_DWT_STRIP_COLS
#define OPJ_DWT_STRIP_COLS 64
#endif

/** Length (number of samples of a row or column) from which the functions
 * below can be used */
#define OPJ_DWT_SIMD_MIN_LEN 32

/** Number of 32-bit values of the scratch buffer ("tmp" below, aligned on
 * 32 bytes) for rows and columns of up to len samples */
#define OPJ_DWT_SIMD_TMP_LEN(len) (((OPJ_SIZE_T)(len) / 2 + 10) * OPJ_DWT_STRIP_COLS)

/** Forward transforms. They have the types of the functions of dwt.c, so that
 * both can be used in the same places, but width / height must be at least
 * OPJ_DWT_SIMD_MIN_LEN, and cols any multiple of 8. even: the first sample is
 * on an even coordinate. */
void opj_dwt53_encode_h_avx2(void* row, void* tmp, OPJ_UINT32 width,
                             OPJ_BOOL even);
void opj_dwt97_encode_h_avx2(void* row, void* tmp, OPJ_UINT32 width,
                             OPJ_BOOL even);
void opj_dwt53_encode_v_avx2(void* array, void* tmp, OPJ_UINT32 height,
                             OPJ_BOOL even, OPJ_UINT32 stride, OPJ_UINT32 cols);
void opj_dwt97_encode_v_avx2(void* array, void* tmp, OPJ_UINT32 height,
                             OPJ_BOOL even, OPJ_UINT32 stride, OPJ_UINT32 cols);

/** Inverse transforms, with the same conditions. */
void opj_dwt53_decode_h_avx2(OPJ_INT32* row, OPJ_INT32* tmp, OPJ_UINT32 width,
                             OPJ_BOOL even);
void opj_dwt97_decode_h_avx2(OPJ_FLOAT32* row, OPJ_FLOAT32* tmp,
                             OPJ_UINT32 width, OPJ_BOOL even);
void opj_dwt53_decode_v_avx2(OPJ_INT32* array, OPJ_INT32* tmp,
                             OPJ_UINT32 height, OPJ_BOOL even,
                             OPJ_UINT32 stride, OPJ_UINT32 cols);
void opj_dwt97_decode_v_avx2(OPJ_FLOAT32* array, OPJ_FLOAT32* tmp,
                             OPJ_UINT32 height, OPJ_BOOL even,
                             OPJ_UINT32 stride, OPJ_UINT32 cols);

#endif /* OPJ_DWT_SIMD_H */
