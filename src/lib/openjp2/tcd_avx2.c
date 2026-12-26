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


/** @file tcd_avx2.c
 *  @brief Last step of the decoder, with AVX2
 *
 *  This file is compiled without -ffast-math.
 */

/* before opj_includes.h, which poisons malloc() and free() */
#include <immintrin.h>

#include "opj_includes.h"

/* The samples of which the sum may not fit in 32 bits */
static void shift_real(OPJ_INT32* p, OPJ_UINT32 n, OPJ_INT32 shift,
                       OPJ_INT32 min, OPJ_INT32 max)
{
    OPJ_UINT32 i;
    for (i = 0; i < n; i++) {
        OPJ_FLOAT32 v;
        memcpy(&v, &p[i], sizeof(v));
        if (v > (OPJ_FLOAT32)INT_MAX) {
            p[i] = max;
        } else if (v < (OPJ_FLOAT32)INT_MIN) {
            p[i] = min;
        } else {
            p[i] = (OPJ_INT32)opj_int64_clamp((OPJ_INT64)opj_lrintf(v) + shift,
                                              min, max);
        }
    }
}

void opj_tcd_dc_level_shift_decode_rows_avx2(OPJ_INT32* p,
        OPJ_UINT32 width,
        OPJ_UINT32 height,
        OPJ_UINT32 stride,
        OPJ_UINT32 qmfbid,
        OPJ_INT32 dc_level_shift,
        OPJ_INT32 min,
        OPJ_INT32 max)
{
    const __m256i vshift = _mm256_set1_epi32(dc_level_shift);
    const __m256i vmin = _mm256_set1_epi32(min);
    const __m256i vmax = _mm256_set1_epi32(max);
    /* below this magnitude, the sum with a shift of up to 2^30 fits */
    const __m256 limit = _mm256_set1_ps(1073741824.0f);
    const __m256 no_sign = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const OPJ_BOOL small_shift = dc_level_shift >= 0 &&
                                 dc_level_shift <= (1 << 30);
    OPJ_UINT32 i, j;

    for (j = 0; j < height; j++, p += width + (OPJ_SIZE_T)stride) {
        i = 0;
        if (qmfbid == 1) {
            for (; i + 8 <= width; i += 8) {
                __m256i v = _mm256_loadu_si256((const __m256i*)(p + i));
                v = _mm256_add_epi32(v, vshift);
                v = _mm256_min_epi32(_mm256_max_epi32(v, vmin), vmax);
                _mm256_storeu_si256((__m256i*)(p + i), v);
            }
            for (; i < width; i++) {
                p[i] = opj_int_clamp((OPJ_INT32)((OPJ_UINT32)p[i] +
                                                 (OPJ_UINT32)dc_level_shift), min, max);
            }
        } else {
            for (; small_shift && i + 8 <= width; i += 8) {
                const __m256 f = _mm256_loadu_ps((const OPJ_FLOAT32*)(p + i));
                const __m256 ok = _mm256_cmp_ps(_mm256_and_ps(f, no_sign), limit,
                                                _CMP_LT_OQ);
                if (_mm256_movemask_ps(ok) == 0xff) {
                    __m256i v = _mm256_add_epi32(_mm256_cvtps_epi32(f), vshift);
                    v = _mm256_min_epi32(_mm256_max_epi32(v, vmin), vmax);
                    _mm256_storeu_si256((__m256i*)(p + i), v);
                } else {
                    shift_real(p + i, 8, dc_level_shift, min, max);
                }
            }
            shift_real(p + i, width - i, dc_level_shift, min, max);
        }
    }
}
