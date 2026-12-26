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

/** @file dwt_avx2.c
 *  @brief 5/3 and 9/7 wavelet transforms with AVX2: see dwt_simd.h
 *
 *  In a row or column of n samples, of which the first is on an even (cas = 0)
 *  or odd (cas = 1) coordinate, low-pass sample j is at position 2 * j + cas
 *  and high-pass sample i at position 2 * i + 1 - cas. The neighbours of high
 *  sample i are the low samples i - cas and i - cas + 1; those of low sample j
 *  are the high samples j - 1 + cas and j + cas.
 *
 *  The 9/7 functions must round as the code of dwt.c does: every lifting step
 *  is a + (b + c) * k, without fused multiply-add. This file is compiled
 *  without -ffast-math.
 */

/* before opj_includes.h, which poisons malloc() and free() */
#include <stddef.h> /* ptrdiff_t */
#include <immintrin.h>

#include "opj_includes.h"
#include "dwt_simd.h"

#define STRIP   OPJ_DWT_STRIP_COLS
/* number of rows ahead of the current one of the prefetches */
#ifndef PF_ROWS
#define PF_ROWS 6
#endif

typedef OPJ_INT32 i32;
typedef OPJ_UINT32 u32;
typedef OPJ_FLOAT32 f32;

#define LDI(p)      _mm256_loadu_si256((const __m256i*)(p))
#define STI(p, v)   _mm256_storeu_si256((__m256i*)(p), v)
#define ADD(a, b)   _mm256_add_epi32(a, b)
#define SUB(a, b)   _mm256_sub_epi32(a, b)
#define SAR(a, n)   _mm256_srai_epi32(a, n)
#define LDF(p)      _mm256_loadu_ps(p)
#define STF(p, v)   _mm256_storeu_ps(p, v)
/* a + (b + c) * k */
#define LIFT(a, b, c, k) _mm256_add_ps(a, _mm256_mul_ps(_mm256_add_ps(b, c), k))

/* Sums that wrap around, as those of the vectors do */
static INLINE i32 add(i32 a, i32 b)
{
    return (i32)((u32)a + (u32)b);
}
static INLINE i32 sub(i32 a, i32 b)
{
    return (i32)((u32)a - (u32)b);
}

/* Prefetches the n values at p, a cache line at a time */
static INLINE void prefetch_row(const void* p, u32 n)
{
    u32 k;
    for (k = 0; k < n; k += 16) {
        _mm_prefetch((const char*)p + k * 4, _MM_HINT_T0);
    }
}

/* Copies rows of n values (a multiple of 8) */
static void copy_rows(i32* OPJ_RESTRICT dst, OPJ_SIZE_T dst_stride,
                      const i32* OPJ_RESTRICT src, OPJ_SIZE_T src_stride,
                      u32 rows, u32 n)
{
    u32 r, k;
    for (r = 0; r < rows; r++) {
        if (r + PF_ROWS < rows) {
            prefetch_row(src + PF_ROWS * src_stride, n);
            prefetch_row(dst + PF_ROWS * dst_stride, n);
        }
        for (k = 0; k < n; k += 8) {
            STI(dst + k, LDI(src + k));
        }
        dst += dst_stride;
        src += src_stride;
    }
}

/* ---------------------------- 5/3, vertical ----------------------------- */

/* One step of the forward transform, on n columns:
 *   d = x1 - ((x0 + x2) >> 1), or x1 - x0 when the row has one neighbour
 *   s = x0 + ((dp + d + 2) >> 2), with d for dp in the first step
 * It writes the low-pass row s only if there is one. s can be the row x0 or a
 * row above it. */
static INLINE void enc53_step(const i32* x0, const i32* x1, const i32* x2,
                              const i32* dp, i32* OPJ_RESTRICT d, i32* s,
                              u32 n, int two_neighbours, int first, int low)
{
    const __m256i two = _mm256_set1_epi32(2);
    u32 k;
    for (k = 0; k < n; k += 8) {
        const __m256i v0 = LDI(x0 + k);
        const __m256i vd = SUB(LDI(x1 + k), two_neighbours ?
                               SAR(ADD(v0, LDI(x2 + k)), 1) : v0);
        STI(d + k, vd);
        if (low) {
            const __m256i vp = first ? vd : LDI(dp + k);
            STI(s + k, ADD(v0, SAR(ADD(ADD(vp, vd), two), 2)));
        }
    }
}

static void enc53_strip(i32* a, i32* hi, u32 height, u32 cas, OPJ_SIZE_T stride,
                        u32 n)
{
    const u32 sn = (height + 1 - cas) >> 1;
    const u32 dn = height - sn;
    u32 i;

#define X(p) (a + (OPJ_SIZE_T)(p) * stride)
#define HI(i) (hi + (OPJ_SIZE_T)(i) * STRIP)
    for (i = 0; i < dn; i++) {
        const u32 p = 2 * i + 1 - cas;
        if (p + PF_ROWS + 1 < height) {
            prefetch_row(X(p + PF_ROWS), n);
            prefetch_row(X(p + PF_ROWS + 1), n);
        }
        if (p == 0) {
            enc53_step(X(1), X(0), NULL, NULL, HI(0), NULL, n, 0, 0, 0);
        } else if (p + 1 == height) {
            enc53_step(X(p - 1), X(p), NULL, HI(i - 1), HI(i), X(i - cas),
                       n, 0, 0, 1);
        } else if (i == 0) {
            enc53_step(X(p - 1), X(p), X(p + 1), NULL, HI(i), X(i - cas),
                       n, 1, 1, 1);
        } else {
            enc53_step(X(p - 1), X(p), X(p + 1), HI(i - 1), HI(i), X(i - cas),
                       n, 1, 0, 1);
        }
    }
    if (sn + cas > dn) {        /* the last row is a low-pass one */
        const __m256i two = _mm256_set1_epi32(2);
        const i32* x = X(height - 1);
        const i32* d = HI(dn - 1);
        i32* s = X(sn - 1);
        u32 k;
        for (k = 0; k < n; k += 8) {
            const __m256i vd = LDI(d + k);
            STI(s + k, ADD(LDI(x + k), SAR(ADD(ADD(vd, vd), two), 2)));
        }
    }
    copy_rows(X(sn), stride, hi, STRIP, dn, n);
#undef HI
}

void opj_dwt53_encode_v_avx2(void* array, void* tmp, OPJ_UINT32 height,
                             OPJ_BOOL even, OPJ_UINT32 stride, OPJ_UINT32 cols)
{
    u32 c;
    for (c = 0; c < cols; c += STRIP) {
        enc53_strip((i32*)array + c, (i32*)tmp, height, even ? 0 : 1, stride,
                    opj_uint_min(cols - c, STRIP));
    }
}

/* One step of the inverse transform, on n columns:
 *   s = l - ((hp + h + 2) >> 2)
 *   d = hp + ((sp + s) >> 1), or hp + s when row d has one neighbour
 * The rows h and hp can be the row d or s: a value is read before it is
 * written. */
static INLINE void dec53_step(const i32* OPJ_RESTRICT l, const i32* hp,
                              const i32* h, const i32* sp, i32* s, i32* d,
                              u32 n, int two_neighbours, int high)
{
    const __m256i two = _mm256_set1_epi32(2);
    u32 k;
    for (k = 0; k < n; k += 8) {
        const __m256i vhp = LDI(hp + k);
        const __m256i vs = SUB(LDI(l + k),
                               SAR(ADD(ADD(vhp, LDI(h + k)), two), 2));
        if (high) {
            const __m256i vd = ADD(vhp, two_neighbours ?
                                   SAR(ADD(LDI(sp + k), vs), 1) : vs);
            STI(d + k, vd);
        }
        STI(s + k, vs);
    }
}

static void dec53_strip(i32* a, i32* lo, u32 height, u32 cas, OPJ_SIZE_T stride,
                        u32 n)
{
    const u32 sn = (height + 1 - cas) >> 1;
    const u32 dn = height - sn;
    u32 i;

#define LO(j) (lo + (OPJ_SIZE_T)(j) * STRIP)
    copy_rows(lo, STRIP, a, stride, sn, n);
    if (!cas) {
        dec53_step(LO(0), X(sn), X(sn), NULL, X(0), NULL, n, 0, 0);
    }
    for (i = 1; i < dn + 1; i++) {
        /* low sample i - cas, and the high sample i - 1 above it */
        const u32 j = i - cas;
        const u32 ih = opj_uint_min(i, dn - 1);
        if (j >= sn) {
            break;
        }
        if (i + PF_ROWS < dn) {
            prefetch_row(X(sn + i + PF_ROWS), n);
        }
        if (2 * (i + PF_ROWS) + 1 < height) {
            prefetch_row(X(2 * (i + PF_ROWS)), n);
            prefetch_row(X(2 * (i + PF_ROWS) + 1), n);
        }
        if (j == 0) {
            dec53_step(LO(j), X(sn + i - 1), X(sn + ih), NULL,
                       X(2 * j + cas), X(2 * i - 1 - cas), n, 0, 1);
        } else {
            dec53_step(LO(j), X(sn + i - 1), X(sn + ih), X(2 * (j - 1) + cas),
                       X(2 * j + cas), X(2 * i - 1 - cas), n, 1, 1);
        }
    }
    if (sn + cas <= dn) {       /* the last row is a high-pass one */
        i32* d = X(height - 1);
        const i32* s = X(height - 2);
        u32 k;
        for (k = 0; k < n; k += 8) {
            STI(d + k, ADD(LDI(d + k), LDI(s + k)));
        }
    }
}

void opj_dwt53_decode_v_avx2(OPJ_INT32* array, OPJ_INT32* tmp,
                             OPJ_UINT32 height, OPJ_BOOL even,
                             OPJ_UINT32 stride, OPJ_UINT32 cols)
{
    u32 c;
    for (c = 0; c < cols; c += STRIP) {
        dec53_strip(array + c, tmp, height, even ? 0 : 1, stride,
                    opj_uint_min(cols - c, STRIP));
    }
}
#undef X
#undef LO

/* --------------------------- 5/3, horizontal ---------------------------- */

/* The even / odd elements of the 16 values a, b */
static INLINE __m256i evens(__m256i a, __m256i b)
{
    return _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(
            _mm256_castsi256_ps(a), _mm256_castsi256_ps(b), 0x88)), 0xd8);
}
static INLINE __m256i odds(__m256i a, __m256i b)
{
    return _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(
            _mm256_castsi256_ps(a), _mm256_castsi256_ps(b), 0xdd)), 0xd8);
}
/* Writes e0, o0, e1, o1, ... */
static INLINE void store_interleaved(i32* p, __m256i e, __m256i o)
{
    const __m256i l = _mm256_unpacklo_epi32(e, o);
    const __m256i h = _mm256_unpackhi_epi32(e, o);
    STI(p, _mm256_permute2x128_si256(l, h, 0x20));
    STI(p + 8, _mm256_permute2x128_si256(l, h, 0x31));
}
/* The last element of a, then the first 7 of b */
static INLINE __m256i shift_in(__m256i a, __m256i b)
{
    return _mm256_alignr_epi8(b, _mm256_permute2x128_si256(a, b, 0x21), 12);
}

void opj_dwt53_encode_h_avx2(void* rowIn, void* tmpIn, OPJ_UINT32 width,
                             OPJ_BOOL even)
{
    i32* row = (i32*)rowIn;
    i32* hi = (i32*)tmpIn;
    const u32 cas = even ? 0 : 1;
    const u32 sn = (width + 1 - cas) >> 1;
    const u32 dn = width - sn;
    const __m256i two = _mm256_set1_epi32(2);
    __m256i dp;
    i32 d, prev;
    u32 i = 0;

    /* From here on x[2 * i] is the left neighbour of high sample i, and is low
     * sample i - cas. For cas = 1, high sample 0 has no left neighbour. */
    const i32* x = row - (ptrdiff_t)cas;
    i32* lo = row - (ptrdiff_t)cas;
    if (cas) {
        hi[0] = prev = sub(x[1], x[2]);
        /* one more step, so that the first write is not on unread samples */
        d = sub(x[3], add(x[2], x[4]) >> 1);
        lo[1] = add(x[2], add(add(prev, d), 2) >> 2);
        hi[1] = prev = d;
        i = 2;
    } else {
        prev = sub(x[1], add(x[0], x[2]) >> 1);
    }
    dp = _mm256_set1_epi32(prev);
    /* 8 high samples and the low samples to their left; reads x[2 * i + 17] */
    for (; 2 * i + 18 <= width + cas; i += 8) {
        const __m256i a = LDI(x + 2 * i);
        const __m256i b = LDI(x + 2 * i + 8);
        const __m256i s0 = evens(a, b);
        const __m256i s1 = evens(LDI(x + 2 * i + 2), LDI(x + 2 * i + 10));
        const __m256i vd = SUB(odds(a, b), SAR(ADD(s0, s1), 1));
        STI(hi + i, vd);
        STI(lo + i, ADD(s0, SAR(ADD(ADD(shift_in(dp, vd), vd), two), 2)));
        dp = vd;
    }
    prev = hi[i - 1];
    for (; i < dn; i++) {
        d = 2 * i + 2 < width + cas ?
            sub(x[2 * i + 1], add(x[2 * i], x[2 * i + 2]) >> 1) :
            sub(x[2 * i + 1], x[2 * i]);
        lo[i] = add(x[2 * i], add(add(prev, d), 2) >> 2);
        hi[i] = prev = d;
    }
    if (sn + cas > dn) {        /* the last sample is a low-pass one */
        lo[dn] = add(x[2 * dn], add(add(prev, prev), 2) >> 2);
    }
    memcpy(row + sn, hi, dn * sizeof(i32));
}

void opj_dwt53_decode_h_avx2(OPJ_INT32* row, OPJ_INT32* tmp, OPJ_UINT32 width,
                             OPJ_BOOL even)
{
    const u32 cas = even ? 0 : 1;
    const u32 sn = (width + 1 - cas) >> 1;
    const u32 dn = width - sn;
    const __m256i two = _mm256_set1_epi32(2);
    i32* s = tmp;
    /* h[j - 1 + cas] and h[j + cas] are the neighbours of low sample j */
    const i32* h = row + sn;
    u32 i, j;

    /* Low-pass samples */
    j = 0;
    if (!cas) {
        s[0] = sub(row[0], add(h[0], 1) >> 1);
        j = 1;
    }
    for (; j + cas + 8 <= dn && j + 8 <= sn; j += 8) {
        const __m256i sum = ADD(LDI(h + j + cas - 1), LDI(h + j + cas));
        STI(s + j, SUB(LDI(row + j), SAR(ADD(sum, two), 2)));
    }
    for (; j < sn; j++) {
        const i32 h0 = h[j + cas - 1];
        s[j] = sub(row[j], j + cas < dn ?
                   add(add(h0, h[j + cas]), 2) >> 2 : add(h0, 1) >> 1);
    }

    /* High-pass samples, and interleaving: low sample i - cas goes to position
     * 2 * i - cas. The high samples that are still to be read are not
     * overwritten: 2 * i + 1 - cas <= sn + i. */
    i = 0;
    if (cas) {
        row[0] = add(h[0], s[0]);
        i = 1;
    }
    for (; i + 8 <= dn && i + 9 - cas <= sn; i += 8) {
        const __m256i s0 = LDI(s + i - cas);
        const __m256i vd = ADD(LDI(h + i),
                               SAR(ADD(s0, LDI(s + i - cas + 1)), 1));
        store_interleaved(row + 2 * i - cas, s0, vd);
    }
    for (; i < dn; i++) {
        const i32 v = h[i];
        const i32 s0 = s[i - cas];
        row[2 * i - cas] = s0;
        row[2 * i + 1 - cas] = add(v, i - cas + 1 < sn ?
                                   add(s0, s[i - cas + 1]) >> 1 : s0);
    }
    if (sn + cas > dn) {        /* the last sample is a low-pass one */
        row[width - 1] = s[sn - 1];
    }
}

/* ---------------------------- 9/7, vertical ----------------------------- */

/* Position p of a column of n samples, extended by symmetry on both sides:
 * the transform of the extended column is the transform with the steps that
 * the standard describes for the first and last samples. */
static INLINE u32 mirror(OPJ_INT32 p, u32 n)
{
    if (p < 0) {
        p = -p;
    }
    return (u32)p < n ? (u32)p : 2 * (n - 1) - (u32)p;
}

static void enc97_strip(f32* a, f32* tmp, u32 height, u32 cas,
                        OPJ_SIZE_T stride, u32 n)
{
    const u32 sn = (height + 1 - cas) >> 1;
    const u32 dn = height - sn;
    /* the results of the last step, and a row for those out of the column */
    f32* const d1 = tmp;
    f32* const s1 = tmp + STRIP;
    f32* const d2 = tmp + 2 * STRIP;
    f32* const none = tmp + 3 * STRIP;
    f32* const hi = tmp + 4 * STRIP;
    const __m256 alpha = _mm256_set1_ps(opj_dwt_alpha);
    const __m256 beta = _mm256_set1_ps(opj_dwt_beta);
    const __m256 gamma = _mm256_set1_ps(opj_dwt_gamma);
    const __m256 delta = _mm256_set1_ps(opj_dwt_delta);
    const __m256 k_low = _mm256_set1_ps(opj_invK);
    const __m256 k_high = _mm256_set1_ps(opj_K);
    i32 i;
    u32 k;

#define X(p) (a + (OPJ_SIZE_T)mirror(p, height) * stride)
    memset(tmp, 0, 3 * STRIP * sizeof(f32));
    /* Step i does the first lifting step for high sample i, the second one for
     * low sample i - cas, the third one for high sample i - 1 and the last one
     * for low sample i - cas - 1. */
    for (i = -2; i <= (i32)(sn + cas); i++) {
        const i32 p = 2 * i + 1 - (i32)cas;
        const i32 js = i - (i32)cas - 1;
        const f32* x0 = X(p - 1);
        const f32* x1 = X(p);
        const f32* x2 = X(p + 1);
        f32* s = js >= 0 ? a + (OPJ_SIZE_T)js * stride : none;
        f32* d = i >= 1 && i <= (i32)dn ? hi + (OPJ_SIZE_T)(i - 1) * STRIP : none;
        if (p + PF_ROWS + 1 < (i32)height) {
            prefetch_row(X(p + PF_ROWS), n);
            prefetch_row(X(p + PF_ROWS + 1), n);
        }
        for (k = 0; k < n; k += 8) {
            const __m256 v0 = LDF(x0 + k);
            const __m256 vd1p = LDF(d1 + k);
            const __m256 vs1p = LDF(s1 + k);
            const __m256 vd2p = LDF(d2 + k);
            const __m256 vd1 = LIFT(LDF(x1 + k), v0, LDF(x2 + k), alpha);
            const __m256 vs1 = LIFT(v0, vd1p, vd1, beta);
            const __m256 vd2 = LIFT(vd1p, vs1p, vs1, gamma);
            const __m256 vs2 = LIFT(vs1p, vd2p, vd2, delta);
            STF(d1 + k, vd1);
            STF(s1 + k, vs1);
            STF(d2 + k, vd2);
            STF(s + k, _mm256_mul_ps(vs2, k_low));
            STF(d + k, _mm256_mul_ps(vd2, k_high));
        }
    }
#undef X
    copy_rows((i32*)a + (OPJ_SIZE_T)sn * stride, stride, (const i32*)hi, STRIP,
              dn, n);
}

void opj_dwt97_encode_v_avx2(void* array, void* tmp, OPJ_UINT32 height,
                             OPJ_BOOL even, OPJ_UINT32 stride, OPJ_UINT32 cols)
{
    u32 c;
    for (c = 0; c < cols; c += STRIP) {
        enc97_strip((f32*)array + c, (f32*)tmp, height, even ? 0 : 1, stride,
                    opj_uint_min(cols - c, STRIP));
    }
}

static void dec97_strip(f32* a, f32* tmp, u32 height, u32 cas,
                        OPJ_SIZE_T stride, u32 n)
{
    const u32 sn = (height + 1 - cas) >> 1;
    const u32 dn = height - sn;
    /* the results of the last step, and a row for those out of the column */
    f32* const d2 = tmp;
    f32* const s1 = tmp + STRIP;
    f32* const d1 = tmp + 2 * STRIP;
    f32* const s0 = tmp + 3 * STRIP;
    f32* const none = tmp + 4 * STRIP;
    /* copies of the last 4 high rows, then of the low rows */
    f32* const last = tmp + 5 * STRIP;
    f32* const lo = tmp + 9 * STRIP;
    const __m256 alpha = _mm256_set1_ps(-opj_dwt_alpha);
    const __m256 beta = _mm256_set1_ps(-opj_dwt_beta);
    const __m256 gamma = _mm256_set1_ps(-opj_dwt_gamma);
    const __m256 delta = _mm256_set1_ps(-opj_dwt_delta);
    const __m256 k_low = _mm256_set1_ps(opj_K);
    const __m256 k_high = _mm256_set1_ps(opj_dwt_two_invK);
    const f32* h;
    i32 i;
    u32 k;

    copy_rows((i32*)last, STRIP, (const i32*)a + (OPJ_SIZE_T)(height - 4) * stride,
              stride, 4, n);
    copy_rows((i32*)lo, STRIP, (const i32*)a, stride, sn, n);

    /* The row of high sample i, in the column extended by symmetry */
#define HIGH(i) \
    k = (mirror(2 * (i) + 1 - (i32)cas, height) - 1 + cas) / 2; \
    h = k + 4 >= dn ? last + (OPJ_SIZE_T)(k + 4 - dn) * STRIP : \
        a + (OPJ_SIZE_T)(sn + k) * stride

    memset(tmp, 0, 4 * STRIP * sizeof(f32));
    HIGH(-2);
    for (k = 0; k < n; k += 8) {
        STF(d2 + k, _mm256_mul_ps(LDF(h + k), k_high));
    }
    /* Step i undoes the last lifting step of the forward transform for low
     * sample i - cas, the third one for high sample i - 1, the second one for
     * low sample i - cas - 1 and the first one for high sample i - 2. */
    for (i = -1; i <= (i32)opj_uint_max(sn + cas, dn + 1); i++) {
        const i32 pl = 2 * i - (i32)cas;
        const f32* l = lo + (OPJ_SIZE_T)((mirror(pl, height) - cas) / 2) * STRIP;
        const i32 ps = pl - 2;
        const i32 pd = pl - 3;
        f32* s = ps >= 0 && ps < (i32)height ? a + (OPJ_SIZE_T)ps * stride : none;
        f32* d = pd >= 0 && pd < (i32)height ? a + (OPJ_SIZE_T)pd * stride : none;
        HIGH(i);
        if (i >= 0 && (u32)i + PF_ROWS < dn) {
            prefetch_row(a + (OPJ_SIZE_T)(sn + (u32)i + PF_ROWS) * stride, n);
        }
        if (i >= 0 && 2 * ((u32)i + PF_ROWS) + 1 < height) {
            prefetch_row(a + (OPJ_SIZE_T)(2 * ((u32)i + PF_ROWS)) * stride, n);
            prefetch_row(a + (OPJ_SIZE_T)(2 * ((u32)i + PF_ROWS) + 1) * stride, n);
        }
        for (k = 0; k < n; k += 8) {
            const __m256 vd2p = LDF(d2 + k);
            const __m256 vs1p = LDF(s1 + k);
            const __m256 vd1p = LDF(d1 + k);
            const __m256 vs0p = LDF(s0 + k);
            const __m256 vd2 = _mm256_mul_ps(LDF(h + k), k_high);
            const __m256 vs1 = LIFT(_mm256_mul_ps(LDF(l + k), k_low), vd2p, vd2,
                                    delta);
            const __m256 vd1 = LIFT(vd2p, vs1p, vs1, gamma);
            const __m256 vs0 = LIFT(vs1p, vd1p, vd1, beta);
            const __m256 vd0 = LIFT(vd1p, vs0p, vs0, alpha);
            STF(d2 + k, vd2);
            STF(s1 + k, vs1);
            STF(d1 + k, vd1);
            STF(s0 + k, vs0);
            STF(s + k, vs0);
            STF(d + k, vd0);
        }
    }
#undef HIGH
}

void opj_dwt97_decode_v_avx2(OPJ_FLOAT32* array, OPJ_FLOAT32* tmp,
                             OPJ_UINT32 height, OPJ_BOOL even,
                             OPJ_UINT32 stride, OPJ_UINT32 cols)
{
    u32 c;
    for (c = 0; c < cols; c += STRIP) {
        dec97_strip(array + c, tmp, height, even ? 0 : 1, stride,
                    opj_uint_min(cols - c, STRIP));
    }
}

/* --------------------------- 9/7, horizontal ---------------------------- */

/* A lifting step: y[i] += (x[i + off - 1] + x[i + off]) * c, for ny samples y
 * of a band and the nx samples x of the other one, where a missing neighbour
 * is replaced by the other one. */
static void lift97(f32* OPJ_RESTRICT y, u32 ny, const f32* OPJ_RESTRICT x,
                   u32 nx, u32 off, f32 c)
{
    const __m256 vc = _mm256_set1_ps(c);
    const f32* xo = x + off;
    const u32 end = opj_uint_min(ny, nx - off);
    u32 i = 0;
    if (off == 0) {
        y[0] = y[0] + (x[0] + x[0]) * c;
        i = 1;
    }
    for (; i + 8 <= end; i += 8) {
        STF(y + i, LIFT(LDF(y + i), LDF(xo + i - 1), LDF(xo + i), vc));
    }
    for (; i < end; i++) {
        y[i] = y[i] + (xo[(ptrdiff_t)i - 1] + xo[i]) * c;
    }
    if (i < ny) {
        y[i] = y[i] + (xo[(ptrdiff_t)i - 1] + xo[(ptrdiff_t)i - 1]) * c;
    }
}

static void scale97(f32* dst, const f32* src, u32 n, f32 c)
{
    const __m256 vc = _mm256_set1_ps(c);
    u32 i;
    for (i = 0; i + 8 <= n; i += 8) {
        STF(dst + i, _mm256_mul_ps(LDF(src + i), vc));
    }
    for (; i < n; i++) {
        dst[i] = src[i] * c;
    }
}

void opj_dwt97_encode_h_avx2(void* rowIn, void* tmpIn, OPJ_UINT32 width,
                             OPJ_BOOL even)
{
    f32* row = (f32*)rowIn;
    const u32 cas = even ? 0 : 1;
    const u32 sn = (width + 1 - cas) >> 1;
    const u32 dn = width - sn;
    f32* s = (f32*)tmpIn;
    f32* d = s + ((sn + 15) & ~7U);
    f32* first = cas ? d : s;   /* of the samples at even positions */
    f32* second = cas ? s : d;
    u32 i;

    for (i = 0; 2 * i + 16 <= width; i += 8) {
        const __m256i a = LDI(row + 2 * i);
        const __m256i b = LDI(row + 2 * i + 8);
        STI(first + i, evens(a, b));
        STI(second + i, odds(a, b));
    }
    for (; 2 * i < width; i++) {
        first[i] = row[2 * i];
        if (2 * i + 1 < width) {
            second[i] = row[2 * i + 1];
        }
    }
    lift97(d, dn, s, sn, 1 - cas, opj_dwt_alpha);
    lift97(s, sn, d, dn, cas, opj_dwt_beta);
    lift97(d, dn, s, sn, 1 - cas, opj_dwt_gamma);
    lift97(s, sn, d, dn, cas, opj_dwt_delta);
    scale97(row, s, sn, opj_invK);
    scale97(row + sn, d, dn, opj_K);
}

void opj_dwt97_decode_h_avx2(OPJ_FLOAT32* row, OPJ_FLOAT32* tmp,
                             OPJ_UINT32 width, OPJ_BOOL even)
{
    const u32 cas = even ? 0 : 1;
    const u32 sn = (width + 1 - cas) >> 1;
    const u32 dn = width - sn;
    f32* s = tmp;
    f32* d = s + ((sn + 15) & ~7U);
    const f32* first = cas ? d : s;
    const f32* second = cas ? s : d;
    u32 i;

    scale97(s, row, sn, opj_K);
    scale97(d, row + sn, dn, opj_dwt_two_invK);
    lift97(s, sn, d, dn, cas, -opj_dwt_delta);
    lift97(d, dn, s, sn, 1 - cas, -opj_dwt_gamma);
    lift97(s, sn, d, dn, cas, -opj_dwt_beta);
    lift97(d, dn, s, sn, 1 - cas, -opj_dwt_alpha);
    for (i = 0; 2 * i + 16 <= width; i += 8) {
        store_interleaved((i32*)row + 2 * i, LDI(first + i), LDI(second + i));
    }
    for (; 2 * i < width; i++) {
        row[2 * i] = first[i];
        if (2 * i + 1 < width) {
            row[2 * i + 1] = second[i];
        }
    }
}
