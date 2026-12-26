//***************************************************************************/
// This software is released under the 2-Clause BSD license, included
// below.
//
// Copyright (c) 2019, Aous Naman
// Copyright (c) 2019, Kakadu Software Pty Ltd, Australia
// Copyright (c) 2019, The University of New South Wales, Australia
// Copyright (c) 2026, Kyle Dent
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are
// met:
//
// 1. Redistributions of source code must retain the above copyright
// notice, this list of conditions and the following disclaimer.
//
// 2. Redistributions in binary form must reproduce the above copyright
// notice, this list of conditions and the following disclaimer in the
// documentation and/or other materials provided with the distribution.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS
// IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED
// TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A
// PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
// HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
// SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED
// TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
// PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
// LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
// NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
// SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
//***************************************************************************/
// This file is part of the OpenJpeg software implementation.
// File: ht_enc_avx2.c
//***************************************************************************/

//***************************************************************************/
/** @file ht_enc_avx2.c
 *  @brief implements the parallel part of the HTJ2K block encoder with AVX2
 *
 *  This file is compiled with AVX2 code generation enabled; its functions
 *  must only be called after a run-time check that the CPU supports AVX2
 *  (see ht_enc.c and ht_enc_simd.h).
 *
 *  Eight columns of a quad row, that is four quads, are coded at a time.
 *  Interleaving the top and the bottom row of samples puts each quad, in
 *  coding order, in one 128-bit lane:
 *
 *      columns  0 1 2 3 4 5 6 7
 *      top      a b c d e f g h        | a i b j | e m f n |  quads 0, 2
 *      bottom   i j k l m n o p        | c k d l | g o h p |  quads 1, 3
 *
 *  so that the significance and EMB patterns are movemasks, and the bits of
 *  the samples of a quad are concatenated by two rounds of 64-bit shifts.
 *  There is no data-dependent branch.
 */

#define OPJ_SKIP_POISON
#include "opj_includes.h"

#include <immintrin.h>

#if defined(__GNUC__)
#pragma GCC poison malloc calloc realloc free
#endif

#include "ht_enc_simd.h"

#if defined(_MSC_VER)
#define OPJ_HT_FORCE_INLINE __forceinline
#elif defined(__GNUC__)
#define OPJ_HT_FORCE_INLINE inline __attribute__((always_inline))
#else
#define OPJ_HT_FORCE_INLINE INLINE
#endif

/** Four 32-bit lanes that are all ones where the bit of the index is set */
#define OPJ_M4(i) { -((i) & 1), -(((i) >> 1) & 1), -(((i) >> 2) & 1), \
                    -(((i) >> 3) & 1) }
static const OPJ_INT32 opj_ht_enc_lanes[16][4] = {
    OPJ_M4(0), OPJ_M4(1), OPJ_M4(2), OPJ_M4(3),
    OPJ_M4(4), OPJ_M4(5), OPJ_M4(6), OPJ_M4(7),
    OPJ_M4(8), OPJ_M4(9), OPJ_M4(10), OPJ_M4(11),
    OPJ_M4(12), OPJ_M4(13), OPJ_M4(14), OPJ_M4(15)
};

/** All ones if more than one bit of the index is set */
#define OPJ_ALL4(v) { v, v, v, v }
static const OPJ_INT32 opj_ht_enc_multi[16][4] = {
    OPJ_ALL4(0), OPJ_ALL4(0), OPJ_ALL4(0), OPJ_ALL4(-1),
    OPJ_ALL4(0), OPJ_ALL4(-1), OPJ_ALL4(-1), OPJ_ALL4(-1),
    OPJ_ALL4(0), OPJ_ALL4(-1), OPJ_ALL4(-1), OPJ_ALL4(-1),
    OPJ_ALL4(-1), OPJ_ALL4(-1), OPJ_ALL4(-1), OPJ_ALL4(-1)
};

/** Part of the context of a quad, shifted by 8, that comes from the
    significance pattern of the quad on its left.
    [0]: initial quad row, (rho >> 1) | (rho & 1);
    [1]: other quad rows, ((rho & 4) >> 1) | ((rho & 8) >> 2) */
static const OPJ_UINT32 opj_ht_enc_left[2][16] = {
    {
        0x000, 0x100, 0x100, 0x100, 0x200, 0x300, 0x300, 0x300,
        0x400, 0x500, 0x500, 0x500, 0x600, 0x700, 0x700, 0x700
    },
    {
        0x000, 0x000, 0x000, 0x000, 0x200, 0x200, 0x200, 0x200,
        0x200, 0x200, 0x200, 0x200, 0x200, 0x200, 0x200, 0x200
    }
};

/** A string of bits being written. There are always fewer than 8 bits in
    acc between two calls. */
typedef struct opj_ht_enc_bits {
    OPJ_UINT8* ptr;
    OPJ_UINT64 acc;
    OPJ_UINT32 n;
} opj_ht_enc_bits_t;

/** Appends the len bits of val, len <= 56; val has no other bits set */
static INLINE void opj_ht_enc_put(opj_ht_enc_bits_t* b, OPJ_UINT64 val,
                                  OPJ_UINT32 len)
{
    b->acc |= val << b->n;
    memcpy(b->ptr, &b->acc, 8);
    b->n += len;
    b->ptr += b->n >> 3;
    b->acc >>= b->n & 0x38;
    b->n &= 7;
}

/** The 128-bit lanes a (low) and b (high) of tables of 4 x 32 bits */
static INLINE __m256i opj_ht_enc_2x128(const OPJ_INT32* a, const OPJ_INT32* b)
{
    return _mm256_inserti128_si256(_mm256_castsi128_si256(
                                       _mm_loadu_si128((const __m128i*)a)),
                                   _mm_loadu_si128((const __m128i*)b), 1);
}

/** Exponents of magnitudes mu < 2^30: number of bits of 2 mu - 1, or 0 */
static INLINE __m256i opj_ht_enc_exponent(__m256i mu)
{
    __m256i v = _mm256_sub_epi32(_mm256_add_epi32(mu, mu),
                                 _mm256_set1_epi32(1));
    /* clear a bit below the 8 most significant ones, so that the conversion
     * to float cannot round up to the next power of 2 */
    v = _mm256_andnot_si256(_mm256_srli_epi32(v, 8), v);
    v = _mm256_srli_epi32(_mm256_castps_si256(_mm256_cvtepi32_ps(v)), 23);
    v = _mm256_sub_epi32(v, _mm256_set1_epi32(126));
    return _mm256_and_si256(v, _mm256_cmpgt_epi32(mu, _mm256_setzero_si256()));
}

/** What is known of two quads, in the lanes of a vector, before their VLC
    codewords are */
typedef struct opj_ht_enc_quads {
    __m256i s;      /**< MagSgn values, 2 (mu - 1) + sign */
    __m256i sig;    /**< all ones for significant samples */
    __m256i Uq;     /**< exponent bound U_q, in all lanes of the quad */
    __m256i uq;     /**< U_q - kappa_q */
    OPJ_UINT32 rho; /**< significance patterns, 4 bits per quad */
    OPJ_UINT32 eps; /**< EMB patterns, 4 bits per quad */
} opj_ht_enc_quads_t;

/** Examines two quads.
    @param q    the result
    @param e    exponents of the samples
    @param s    MagSgn values of the samples
    @param k    kappa_q of a quad with more than one significant sample, in
                all lanes of the quad; at least 1 */
static INLINE void opj_ht_enc_examine(opj_ht_enc_quads_t* q, __m256i e,
                                      __m256i s, __m256i k)
{
    __m256i e_max, eps;

    q->s = s;
    q->sig = _mm256_cmpgt_epi32(e, _mm256_setzero_si256());
    q->rho = (OPJ_UINT32)_mm256_movemask_ps(_mm256_castsi256_ps(q->sig));

    e_max = _mm256_max_epi32(e, _mm256_shuffle_epi32(e, 0x4E));
    e_max = _mm256_max_epi32(e_max, _mm256_shuffle_epi32(e_max, 0xB1));

    k = _mm256_and_si256(k, opj_ht_enc_2x128(opj_ht_enc_multi[q->rho & 15],
                         opj_ht_enc_multi[q->rho >> 4]));
    k = _mm256_max_epi32(k, _mm256_set1_epi32(1));
    q->Uq = _mm256_max_epi32(e_max, k);
    q->uq = _mm256_sub_epi32(q->Uq, k);
    eps = _mm256_and_si256(_mm256_cmpeq_epi32(e, e_max),
                           _mm256_cmpgt_epi32(e_max, k));
    q->eps = (OPJ_UINT32)_mm256_movemask_ps(_mm256_castsi256_ps(eps));
}

/** Makes the MagSgn bits of the samples of two quads and joins those of the
    first two, and of the last two, samples of each quad.
    @param q    the quads
    @param ek0  e_k pattern of the quad in the low lane
    @param ek1  e_k pattern of the quad in the high lane
    @param len  numbers of bits, 64-bit lanes
    @return the bits, 64-bit lanes */
static INLINE __m256i opj_ht_enc_magsgn(const opj_ht_enc_quads_t* q,
                                        OPJ_UINT32 ek0, OPJ_UINT32 ek1,
                                        __m256i* len)
{
    const __m256i one = _mm256_set1_epi32(1);
    const __m256i low = _mm256_set1_epi64x(0xFFFFFFFF);
    __m256i m, v, m0;

    m = _mm256_add_epi32(q->Uq, opj_ht_enc_2x128(opj_ht_enc_lanes[ek0],
                         opj_ht_enc_lanes[ek1]));
    m = _mm256_and_si256(m, q->sig);
    v = _mm256_and_si256(q->s, _mm256_sub_epi32(_mm256_sllv_epi32(one, m),
                         one));
    m0 = _mm256_and_si256(m, low);
    *len = _mm256_add_epi64(m0, _mm256_srli_epi64(m, 32));
    return _mm256_or_si256(_mm256_and_si256(v, low),
                           _mm256_sllv_epi64(_mm256_srli_epi64(v, 32), m0));
}

/** Codes one row of quads.
    @param ws        workspace
    @param top       top samples of the quads
    @param bottom    bottom samples of the quads, or NULL
    @param width     number of columns
    @param initial   1 for the initial row of quads, else 0
    @param narrow    1 if no exponent bound exceeds 14, else 0
    @param prev      exponents of the bottom samples of the previous row,
                     followed by at least 2 zeros after the end of the row
                     rounded up to 8 samples, and preceded by one
    @param cur       receives the exponents of this row, rounded up to 8
    @param ms        MagSgn string
    @param vlc       VLC string
    @param mel       MEL symbols
*/
static OPJ_HT_FORCE_INLINE void opj_ht_enc_quad_row(
    const opj_ht_enc_simd_ws_t* ws,
    const OPJ_UINT32* top, const OPJ_UINT32* bottom, OPJ_UINT32 width,
    int initial, int narrow, const OPJ_INT32* prev, OPJ_INT32* cur,
    opj_ht_enc_bits_t* ms, opj_ht_enc_bits_t* vlc, opj_ht_enc_bits_t* mel)
{
    const OPJ_UINT16* const vlc_tbl = ws->vlc_tbl[initial ? 0 : 1];
    const OPJ_UINT32* const uvlc = ws->uvlc_pair[initial ? 0 : 1];
    const OPJ_UINT32* const left = opj_ht_enc_left[initial ? 0 : 1];
    const __m256i zero = _mm256_setzero_si256();
    const __m256i one = _mm256_set1_epi32(1);
    const __m256i mag = _mm256_set1_epi32(0x7FFFFFFF);
    OPJ_UINT32 cq = 0; /* context of the next quad, from the quad before */
    OPJ_UINT32 x;

    for (x = 0; x < width; x += 8) {
        __m256i a, b, sa, sb, ea, eb, k;
        __m256i code02, code13, len02, len13, cA, cB, lA, lB;
        opj_ht_enc_quads_t q02, q13;
        OPJ_UINT32 c0, c1, c2, c3, t0, t1, t2, t3, z0, z1, z2, z3;
        OPJ_UINT32 rho0, rho1, rho2, rho3, u01, u23, l, n, ev;
        OPJ_UINT64 v;

        /* samples */
        if (x + 8 <= width) {
            a = _mm256_loadu_si256((const __m256i*)(top + x));
            b = bottom ? _mm256_loadu_si256((const __m256i*)(bottom + x))
                : zero;
        } else {
            OPJ_UINT32 tmp[16];
            memset(tmp, 0, sizeof(tmp));
            memcpy(tmp, top + x, (width - x) * sizeof(OPJ_UINT32));
            if (bottom) {
                memcpy(tmp + 8, bottom + x, (width - x) * sizeof(OPJ_UINT32));
            }
            a = _mm256_loadu_si256((const __m256i*)tmp);
            b = _mm256_loadu_si256((const __m256i*)(tmp + 8));
        }

        /* MagSgn values, garbage where a sample is 0, and exponents */
        sa = _mm256_srli_epi32(a, 31);
        sb = _mm256_srli_epi32(b, 31);
        a = _mm256_and_si256(a, mag);
        b = _mm256_and_si256(b, mag);
        ea = opj_ht_enc_exponent(a);
        eb = opj_ht_enc_exponent(b);
        a = _mm256_sub_epi32(a, one);
        b = _mm256_sub_epi32(b, one);
        sa = _mm256_add_epi32(sa, _mm256_add_epi32(a, a));
        sb = _mm256_add_epi32(sb, _mm256_add_epi32(b, b));

        /* from the quads above: with e the exponents of their bottom
         * samples, kappa is max(e[x - 1], ..., e[x + 2]) - 1 for the quad at
         * columns x and x + 1, and its context has bit 0 if e[x - 1] or
         * e[x] is not 0 and bit 2 if e[x + 1] or e[x + 2] is not 0 */
        if (initial) {
            k = one;
            c0 = c1 = c2 = c3 = 0;
        } else {
            const __m256i l_e = _mm256_max_epi32(
                                    _mm256_loadu_si256((const __m256i*)(prev + x)),
                                    _mm256_loadu_si256((const __m256i*)(prev + x - 1)));
            const __m256i r_e = _mm256_max_epi32(
                                    _mm256_loadu_si256((const __m256i*)(prev + x + 1)),
                                    _mm256_loadu_si256((const __m256i*)(prev + x + 2)));
            const OPJ_UINT32 l_s = (OPJ_UINT32)_mm256_movemask_ps(
                                       _mm256_castsi256_ps(_mm256_cmpgt_epi32(l_e, zero)));
            const OPJ_UINT32 r_s = (OPJ_UINT32)_mm256_movemask_ps(
                                       _mm256_castsi256_ps(_mm256_cmpgt_epi32(r_e, zero)));
            k = _mm256_max_epi32(l_e, r_e);
            k = _mm256_max_epi32(_mm256_sub_epi32(k, one), one);
            /* the contexts, shifted by 8 */
            c0 = (l_s & 1) << 8 | (r_s & 1) << 10;
            c1 = (l_s & 4) << 6 | (r_s & 4) << 8;
            c2 = (l_s & 16) << 4 | (r_s & 16) << 6;
            c3 = (l_s & 64) << 2 | (r_s & 64) << 4;
        }
        _mm256_storeu_si256((__m256i*)(cur + x), eb);

        opj_ht_enc_examine(&q02, _mm256_unpacklo_epi32(ea, eb),
                           _mm256_unpacklo_epi32(sa, sb),
                           _mm256_shuffle_epi32(k, 0x00));
        opj_ht_enc_examine(&q13, _mm256_unpackhi_epi32(ea, eb),
                           _mm256_unpackhi_epi32(sa, sb),
                           _mm256_shuffle_epi32(k, 0xAA));

        /* contexts and VLC codewords */
        rho0 = q02.rho & 15;
        rho2 = q02.rho >> 4;
        rho1 = q13.rho & 15;
        rho3 = q13.rho >> 4;
        c0 |= cq;
        c1 |= left[rho0];
        c2 |= left[rho1];
        c3 |= left[rho2];
        cq = left[rho3];
        t0 = vlc_tbl[c0 + (rho0 << 4) + (q02.eps & 15)];
        t1 = vlc_tbl[c1 + (rho1 << 4) + (q13.eps & 15)];
        t2 = vlc_tbl[c2 + (rho2 << 4) + (q02.eps >> 4)];
        t3 = vlc_tbl[c3 + (rho3 << 4) + (q13.eps >> 4)];
        z0 = c0 == 0;
        z1 = c1 == 0;
        z2 = c2 == 0;
        z3 = c3 == 0;
        if (x + 7 > width) { /* fewer than 4 quads */
            t3 = z3 = 0;
            if (x + 5 > width) {
                t2 = z2 = 0;
            }
            if (x + 3 > width) {
                t1 = z1 = 0;
            }
        }

        /* (u_q0 << 5) + u_q1 of both pairs of quads */
        k = _mm256_blend_epi32(q02.uq, q13.uq, 0xAA);
        k = _mm256_or_si256(_mm256_slli_epi64(k, 5), _mm256_srli_epi64(k, 32));
        u01 = (OPJ_UINT32)_mm_cvtsi128_si32(_mm256_castsi256_si128(k)) & 1023;
        u23 = (OPJ_UINT32)_mm_cvtsi128_si32(_mm256_extracti128_si256(k, 1))
              & 1023;

        /* MEL: whether a quad is significant, if its context is 0; and in the
         * initial row, whether u_q > 2 in both quads of a pair, if they are
         * both above 0 */
        ev = (OPJ_UINT32)(rho0 != 0) & z0;
        n = z0;
        ev |= ((OPJ_UINT32)(rho1 != 0) & z1) << n;
        n += z1;
        if (initial) {
            const OPJ_UINT32 ua = u01 >> 5, ub = u01 & 31;
            const OPJ_UINT32 p = (OPJ_UINT32)((ua != 0) & (ub != 0));
            ev |= (p & (OPJ_UINT32)((ua > 2) & (ub > 2))) << n;
            n += p;
        }
        ev |= ((OPJ_UINT32)(rho2 != 0) & z2) << n;
        n += z2;
        ev |= ((OPJ_UINT32)(rho3 != 0) & z3) << n;
        n += z3;
        if (initial) {
            const OPJ_UINT32 ua = u23 >> 5, ub = u23 & 31;
            const OPJ_UINT32 p = (OPJ_UINT32)((ua != 0) & (ub != 0));
            ev |= (p & (OPJ_UINT32)((ua > 2) & (ub > 2))) << n;
            n += p;
        }
        opj_ht_enc_put(mel, ev, n);

        /* VLC: the codewords of a pair of quads, then their u_q */
        l = (t0 >> 4) & 7;
        v = (OPJ_UINT64)(t0 >> 8) | (OPJ_UINT64)(t1 >> 8) << l;
        l += (t1 >> 4) & 7;
        v |= (OPJ_UINT64)(uvlc[u01] & 0xFFFF) << l;
        opj_ht_enc_put(vlc, v, l + (uvlc[u01] >> 16));
        l = (t2 >> 4) & 7;
        v = (OPJ_UINT64)(t2 >> 8) | (OPJ_UINT64)(t3 >> 8) << l;
        l += (t3 >> 4) & 7;
        v |= (OPJ_UINT64)(uvlc[u23] & 0xFFFF) << l;
        opj_ht_enc_put(vlc, v, l + (uvlc[u23] >> 16));

        /* MagSgn */
        code02 = opj_ht_enc_magsgn(&q02, t0 & 15, t2 & 15, &len02);
        code13 = opj_ht_enc_magsgn(&q13, t1 & 15, t3 & 15, &len13);
        cA = _mm256_unpacklo_epi64(code02, code13); /* first halves of quads */
        cB = _mm256_unpackhi_epi64(code02, code13); /* second halves */
        lA = _mm256_unpacklo_epi64(len02, len13);
        lB = _mm256_unpackhi_epi64(len02, len13);
        if (narrow) {
            OPJ_UINT64 code[4];
            OPJ_UINT64 len[4];
            cA = _mm256_or_si256(cA, _mm256_sllv_epi64(cB, lA));
            lA = _mm256_add_epi64(lA, lB);
            _mm256_storeu_si256((__m256i*)code, cA);
            _mm256_storeu_si256((__m256i*)len, lA);
            opj_ht_enc_put(ms, code[0], (OPJ_UINT32)len[0]);
            opj_ht_enc_put(ms, code[1], (OPJ_UINT32)len[1]);
            opj_ht_enc_put(ms, code[2], (OPJ_UINT32)len[2]);
            opj_ht_enc_put(ms, code[3], (OPJ_UINT32)len[3]);
        } else {
            OPJ_UINT64 code[8];
            OPJ_UINT64 len[8];
            int i;
            _mm256_storeu_si256((__m256i*)code, cA);
            _mm256_storeu_si256((__m256i*)(code + 4), cB);
            _mm256_storeu_si256((__m256i*)len, lA);
            _mm256_storeu_si256((__m256i*)(len + 4), lB);
            for (i = 0; i < 4; ++i) {
                opj_ht_enc_put(ms, code[i], (OPJ_UINT32)len[i]);
                opj_ht_enc_put(ms, code[i + 4], (OPJ_UINT32)len[i + 4]);
            }
        }
    }
}

void opj_ht_enc_cblk_avx2(opj_ht_enc_simd_ws_t* ws, const OPJ_UINT32* buf,
                          OPJ_UINT32 width, OPJ_UINT32 height,
                          OPJ_UINT32 e_bits)
{
    opj_ht_enc_bits_t ms, vlc, mel;
    const size_t e_size = (8 + ((width + 7U) & ~7U) + 8) * sizeof(OPJ_INT32);
    OPJ_INT32* prev = ws->e[0] + 8;
    OPJ_INT32* cur = ws->e[1] + 8;
    OPJ_UINT32 y;

    assert(width <= 1024 && height <= 1024 && width * height <= 4096);
    assert(e_bits <= OPJ_HT_ENC_SIMD_MAX_E);

    memset(ws->e[0], 0, e_size);
    memset(ws->e[1], 0, e_size);
    ms.ptr = ws->ms;
    mel.ptr = ws->mel;
    ms.acc = mel.acc = 0;
    ms.n = mel.n = 0;
    /* the first 4 bits of the VLC bitstream are ones */
    vlc.ptr = ws->vlc;
    vlc.acc = 0xF;
    vlc.n = 4;

    for (y = 0; y < height; y += 2) {
        const OPJ_UINT32* top = buf + (OPJ_SIZE_T)y * width;
        const OPJ_UINT32* bottom = y + 1 < height ? top + width : NULL;
        OPJ_INT32* tmp;
        if (e_bits <= 14) {
            if (y == 0) {
                opj_ht_enc_quad_row(ws, top, bottom, width, 1, 1, prev, cur,
                                    &ms, &vlc, &mel);
            } else {
                opj_ht_enc_quad_row(ws, top, bottom, width, 0, 1, prev, cur,
                                    &ms, &vlc, &mel);
            }
        } else {
            if (y == 0) {
                opj_ht_enc_quad_row(ws, top, bottom, width, 1, 0, prev, cur,
                                    &ms, &vlc, &mel);
            } else {
                opj_ht_enc_quad_row(ws, top, bottom, width, 0, 0, prev, cur,
                                    &ms, &vlc, &mel);
            }
        }
        tmp = prev;
        prev = cur;
        cur = tmp;
    }

    ws->ms_bits = (OPJ_UINT32)(ms.ptr - ws->ms) * 8U + ms.n;
    ws->vlc_bits = (OPJ_UINT32)(vlc.ptr - ws->vlc) * 8U + vlc.n;
    ws->mel_bits = (OPJ_UINT32)(mel.ptr - ws->mel) * 8U + mel.n;
}

/** Bitwise OR of the lanes of a vector */
static INLINE OPJ_UINT32 opj_ht_enc_or_lanes(__m256i v)
{
    __m128i w = _mm_or_si128(_mm256_castsi256_si128(v),
                             _mm256_extracti128_si256(v, 1));
    w = _mm_or_si128(w, _mm_shuffle_epi32(w, 0x4E));
    w = _mm_or_si128(w, _mm_shuffle_epi32(w, 0xB1));
    return (OPJ_UINT32)_mm_cvtsi128_si32(w);
}

/** Loads n < 8 samples, followed by zeros */
static INLINE __m256i opj_ht_enc_load_partial(const void* src, OPJ_UINT32 n)
{
    OPJ_INT32 tmp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    memcpy(tmp, src, n * sizeof(OPJ_INT32));
    return _mm256_loadu_si256((const __m256i*)tmp);
}

static INLINE void opj_ht_enc_store_partial(void* dst, __m256i v,
        OPJ_UINT32 n)
{
    OPJ_INT32 tmp[8];
    _mm256_storeu_si256((__m256i*)tmp, v);
    memcpy(dst, tmp, n * sizeof(OPJ_INT32));
}

OPJ_UINT32 opj_ht_enc_load_rev_avx2(OPJ_UINT32* dst, const OPJ_INT32* src,
                                    OPJ_SIZE_T stride, OPJ_UINT32 width,
                                    OPJ_UINT32 height)
{
    const __m256i sign = _mm256_set1_epi32((int)0x80000000U);
    __m256i all = _mm256_setzero_si256();
    OPJ_UINT32 i, j;

    for (j = 0; j < height; ++j) {
        __m256i v, m;
        for (i = 0; i + 8 <= width; i += 8) {
            v = _mm256_loadu_si256((const __m256i*)(src + i));
            m = _mm256_abs_epi32(v);
            all = _mm256_or_si256(all, m);
            _mm256_storeu_si256((__m256i*)(dst + i),
                                _mm256_or_si256(m, _mm256_and_si256(v, sign)));
        }
        if (i < width) {
            v = opj_ht_enc_load_partial(src + i, width - i);
            m = _mm256_abs_epi32(v);
            all = _mm256_or_si256(all, m);
            opj_ht_enc_store_partial(dst + i, _mm256_or_si256(m,
                                     _mm256_and_si256(v, sign)), width - i);
        }
        src += stride;
        dst += width;
    }
    return opj_ht_enc_or_lanes(all);
}

OPJ_UINT32 opj_ht_enc_load_irrev_avx2(OPJ_UINT32* dst,
                                      const OPJ_FLOAT32* src,
                                      OPJ_SIZE_T stride, OPJ_UINT32 width,
                                      OPJ_UINT32 height,
                                      OPJ_FLOAT32 scale,
                                      OPJ_UINT32 fracbits, OPJ_BOOL* ok)
{
    const __m256i sign = _mm256_set1_epi32((int)0x80000000U);
    const __m256 factor = _mm256_set1_ps(scale);
    const __m128i shift = _mm_cvtsi32_si128((int)fracbits);
    __m256i all = _mm256_setzero_si256();
    OPJ_UINT32 i, j, max_mag;

    for (j = 0; j < height; ++j) {
        for (i = 0; i < width; i += 8) {
            const OPJ_BOOL full = i + 8 <= width;
            const __m256 f = full ? _mm256_loadu_ps(src + i)
                             : _mm256_castsi256_ps(
                                 opj_ht_enc_load_partial(src + i, width - i));
            /* rounds to the nearest integer; a value that does not fit
             * gives -2^31 */
            const __m256i q = _mm256_cvtps_epi32(_mm256_mul_ps(f, factor));
            const __m256i m = _mm256_srl_epi32(_mm256_abs_epi32(q), shift);
            /* the sign bit is that of q, also when the magnitude is 0 */
            const __m256i r = _mm256_or_si256(m, _mm256_and_si256(q, sign));
            all = _mm256_or_si256(all, m);
            if (full) {
                _mm256_storeu_si256((__m256i*)(dst + i), r);
            } else {
                opj_ht_enc_store_partial(dst + i, r, width - i);
            }
        }
        src += stride;
        dst += width;
    }
    max_mag = opj_ht_enc_or_lanes(all);
    *ok = (max_mag >> (31U - fracbits)) == 0;
    return max_mag;
}
