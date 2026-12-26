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

/* Compares the HT block encoder that is chosen at run time with the portable
 * one, on random code-blocks: both must write the same bytes.
 *
 *   test_ht_enc [number of code-blocks] [seed]
 */

#include "opj_includes.h"

static OPJ_UINT64 rng_state = 88172645463325252ULL;

/* xorshift64: the C library's rand() differs between platforms */
static OPJ_UINT32 rnd(void)
{
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return (OPJ_UINT32)(rng_state >> 11);
}

static OPJ_UINT32 rndn(OPJ_UINT32 n)
{
    return n ? rnd() % n : 0;
}

/* Fills n samples in sign-magnitude form, of a kind chosen at random, with
 * magnitudes below 2^bits */
static void fill(OPJ_UINT32* p, OPJ_UINT32 w, OPJ_UINT32 h, OPJ_UINT32 bits)
{
    const OPJ_UINT32 kind = rndn(6);
    const OPJ_UINT32 density = 1 + rndn(100); /* % of nonzero samples */
    const OPJ_UINT32 mask = (1U << bits) - 1U;
    OPJ_UINT32 i;

    for (i = 0; i < w * h; ++i) {
        OPJ_UINT32 mag;
        switch (kind) {
        case 0: /* uniform */
            mag = rnd() & mask;
            break;
        case 1: /* uniform exponent */
            mag = rnd() & ((1U << rndn(bits + 1)) - 1U);
            break;
        case 2: /* long runs of 1s, for the stuffing of the MagSgn bitstream */
            mag = mask;
            break;
        case 3: /* powers of 2, and their neighbours */
            mag = (1U << rndn(bits)) + rndn(3) - 1U;
            mag = mag > mask ? mask : mag;
            break;
        case 4: /* a few large samples among small ones */
            mag = rndn(50) ? rndn(3) : rnd() & mask;
            break;
        default: /* halves of the block with different ranges */
            mag = rnd() & (i % w < w / 2 ? mask : mask >> (bits / 2));
            break;
        }
        if (rndn(100) >= density) {
            mag = 0;
        }
        mag &= mask;
        /* a 0 may have a sign: a quantised small negative sample does */
        p[i] = mag | (kind == 2 || rndn(2) ? 0x80000000U : 0U);
    }
}

int main(int argc, char** argv)
{
    const long iters = argc > 1 ? atol(argv[1]) : 20000;
    long it, failures = 0, coded = 0;
    size_t bytes = 0;
    opj_t1_t *t1_scalar = opj_t1_create(OPJ_TRUE);
    opj_t1_t *t1_default = opj_t1_create(OPJ_TRUE);
    OPJ_INT32 *plane = (OPJ_INT32*)opj_malloc(4096 * 2 * sizeof(OPJ_INT32));
    opj_tcd_cblk_enc_t cblk[2];
    opj_tcd_pass_t passes[2];

    if (!t1_scalar || !t1_default || !plane) {
        return 1;
    }
    if (argc > 2) {
        rng_state ^= (OPJ_UINT64)atol(argv[2]) * 0x9E3779B97F4A7C15ULL;
    }
    t1_scalar->ht_enc_impl = OPJ_HT_ENC_IMPL_SCALAR;
    t1_scalar->data = (OPJ_INT32*)opj_aligned_malloc(4096 * sizeof(OPJ_INT32));
    t1_default->data = (OPJ_INT32*)opj_aligned_malloc(4096 * sizeof(OPJ_INT32));
    if (!t1_scalar->data || !t1_default->data) {
        return 1;
    }
    memset(cblk, 0, sizeof(cblk));

    for (it = 0; it < iters; ++it) {
        OPJ_UINT32 i, j, w, h, stride, max_mag = 0, max_mag2 = 0;
        OPJ_BOOL r0, r1;
        OPJ_UINT32* d = (OPJ_UINT32*)t1_scalar->data;

        /* a legal code-block geometry: w <= 2^a, h <= 2^b, a + b <= 12 */
        do {
            OPJ_UINT32 a = rndn(11), b = rndn(11);
            if (a + b > 12) {
                continue;
            }
            w = rndn(2) ? 1U << a : 1 + rndn(1U << a);
            h = rndn(2) ? 1U << b : 1 + rndn(1U << b);
            break;
        } while (1);
        fill(d, w, h, 1 + rndn(30));
        for (i = 0; i < w * h; ++i) {
            max_mag |= d[i] & 0x7FFFFFFFU;
        }

        /* the same samples as two's complement integers, in a tile */
        stride = w + rndn(4096 / h);
        for (j = 0; j < h; ++j) {
            for (i = 0; i < w; ++i) {
                const OPJ_UINT32 v = d[j * w + i];
                const OPJ_INT32 mag = (OPJ_INT32)(v & 0x7FFFFFFFU);
                plane[j * stride + i] = v >> 31 ? -mag : mag;
            }
        }
        t1_scalar->w = t1_default->w = w;
        t1_scalar->h = t1_default->h = h;
        if (opj_t1_ht_load_rev(t1_default, plane, stride, &max_mag2)) {
            for (i = 0; i < w * h; ++i) {
                const OPJ_UINT32 v = d[i] == 0x80000000U ? 0 : d[i];
                if ((OPJ_UINT32)t1_default->data[i] != v) {
                    break;
                }
            }
            if (i < w * h || max_mag2 != max_mag) {
                fprintf(stderr, "block %ld: loading %u x %u samples differs\n",
                        it, w, h);
                ++failures;
            }
        }
        memcpy(t1_default->data, d, (size_t)w * h * sizeof(OPJ_INT32));
        if (max_mag == 0) {
            continue;
        }

        cblk[0].passes = passes;
        cblk[1].passes = passes + 1;
        memset(passes, 0, sizeof(passes));
        r0 = opj_t1_ht_encode_cblk(t1_scalar, &cblk[0], max_mag);
        r1 = opj_t1_ht_encode_cblk(t1_default, &cblk[1], max_mag);
        if (r0 != r1) {
            fprintf(stderr, "block %ld: return values differ (%d and %d)\n",
                    it, r0, r1);
            ++failures;
        } else if (r0) {
            ++coded;
            bytes += passes[0].len;
            if (passes[0].len != passes[1].len
                    || memcmp(cblk[0].data, cblk[1].data, passes[0].len) != 0) {
                fprintf(stderr, "block %ld: %u x %u samples, max. magnitude "
                        "%u: %u and %u bytes, or other bytes\n", it, w, h,
                        max_mag, passes[0].len, passes[1].len);
                ++failures;
            }
        }
        if (failures > 20) {
            break;
        }
    }

    printf("%ld code-blocks, %ld coded (%lu bytes), %ld failures; default "
           "implementation %u\n", it, coded, (unsigned long)bytes, failures,
           t1_default->ht_enc_impl);
    for (it = 0; it < 2; ++it) {
        if (cblk[it].data) {
            opj_free(cblk[it].data - 1);
        }
    }
    opj_free(plane);
    opj_t1_destroy(t1_scalar);
    opj_t1_destroy(t1_default);
    return failures ? 1 : 0;
}
