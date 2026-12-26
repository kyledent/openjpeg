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


/* Compares the wavelet transforms that are chosen at run time with those of
 * dwt.c, on tiles of random sizes, positions and numbers of resolutions: both
 * must give the same samples, bit for bit. The same for the level shift that
 * ends the decoding, on rows of random values. The 5/3 transforms must also give
 * the samples back.
 *
 *   test_dwt [number of tiles] [seed]
 */

#include "opj_includes.h"
#include "opj_cpu.h"

/* values after the tile, that nothing may change */
#define GUARD 64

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

/* A length: often short, and often next to a multiple of 32 */
static OPJ_INT32 rnd_len(void)
{
    switch (rndn(4)) {
    case 0:
        return 1 + (OPJ_INT32)rndn(80);
    case 1:
        return 32 * (1 + (OPJ_INT32)rndn(12)) - 2 + (OPJ_INT32)rndn(5);
    default:
        return 1 + (OPJ_INT32)rndn(500);
    }
}

static void fill(OPJ_INT32* p, size_t n, OPJ_BOOL real)
{
    const OPJ_UINT32 bits = 1 + rndn(24);
    const OPJ_INT32 half = (OPJ_INT32)1 << (bits - 1);
    size_t i;
    for (i = 0; i < n; i++) {
        OPJ_INT32 v = (OPJ_INT32)(rnd() & (((OPJ_UINT32)1 << bits) - 1)) - half;
        if (real) {
            const OPJ_FLOAT32 f = (OPJ_FLOAT32)v * 0.37f;
            memcpy(&p[i], &f, sizeof(f));
        } else {
            p[i] = v;
        }
    }
}

/* Number of samples that differ */
static size_t count_differences(const OPJ_INT32* a, const OPJ_INT32* b,
                                size_t n, OPJ_BOOL real)
{
    size_t i, bad = 0;
    (void)real;
#ifdef __FMA__
    /* The compiler may use fused multiply-add in dwt.c, which rounds
     * differently: compare the values */
    if (real) {
        OPJ_FLOAT32 max = 0;
        for (i = 0; i < n; i++) {
            OPJ_FLOAT32 f;
            memcpy(&f, &a[i], sizeof(f));
            f = f < 0 ? -f : f;
            max = f > max ? f : max;
        }
        for (i = 0; i < n; i++) {
            OPJ_FLOAT32 f, g;
            memcpy(&f, &a[i], sizeof(f));
            memcpy(&g, &b[i], sizeof(g));
            f = f < g ? g - f : f - g;
            bad += !(f <= max * 1e-5f);
        }
        return bad;
    }
#endif
    for (i = 0; i < n; i++) {
        bad += a[i] != b[i];
    }
    return bad;
}

/* Level shift of random rows, some with values that do not fit in 32 bits */
static int test_level_shift(void)
{
    const OPJ_UINT32 width = 1 + rndn(100), height = 1 + rndn(4);
    const OPJ_UINT32 stride = rndn(5);
    const OPJ_UINT32 n = (width + stride) * height;
    const OPJ_UINT32 real = rndn(2), prec = 1 + rndn(31), wild = rndn(3) == 0;
    const OPJ_BOOL sgnd = (OPJ_BOOL)rndn(2);
    const OPJ_INT32 shift = sgnd ? 0 : (OPJ_INT32)1 << (prec - 1);
    const OPJ_INT32 max = (OPJ_INT32)(((OPJ_UINT32)1 << (sgnd ? prec - 1 : prec)) - 1);
    const OPJ_INT32 min = sgnd ? -max - 1 : 0;
    OPJ_INT32 a[520 + GUARD], b[520 + GUARD];
    OPJ_UINT32 i;

    for (i = 0; i < 520 + GUARD; i++) {
        /* (sums of integers have to fit, or their result is not defined) */
        const OPJ_INT32 v = (OPJ_INT32)(rnd() << 1) >> (1 + rndn(prec > 29 ? 20 : 30));
        a[i] = v;
        if (real) {
            OPJ_FLOAT32 f = (OPJ_FLOAT32)v * 0.25f;
            if (wild && rndn(8) == 0) {
                static const OPJ_FLOAT32 values[6] = {
                    2147483648.0f, -2147483648.0f, 4.0e9f, -4.0e9f, 1.5e30f,
                    1073741824.0f
                };
                f = values[rndn(6)];
            } else if (rndn(4) == 0) {
                f = (OPJ_FLOAT32)(v >> 20) + 0.5f;
            }
            memcpy(&a[i], &f, sizeof(f));
        } else if (v > INT_MAX - shift) {
            a[i] = v - shift;
        }
    }
    memcpy(b, a, sizeof(a));
    opj_tcd_dc_level_shift_decode_rows(a, width, height, stride, 1 - real, shift,
                                       min, max, OPJ_FALSE);
    opj_tcd_dc_level_shift_decode_rows(b, width, height, stride, 1 - real, shift,
                                       min, max, OPJ_TRUE);
    if (memcmp(a, b, sizeof(a))) {
        for (i = 0; a[i] == b[i]; i++) {
        }
        printf("level shift: %u x %u, stride %u, %s, %u bits, shift %d: sample %u "
               "of %u: %d, not %d\n", width, height, stride,
               real ? "irreversible" : "reversible", prec, shift, i, n, b[i], a[i]);
        return 1;
    }
    return 0;
}

int main(int argc, char** argv)
{
    static const char* const names[4] = {
        "forward 5/3", "inverse 5/3", "forward 9/7", "inverse 9/7"
    };
    const int count = argc > 1 ? atoi(argv[1]) : 2000;
    opj_thread_pool_t* pools[2];
    size_t samples = 0;
    int failures = 0, n;

    if (argc > 2) {
        rng_state += (OPJ_UINT64)strtoul(argv[2], NULL, 10) * 0x9E3779B97F4A7C15ULL;
    }
    if (!opj_cpu_has_avx2()) {
        printf("no run-time chosen code for this CPU or build: nothing to compare\n");
        return 0;
    }
    pools[0] = opj_thread_pool_create(0);
    pools[1] = opj_thread_pool_create(3);
    if (!pools[0] || !pools[1]) {
        return 1;
    }

    for (n = 0; n < count; n++) {
        const OPJ_INT32 x0 = rndn(2) ? (OPJ_INT32)rndn(200) : 0;
        const OPJ_INT32 y0 = rndn(2) ? (OPJ_INT32)rndn(200) : 0;
        const OPJ_INT32 w = rnd_len(), h = rnd_len();
        const size_t size = (size_t)w * (size_t)h;
        const OPJ_UINT32 numres = 1 + rndn(7);
        const OPJ_UINT32 pool = rndn(4) == 0;
        opj_tcd_resolution_t res[8];
        opj_tcd_tilecomp_t tilec;
        opj_tcd_t tcd;
        OPJ_INT32 *in, *out[2];
        OPJ_UINT32 r;
        int kind, i;

        memset(res, 0, sizeof(res));
        memset(&tilec, 0, sizeof(tilec));
        memset(&tcd, 0, sizeof(tcd));
        tilec.x0 = x0;
        tilec.y0 = y0;
        tilec.x1 = x0 + w;
        tilec.y1 = y0 + h;
        tilec.numresolutions = numres;
        tilec.minimum_num_resolutions = numres;
        tilec.resolutions = res;
        for (r = 0; r < numres; r++) {
            const OPJ_INT32 level = (OPJ_INT32)(numres - 1 - r);
            res[r].x0 = opj_int_ceildivpow2(tilec.x0, level);
            res[r].y0 = opj_int_ceildivpow2(tilec.y0, level);
            res[r].x1 = opj_int_ceildivpow2(tilec.x1, level);
            res[r].y1 = opj_int_ceildivpow2(tilec.y1, level);
        }
        tcd.whole_tile_decoding = OPJ_TRUE;
        tcd.thread_pool = pools[pool];

        in = (OPJ_INT32*)opj_malloc((size + GUARD) * sizeof(OPJ_INT32));
        out[0] = (OPJ_INT32*)opj_malloc((size + GUARD) * sizeof(OPJ_INT32));
        out[1] = (OPJ_INT32*)opj_malloc((size + GUARD) * sizeof(OPJ_INT32));
        if (!in || !out[0] || !out[1]) {
            return 1;
        }
        for (kind = 0; kind < 4; kind++) {
            size_t bad;
            OPJ_BOOL ok = OPJ_TRUE;
            fill(in, size + GUARD, kind >= 2);
            for (i = 0; i < 2; i++) {
                memcpy(out[i], in, (size + GUARD) * sizeof(OPJ_INT32));
                tilec.data = out[i];
                tcd.use_avx2 = i;
                switch (kind) {
                case 0:
                    ok &= opj_dwt_encode(&tcd, &tilec);
                    break;
                case 1:
                    ok &= opj_dwt_decode(&tcd, &tilec, numres);
                    break;
                case 2:
                    ok &= opj_dwt_encode_real(&tcd, &tilec);
                    break;
                default:
                    ok &= opj_dwt_decode_real(&tcd, &tilec, numres);
                    break;
                }
            }
            bad = count_differences(out[0], out[1], size, kind >= 2);
            if (kind == 0) {
                for (i = 0; i < 2; i++) {
                    tilec.data = out[i];
                    tcd.use_avx2 = i;
                    ok &= opj_dwt_decode(&tcd, &tilec, numres);
                    if (memcmp(out[i], in, size * sizeof(OPJ_INT32))) {
                        printf("tile %d: no round trip (%s functions)\n", n,
                               i ? "default" : "portable");
                        ok = OPJ_FALSE;
                    }
                }
            }
            if (memcmp(out[1] + size, in + size, GUARD * sizeof(OPJ_INT32))) {
                printf("tile %d, %s: wrote past the end\n", n, names[kind]);
                ok = OPJ_FALSE;
            }
            if (bad || !ok) {
                failures++;
                if (failures <= 20) {
                    printf("tile %d, %s: %d x %d at (%d, %d), %u resolutions, "
                           "%u threads: %lu of %lu samples differ\n", n, names[kind],
                           w, h, x0, y0, numres, pool * 3, (unsigned long)bad,
                           (unsigned long)size);
                }
            }
            samples += size;
        }
        opj_free(in);
        opj_free(out[0]);
        opj_free(out[1]);
        for (i = 0; i < 20; i++) {
            failures += test_level_shift();
        }
    }
    opj_thread_pool_destroy(pools[0]);
    opj_thread_pool_destroy(pools[1]);
    printf("%d tiles, 4 transforms and 20 level shifts each, %.1f million samples: %d failures\n", count,
           (double)samples * 1e-6, failures);
    return failures ? 1 : 0;
}
