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

#include "opj_includes.h"
#include "opj_cpu.h"

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#endif

OPJ_BOOL opj_cpu_has_avx2(void)
{
    const char* env = getenv("OPJ_CPU");
    if (env != NULL && strcmp(env, "baseline") == 0) {
        return OPJ_FALSE;
    }
    {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
        int regs[4];
        __cpuid(regs, 0);
        if (regs[0] < 7) {
            return OPJ_FALSE;
        }
        __cpuid(regs, 1);
        /* OSXSAVE (bit 27) and AVX (bit 28) */
        if ((regs[2] & (1 << 27)) == 0 || (regs[2] & (1 << 28)) == 0) {
            return OPJ_FALSE;
        }
        /* the operating system saves the XMM and YMM registers */
        if ((_xgetbv(0) & 6) != 6) {
            return OPJ_FALSE;
        }
        __cpuidex(regs, 7, 0);
        return (regs[1] & (1 << 5)) != 0 ? OPJ_TRUE : OPJ_FALSE; /* AVX2 */
#elif defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
        /* also checks that the operating system saves the YMM registers */
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") ? OPJ_TRUE : OPJ_FALSE;
#else
        return OPJ_FALSE;
#endif
    }
}
