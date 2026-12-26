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
// File: ht_enc_simd.h
//***************************************************************************/

#ifndef OPJ_HT_ENC_SIMD_H
#define OPJ_HT_ENC_SIMD_H

/** @file ht_enc_simd.h
 *  @brief Interface between the HT block encoder front end (ht_enc.c) and
 *         its SIMD back ends (ht_enc_avx2.c)

A back end does the parallel part of the block coder: it finds the
significance patterns, exponents, contexts and codewords of all quads, and
writes the three HT bitstreams as plain strings of bits, without any
stuffing and unterminated. The front end does the serial part, in portable
C: MEL run-length coding, bit-stuffing, termination and merging.
The coded code-block is bit-exactly that of the scalar encoder.

All strings are written LSB first: bit i is bit i % 8 of byte i / 8.
*/

/** Largest exponent bound (bits of 2 mu - 1) that the back ends handle;
    code-blocks with larger samples are coded by the scalar encoder */
#define OPJ_HT_ENC_SIMD_MAX_E       28
/** Bytes that a back end may write past the end of a string */
#define OPJ_HT_ENC_SIMD_PAD         32
/** MagSgn bits: at most OPJ_HT_ENC_SIMD_MAX_E per sample */
#define OPJ_HT_ENC_SIMD_MS_CAP      (4096 * OPJ_HT_ENC_SIMD_MAX_E / 8)
/** VLC bits: at most 15 per quad, and 4 initial bits; see ht_enc.c */
#define OPJ_HT_ENC_SIMD_VLC_CAP     (1024 * 15 / 8 + 1)
/** MEL symbols: at most one per quad, and one per pair of quads in the
    initial row */
#define OPJ_HT_ENC_SIMD_MEL_CAP     ((1024 + 256) / 8)
/** Exponents of one row: 1024 samples, one before, and past the end room
    for the row rounded up to 8 samples and for 8 more */
#define OPJ_HT_ENC_SIMD_E_SIZE      (8 + 1024 + 8 + 8)

/** Workspace of the SIMD HT block encoders. One per opj_t1_t, allocated
    (32-byte aligned) on first use; nothing in it is shared between
    threads. */
typedef struct opj_ht_enc_simd_ws {
    /** exponents of the bottom samples of this and the previous quad row;
        sample x is at index 8 + x */
    OPJ_INT32 e[2][OPJ_HT_ENC_SIMD_E_SIZE];
    /** UVLC codes of a pair of quads, indexed by (u_q0 << 5) + u_q1:
        code in bits 0-15, length in bits 16 and up.
        [0]: initial quad row, [1]: other quad rows */
    OPJ_UINT32 uvlc_pair[2][1024];
    /** VLC tables: [0] initial quad row, [1] other quad rows; indexed by
        (c_q << 8) + (rho << 4) + eps, (cwd << 8) + (cwd_len << 4) + e_k */
    const OPJ_UINT16* vlc_tbl[2];
    /** the strings, written by a back end */
    OPJ_UINT8 ms[OPJ_HT_ENC_SIMD_MS_CAP + OPJ_HT_ENC_SIMD_PAD];
    OPJ_UINT8 vlc[OPJ_HT_ENC_SIMD_VLC_CAP + OPJ_HT_ENC_SIMD_PAD];
    OPJ_UINT8 mel[OPJ_HT_ENC_SIMD_MEL_CAP + OPJ_HT_ENC_SIMD_PAD];
    /** lengths of the strings, in bits */
    OPJ_UINT32 ms_bits;
    OPJ_UINT32 vlc_bits;
    OPJ_UINT32 mel_bits;
} opj_ht_enc_simd_ws_t;

/**
Code the quads of one code-block with AVX2 into the strings of ws.
Only call when the CPU supports AVX2.
@param ws       workspace, with its tables initialised
@param buf      samples, row after row: bit 31 is the sign, bits 30-0 are
                the magnitude
@param width    1..1024
@param height   1..1024, width * height <= 4096
@param e_bits   bound of the exponents, <= OPJ_HT_ENC_SIMD_MAX_E
*/
void opj_ht_enc_cblk_avx2(opj_ht_enc_simd_ws_t* ws, const OPJ_UINT32* buf,
                          OPJ_UINT32 width, OPJ_UINT32 height,
                          OPJ_UINT32 e_bits);

/**
Convert the samples of a code-block of a reversible (5/3) component to
sign-magnitude form, with AVX2.
Only call when the CPU supports AVX2.
@param dst      destination, width * height samples, row after row
@param src      first sample of the code-block in the tile component
@param stride   stride of src
@param width    width of the code-block
@param height   height of the code-block
@return the bitwise OR of all magnitudes
*/
OPJ_UINT32 opj_ht_enc_load_rev_avx2(OPJ_UINT32* dst, const OPJ_INT32* src,
                                    OPJ_SIZE_T stride, OPJ_UINT32 width,
                                    OPJ_UINT32 height);

/**
Quantise the samples of a code-block of an irreversible (9/7) component to
sign-magnitude form, with AVX2. The parameters and the result are those of
opj_ht_enc_load_rev_avx2(), and:
@param scale    2^fracbits divided by the quantisation step
@param fracbits fractional bits of the fixed-point quantisation
@param ok       set to OPJ_FALSE if a sample does not fit the fixed-point
                format; the result is then undefined
*/
OPJ_UINT32 opj_ht_enc_load_irrev_avx2(OPJ_UINT32* dst,
                                      const OPJ_FLOAT32* src,
                                      OPJ_SIZE_T stride, OPJ_UINT32 width,
                                      OPJ_UINT32 height,
                                      OPJ_FLOAT32 scale,
                                      OPJ_UINT32 fracbits, OPJ_BOOL* ok);

#endif /* OPJ_HT_ENC_SIMD_H */
