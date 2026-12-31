// SSE2 routines for llama.cpp's 8-column layout of Q4_K, Q5_K and Q6_K, for x86 chips without AVX.
// R = 1 row (writing) or 4 rows (reading). Q5_K and Q6_K are stored one byte per weight.
// Integer sums match the plain C code exactly; only the order of the float additions differs.
#pragma once
#if defined(__SSE2__) && !defined(__AVX__)
#define SSE2_REPACK 1
#include <emmintrin.h>
#include <type_traits>
#include <vector>

#ifndef SSE2R_HINT
#define SSE2R_HINT _MM_HINT_NTA // past the second cache, which keeps what is needed again: vectors, sums and the kernel's code
#endif
static const int sse2r_ahead = 1024; // bytes; nearer and farther were slower
#define SSE2R_PF(p) _mm_prefetch((const char *) (p) + sse2r_ahead, SSE2R_HINT)

template <int R> struct sse2r_q8;
template <> struct sse2r_q8<1> { using type = block_q8_K; };
template <> struct sse2r_q8<4> { using type = block_q8_Kx4; };

static inline float sse2r_d(const block_q8_K & a, int) { return a.d; }
static inline float sse2r_d(const block_q8_Kx4 & a, int m) { return a.d[m]; }

// activation sum under one Q4_K/Q5_K sub-block of 32 weights
static inline int sse2r_bsum(const block_q8_K & a, int sb, int) { return a.bsums[2 * sb] + a.bsums[2 * sb + 1]; }
static inline int sse2r_bsum(const block_q8_Kx4 & a, int sb, int m) {
    const int16_t * b = a.bsums + sb * 8 + m * 4 - (sb % 2) * 6;
    return b[0] + b[1];
}

static inline __m128 sse2r_fp16x4(const ggml_half * h) {
    return _mm_set_ps(GGML_CPU_FP16_TO_FP32(h[3]), GGML_CPU_FP16_TO_FP32(h[2]), GGML_CPU_FP16_TO_FP32(h[1]), GGML_CPU_FP16_TO_FP32(h[0]));
}

// 8 column scales into 4 registers of [column j x4, column j+1 x4]
static inline void sse2r_pairs(__m128i s, __m128i out[4]) {
    const __m128i a = _mm_unpacklo_epi16(s, s);
    const __m128i b = _mm_unpackhi_epi16(s, s);
    out[0] = _mm_unpacklo_epi32(a, a);
    out[1] = _mm_unpackhi_epi32(a, a);
    out[2] = _mm_unpacklo_epi32(b, b);
    out[3] = _mm_unpackhi_epi32(b, b);
}

// two [col, col, col+1, col+1] registers into one value per column
static inline __m128 sse2r_cols(__m128i a, __m128i b) {
    const __m128 x = _mm_castsi128_ps(a);
    const __m128 y = _mm_castsi128_ps(b);
    return _mm_cvtepi32_ps(_mm_add_epi32(_mm_castps_si128(_mm_shuffle_ps(x, y, 0x88)), _mm_castps_si128(_mm_shuffle_ps(x, y, 0xDD))));
}

// Q5_K and Q6_K are widened to one byte per weight at load time, so no bit unpacking is left
struct sse2r_q5x8 {
    ggml_half d[8];
    ggml_half dmin[8];
    uint8_t   scales[96];
    uint8_t   q[QK_K * 8]; // chunk k, column pair p: 16 bytes of first-half weights, then 16 of second-half
};
struct sse2r_q6x8 {
    ggml_half d[8];
    int8_t    scales[QK_K / 16 * 8];
    int8_t    q[QK_K * 8]; // same order as above, already offset by -32
};

static inline sse2r_q5x8 sse2r_widen_q5(const block_q5_Kx8 & b) {
    sse2r_q5x8 o;
    memcpy(o.d, b.d, sizeof(o.d));
    memcpy(o.dmin, b.dmin, sizeof(o.dmin));
    memcpy(o.scales, b.scales, sizeof(o.scales));
    for (int k = 0; k < 16; k++) {
        for (int p = 0; p < 4; p++) {
            for (int i = 0; i < 16; i++) {
                const int w = b.qs[k * 64 + p * 16 + i];
                const int h = b.qh[(k % 4) * 64 + p * 16 + i] >> (2 * (k / 4));
                o.q[k * 128 + p * 32 + i]      = (uint8_t) ((w & 15) | ((h & 1) << 4));
                o.q[k * 128 + p * 32 + 16 + i] = (uint8_t) ((w >> 4) | ((h & 2) << 3));
            }
        }
    }
    return o;
}

static inline sse2r_q6x8 sse2r_widen_q6(const block_q6_Kx8 & b) {
    sse2r_q6x8 o;
    memcpy(o.d, b.d, sizeof(o.d));
    memcpy(o.scales, b.scales, sizeof(o.scales));
    for (int k = 0; k < 16; k++) {
        for (int p = 0; p < 4; p++) {
            for (int i = 0; i < 16; i++) {
                const int w = b.ql[k * 64 + p * 16 + i];
                const int h = b.qh[((k / 8) * 4 + k % 4) * 64 + p * 16 + i] >> (((k % 8) / 4) * 2);
                o.q[k * 128 + p * 32 + i]      = (int8_t) (((w & 15) | ((h & 3) << 4)) - 32);
                o.q[k * 128 + p * 32 + 16 + i] = (int8_t) (((w >> 4) | (h & 0x30)) - 32);
            }
        }
    }
    return o;
}

// bytes a weight matrix needs when widened, 0 when it keeps llama.cpp's size
static inline size_t sse2r_wide_bytes(const ggml_tensor * t) {
    if (ggml_n_dims(t) != 2 || t->ne[1] % 8 != 0) return 0;
    const size_t groups = (size_t) (t->ne[1] / 8) * (size_t) (t->ne[0] / QK_K);
    if (t->type == GGML_TYPE_Q5_K) return groups * sizeof(sse2r_q5x8);
    if (t->type == GGML_TYPE_Q6_K) return groups * sizeof(sse2r_q6x8);
    return 0;
}

// byte offset of a column of weights; llama.cpp's own stride is wrong for widened tensors
static inline size_t sse2r_offset(const ggml_tensor * t, int64_t row) {
    const size_t wide = sse2r_wide_bytes(t);
    return wide ? wide / (size_t) t->ne[1] * (size_t) row : (size_t) row * t->nb[1];
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize ("no-prefetch-loop-arrays") // these routines look ahead by themselves, the compiler's own additions only cost time
#endif
#define SSE2R_KEEP(v) __asm__("" : "+x"(v)) // stops the compiler from reordering, which costs registers

// activations of nb blocks for R vectors, unpacked once per call: per 8 of the first and 8 of the second half {even, odd, even, odd}, each for two columns
// K = 4: odd ones of the first half times 256; K = 5: plain; K = 6: all times 256
template <int R, int K> static const __m128i * sse2r_unpack(const typename sse2r_q8<R>::type * a, int nb) {
    struct reg { __m128i v; };
    static thread_local std::vector<reg> room;
    if (room.size() < (size_t) nb * 64 * R) room.resize((size_t) nb * 64 * R);
    __m128i * o = &room.data()->v;
    const int gs = K == 6 ? 8 : 4, is = K == 6 ? 2 : 4, half = K == 6 ? 64 : 32;
    const __m128i top = _mm_set1_epi16((short) 0xFF00);
    for (int l = 0; l < nb; l++) for (int g = 0; g < gs; g++) for (int i = 0; i < is; i++) for (int m = 0; m < R; m++) {
        const int at = K == 6 ? (g / 4) * 128 + (g % 4) * 16 + i * 8 : g * 64 + i * 8;
        for (int h = 0; h < 2; h++, o += 2) {
            __m128i x = _mm_loadl_epi64((const __m128i *) (a[l].qs + (at + h * half) * R + m * 8));
            x = _mm_unpacklo_epi64(x, x);
            const __m128i e8 = _mm_slli_epi16(x, 8);
            o[0] = K == 6 ? e8 : _mm_srai_epi16(e8, 8);
            o[1] = K == 6 || (K == 4 && h == 0) ? _mm_and_si128(x, top) : _mm_srai_epi16(x, 8);
        }
    }
    return &room.data()->v;
}

// scales (low 8 bytes) and mins (high 8 bytes) of one sub-block
static inline __m128i sse2r_scales(const uint8_t * p) {
    const __m128i x = _mm_loadu_si128((const __m128i *) p), f = _mm_set1_epi8(0x0F);
    const __m128i lo = _mm_and_si128(x, _mm_set1_epi8(0x3F));
    const __m128i hi = _mm_or_si128(_mm_and_si128(_mm_srli_epi32(x, 2), _mm_set1_epi8(0x30)),
                                    _mm_unpackhi_epi32(_mm_and_si128(x, f), _mm_and_si128(_mm_srli_epi32(x, 4), f)));
    return _mm_unpacklo_epi32(lo, hi);
}

#define SSE2R_MAC(acc, op, act, w) do { __m128i t_ = op(_mm_load_si128(act), w); SSE2R_KEEP(t_); acc = _mm_add_epi16(acc, t_); SSE2R_KEEP(acc); } while (0)

static thread_local int sse2r_real = 4; // how many vectors of the next group of four are wanted: 2 to 4

// MV: the vectors of a group of R that are wanted, the others are padding
template <int R, int MV, typename B>
static void sse2r_q45(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    using A = typename sse2r_q8<R>::type;
    constexpr bool four = std::is_same<B, block_q4_Kx8>::value;
    const int nb = n / QK_K, ny = R == 1 ? 1 : nr / R;
    for (int y = 0; y < ny; y++) {
        const A * a = (const A *) vy + y * nb;
        const __m128i * act = sse2r_unpack<R, four ? 4 : 5>(a, nb);
        for (int x = 0; x < nc / 8; x++) {
            const B * b = (const B *) vx + x * nb;
            __m128 sumf[R][2], summ[R][2];
            for (int m = 0; m < MV; m++) sumf[m][0] = sumf[m][1] = summ[m][0] = summ[m][1] = _mm_setzero_ps();
            for (int l = 0; l < nb; l++) {
                __m128i sc[8][4], mins[4][2], isum[R][4];
                for (int sb = 0; sb < 8; sb += 2) {
                    const __m128i zero = _mm_setzero_si128(), u = sse2r_scales(b[l].scales + 12 * sb), v = sse2r_scales(b[l].scales + 12 * sb + 12);
                    sse2r_pairs(_mm_unpacklo_epi8(u, zero), sc[sb]);
                    sse2r_pairs(_mm_unpacklo_epi8(v, zero), sc[sb + 1]);
                    const __m128i mu = _mm_unpackhi_epi8(u, zero), mv = _mm_unpackhi_epi8(v, zero);
                    mins[sb / 2][0] = _mm_unpacklo_epi16(mu, mv);
                    mins[sb / 2][1] = _mm_unpackhi_epi16(mu, mv);
                }
                for (int m = 0; m < MV; m++) for (int p = 0; p < 4; p++) isum[m][p] = _mm_setzero_si128();
                for (int g = 0; g < 4; g++) {
                    const __m128i * e = act + (l * 4 + g) * 16 * R;
                    for (int p = 0; p < 4; p++) {
                        __m128i low[R], high[R];
                        for (int m = 0; m < MV; m++) low[m] = high[m] = _mm_setzero_si128();
                        #pragma GCC unroll 4
                        for (int i = 0; i < 4; i++) {
                            const int k = 4 * g + i;
                            __m128i le, lo, he, ho;
                            if constexpr (four) {
                                const __m128i m4 = _mm_set1_epi16(0x000F), m8 = _mm_set1_epi16(0x0F00);
                                if (p == 0) SSE2R_PF(b[l].qs + k * 64);
                                ho = _mm_loadu_si128((const __m128i *) (b[l].qs + k * 64 + p * 16));
                                le = _mm_and_si128(ho, m4); lo = _mm_and_si128(ho, m8);
                                he = _mm_and_si128(_mm_srli_epi16(ho, 4), m4); ho = _mm_srli_epi16(ho, 12);
                            } else {
                                const __m128i m8 = _mm_set1_epi16(0x00FF);
                                if (!(p & 1)) SSE2R_PF(b[l].q + k * 128 + p * 32);
                                lo = _mm_loadu_si128((const __m128i *) (b[l].q + k * 128 + p * 32));
                                ho = _mm_loadu_si128((const __m128i *) (b[l].q + k * 128 + p * 32 + 16));
                                le = _mm_and_si128(lo, m8); lo = _mm_srli_epi16(lo, 8);
                                he = _mm_and_si128(ho, m8); ho = _mm_srli_epi16(ho, 8);
                            }
                            SSE2R_KEEP(le); SSE2R_KEEP(lo); SSE2R_KEEP(he); SSE2R_KEEP(ho);
                            #pragma GCC unroll 4
                            for (int m = 0; m < MV; m++) {
                                const __m128i * q = e + (i * R + m) * 4;
                                SSE2R_MAC(low[m], _mm_mullo_epi16, q, le);
                                if constexpr (four) SSE2R_MAC(low[m], _mm_mulhi_epi16, q + 1, lo); else SSE2R_MAC(low[m], _mm_mullo_epi16, q + 1, lo);
                                SSE2R_MAC(high[m], _mm_mullo_epi16, q + 2, he);
                                SSE2R_MAC(high[m], _mm_mullo_epi16, q + 3, ho);
                            }
                        }
                        #pragma GCC unroll 4
                        for (int m = 0; m < MV; m++) {
                            isum[m][p] = _mm_add_epi32(isum[m][p], _mm_add_epi32(_mm_madd_epi16(low[m], sc[2 * g][p]), _mm_madd_epi16(high[m], sc[2 * g + 1][p])));
                        }
                    }
                }
                const __m128 d0 = sse2r_fp16x4(b[l].d), d1 = sse2r_fp16x4(b[l].d + 4);
                const __m128 n0 = sse2r_fp16x4(b[l].dmin), n1 = sse2r_fp16x4(b[l].dmin + 4);
                for (int m = 0; m < MV; m++) {
                    __m128i imlo = _mm_setzero_si128(), imhi = _mm_setzero_si128();
                    for (int sb = 0; sb < 8; sb += 2) {
                        const __m128i v = _mm_set1_epi32((int) ((uint32_t) (uint16_t) sse2r_bsum(a[l], sb, m) | (uint32_t) sse2r_bsum(a[l], sb + 1, m) << 16));
                        imlo = _mm_add_epi32(imlo, _mm_madd_epi16(mins[sb / 2][0], v));
                        imhi = _mm_add_epi32(imhi, _mm_madd_epi16(mins[sb / 2][1], v));
                    }
                    const __m128 ad = _mm_set1_ps(sse2r_d(a[l], m));
                    sumf[m][0] = _mm_add_ps(sumf[m][0], _mm_mul_ps(sse2r_cols(isum[m][0], isum[m][1]), _mm_mul_ps(d0, ad)));
                    sumf[m][1] = _mm_add_ps(sumf[m][1], _mm_mul_ps(sse2r_cols(isum[m][2], isum[m][3]), _mm_mul_ps(d1, ad)));
                    summ[m][0] = _mm_add_ps(summ[m][0], _mm_mul_ps(_mm_cvtepi32_ps(imlo), _mm_mul_ps(n0, ad)));
                    summ[m][1] = _mm_add_ps(summ[m][1], _mm_mul_ps(_mm_cvtepi32_ps(imhi), _mm_mul_ps(n1, ad)));
                }
            }
            for (int m = 0; m < MV; m++) {
                float * out = s + (y * R + m) * bs + x * 8;
                _mm_storeu_ps(out, _mm_sub_ps(sumf[m][0], summ[m][0]));
                _mm_storeu_ps(out + 4, _mm_sub_ps(sumf[m][1], summ[m][1]));
            }
        }
    }
}

template <int R, int MV>
static void sse2r_q6(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    using A = typename sse2r_q8<R>::type;
    const int nb = n / QK_K, ny = R == 1 ? 1 : nr / R;
    for (int y = 0; y < ny; y++) {
        const A * a = (const A *) vy + y * nb;
        const __m128i * act = sse2r_unpack<R, 6>(a, nb);
        for (int x = 0; x < nc / 8; x++) {
            const sse2r_q6x8 * b = (const sse2r_q6x8 *) vx + x * nb;
            __m128 sumf[R][2];
            for (int m = 0; m < MV; m++) sumf[m][0] = sumf[m][1] = _mm_setzero_ps();
            for (int l = 0; l < nb; l++) {
                __m128i isum[R][4];
                for (int m = 0; m < MV; m++) for (int p = 0; p < 4; p++) isum[m][p] = _mm_setzero_si128();
                for (int g = 0; g < 8; g++) {
                    const int8_t * cs = b[l].scales + 8 * (8 * (g / 4) + g % 4);
                    const __m128i sl = _mm_loadl_epi64((const __m128i *) cs), sh = _mm_loadl_epi64((const __m128i *) (cs + 32));
                    __m128i scl[4], sch[4];
                    sse2r_pairs(_mm_srai_epi16(_mm_unpacklo_epi8(sl, sl), 8), scl);
                    sse2r_pairs(_mm_srai_epi16(_mm_unpacklo_epi8(sh, sh), 8), sch);
                    const __m128i * e = act + (l * 8 + g) * 8 * R;
                    for (int p = 0; p < 4; p++) {
                        __m128i low[R], high[R];
                        for (int m = 0; m < MV; m++) low[m] = high[m] = _mm_setzero_si128();
                        #pragma GCC unroll 2
                        for (int i = 0; i < 2; i++) {
                            const int k = 2 * g + i;
                            const __m128i top = _mm_set1_epi16((short) 0xFF00);
                            if (!(p & 1)) SSE2R_PF(b[l].q + k * 128 + p * 32);
                            __m128i le = _mm_loadu_si128((const __m128i *) (b[l].q + k * 128 + p * 32));
                            __m128i he = _mm_loadu_si128((const __m128i *) (b[l].q + k * 128 + p * 32 + 16));
                            __m128i lo = _mm_and_si128(le, top), ho = _mm_and_si128(he, top);
                            le = _mm_slli_epi16(le, 8); he = _mm_slli_epi16(he, 8);
                            SSE2R_KEEP(le); SSE2R_KEEP(lo); SSE2R_KEEP(he); SSE2R_KEEP(ho);
                            #pragma GCC unroll 4
                            for (int m = 0; m < MV; m++) {
                                const __m128i * q = e + (i * R + m) * 4;
                                SSE2R_MAC(low[m], _mm_mulhi_epi16, q, le);
                                SSE2R_MAC(low[m], _mm_mulhi_epi16, q + 1, lo);
                                SSE2R_MAC(high[m], _mm_mulhi_epi16, q + 2, he);
                                SSE2R_MAC(high[m], _mm_mulhi_epi16, q + 3, ho);
                            }
                        }
                        #pragma GCC unroll 4
                        for (int m = 0; m < MV; m++) isum[m][p] = _mm_add_epi32(isum[m][p], _mm_add_epi32(_mm_madd_epi16(low[m], scl[p]), _mm_madd_epi16(high[m], sch[p])));
                    }
                }
                const __m128 d0 = sse2r_fp16x4(b[l].d), d1 = sse2r_fp16x4(b[l].d + 4);
                for (int m = 0; m < MV; m++) {
                    const __m128 ad = _mm_set1_ps(sse2r_d(a[l], m));
                    sumf[m][0] = _mm_add_ps(sumf[m][0], _mm_mul_ps(sse2r_cols(isum[m][0], isum[m][1]), _mm_mul_ps(d0, ad)));
                    sumf[m][1] = _mm_add_ps(sumf[m][1], _mm_mul_ps(sse2r_cols(isum[m][2], isum[m][3]), _mm_mul_ps(d1, ad)));
                }
            }
            for (int m = 0; m < MV; m++) {
                float * out = s + (y * R + m) * bs + x * 8;
                _mm_storeu_ps(out, sumf[m][0]);
                _mm_storeu_ps(out + 4, sumf[m][1]);
            }
        }
    }
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

// activations for 4 rows, 8 bytes per row in turn, matching ggml_quantize_mat_q8_K_4x8
static void sse2r_quantize_4x8(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    block_q8_Kx4 * y = (block_q8_Kx4 *) vy;
    const __m128  absmask = _mm_castsi128_ps(_mm_set1_epi32(0x7FFFFFFF));
    const __m128i ones    = _mm_set1_epi16(1);
    for (int64_t i = 0; i < k / QK_K; ++i) {
        for (int m = 0; m < 4; ++m) {
            const float * r = x + m * k + i * QK_K;
            __m128 vmax = _mm_setzero_ps();
            for (int j = 0; j < QK_K; j += 4) vmax = _mm_max_ps(_mm_and_ps(_mm_loadu_ps(r + j), absmask), vmax);
            vmax = _mm_max_ps(vmax, _mm_movehl_ps(vmax, vmax));
            vmax = _mm_max_ss(vmax, _mm_shuffle_ps(vmax, vmax, 1));
            const float amax = _mm_cvtss_f32(vmax);
            float iscale = 0;
            if (amax) {
                int at = 0;
                while (at < QK_K - 1 && fabsf(r[at]) != amax) ++at; // first largest magnitude, keeps its sign
                iscale = -127.f / r[at];
            }
            y[i].d[m] = amax ? 1 / iscale : 0;
            const __m128 vs = _mm_set1_ps(iscale);
            for (int u = 0; u < 16; ++u) {
                const float * f = r + 16 * u;
                const __m128i w0 = _mm_packs_epi32(_mm_cvtps_epi32(_mm_mul_ps(vs, _mm_loadu_ps(f))), _mm_cvtps_epi32(_mm_mul_ps(vs, _mm_loadu_ps(f + 4))));
                const __m128i w1 = _mm_packs_epi32(_mm_cvtps_epi32(_mm_mul_ps(vs, _mm_loadu_ps(f + 8))), _mm_cvtps_epi32(_mm_mul_ps(vs, _mm_loadu_ps(f + 12))));
                const __m128i v  = _mm_packs_epi16(w0, w1);
                _mm_storel_epi64((__m128i *) (y[i].qs + (2 * u) * 32 + m * 8), v);
                _mm_storel_epi64((__m128i *) (y[i].qs + (2 * u + 1) * 32 + m * 8), _mm_unpackhi_epi64(v, v));
                __m128i t = _mm_add_epi32(_mm_madd_epi16(w0, ones), _mm_madd_epi16(w1, ones));
                t = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0x4E));
                t = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0xB1));
                y[i].bsums[(u / 4) * 16 + m * 4 + u % 4] = (int16_t) _mm_cvtsi128_si32(t);
            }
        }
    }
}
#endif
