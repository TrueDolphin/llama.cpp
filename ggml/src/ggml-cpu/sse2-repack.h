// SSE2 routines for llama.cpp's 8-column layout of Q4_K, Q5_K and Q6_K, for x86 chips without AVX.
// R = 1 row (writing) or 4 rows (reading). Q5_K and Q6_K are stored one byte per weight.
// Integer sums match the plain C code exactly; only the order of the float additions differs.
#pragma once
#if defined(__SSE2__) && !defined(__AVX__)
#define SSE2_REPACK 1
#include <emmintrin.h>

#define SSE2R_PF(p) _mm_prefetch((const char *) (p) + 1536, _MM_HINT_T0)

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

// 8 activations as even and odd int16, repeated for the two columns held in one register
static inline void sse2r_act(const int8_t * p, __m128i & even, __m128i & odd) {
    __m128i x = _mm_loadl_epi64((const __m128i *) p);
    x    = _mm_unpacklo_epi64(x, x);
    even = _mm_srai_epi16(_mm_slli_epi16(x, 8), 8);
    odd  = _mm_srai_epi16(x, 8);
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

// 6-bit scales and mins of one Q4_K/Q5_K sub-block for all 8 columns, same bit moves as the plain code
static inline void sse2r_scales(const uint8_t * p, __m128i sc[4], __m128i & mlo, __m128i & mhi) {
    uint32_t w0, w1, w2;
    memcpy(&w0, p, 4);
    memcpy(&w1, p + 4, 4);
    memcpy(&w2, p + 8, 4);
    const __m128i zero = _mm_setzero_si128();
    const __m128i s  = _mm_unpacklo_epi8(_mm_unpacklo_epi32(_mm_cvtsi32_si128((int) (w0 & 0x3f3f3f3f)),
                                                            _mm_cvtsi32_si128((int) ((w2 & 0x0f0f0f0f) | ((w0 >> 2) & 0x30303030)))), zero);
    const __m128i mn = _mm_unpacklo_epi8(_mm_unpacklo_epi32(_mm_cvtsi32_si128((int) (w1 & 0x3f3f3f3f)),
                                                            _mm_cvtsi32_si128((int) (((w2 >> 4) & 0x0f0f0f0f) | ((w1 >> 2) & 0x30303030)))), zero);
    sse2r_pairs(s, sc);
    mlo = _mm_unpacklo_epi16(mn, zero);
    mhi = _mm_unpackhi_epi16(mn, zero);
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

// the 32 weights of chunk k, column pair p, as int16: first/second half, even/odd positions
static inline void sse2r_split(const block_q4_Kx8 & b, int k, int p, __m128i & le, __m128i & lo, __m128i & he, __m128i & ho) {
    const __m128i m4 = _mm_set1_epi16(0x000F);
    if (p == 0) SSE2R_PF(b.qs + k * 64 + p * 16);
    const __m128i w  = _mm_loadu_si128((const __m128i *) (b.qs + k * 64 + p * 16));
    le = _mm_and_si128(w, m4);
    he = _mm_and_si128(_mm_srli_epi16(w, 4), m4);
    lo = _mm_and_si128(_mm_srli_epi16(w, 8), m4);
    ho = _mm_srli_epi16(w, 12);
}

static inline void sse2r_split(const sse2r_q5x8 & b, int k, int p, __m128i & le, __m128i & lo, __m128i & he, __m128i & ho) {
    const __m128i m8 = _mm_set1_epi16(0x00FF);
    if (!(p & 1)) SSE2R_PF(b.q + k * 128 + p * 32);
    const __m128i a  = _mm_loadu_si128((const __m128i *) (b.q + k * 128 + p * 32));
    const __m128i c  = _mm_loadu_si128((const __m128i *) (b.q + k * 128 + p * 32 + 16));
    le = _mm_and_si128(a, m8);
    lo = _mm_srli_epi16(a, 8);
    he = _mm_and_si128(c, m8);
    ho = _mm_srli_epi16(c, 8);
}

// add one chunk of weights times activations; int16 cannot overflow within the chunks that share a scale
#define SSE2R_MAC(acc, we, wo, ae, ao) acc = _mm_add_epi16(acc, _mm_add_epi16(_mm_mullo_epi16(we, ae), _mm_mullo_epi16(wo, ao)))

template <int R, typename B>
static void sse2r_q45(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    using A = typename sse2r_q8<R>::type;
    const int     nb  = n / QK_K;
    const int     ny  = R == 1 ? 1 : nr / R;

    for (int y = 0; y < ny; y++) {
        const A * a = (const A *) vy + y * nb;
        for (int x = 0; x < nc / 8; x++) {
            const B * b = (const B *) vx + x * nb;
            __m128 sumf[R][2], summ[R][2];
            for (int m = 0; m < R; m++) {
                sumf[m][0] = sumf[m][1] = summ[m][0] = summ[m][1] = _mm_setzero_ps();
            }
            for (int l = 0; l < nb; l++) {
                __m128i sc[8][4], mlo[8], mhi[8];
                for (int sb = 0; sb < 8; sb++) {
                    sse2r_scales(b[l].scales + 12 * sb, sc[sb], mlo[sb], mhi[sb]);
                }
                __m128i isum[R][4];
                for (int m = 0; m < R; m++) {
                    for (int p = 0; p < 4; p++) isum[m][p] = _mm_setzero_si128();
                }
                for (int g = 0; g < 4; g++) { // 4 chunks share one pair of sub-block scales
                    __m128i act[4][R][4];
                    for (int i = 0; i < 4; i++) {
                        for (int m = 0; m < R; m++) {
                            const int8_t * q = a[l].qs + g * 64 * R + i * 8 * R + m * 8;
                            sse2r_act(q, act[i][m][0], act[i][m][1]);
                            sse2r_act(q + 32 * R, act[i][m][2], act[i][m][3]);
                        }
                    }
                    for (int p = 0; p < 4; p++) { // two columns at a time
                        __m128i low[R], high[R];
                        for (int m = 0; m < R; m++) low[m] = high[m] = _mm_setzero_si128();
                        for (int i = 0; i < 4; i++) {
                            __m128i le, lo, he, ho;
                            sse2r_split(b[l], 4 * g + i, p, le, lo, he, ho);
                            for (int m = 0; m < R; m++) {
                                SSE2R_MAC(low[m], le, lo, act[i][m][0], act[i][m][1]);
                                SSE2R_MAC(high[m], he, ho, act[i][m][2], act[i][m][3]);
                            }
                        }
                        for (int m = 0; m < R; m++) {
                            isum[m][p] = _mm_add_epi32(isum[m][p], _mm_add_epi32(_mm_madd_epi16(low[m], sc[2 * g][p]), _mm_madd_epi16(high[m], sc[2 * g + 1][p])));
                        }
                    }
                }
                const __m128 d0 = sse2r_fp16x4(b[l].d), d1 = sse2r_fp16x4(b[l].d + 4);
                const __m128 n0 = sse2r_fp16x4(b[l].dmin), n1 = sse2r_fp16x4(b[l].dmin + 4);
                for (int m = 0; m < R; m++) {
                    __m128i imlo = _mm_setzero_si128(), imhi = _mm_setzero_si128();
                    for (int sb = 0; sb < 8; sb++) {
                        const __m128i v = _mm_set1_epi16((short) sse2r_bsum(a[l], sb, m));
                        imlo = _mm_add_epi32(imlo, _mm_madd_epi16(mlo[sb], v));
                        imhi = _mm_add_epi32(imhi, _mm_madd_epi16(mhi[sb], v));
                    }
                    const __m128 ad = _mm_set1_ps(sse2r_d(a[l], m));
                    sumf[m][0] = _mm_add_ps(sumf[m][0], _mm_mul_ps(sse2r_cols(isum[m][0], isum[m][1]), _mm_mul_ps(d0, ad)));
                    sumf[m][1] = _mm_add_ps(sumf[m][1], _mm_mul_ps(sse2r_cols(isum[m][2], isum[m][3]), _mm_mul_ps(d1, ad)));
                    summ[m][0] = _mm_add_ps(summ[m][0], _mm_mul_ps(_mm_cvtepi32_ps(imlo), _mm_mul_ps(n0, ad)));
                    summ[m][1] = _mm_add_ps(summ[m][1], _mm_mul_ps(_mm_cvtepi32_ps(imhi), _mm_mul_ps(n1, ad)));
                }
            }
            for (int m = 0; m < R; m++) {
                float * out = s + (y * R + m) * bs + x * 8;
                _mm_storeu_ps(out, _mm_sub_ps(sumf[m][0], summ[m][0]));
                _mm_storeu_ps(out + 4, _mm_sub_ps(sumf[m][1], summ[m][1]));
            }
        }
    }
}

template <int R>
static void sse2r_q6(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    using A = typename sse2r_q8<R>::type;
    const int     nb  = n / QK_K;
    const int     ny  = R == 1 ? 1 : nr / R;

    for (int y = 0; y < ny; y++) {
        const A * a = (const A *) vy + y * nb;
        for (int x = 0; x < nc / 8; x++) {
            const sse2r_q6x8 * b = (const sse2r_q6x8 *) vx + x * nb;
            __m128 sumf[R][2];
            for (int m = 0; m < R; m++) sumf[m][0] = sumf[m][1] = _mm_setzero_ps();
            for (int l = 0; l < nb; l++) {
                __m128i isum[R][4];
                for (int m = 0; m < R; m++) {
                    for (int p = 0; p < 4; p++) isum[m][p] = _mm_setzero_si128();
                }
                for (int h = 0; h < 2; h++) {     // 128 weights per column
                    for (int g = 0; g < 4; g++) { // 2 chunks share one pair of scales
                        const __m128i sl = _mm_loadl_epi64((const __m128i *) (b[l].scales + 8 * (8 * h + g)));
                        const __m128i sh = _mm_loadl_epi64((const __m128i *) (b[l].scales + 8 * (8 * h + g + 4)));
                        __m128i scl[4], sch[4];
                        sse2r_pairs(_mm_srai_epi16(_mm_unpacklo_epi8(sl, sl), 8), scl);
                        sse2r_pairs(_mm_srai_epi16(_mm_unpacklo_epi8(sh, sh), 8), sch);
                        __m128i act[2][R][4];
                        for (int i = 0; i < 2; i++) {
                            for (int m = 0; m < R; m++) {
                                const int8_t * q = a[l].qs + h * 128 * R + (2 * g + i) * 8 * R + m * 8;
                                sse2r_act(q, act[i][m][0], act[i][m][1]);
                                sse2r_act(q + 64 * R, act[i][m][2], act[i][m][3]);
                            }
                        }
                        for (int p = 0; p < 4; p++) {
                            __m128i low[R], high[R];
                            for (int m = 0; m < R; m++) low[m] = high[m] = _mm_setzero_si128();
                            for (int i = 0; i < 2; i++) {
                                const int k = 8 * h + 2 * g + i;
                                if (!(p & 1)) SSE2R_PF(b[l].q + k * 128 + p * 32);
                                const __m128i u  = _mm_loadu_si128((const __m128i *) (b[l].q + k * 128 + p * 32));
                                const __m128i v  = _mm_loadu_si128((const __m128i *) (b[l].q + k * 128 + p * 32 + 16));
                                const __m128i le = _mm_srai_epi16(_mm_slli_epi16(u, 8), 8);
                                const __m128i lo = _mm_srai_epi16(u, 8);
                                const __m128i he = _mm_srai_epi16(_mm_slli_epi16(v, 8), 8);
                                const __m128i ho = _mm_srai_epi16(v, 8);
                                for (int m = 0; m < R; m++) {
                                    SSE2R_MAC(low[m], le, lo, act[i][m][0], act[i][m][1]);
                                    SSE2R_MAC(high[m], he, ho, act[i][m][2], act[i][m][3]);
                                }
                            }
                            for (int m = 0; m < R; m++) {
                                isum[m][p] = _mm_add_epi32(isum[m][p], _mm_add_epi32(_mm_madd_epi16(low[m], scl[p]), _mm_madd_epi16(high[m], sch[p])));
                            }
                        }
                    }
                }
                const __m128 d0 = sse2r_fp16x4(b[l].d), d1 = sse2r_fp16x4(b[l].d + 4);
                for (int m = 0; m < R; m++) {
                    const __m128 ad = _mm_set1_ps(sse2r_d(a[l], m));
                    sumf[m][0] = _mm_add_ps(sumf[m][0], _mm_mul_ps(sse2r_cols(isum[m][0], isum[m][1]), _mm_mul_ps(d0, ad)));
                    sumf[m][1] = _mm_add_ps(sumf[m][1], _mm_mul_ps(sse2r_cols(isum[m][2], isum[m][3]), _mm_mul_ps(d1, ad)));
                }
            }
            for (int m = 0; m < R; m++) {
                float * out = s + (y * R + m) * bs + x * 8;
                _mm_storeu_ps(out, sumf[m][0]);
                _mm_storeu_ps(out + 4, sumf[m][1]);
            }
        }
    }
}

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
