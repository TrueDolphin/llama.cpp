// SSE2 versions of the Q4_K, Q5_K and Q6_K dot products and the Q8_K quantiser, for x86 chips without SSSE3 or AVX.
// Integer work matches the generic C code exactly; only the order of the float additions differs.
// Included by ggml-cpu/arch/x86/quants.c.
#pragma once
#include <emmintrin.h>

static inline int sse2_hsum_i32(__m128i v) {
    v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0x4E));
    v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0xB1));
    return _mm_cvtsi128_si32(v);
}

// 16 weights (already widened to two int16 halves) times their block scale, multiply-added with 16 activations
static inline __m128i sse2_add16(__m128i acc, __m128i wlo, __m128i whi, int scale, const int8_t * q8) {
    const __m128i s   = _mm_set1_epi16((short) scale);
    const __m128i q   = _mm_loadu_si128((const __m128i *) q8);
    const __m128i qlo = _mm_srai_epi16(_mm_unpacklo_epi8(q, q), 8);
    const __m128i qhi = _mm_srai_epi16(_mm_unpackhi_epi8(q, q), 8);
    const __m128i p   = _mm_add_epi32(_mm_madd_epi16(_mm_mullo_epi16(wlo, s), qlo), _mm_madd_epi16(_mm_mullo_epi16(whi, s), qhi));
    return _mm_add_epi32(acc, p);
}

// unpack the 6-bit scales and mins of a Q4_K or Q5_K block, same bit moves as the generic code
static inline void sse2_scales_mins(const uint8_t * packed, uint32_t utmp[4]) {
    memcpy(utmp, packed, 12);
    utmp[3] = ((utmp[2] >> 4) & 0x0f0f0f0f) | (((utmp[1] >> 6) & 0x03030303) << 4);
    const uint32_t uaux = utmp[1] & 0x3f3f3f3f;
    utmp[1] = (utmp[2] & 0x0f0f0f0f) | (((utmp[0] >> 6) & 0x03030303) << 4);
    utmp[2] = uaux;
    utmp[0] &= 0x3f3f3f3f;
}

// sum of activation group sums times the block mins
static inline int sse2_sum_mins(const int16_t * bsums, const uint8_t * mins) {
    const __m128i zero = _mm_setzero_si128();
    __m128i mn = _mm_loadl_epi64((const __m128i *) mins);
    mn = _mm_unpacklo_epi8(mn, mn); // each min covers two groups of 16
    const __m128i b0 = _mm_loadu_si128((const __m128i *) bsums);
    const __m128i b1 = _mm_loadu_si128((const __m128i *) (bsums + 8));
    return sse2_hsum_i32(_mm_add_epi32(_mm_madd_epi16(b0, _mm_unpacklo_epi8(mn, zero)), _mm_madd_epi16(b1, _mm_unpackhi_epi8(mn, zero))));
}

static void sse2_dot_q4_K_q8_K(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy) {
    const block_q4_K * x = (const block_q4_K *) vx;
    const block_q8_K * y = (const block_q8_K *) vy;
    const __m128i zero = _mm_setzero_si128();
    const __m128i m4   = _mm_set1_epi8(0x0F);
    float sumf = 0;
    for (int i = 0; i < n / QK_K; ++i) {
        uint32_t utmp[4];
        sse2_scales_mins(x[i].scales, utmp);
        const uint8_t * scales = (const uint8_t *) &utmp[0];
        const int sumi = sse2_sum_mins(y[i].bsums, (const uint8_t *) &utmp[2]);

        __m128i acc = zero;
        for (int c = 0; c < 4; ++c) {       // 32 packed bytes hold 64 weights
            for (int h = 0; h < 32; h += 16) {
                const __m128i b  = _mm_loadu_si128((const __m128i *) (x[i].qs + 32*c + h));
                const __m128i lo = _mm_and_si128(b, m4);
                const __m128i hi = _mm_and_si128(_mm_srli_epi16(b, 4), m4);
                acc = sse2_add16(acc, _mm_unpacklo_epi8(lo, zero), _mm_unpackhi_epi8(lo, zero), scales[2*c],     y[i].qs + 64*c + h);
                acc = sse2_add16(acc, _mm_unpacklo_epi8(hi, zero), _mm_unpackhi_epi8(hi, zero), scales[2*c + 1], y[i].qs + 64*c + 32 + h);
            }
        }
        sumf += GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d * sse2_hsum_i32(acc);
        sumf -= GGML_CPU_FP16_TO_FP32(x[i].dmin) * y[i].d * sumi;
    }
    *s = sumf;
}

static void sse2_dot_q5_K_q8_K(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy) {
    const block_q5_K * x = (const block_q5_K *) vx;
    const block_q8_K * y = (const block_q8_K *) vy;
    const __m128i zero = _mm_setzero_si128();
    const __m128i m4   = _mm_set1_epi8(0x0F);
    const __m128i c16  = _mm_set1_epi8(16);
    float sumf = 0;
    for (int i = 0; i < n / QK_K; ++i) {
        uint32_t utmp[4];
        sse2_scales_mins(x[i].scales, utmp);
        const uint8_t * scales = (const uint8_t *) &utmp[0];
        const int sumi = sse2_sum_mins(y[i].bsums, (const uint8_t *) &utmp[2]);

        __m128i acc = zero;
        for (int c = 0; c < 4; ++c) {       // bit 2c of qh belongs to the low nibbles, bit 2c+1 to the high ones
            const __m128i blo = _mm_set1_epi8((char) (1 << (2*c)));
            const __m128i bhi = _mm_set1_epi8((char) (2 << (2*c)));
            for (int h = 0; h < 32; h += 16) {
                const __m128i b  = _mm_loadu_si128((const __m128i *) (x[i].qs + 32*c + h));
                const __m128i hm = _mm_loadu_si128((const __m128i *) (x[i].qh + h));
                const __m128i lo = _mm_or_si128(_mm_and_si128(b, m4), _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(hm, blo), blo), c16));
                const __m128i hi = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(b, 4), m4), _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(hm, bhi), bhi), c16));
                acc = sse2_add16(acc, _mm_unpacklo_epi8(lo, zero), _mm_unpackhi_epi8(lo, zero), scales[2*c],     y[i].qs + 64*c + h);
                acc = sse2_add16(acc, _mm_unpacklo_epi8(hi, zero), _mm_unpackhi_epi8(hi, zero), scales[2*c + 1], y[i].qs + 64*c + 32 + h);
            }
        }
        sumf += GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d * sse2_hsum_i32(acc);
        sumf -= GGML_CPU_FP16_TO_FP32(x[i].dmin) * y[i].d * sumi;
    }
    *s = sumf;
}

// widen signed bytes to int16 and add them in
static inline __m128i sse2_add16s(__m128i acc, __m128i w, int scale, const int8_t * q8) {
    return sse2_add16(acc, _mm_srai_epi16(_mm_unpacklo_epi8(w, w), 8), _mm_srai_epi16(_mm_unpackhi_epi8(w, w), 8), scale, q8);
}

static void sse2_dot_q6_K_q8_K(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy) {
    const block_q6_K * x = (const block_q6_K *) vx;
    const block_q8_K * y = (const block_q8_K *) vy;
    const __m128i m4  = _mm_set1_epi8(0x0F);
    const __m128i m2  = _mm_set1_epi8(0x30);
    const __m128i c32 = _mm_set1_epi8(32);
    float sumf = 0;
    for (int i = 0; i < n / QK_K; ++i) {
        __m128i acc = _mm_setzero_si128();
        for (int j = 0; j < 2; ++j) {       // 128 weights per pass
            for (int h = 0; h < 2; ++h) {
                const __m128i a = _mm_loadu_si128((const __m128i *) (x[i].ql + 64*j + 16*h));
                const __m128i b = _mm_loadu_si128((const __m128i *) (x[i].ql + 64*j + 32 + 16*h));
                const __m128i t = _mm_loadu_si128((const __m128i *) (x[i].qh + 32*j + 16*h));
                // low 4 bits from ql, high 2 bits from qh, then shift to -32..31
                const __m128i v0 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(a, m4), _mm_and_si128(_mm_slli_epi16(t, 4), m2)), c32);
                const __m128i v1 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(b, m4), _mm_and_si128(_mm_slli_epi16(t, 2), m2)), c32);
                const __m128i v2 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(a, 4), m4), _mm_and_si128(t, m2)), c32);
                const __m128i v3 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(b, 4), m4), _mm_and_si128(_mm_srli_epi16(t, 2), m2)), c32);
                const int8_t * sc = x[i].scales + 8*j;
                const int8_t * q8 = y[i].qs + 128*j + 16*h;
                acc = sse2_add16s(acc, v0, sc[0 + h], q8);
                acc = sse2_add16s(acc, v1, sc[2 + h], q8 + 32);
                acc = sse2_add16s(acc, v2, sc[4 + h], q8 + 64);
                acc = sse2_add16s(acc, v3, sc[6 + h], q8 + 96);
            }
        }
        sumf += GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d * sse2_hsum_i32(acc);
    }
    *s = sumf;
}

static void sse2_quantize_row_q8_K(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    block_q8_K * y = (block_q8_K *) vy;
    const __m128  absmask = _mm_castsi128_ps(_mm_set1_epi32(0x7FFFFFFF));
    const __m128i ones    = _mm_set1_epi16(1);
    for (int64_t i = 0; i < k / QK_K; ++i, x += QK_K) {
        __m128 vmax = _mm_setzero_ps();
        for (int j = 0; j < QK_K; j += 4) vmax = _mm_max_ps(_mm_and_ps(_mm_loadu_ps(x + j), absmask), vmax);
        vmax = _mm_max_ps(vmax, _mm_movehl_ps(vmax, vmax));
        vmax = _mm_max_ss(vmax, _mm_shuffle_ps(vmax, vmax, 1));
        const float amax = _mm_cvtss_f32(vmax);
        if (!amax) {
            y[i].d = 0;
            memset(y[i].qs, 0, QK_K);
            memset(y[i].bsums, 0, sizeof(y[i].bsums));
            continue;
        }
        int m = 0;
        while (m < QK_K - 1 && fabsf(x[m]) != amax) ++m; // first largest magnitude, keeps its sign
        const float iscale = -127.f / x[m];
        const __m128 vs = _mm_set1_ps(iscale);
        for (int j = 0; j < QK_K; j += 16) {
            const __m128i i0 = _mm_cvtps_epi32(_mm_mul_ps(vs, _mm_loadu_ps(x + j)));
            const __m128i i1 = _mm_cvtps_epi32(_mm_mul_ps(vs, _mm_loadu_ps(x + j + 4)));
            const __m128i i2 = _mm_cvtps_epi32(_mm_mul_ps(vs, _mm_loadu_ps(x + j + 8)));
            const __m128i i3 = _mm_cvtps_epi32(_mm_mul_ps(vs, _mm_loadu_ps(x + j + 12)));
            const __m128i w0 = _mm_packs_epi32(i0, i1);
            const __m128i w1 = _mm_packs_epi32(i2, i3);
            _mm_storeu_si128((__m128i *) (y[i].qs + j), _mm_packs_epi16(w0, w1));
            y[i].bsums[j / 16] = (int16_t) sse2_hsum_i32(_mm_add_epi32(_mm_madd_epi16(w0, ones), _mm_madd_epi16(w1, ones)));
        }
        y[i].d = 1 / iscale;
    }
}
