// Delta-net step (GGML_OP_GATED_DELTA_NET) one state row at a time, for x86 with SSE2 and no AVX.
// Each row goes through all tokens in the first cache level and is written once, straight to where it is kept.
// The sums run in the same order as ggml's own loops, so every bit of the result is the same.

#pragma once
#include <emmintrin.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <vector>

#define SSE2GDN_MAX_ROW 512

struct sse2gdn_token {
    const float * k, * v, * q; // q and out are unused for replayed tokens
    float * out;
    float g, beta;
};

// adds 8 partial sums in the order of GGML_F32x4_REDUCE: the last four as (0+1) + (2+3)
#define SSE2GDN_REDUCE(res) do { \
    s0 = _mm_add_ps(s0, s4); s1 = _mm_add_ps(s1, s5); s2 = _mm_add_ps(s2, s6); s3 = _mm_add_ps(s3, s7); \
    s0 = _mm_add_ps(s0, s2); s1 = _mm_add_ps(s1, s3); s0 = _mm_add_ps(s0, s1); \
    s0 = _mm_add_ps(s0, _mm_shuffle_ps(s0, s0, 0xB1)); res = _mm_cvtss_f32(_mm_add_ss(s0, _mm_movehl_ps(s0, s0))); } while (0)
#define SSE2GDN_ZERO __m128 s0 = _mm_setzero_ps(), s1 = s0, s2 = s0, s3 = s0, s4 = s0, s5 = s0, s6 = s0, s7 = s0

// out = in * g, returns the dot product of out and k
static inline float sse2gdn_decay(float * out, const float * in, float g, const float * k, int64_t n) {
    const __m128 vg = _mm_set1_ps(g);
    SSE2GDN_ZERO;
    float res;
#define X(j) { const __m128 r = _mm_mul_ps(_mm_loadu_ps(in + i + 4*j), vg); _mm_store_ps(out + i + 4*j, r); s##j = _mm_add_ps(s##j, _mm_mul_ps(r, _mm_loadu_ps(k + i + 4*j))); }
    for (int64_t i = 0; i < n; i += 32) { X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7) }
#undef X
    SSE2GDN_REDUCE(res);
    return res;
}

// row += k * d, then row *= g; returns the dot product of the row with k2: the end of one token and the start of the next
static inline float sse2gdn_add_decay(float * row, const float * k, float d, float g, const float * k2, int64_t n) {
    const __m128 vd = _mm_set1_ps(d), vg = _mm_set1_ps(g);
    SSE2GDN_ZERO;
    float res;
#define X(j) { const __m128 r = _mm_mul_ps(_mm_add_ps(_mm_mul_ps(_mm_loadu_ps(k + i + 4*j), vd), _mm_loadu_ps(row + i + 4*j)), vg); \
    _mm_store_ps(row + i + 4*j, r); s##j = _mm_add_ps(s##j, _mm_mul_ps(r, _mm_loadu_ps(k2 + i + 4*j))); }
    for (int64_t i = 0; i < n; i += 32) { X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7) }
#undef X
    SSE2GDN_REDUCE(res);
    return res;
}

// out = in + k * d
static inline void sse2gdn_add(float * out, const float * in, const float * k, float d, int64_t n) {
    const __m128 vd = _mm_set1_ps(d);
    for (int64_t i = 0; i < n; i += 4) {
        _mm_storeu_ps(out + i, _mm_add_ps(_mm_mul_ps(_mm_loadu_ps(k + i), vd), _mm_loadu_ps(in + i)));
    }
}

// out = in + k * d, returns the dot product of out and q
static inline float sse2gdn_update(float * out, const float * in, const float * k, float d, const float * q, int64_t n) {
    const __m128 vd = _mm_set1_ps(d);
    SSE2GDN_ZERO;
    float res;
#define X(j) { const __m128 r = _mm_add_ps(_mm_mul_ps(_mm_loadu_ps(k + i + 4*j), vd), _mm_loadu_ps(in + i + 4*j)); \
    _mm_storeu_ps(out + i + 4*j, r); s##j = _mm_add_ps(s##j, _mm_mul_ps(r, _mm_loadu_ps(q + i + 4*j))); }
    for (int64_t i = 0; i < n; i += 32) { X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7) }
#undef X
    SSE2GDN_REDUCE(res);
    return res;
}

// all rows of one head for one group of tokens; kept (may be null) gets the rows after the replay, dst (may be null) after all tokens
static inline void sse2gdn_rows(int64_t n, const float * state, float * dst, float * kept, const struct sse2gdn_token * rep, int64_t n_rep,
        const struct sse2gdn_token * tok, int64_t n_new, float scale) {
    alignas(64) float row[SSE2GDN_MAX_ROW];
    for (int64_t j = 0; j < n; j++) {
        const float * r = state + j*n;
#if defined(__GNUC__)
        for (int64_t i = 0; i < n; i += 16) { __builtin_prefetch(r + 2*n + i); }
#endif
        if (n_rep > 0) {
            float sum = sse2gdn_decay(row, r, rep[0].g, rep[0].k, n);
            for (int64_t t = 0; t + 1 < n_rep; t++) {
                sum = sse2gdn_add_decay(row, rep[t].k, (rep[t].v[j] - sum) * rep[t].beta, rep[t + 1].g, rep[t + 1].k, n);
            }
            sse2gdn_add(row, row, rep[n_rep - 1].k, (rep[n_rep - 1].v[j] - sum) * rep[n_rep - 1].beta, n);
            r = row;
        }
        if (kept && kept + j*n != r) { memcpy(kept + j*n, r, n * sizeof(float)); }
        for (int64_t t = 0; t < n_new; t++) {
            const float sum = sse2gdn_decay(row, r, tok[t].g, tok[t].k, n);
            r = row;
            float * to = dst && t == n_new - 1 ? dst + j*n : row; // the last step writes the row where it is kept
            tok[t].out[j] = sse2gdn_update(to, row, tok[t].k, (tok[t].v[j] - sum) * tok[t].beta, tok[t].q, n) * scale;
        }
    }
}

// one head: n_rep replayed tokens, then n_new new ones; dst gets the state after the replay (keep) or after all tokens
// ggml keeps the tokens of a head 8 KB apart, where they push each other out of the first cache level: more than a few are packed in groups
#define SSE2GDN_GROUP 16
static inline void sse2gdn_head(int64_t n, const float * state, float * dst, bool keep, const struct sse2gdn_token * rep, int64_t n_rep,
        const struct sse2gdn_token * tok, int64_t n_new, float scale) {
    if (n_rep + n_new <= 4) {
        sse2gdn_rows(n, state, keep ? nullptr : dst, keep ? dst : nullptr, rep, n_rep, tok, n_new, scale);
        return;
    }
    alignas(64) static thread_local float pack[SSE2GDN_GROUP * 4 * SSE2GDN_MAX_ROW], pack_rep[SSE2GDN_GROUP * 2 * SSE2GDN_MAX_ROW];
    static thread_local std::vector<float> running; // state between the groups when dst has to stay as it was after the replay
    struct sse2gdn_token r[SSE2GDN_GROUP], g[SSE2GDN_GROUP];
    const size_t bytes = n * sizeof(float);
    const bool pack_r = n_rep <= SSE2GDN_GROUP;
    for (int64_t t = 0; pack_r && t < n_rep; t++) {
        float * k = pack_rep + 2*t*n;
        memcpy(k, rep[t].k, bytes); memcpy(k + n, rep[t].v, bytes);
        r[t] = rep[t]; r[t].k = k; r[t].v = k + n;
    }
    if (keep && n_new > SSE2GDN_GROUP) { running.resize(n * n); }
    for (int64_t a = 0; a < n_new; a += SSE2GDN_GROUP) {
        const int64_t c = n_new - a < SSE2GDN_GROUP ? n_new - a : SSE2GDN_GROUP;
        const bool last = a + c == n_new;
        for (int64_t t = 0; t < c; t++) {
            float * k = pack + 4*t*n;
            memcpy(k, tok[a + t].k, bytes); memcpy(k + n, tok[a + t].q, bytes); memcpy(k + 2*n, tok[a + t].v, bytes);
            g[t] = tok[a + t]; g[t].k = k; g[t].q = k + n; g[t].v = k + 2*n; g[t].out = k + 3*n;
        }
        float * now = keep ? (last ? nullptr : running.data()) : dst;
        sse2gdn_rows(n, a == 0 ? state : keep ? running.data() : dst, now, a == 0 && keep ? dst : nullptr, pack_r ? r : rep, a == 0 ? n_rep : 0, g, c, scale);
        for (int64_t t = 0; t < c; t++) { memcpy(tok[a + t].out, g[t].out, bytes); }
    }
}
