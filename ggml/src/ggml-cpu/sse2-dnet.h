// One machine's heads of a delta-net layer, run the same way everywhere: their rows of q, k, v and z, the short convolution,
// the delta-net step, the output norm and gate, then the matching columns of the output matrix. The heads' running state stays
// where they are computed, and each machine returns its part of the output sum, so a layer needs one round trip.
#pragma once
#include "sse2-ffn.h"
#include "sse2-gdn.h"
#include <cmath>

extern "C" void ggml_vec_silu_f32(const int n, float * y, const float * x);

namespace sse2dnet {

using sse2ffn::PIECE;
using sse2ffn::LOT;

// weights and running state of `all` heads, of which a job computes some
struct layer {
    const ggml_tensor * in = nullptr, * z = nullptr; // rows of in: q of all heads, then k and v; z may be a matrix of its own or follow in the same one
    const float * ker = nullptr, * norm = nullptr; // convolution weights [taps][3 * all * dim], output norm [dim]
    float eps = 0;
    int64_t all = 0, dim = 0, taps = 0, pend = 0; // pend: tokens kept pending so that wrong guesses can be undone, or 0
    float * s = nullptr, * hist = nullptr;        // delta-net state [all][dim][dim], convolution inputs: the last taps-1, then the pending ones
    float * pk = nullptr, * pv = nullptr, * pgb = nullptr; // pending k and v [pend][all * dim], gates then betas [2 * pend][all]
    bool by_channel = false;                      // hist is [channel][time], as llama.cpp keeps it without undo, instead of [time][channel]

    int64_t wide() const { return all * dim; }
    int64_t times() const { return taps - 1 + pend; }
    int64_t step_t() const { return by_channel ? 1 : 3 * wide(); }
    int64_t step_c() const { return by_channel ? taps - 1 : 1; }
    size_t floats() const { return (size_t) (wide() * dim + times() * 3 * wide() + 2 * pend * wide() + 2 * pend * all); }
    // the whole state in one block, as the helpers keep and send it
    void place(float * p) {
        s = p; p += wide() * dim; hist = p; p += times() * 3 * wide();
        pk = p; p += pend * wide(); pv = p; p += pend * wide(); pgb = p;
        by_channel = false;
    }
};

// state of some heads from one place to another
static inline void copy_heads(const layer & to, int64_t h_to, const layer & from, int64_t h_from, int64_t heads) {
    const int64_t d = to.dim, w = heads * d;
    const size_t row = (size_t) w * sizeof(float);
    memcpy(to.s + h_to * d * d, from.s + h_from * d * d, (size_t) d * row);
    for (int64_t t = 0; t < to.times(); t++) for (int64_t p = 0; p < 3; p++) {
        float * o = to.hist + t * to.step_t() + (p * to.wide() + h_to * d) * to.step_c();
        const float * i = from.hist + t * from.step_t() + (p * from.wide() + h_from * d) * from.step_c();
        for (int64_t c = 0; c < w; c++) o[c * to.step_c()] = i[c * from.step_c()];
    }
    for (int64_t t = 0; t < to.pend; t++) {
        memcpy(to.pk + t * to.wide() + h_to * d, from.pk + t * from.wide() + h_from * d, row);
        memcpy(to.pv + t * to.wide() + h_to * d, from.pv + t * from.wide() + h_from * d, row);
    }
    for (int64_t t = 0; t < 2 * to.pend; t++) memcpy(to.pgb + t * to.all + h_to, from.pgb + t * from.all + h_from, (size_t) heads * sizeof(float));
}

// how much each head forgets and learns: two small Q8_0 matrices with one row per head, with ggml's own rounding
struct gates {
    std::vector<int8_t> q;    // [2 * heads][cols]: alpha rows, then beta rows
    std::vector<float> scale; // [2 * heads][cols / 32]
    const float * bias = nullptr, * a = nullptr;
    int64_t heads = 0, cols = 0;

    bool set(const ggml_tensor * alpha, const ggml_tensor * beta, const ggml_tensor * dt, const ggml_tensor * by) {
        if (!alpha || !beta || alpha->type != GGML_TYPE_Q8_0 || beta->type != GGML_TYPE_Q8_0 || !ggml_are_same_shape(alpha, beta) || dt->type != GGML_TYPE_F32 || by->type != GGML_TYPE_F32) return false;
        if (!ggml_backend_buffer_is_host(alpha->buffer) || !ggml_backend_buffer_is_host(beta->buffer)) return false; // rows in another order
        heads = alpha->ne[1]; cols = alpha->ne[0];
        const int64_t blocks = cols / QK8_0;
        q.resize((size_t) (2 * heads * cols));
        scale.resize((size_t) (2 * heads * blocks));
        for (int64_t r = 0; r < 2 * heads; r++) {
            const ggml_tensor * t = r < heads ? alpha : beta;
            const block_q8_0 * x = (const block_q8_0 *) ((const char *) t->data + (size_t) (r % heads) * t->nb[1]);
            for (int64_t b = 0; b < blocks; b++) {
                memcpy(q.data() + r * cols + b * QK8_0, x[b].qs, QK8_0);
                scale[(size_t) (r * blocks + b)] = ggml_fp16_to_fp32(x[b].d);
            }
        }
        bias = (const float *) dt->data; a = (const float *) by->data;
        return true;
    }

    // the part of the sums that belongs to blocks [b0, b1) of a token's input, for all rows
    void part(const block_q8_0 * x, const float * x_scale, int64_t b0, int64_t b1, float * sums) const {
        const int64_t blocks = cols / QK8_0;
        for (int64_t r = 0; r < 2 * heads; r++) {
            const int8_t * w = q.data() + r * cols;
            const float * d = scale.data() + r * blocks;
            float sum = 0;
            for (int64_t b = b0; b < b1; b++) sum += (float) dot(w + b * QK8_0, x[b].qs) * (d[b] * x_scale[b]);
            sums[r] = sum;
        }
    }
    // from the whole sums to the gates and betas of heads [first, first + some)
    void finish(const float * sums, int64_t first, int64_t some, float * gate, float * beta) const {
        for (int64_t h = first; h < first + some; h++) {
            const float s = sums[h] + bias[h];
            gate[h] = (s > 20.0f ? s : log1pf(expf(s))) * a[h];
            beta[h] = 1.f / (1.f + expf(-sums[heads + h]));
        }
    }
    static int dot(const int8_t * w, const int8_t * x) {
        __m128i acc = _mm_setzero_si128();
        for (int k = 0; k < QK8_0; k += 16) {
            const __m128i u = _mm_loadu_si128((const __m128i *) (w + k)), v = _mm_loadu_si128((const __m128i *) (x + k));
            const __m128i ul = _mm_srai_epi16(_mm_unpacklo_epi8(u, u), 8), uh = _mm_srai_epi16(_mm_unpackhi_epi8(u, u), 8);
            const __m128i vl = _mm_srai_epi16(_mm_unpacklo_epi8(v, v), 8), vh = _mm_srai_epi16(_mm_unpackhi_epi8(v, v), 8);
            acc = _mm_add_epi32(acc, _mm_add_epi32(_mm_madd_epi16(ul, vl), _mm_madd_epi16(uh, vh)));
        }
        acc = _mm_add_epi32(acc, _mm_shuffle_epi32(acc, 0x4e));
        acc = _mm_add_epi32(acc, _mm_shuffle_epi32(acc, 0xb1));
        return _mm_cvtsi128_si32(acc);
    }

    // rows [from, to) for one quantised token: gates to gate[head], betas to beta[head]
    void run(const block_q8_0 * x, const float * x_scale, int64_t from, int64_t to, float * gate, float * beta) const {
        const int64_t blocks = cols / QK8_0;
        for (int64_t r = from; r < to; r++) {
            const int8_t * w = q.data() + r * cols;
            const float * d = scale.data() + r * blocks;
            float sum = 0;
            for (int64_t b = 0; b < blocks; b++) {
                sum += (float) dot(w + b * QK8_0, x[b].qs) * (d[b] * x_scale[b]);
            }
            if (r < heads) {
                sum += bias[r];
                gate[r] = (sum > 20.0f ? sum : log1pf(expf(sum))) * a[r];
            } else {
                beta[r - heads] = 1.f / (1.f + expf(-sum));
            }
        }
    }
};

struct job {
    layer * l;
    const ggml_tensor * out;      // only the columns of these heads
    int64_t first, heads, n;      // heads [first, first+heads) of the layer, for n tokens
    int64_t n_rep;                // pending tokens that turned out right
    bool keep, last;              // these tokens may be undone later; last: their output is wanted, not only the new state
    const char * act;
    const float * gate, * beta;   // [n][step], starting at the first of these heads
    int64_t step;
    float * sum;                  // n x out rows
    std::vector<float> raw, fin;
    std::vector<char> q;
    std::unique_ptr<std::atomic<int>[]> left;
    std::atomic<int64_t> next[5];
    int64_t cols, blocks, lots, pad, room = 0;
    int64_t down_rows() const { return out->ne[1]; }
    sse2ffn::slicer parts;
    bool chips = false;           // the graphics chip may help
    sse2ffn::chip qkvz, back;

    // one thread, before the rounds; the other threads may start once it is done
    void prepare() {
        cols = heads * l->dim; blocks = cols / QK_K; lots = (n + LOT - 1) / LOT; pad = split_vectors(n);
        raw.resize((size_t) (pad * 4 * cols));
        fin.resize((size_t) (pad * cols));
        q.resize((size_t) (pad * blocks) * sizeof(block_q8_K));
        if (room < blocks) { room = blocks; left.reset(new std::atomic<int>[(size_t) room]); }
        for (int64_t i = 0; i < blocks; i++) left[i].store((int) (QK_K / l->dim), std::memory_order_relaxed);
        for (auto & x : next) x.store(0, std::memory_order_relaxed);
        const ggml_tensor * t[4];
        int64_t from[4], many[4];
        for (int i = 0; i < 4; i++) { const int64_t p = turn(i); t[i] = own(p) ? l->z : l->in; from[i] = (own(p) ? 0 : p) * l->wide() + first * l->dim; many[i] = cols; }
        const int64_t zero = 0, rows = out->ne[1];
        qkvz.plan(sse2ffn::chip::NET_IN, 4, t, from, many, chips ? n : 0, false);
        back.plan(sse2ffn::chip::NET_OUT, 1, &out, &zero, &rows, chips && last ? n : 0, true);
    }
    bool own(int64_t part) const { return part == 3 && l->z != l->in; } // z in a matrix of its own
    int64_t turn(int i) const { return l->z != l->in ? (i + 3) % 4 : i; } // the order of the parts: the first one is never the chip's, the others are alike
    float * mid(int64_t b, int64_t v) { return fin.data() + (b * pad + v) * QK_K; }

    // the three rounds, by any number of threads; the first and the last end with a barrier
    // 64 rows of q, k, v or z
    template <typename Barrier> void round1(int ith, const Barrier & barrier) {
        int64_t here = 0;
        for (int p = 0; p < 4; p++) here += qkvz.here(p);
        share_step(qkvz, act, next, lots, here, 4 * cols - here, ith, barrier, [&](int64_t lot, int64_t at, bool its) {
            const int64_t v0 = lot * LOT, nv = std::min(LOT, n - v0);
            int p = 0;
            for (int64_t k; at >= (k = its ? cols - qkvz.here(p) : qkvz.here(p)); p++) at -= k;
            if (its) at += qkvz.here(p);
            float * o = raw.data() + (v0 * 4 + turn(p)) * cols + at;
            if (its) qkvz.get(p, v0, nv, at, PIECE, o, 4 * cols);
            else sse2net_mul(qkvz.t[p], act + (size_t) (v0 * l->in->ne[0] / QK_K) * sizeof(block_q8_K), nv, o, 4 * cols, qkvz.first[p] + at, PIECE);
        });
    }
    void round2() { for (int64_t i; (i = next[2].fetch_add(1, std::memory_order_relaxed)) < heads;) head(i); }
    // 64 rows of the output matrix
    template <typename Barrier> void round3(int ith, const Barrier & barrier) {
        if (!last) { barrier(); return; } // the first thread sets up the next step right after this
        share_step(back, q.data(), next + 3, lots, back.here(0), back.take[0], ith, barrier, [&](int64_t lot, int64_t r, bool its) {
            const int64_t v0 = lot * LOT, nv = std::min(LOT, n - v0), rows = out->ne[1];
            if (its) r += back.here(0);
            if (its) back.get(0, v0, nv, r, PIECE, sum + v0 * rows + r, rows);
            else sse2net_mul(out, q.data() + (size_t) (v0 * blocks) * sizeof(block_q8_K), nv, sum + v0 * rows + r, rows, r, PIECE);
            parts.done(sum, rows, v0, nv, r);
        });
    }

    // x scaled to root mean square 1, with ggml's own rounding
    static float scale_of(const float * x, int64_t d, float eps) {
        double t = 0;
        for (int64_t i = 0; i < d; i++) t += (double) (x[i] * x[i]);
        const float mean = (float) (t / (double) d);
        return 1.0f / sqrtf(mean + eps);
    }

    // everything of one head between the two matrices, for all tokens
    void head(int64_t h) {
        const int64_t d = l->dim, w = l->wide(), T = l->taps - 1, me = first + h;
        static thread_local std::vector<float> buf;
        static thread_local std::vector<const float *> src;
        static thread_local std::vector<sse2gdn_token> rep, tok;
        buf.resize((size_t) ((3 * n + T + 1) * d));
        src.resize((size_t) (T + n));
        rep.resize((size_t) n_rep);
        tok.resize((size_t) n);
        float * win = buf.data() + 3 * n * d, * tmp = win + T * d;
        for (int64_t p = 0; p < 3; p++) {
            const int64_t chan = p * w + me * d, st = l->step_t(), sc = l->step_c();
            float * hist = l->hist + chan * sc;
            for (int64_t j = 0; j < T; j++) {
                src[(size_t) j] = hist + (n_rep + j) * st;
                if (sc == 1) continue;
                for (int64_t i = 0; i < d; i++) win[j * d + i] = hist[(n_rep + j) * st + i * sc];
                src[(size_t) j] = win + j * d;
            }
            for (int64_t t = 0; t < n; t++) src[(size_t) (T + t)] = raw.data() + (t * 4 + p) * cols + h * d;
            for (int64_t t = 0; t < n; t++) {
                float * y = buf.data() + (p * n + t) * d;
                for (int64_t i = 0; i < d; i += 4) {
                    __m128 a = _mm_setzero_ps();
                    for (int64_t k = 0; k <= T; k++) a = _mm_add_ps(a, _mm_mul_ps(_mm_loadu_ps(src[(size_t) (t + k)] + i), _mm_loadu_ps(l->ker + k * 3 * w + chan + i)));
                    _mm_storeu_ps(y + i, a);
                }
                ggml_vec_silu_f32((int) d, y, y);
                if (p == 2) continue;
                const __m128 a = _mm_set1_ps(scale_of(y, d, l->eps / (float) d)), b = _mm_set1_ps(1.0f / sqrtf((float) d));
                for (int64_t i = 0; i < d; i += 4) _mm_storeu_ps(y + i, _mm_mul_ps(_mm_mul_ps(_mm_loadu_ps(y + i), a), b));
            }
            // the window after the kept tokens moves to the front (never over a row still to be read), the new tokens behind it if they may be undone
            for (int64_t j = 0; j < (keep ? T + n : T); j++) {
                const float * from = src[(size_t) (keep ? j : n + j)];
                for (int64_t i = 0; i < d; i++) hist[j * st + i * sc] = from[i];
            }
        }
        for (int64_t t = 0; t < n_rep; t++) {
            rep[(size_t) t] = { l->pk + t * w + me * d, l->pv + t * w + me * d, nullptr, nullptr, expf(l->pgb[t * l->all + me]), l->pgb[(l->pend + t) * l->all + me] };
        }
        const int64_t share = QK_K / d, b = h / share;
        for (int64_t t = 0; t < n; t++) {
            const float * x = buf.data() + t * d;
            tok[(size_t) t] = { x + n * d, x + 2 * n * d, x, mid(b, t) + h % share * d, expf(gate[t * step + h]), beta[t * step + h] };
        }
        float * s = l->s + me * d * d;
        sse2gdn_head(d, s, s, keep, rep.data(), n_rep, tok.data(), n, 1.0f / sqrtf((float) d));
        for (int64_t t = 0; keep && t < n; t++) {
            memcpy(l->pk + t * w + me * d, tok[(size_t) t].k, (size_t) d * sizeof(float));
            memcpy(l->pv + t * w + me * d, tok[(size_t) t].v, (size_t) d * sizeof(float));
            l->pgb[t * l->all + me] = gate[t * step + h];
            l->pgb[(l->pend + t) * l->all + me] = beta[t * step + h];
        }
        if (!last) return;
        for (int64_t t = 0; t < n; t++) {
            float * o = tok[(size_t) t].out;
            const __m128 a = _mm_set1_ps(scale_of(o, d, l->eps));
            ggml_vec_silu_f32((int) d, tmp, raw.data() + (t * 4 + 3) * cols + h * d);
            for (int64_t i = 0; i < d; i += 4) {
                _mm_storeu_ps(o + i, _mm_mul_ps(_mm_mul_ps(_mm_mul_ps(_mm_loadu_ps(o + i), a), _mm_loadu_ps(l->norm + i)), _mm_loadu_ps(tmp + i)));
            }
        }
        if (left[b].fetch_sub(1, std::memory_order_acq_rel) != 1) return; // whoever completes a block of 256 quantises it
        const size_t row = (size_t) blocks * sizeof(block_q8_K);
        for (int64_t v = 0; v < n; v += 4) sse2ffn::pack(mid(b, v), QK_K, std::min<int64_t>(4, n - v), q.data() + (size_t) v * row, (size_t) b, QK_K);
    }
};

} // namespace sse2dnet
