// One machine's heads of a normal attention layer, run the same way everywhere: their rows of q and the output gate, the keys and values
// those heads read, norms, rotation, the look back over earlier tokens, the gate, then the matching columns of the output matrix.
// Every machine keeps the keys and values it reads as plain floats, so nothing is converted while looking back.
// Rounds exactly like llama.cpp's own steps do for fewer than 64 tokens at a time.
#pragma once
#include "sse2-ffn.h"
#include <sys/mman.h>
#include <algorithm>
#include <cmath>

extern "C" void sse2attn_rope_table(const int32_t * op_params, int64_t dim, const int32_t * pos, int64_t stride, float * table); // in ops.cpp

namespace sse2attn {

using sse2ffn::PIECE;
using sse2ffn::LOT;

static const int64_t MAX_DIM = 1024, CELLS = 64; // largest head, earlier tokens handled at a time

struct layer {
    const ggml_tensor * q = nullptr, * k = nullptr, * v = nullptr; // q: rows of each head, then of its gate
    int64_t q_first = 0;                             // the head q starts with
    int64_t all = 0, kv_all = 0, dim = 0, cells = 0; // heads, key heads, numbers per head, most tokens remembered
    int32_t rope[16] = {};                           // settings of llama.cpp's rotation step
    float eps = 0, scale = 0;
    const float * q_norm = nullptr, * k_norm = nullptr;
    std::vector<std::shared_ptr<float>> past;        // per key head: [cells][key, value], only touched pages take memory

    int64_t ratio() const { return all / kv_all; }
    int64_t turned() const { return rope[1]; }       // the first numbers of a head carry the position
    float * at(int64_t kv, int64_t cell) const { return past[(size_t) kv].get() + cell * 2 * dim; }
    bool make_room(int64_t kv) {
        past.resize((size_t) kv_all);
        if (past[(size_t) kv]) return true;
        const size_t bytes = (size_t) (cells * 2 * dim) * sizeof(float);
        void * p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (p == MAP_FAILED) return false;
        madvise(p, bytes, MADV_HUGEPAGE);
        past[(size_t) kv] = std::shared_ptr<float>((float *) p, [bytes](float * x) { munmap(x, bytes); });
        return true;
    }
};

// what a request says about its n tokens, as it travels: how many outputs are wanted and which, cells, positions, how many runs of cells each token reads, the runs
struct plan {
    std::vector<int32_t> raw;
    std::vector<int32_t> at; // first run of each token
    const int32_t * want = nullptr, * cell = nullptr, * pos = nullptr, * run = nullptr;
    int64_t n = 0, m = 0;

    // false if it doesn't fit the layer
    bool read(int64_t tokens, int64_t cells) {
        n = tokens;
        const int64_t size = (int64_t) raw.size();
        if (size < 1 || raw[0] < 0 || raw[0] > n) return false;
        m = raw[0];
        if (size < 1 + m + 6 * n) return false;
        want = raw.data() + 1; cell = want + m; pos = cell + n;
        const int32_t * count = pos + 4 * n;
        run = count + n;
        at.assign((size_t) n + 1, 0);
        for (int64_t t = 0; t < n; t++) {
            if (count[t] < 0 || count[t] > cells || cell[t] < 0 || cell[t] >= cells) return false;
            at[(size_t) t + 1] = at[(size_t) t] + count[t];
        }
        if (size != 1 + m + 6 * n + 2 * (int64_t) at[(size_t) n]) return false;
        for (int64_t r = 0; r < at[(size_t) n]; r++) if (run[2 * r] < 0 || run[2 * r] >= run[2 * r + 1] || run[2 * r + 1] > cells) return false;
        for (int64_t w = 0; w < m; w++) if (want[w] < (w ? want[w - 1] + 1 : 0) || want[w] >= n) return false;
        return true;
    }
    int64_t first_wanted(int64_t t) const { return std::lower_bound(want, want + m, (int32_t) t) - want; }
};

// cosines then sines for each token; the layers of one pass share them
struct turns {
    std::vector<int32_t> key;
    std::vector<float> table;
    const float * get(const layer & l, const int32_t * pos, int64_t n) {
        std::vector<int32_t> now(pos, pos + 4 * n);
        now.insert(now.end(), l.rope, l.rope + 16);
        now.push_back((int32_t) l.dim);
        if (now != key) {
            table.resize((size_t) (n * l.turned()));
            for (int64_t t = 0; t < n; t++) sse2attn_rope_table(l.rope, l.dim, pos + t, n, table.data() + t * l.turned());
            key.swap(now);
        }
        return table.data();
    }
};

// x to root mean square 1, times the weights
static inline void norm(float * x, const float * w, int64_t d, float eps) {
    double sum = 0;
    for (int64_t i = 0; i < d; i++) sum += (double) (x[i] * x[i]);
    const float mean = (float) (sum / (double) d);
    const __m128 a = _mm_set1_ps(1.0f / sqrtf(mean + eps));
    for (int64_t i = 0; i < d; i += 4) _mm_storeu_ps(x + i, _mm_mul_ps(_mm_mul_ps(_mm_loadu_ps(x + i), a), _mm_loadu_ps(w + i)));
}

static inline void turn(float * x, const float * table, int64_t d) {
    const int64_t half = d / 2;
    for (int64_t i = 0; i < half; i += 4) {
        const __m128 a = _mm_loadu_ps(x + i), b = _mm_loadu_ps(x + half + i), c = _mm_loadu_ps(table + i), s = _mm_loadu_ps(table + half + i);
        _mm_storeu_ps(x + i,        _mm_sub_ps(_mm_mul_ps(a, c), _mm_mul_ps(b, s)));
        _mm_storeu_ps(x + half + i, _mm_add_ps(_mm_mul_ps(a, s), _mm_mul_ps(b, c)));
    }
}

// adds in the same order as ggml_vec_dot_f16_f32 without AVX: 64 numbers at a time
static inline float dot(const float * x, const float * y, int64_t d) {
    double sum = 0;
    for (int64_t i = 0; i < d; i += 64, x += 64, y += 64) {
        const auto two = [&](int j) { return _mm_add_ps(_mm_mul_ps(_mm_loadu_ps(x + 32 + j), _mm_loadu_ps(y + 32 + j)), _mm_mul_ps(_mm_loadu_ps(x + j), _mm_loadu_ps(y + j))); };
        const __m128 a = _mm_add_ps(_mm_add_ps(two(0), two(16)), _mm_add_ps(two(8),  two(24)));
        const __m128 b = _mm_add_ps(_mm_add_ps(two(4), two(20)), _mm_add_ps(two(12), two(28)));
        const __m128 c = _mm_add_ps(a, b), t = _mm_add_ps(c, _mm_shuffle_ps(c, c, 0xB1)); // 0+1 and 2+3
        sum += _mm_cvtss_f32(_mm_add_ss(t, _mm_movehl_ps(t, t)));
    }
    return (float) sum;
}

// running softmax of one head and token
struct look { float most = -INFINITY, sum = 0; };

// cells [from, to) of one key head, one after the other
static inline void look_back(const layer & l, int64_t kv, int64_t from, int64_t to, const float * q, float * acc, look & s) {
    const int64_t d = l.dim;
    for (int64_t c = from; c < to; c++) {
        const float * key = l.at(kv, c), * value = key + d;
        const float score = dot(key, q, d) * l.scale;
        if (score > s.most) {
            const float less = expf(s.most - score);
            const __m128 a = _mm_set1_ps(less);
            s.most = score;
            for (int64_t i = 0; i < d; i += 4) _mm_storeu_ps(acc + i, _mm_add_ps(_mm_loadu_ps(value + i), _mm_mul_ps(_mm_loadu_ps(acc + i), a)));
            s.sum = s.sum * less + 1.0f;
        } else {
            const float part = expf(score - s.most);
            const __m128 a = _mm_set1_ps(part);
            for (int64_t i = 0; i < d; i += 4) _mm_storeu_ps(acc + i, _mm_add_ps(_mm_mul_ps(_mm_loadu_ps(value + i), a), _mm_loadu_ps(acc + i)));
            s.sum = s.sum + part;
        }
    }
}

struct job {
    layer * l;
    const ggml_tensor * out;   // only the columns of these heads
    const plan * p;
    const float * table;       // rotation of every token of the plan
    int64_t first, heads;      // heads [first, first+heads)
    int64_t kv0, kvs;          // key heads whose keys and values are computed here, the others are in place already
    int64_t t0, n;             // tokens [t0, t0+n) of the plan
    const char * act;          // from token t0 on
    float * sum;               // [wanted tokens][out rows]
    std::function<void(int64_t kv, int64_t t, const ggml_fp16_t * key_value)> save; // new keys and values in llama.cpp's own format
    int64_t w0, m;             // the wanted ones among these tokens
    std::vector<float> raw_q, raw_kv, fin;
    std::vector<char> q8;
    std::unique_ptr<std::atomic<int>[]> left;
    std::atomic<int64_t> next[5];
    int64_t cols, blocks, lots, wlots, wpad, qrows, krows, room = 0;
    int64_t down_rows() const { return out->ne[1]; }
    sse2ffn::slicer parts;
    bool chips = false;        // the graphics chip may help
    sse2ffn::chip ask, back;   // with q, and with the output matrix

    // key heads that heads [first, first+heads) read
    void keys_of_heads() { kv0 = first / l->ratio(); kvs = (first + heads - 1) / l->ratio() + 1 - kv0; }

    // one thread, before the rounds; the other threads may start once it is done
    void prepare() {
        w0 = p->first_wanted(t0); m = p->first_wanted(t0 + n) - w0;
        cols = heads * l->dim; blocks = cols / QK_K; qrows = heads * 2 * l->dim; krows = kvs * 2 * l->dim;
        lots = (n + LOT - 1) / LOT; wlots = (m + LOT - 1) / LOT; wpad = split_vectors(m);
        raw_q.resize((size_t) (split_vectors(n) * qrows));
        raw_kv.resize((size_t) (split_vectors(n) * krows));
        fin.resize((size_t) (wpad * cols));
        q8.resize((size_t) (wpad * blocks) * sizeof(block_q8_K));
        if (room < lots * kvs) { room = lots * kvs; left.reset(new std::atomic<int>[(size_t) room]); }
        for (int64_t i = 0; i < lots * kvs; i++) left[i].store((int) (2 * l->dim / PIECE), std::memory_order_relaxed);
        for (auto & x : next) x.store(0, std::memory_order_relaxed);
        const int64_t from = (first - l->q_first) * 2 * l->dim, zero = 0, rows = out->ne[1];
        ask.plan(sse2ffn::chip::LOOK_IN, 1, &l->q, &from, &qrows, chips ? n : 0, true);
        back.plan(sse2ffn::chip::LOOK_OUT, 1, &out, &zero, &rows, chips ? m : 0, true);
    }
    float * mid(int64_t b, int64_t w) { return fin.data() + (b * wpad + w) * QK_K; }

    // the three rounds, by any number of threads; the first and the last end with a barrier
    template <typename Barrier> void round1(int ith, const Barrier & barrier) {
        share_step(ask, act, next, lots, ask.here(0) + krows, ask.take[0], ith, barrier, [&](int64_t lot, int64_t at, bool its) {
            const int64_t v0 = lot * LOT, here = ask.here(0);
            if (its) ask.get(0, v0, std::min(LOT, n - v0), here + at, PIECE, raw_q.data() + v0 * qrows + here + at, qrows);
            else rows(lot, at < here ? at : at - here + qrows);
        });
    }
    void round2() { for (int64_t i; (i = next[2].fetch_add(1, std::memory_order_relaxed)) < blocks * wlots;) block(i / wlots, i % wlots * LOT); }
    // 64 rows of the output matrix
    template <typename Barrier> void round3(int ith, const Barrier & barrier) {
        share_step(back, q8.data(), next + 3, wlots, back.here(0), back.take[0], ith, barrier, [&](int64_t lot, int64_t r, bool its) {
            const int64_t v0 = lot * LOT, nv = std::min(LOT, m - v0), all = out->ne[1];
            if (its) r += back.here(0);
            if (its) back.get(0, v0, nv, r, PIECE, sum + v0 * all + r, all);
            else sse2net_mul(out, q8.data() + (size_t) (v0 * blocks) * sizeof(block_q8_K), nv, sum + v0 * all + r, all, r, PIECE);
            parts.done(sum, all, v0, nv, r);
        });
    }

    // 64 rows of q, k or v; whoever completes the key and value of a head puts them in their cells
    void rows(int64_t lot, int64_t at) {
        const int64_t v0 = lot * LOT, nv = std::min(LOT, n - v0), d = l->dim;
        const char * a = act + (size_t) (v0 * l->q->ne[0] / QK_K) * sizeof(block_q8_K);
        if (at < qrows) {
            sse2net_mul(l->q, a, nv, raw_q.data() + v0 * qrows + at, qrows, (first - l->q_first) * 2 * d + at, PIECE);
            return;
        }
        at -= qrows;
        const int64_t kv = at / (2 * d), in = at % (2 * d);
        sse2net_mul(in < d ? l->k : l->v, a, nv, raw_kv.data() + v0 * krows + at, krows, (kv0 + kv) * d + in % d, PIECE);
        if (left[lot * kvs + kv].fetch_sub(1, std::memory_order_acq_rel) != 1) return;
        ggml_fp16_t h[2 * MAX_DIM];
        for (int64_t t = v0; t < v0 + nv; t++) {
            float * x = raw_kv.data() + t * krows + kv * 2 * d;
            norm(x, l->k_norm, d, l->eps);
            turn(x, table + (t0 + t) * l->turned(), l->turned());
            ggml_cpu_fp32_to_fp16(x, h, 2 * d);
            ggml_cpu_fp16_to_fp32(h, l->at(kv0 + kv, p->cell[t0 + t]), 2 * d);
            if (save) save(kv0 + kv, t0 + t, h);
        }
    }

    // 256 columns of what goes into the output matrix, for up to 32 wanted tokens from w1 on
    void block(int64_t b, int64_t w1) {
        const int64_t d = l->dim, share = QK_K / d, nw = std::min(LOT, m - w1);
        static thread_local std::vector<float> qs, acc;
        static thread_local std::vector<look> st;
        qs.resize((size_t) (nw * QK_K));
        acc.assign((size_t) (nw * QK_K), 0.0f);
        st.assign((size_t) (nw * share), look());
        int64_t lo = l->cells, hi = 0;
        for (int64_t w = 0; w < nw; w++) {
            const int64_t t = p->want[w0 + w1 + w];
            for (int64_t i = 0; i < share; i++) {
                float * x = qs.data() + w * QK_K + i * d;
                memcpy(x, raw_q.data() + (t - t0) * qrows + (b * share + i) * 2 * d, (size_t) d * sizeof(float));
                norm(x, l->q_norm, d, l->eps);
                turn(x, table + t * l->turned(), l->turned());
            }
            for (int64_t r = p->at[(size_t) t]; r < p->at[(size_t) t + 1]; r++) { lo = std::min<int64_t>(lo, p->run[2 * r]); hi = std::max<int64_t>(hi, p->run[2 * r + 1]); }
        }
        for (int64_t c = lo; c < hi; c += CELLS) for (int64_t w = 0; w < nw; w++) { // a few cells for every token, so they are read from memory once
            const int64_t t = p->want[w0 + w1 + w];
            for (int64_t r = p->at[(size_t) t]; r < p->at[(size_t) t + 1]; r++) {
                const int64_t from = std::max<int64_t>(c, p->run[2 * r]), to = std::min<int64_t>(c + CELLS, p->run[2 * r + 1]);
                for (int64_t i = 0; from < to && i < share; i++) {
                    look_back(*l, (first + b * share + i) / l->ratio(), from, to, qs.data() + w * QK_K + i * d, acc.data() + w * QK_K + i * d, st[(size_t) (w * share + i)]);
                }
            }
        }
        for (int64_t w = 0; w < nw; w++) for (int64_t i = 0; i < share; i++) {
            const float sum = st[(size_t) (w * share + i)].sum, a = sum == 0.0f ? 0.0f : 1.0f / sum;
            const float * x = acc.data() + w * QK_K + i * d, * g = raw_q.data() + (p->want[w0 + w1 + w] - t0) * qrows + (b * share + i) * 2 * d + d;
            float * o = mid(b, w1 + w) + i * d;
            for (int64_t j = 0; j < d; j++) o[j] = x[j] * a * (1.f / (1.f + expf(-g[j])));
        }
        const size_t row = (size_t) blocks * sizeof(block_q8_K);
        for (int64_t w = w1; w < w1 + nw; w += 4) sse2ffn::pack(mid(b, w), QK_K, std::min<int64_t>(4, w1 + nw - w), q8.data() + (size_t) w * row, (size_t) b, QK_K);
    }
};

} // namespace sse2attn
