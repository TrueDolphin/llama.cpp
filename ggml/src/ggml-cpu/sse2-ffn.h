// One slice of a feed-forward block (up, gate, swiglu, then the matching columns of down), run the same way on every machine.
// Each machine returns its part of the sum behind the down matrix, so the block needs one round trip instead of two.
#pragma once
#include "split-proto.h"
#include <emmintrin.h>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <vector>

extern "C" bool sse2net_mul(const struct ggml_tensor * t, const void * act, int64_t n, float * out, int64_t stride, int64_t first, int64_t count);
extern "C" void ggml_vec_swiglu_f32(const int n, float * y, const float * x, const float * g);

// the graphics chip's side, in sse2-gpu-layer.h; it needs a copy of its rows first, stage returns how many of the last ones it has
extern "C" int64_t sse2gpu_layer_stage(const struct ggml_tensor * const * t, const int64_t * first, const int64_t * rows, int parts);
extern "C" bool sse2gpu_layer_begin(const struct ggml_tensor * const * t, const int64_t * first, const int64_t * take, int count, const void * act, int64_t n, bool joined);
extern "C" double sse2gpu_layer_finish(const float ** sums); // returns the ms it had to wait, less than 0 if the chip doesn't answer
extern "C" bool sse2gpu_layer_pair();
extern "C" bool sse2gpu_layer_single(); // can it do a single vector?

namespace sse2ffn {

static const int64_t PIECE = 64, LOT = 32; // rows and vectors handled at a time

// The chip's part of one step: the last rows of up to 4 matrices with the same input, for all vectors but a single one left over.
// Its numbers are the processor's, bit for bit, so any division gives the same result; the one measured to be the fastest is used.
struct chip {
    // times per vector of the divisions tried so far, in sixteenths of what the chip may have
    struct tuner {
        enum { LEVELS = 16 };
        double ms[LEVELS + 1] = {};
        int n[LEVELS + 1] = {}, best = LEVELS * 5 / 8, now = 0, calls = 0;
        uint32_t dice = 1;
        int next() { // mostly the best one, sometimes one near it
            dice = dice * 1664525 + 1013904223;
            const uint32_t r = dice >> 16;
            now = best;
            if (r % (++calls < 100 ? 3 : 16) == 0) { static const int step[] = { -3, -2, -1, -1, 1, 1, 2, 3 }; now += step[r / 256 % 8]; }
            return now = std::min<int>(std::max(now, 1), LEVELS);
        }
        void took(double t) {
            if (n[now]) t = std::min(t, 2 * ms[now]); // something else ran in between
            ms[now] += (t - ms[now]) * std::max(0.05, 1.0 / ++n[now]);
            for (int i = 1; i <= LEVELS; i++) if (n[i] > 2 && (n[best] == 0 || ms[i] < ms[best])) best = i;
        }
    };
    // long batches come too rarely to try divisions: there both sides should simply end at the same time
    struct balance {
        double share = 0.8, grow = 0.15; // of what the chip may have
        bool more = true;
        void took(double part, double cpu, double wait) { // part: the chip's rows of all; ms
            const bool early = wait < 0.03 * cpu; // the chip had ended before the processor
            if (early != more) grow = std::max(0.02, grow / 2);
            more = early;
            if (early) share *= 1 + grow;
            else { const double chip = part / (cpu + wait), own = (1 - part) / cpu; share *= chip / (chip + own) / part; }
            share = std::min(1.0, std::max(0.1, share));
        }
    };
    enum { FFN_IN, FFN_OUT, NET_IN, NET_OUT, LOOK_IN, LOOK_OUT, SCORES, STEPS };
    bool on = false, joined = false;
    int64_t take[4] = {}, apart[4];                   // rows of each matrix
    int count = 0;
    int64_t n = 0, nc = 0, rows[4], first[4]; // vectors, those the chip computes
    const ggml_tensor * t[4];
    const float * sums[4];
    const char * act = nullptr;
    tuner * tune = nullptr;
    balance * even_out = nullptr;
    int64_t t0 = 0, t1 = 0;
    int step = 0, lot = 0;                  // which step, and which class of n
    std::vector<float> spare;
    double handed = 0;

    // one thread: rows [first, first+rows) of each matrix are this machine's; even: the same number of rows of each goes to the chip,
    // otherwise all but the first matrix are one matrix there, whose last rows it computes: it is only fast with many rows at a time
    void plan(int which, int k, const ggml_tensor * const * ts, const int64_t * from, const int64_t * many, int64_t vectors, bool even) {
        static const char * env = getenv("GGML_GPU_LAYERS_MIN");
        static const double least = env ? atof(env) : 1e6; // smaller steps aren't worth the hand-over
        static const char * env1 = getenv("GGML_GPU_LAYERS_MIN1");
        static const double least1 = env1 ? atof(env1) : 2e6; // for a single vector, which costs the processor more per weight
        static tuner tuners[STEPS][3][6]; // by weight type and class of n
        static balance balances[STEPS][3];
        on = false;
        n = vectors; nc = n % 4 == 1 ? n - 1 : split_vectors(n); count = k;
        double work = 0;
        for (int i = 0; i < k; i++) { t[i] = ts[i]; first[i] = from[i]; rows[i] = many[i]; take[i] = 0; work += (double) (many[i] * ts[i]->ne[0]); }
        if (n < 1 || work * 4 < least) return;
        int64_t cap[4]; // the copies are made at the first use whatever n is, so llama.cpp's warm-up run makes them
        joined = !even;
        if (joined) {
            if (sse2gpu_layer_stage(t + 1, first + 1, rows + 1, k - 1) < PIECE) return;
            for (int i = 0; i < k; i++) cap[i] = i ? rows[i] : 0;
        } else for (int i = 0; i < k; i++) if ((cap[i] = sse2gpu_layer_stage(t + i, first + i, rows + i, 1)) < PIECE) return;
        if (n == 1 && sse2gpu_layer_single()) nc = 1;
        if (n == 2 && sse2gpu_layer_pair()) nc = 2;
        if (nc < 1 || nc > 512 || (nc == 1 ? work < least1 : work * (double) nc < least)) return;
        step = which; lot = nc == 1 ? 4 : nc == 2 ? 5 : nc <= 4 ? 0 : nc <= 8 ? 1 : nc <= 16 ? 2 : nc <= 32 ? 3 : 6;
        const int kind = ts[k - 1]->type == GGML_TYPE_Q4_K ? 0 : ts[k - 1]->type == GGML_TYPE_Q5_K ? 1 : 2;
        tune = lot < 6 ? &tuners[step][kind][lot] : nullptr;
        even_out = lot < 6 ? nullptr : &balances[step][kind];
        int64_t can = 0;
        for (int i = 0; i < k; i++) can += cap[i] / PIECE;
        if (even) { can = cap[0] / PIECE; for (int i = 1; i < k; i++) can = std::min(can, cap[i] / PIECE); }
        const int64_t pieces = std::max<int64_t>(1, tune ? (can * tune->next() + tuner::LEVELS / 2) / tuner::LEVELS : std::min(can, (int64_t) ((double) can * even_out->share + 0.5)));
        for (int64_t i = k - 1, left = pieces * PIECE; i >= 0; i--) { take[i] = std::min(cap[i], left); if (joined) left -= take[i]; }
        on = true;
    }
    bool has(int i, int64_t row) const { return on && row >= rows[i] - take[i]; }
    int64_t here(int i) const { return on ? rows[i] - take[i] : rows[i]; } // the first rows are computed here

    // thread 0
    void begin(const char * a) {
        act = a;
        if (!on) return;
        t1 = ggml_time_us();
        int64_t together = 0;
        for (int i = 0; i < count; i++) { apart[i] = take[i]; together += take[i]; }
        if (!(joined ? sse2gpu_layer_begin(t + 1, first + 1, &together, 1, act, nc, true) : sse2gpu_layer_begin(t, first, take, count, act, nc, false))) {
            instead();
            t0 = 0;
            return;
        }
        t0 = ggml_time_us();
        handed = (double) (t0 - t1) / 1e3;
    }
    void instead() { // never seen, but then the chip's work is done here
        int64_t all = 0, at = 0;
        for (int i = 0; i < count; i++) all += take[i] * nc;
        spare.resize((size_t) all);
        for (int i = 0; i < count; i++) {
            if (take[i]) sse2net_mul(t[i], act, nc, spare.data() + at, take[i], first[i] + rows[i] - take[i], take[i]);
            sums[i] = spare.data() + at; at += take[i] * nc;
        }
    }
    void finish() {
        if (!on || !t0) return;
        const int64_t t2 = ggml_time_us();
        const double wait = sse2gpu_layer_finish(sums);
        if (wait < 0) return instead();
        if (joined) { // the rows of all matrices are in one row
            int64_t at = 0;
            for (int i = 0; i < count; i++) at += take[i];
            for (int i = count - 1; i >= 0; i--) { apart[i] = at; sums[i] = sums[0]; }
            for (int i = 0, off = 0; i < count; off += (int) take[i++]) sums[i] += off;
        }
        const int64_t t3 = ggml_time_us();
        if (tune) tune->took((double) (t3 - t1) / 1e3 / (double) nc);
        else {
            double its = 0, all = 0;
            for (int i = 0; i < count; i++) { its += (double) take[i]; all += (double) rows[i]; }
            even_out->took(its / all, (double) (t2 - t0) / 1e3, wait);
        }
        static const bool log = getenv("GGML_GPU_SCORE_LOG") != nullptr;
        if (log) {
            double its = 0, all = 0;
            for (int i = 0; i < count; i++) { its += (double) take[i]; all += (double) rows[i]; }
            report(its / all, (double) (t2 - t0) / 1e3, wait, (double) (t3 - t2) / 1e3 - wait);
        }
        static const bool check = getenv("GGML_GPU_LAYERS_VERIFY") != nullptr;
        if (check) verify();
    }
    void report(double part, double cpu, double wait, double fetch) {
        static struct { int n; double sum[5]; } all[STEPS][7] = {};
        static const char * const names[] = { "feed-forward in", "feed-forward out", "delta-net in", "delta-net out", "attention in", "attention out", "draft scoring" };
        auto & x = all[step][lot];
        const double now[5] = { part, handed, cpu, wait, fetch };
        for (int i = 0; i < 5; i++) x.sum[i] += now[i];
        if (++x.n < 200) return;
        fprintf(stderr, "gpu-layers: %-16s %3d vectors: %2.0f %% on the chip; hand-over %.2f, own rows %.2f, waiting %.2f, fetching %.2f ms\n", names[step], (int) nc, x.sum[0] / x.n * 100, x.sum[1] / x.n, x.sum[2] / x.n, x.sum[3] / x.n, x.sum[4] / x.n);
        x = {};
    }
    // GGML_GPU_LAYERS_VERIFY=1: the chip's numbers against the processor's
    void verify() {
        static long long seen = 0, bad = 0, steps = 0;
        for (int i = 0; i < count; i++) if (take[i]) {
            spare.resize((size_t) (nc * take[i]));
            sse2net_mul(t[i], act, nc, spare.data(), take[i], first[i] + rows[i] - take[i], take[i]);
            for (int64_t k = 0; k < std::min(n, nc) * take[i]; k++, seen++) if (memcmp(&spare[(size_t) k], sums[i] + k / take[i] * apart[i] + k % take[i], sizeof(float)) != 0 && bad++ < 5) {
                fprintf(stderr, "gpu-layers: %s, vector %d of %d, row %d: %.9g on the chip, %.9g here\n", t[i]->name, (int) (k / take[i]), (int) n, (int) (first[i] + rows[i] - take[i] + k % take[i]), sums[i][k / take[i] * apart[i] + k % take[i]], spare[(size_t) k]);
            }
        }
        if (++steps % 500 == 0) fprintf(stderr, "gpu-layers: %lld numbers compared in %lld steps, %lld differ\n", seen, steps, bad);
    }
    // any thread, afterwards: rows [row, row+many) of matrix i, all of them the chip's, for vectors [v0, v0+nv)
    void get(int i, int64_t v0, int64_t nv, int64_t row, int64_t many, float * out, int64_t stride) const {
        const int64_t k = std::min(nv, std::max<int64_t>(0, nc - v0));
        for (int64_t v = 0; v < k; v++) memcpy(out + v * stride, sums[i] + (v0 + v) * apart[i] + row - (rows[i] - take[i]), (size_t) many * sizeof(float));
        if (k < nv) sse2net_mul(t[i], act + (size_t) ((v0 + k) * t[i]->ne[0] / QK_K) * sizeof(block_q8_K), nv - k, out + k * stride, stride, first[i] + row, many);
    }
};

// one matrix step by all threads: the first rows here while the chip does the last ones, then what is left to do with those; work(lot, row, from the chip)
template <typename Barrier, typename Work>
static inline void share_step(chip & c, const char * act, std::atomic<int64_t> * next, int64_t lots, int64_t here, int64_t there, int ith, const Barrier & barrier, const Work & work) {
    const bool on = c.on;
    if (ith == 0) c.begin(act);
    for (int64_t i, k = here / PIECE; (i = next[0].fetch_add(1, std::memory_order_relaxed)) < lots * k;) work(i / k, i % k * PIECE, false);
    barrier();
    if (!on) return;
    if (ith == 0) c.finish();
    barrier();
    for (int64_t i, k = there / PIECE; (i = next[1].fetch_add(1, std::memory_order_relaxed)) < lots * k;) work(i / k, i % k * PIECE, true);
    barrier();
}

// k (1 to 4) float vectors of cols values, stride apart, into the layout the matrix routines read, from block `at` of the row on
static inline void pack(const float * x, int64_t stride, int64_t k, char * q, size_t at, int64_t cols) {
    if (k == 1) {
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(x, q + at * sizeof(block_q8_K), cols);
    } else if (k == 4 && stride == cols) {
        ggml_quantize_mat_q8_K_4x8(x, q + at * sizeof(block_q8_Kx4), cols);
    } else { // 2 or 3 vectors are padded with zeros to 4
        static thread_local std::vector<float> pad;
        pad.assign((size_t) (4 * cols), 0.0f);
        for (int64_t i = 0; i < k; i++) memcpy(pad.data() + i * cols, x + i * stride, (size_t) cols * sizeof(float));
        ggml_quantize_mat_q8_K_4x8(pad.data(), q + at * sizeof(block_q8_Kx4), cols);
    }
}

// 64 sums in 16 bits, the largest becomes 32767; both sides round the same way, so results don't depend on who computed them
static inline void shorten(const float * x, split_short & o) {
    const __m128 sign = _mm_castsi128_ps(_mm_set1_epi32(0x7FFFFFFF));
    __m128 m = _mm_setzero_ps();
    for (int i = 0; i < PIECE; i += 4) m = _mm_max_ps(m, _mm_and_ps(_mm_loadu_ps(x + i), sign));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    const float most = _mm_cvtss_f32(m);
    o.scale = most / 32767.0f;
    const __m128 by = _mm_set1_ps(o.scale > 0 ? 1.0f / o.scale : 0.0f);
    for (int i = 0; i < PIECE; i += 8) {
        const __m128i a = _mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(x + i), by)), c = _mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(x + i + 4), by));
        _mm_storeu_si128((__m128i *) (o.x + i), _mm_packs_epi32(a, c));
    }
}

static inline void lengthen(const split_short & o, float * x) {
    const __m128 by = _mm_set1_ps(o.scale);
    for (int i = 0; i < PIECE; i += 8) {
        const __m128i v = _mm_loadu_si128((const __m128i *) (o.x + i));
        _mm_storeu_ps(x + i,     _mm_mul_ps(_mm_cvtepi32_ps(_mm_srai_epi32(_mm_unpacklo_epi16(v, v), 16)), by));
        _mm_storeu_ps(x + i + 4, _mm_mul_ps(_mm_cvtepi32_ps(_mm_srai_epi32(_mm_unpackhi_epi16(v, v), 16)), by));
    }
}

// tells a helper which slices of the sums are complete, so it can send them while the rest is still being computed
struct slicer {
    split_short * box = nullptr; // the sums in 16 bits go here too, for k vectors
    int64_t k = 0;
    std::function<void(int64_t)> ready; // called with the slice, by whichever thread finishes it; not for the last one
    std::atomic<int64_t> left[SPLIT_SLICES];
    int64_t each = 0, count = 0;
    void start(int64_t rows, int64_t slices, std::function<void(int64_t)> f) {
        ready = std::move(f); count = slices; each = rows / slices;
        for (auto & x : left) x.store(each, std::memory_order_relaxed);
    }
    // rows [r, r + PIECE) of vectors [v0, v0 + nv) are done
    void done(const float * sums, int64_t rows, int64_t v0, int64_t nv, int64_t r) {
        for (int64_t v = v0; box && v < v0 + nv; v++) shorten(sums + v * rows + r, box[r / PIECE * k + v]);
        if (ready && r / each < count - 1 && left[r / each].fetch_sub(PIECE, std::memory_order_acq_rel) == PIECE) ready(r / each);
    }
};

struct job {
    const ggml_tensor * up, * gate, * down; // down holds only the columns of this slice
    int64_t first, cols, n;                 // rows [first, first+cols) of up and gate, for n vectors
    const char * act;
    float * out;                            // n x down rows
    bool chips = false;                     // the graphics chip may help
    std::vector<float> h;
    std::vector<char> q;
    std::unique_ptr<std::atomic<int>[]> left;
    std::atomic<int64_t> next[4];
    int64_t blocks, lots, pad, room = 0;
    int64_t down_rows() const { return down->ne[1]; }
    slicer parts;
    chip in, last;

    // one thread, before the two rounds
    void prepare() {
        blocks = cols / QK_K; lots = (n + LOT - 1) / LOT; pad = split_vectors(n);
        h.resize((size_t) (pad * cols));
        q.resize((size_t) (pad * blocks) * sizeof(block_q8_K));
        if (room < lots * blocks) { room = lots * blocks; left.reset(new std::atomic<int>[(size_t) room]); }
        for (int64_t i = 0; i < lots * blocks; i++) left[i].store((int) (QK_K / PIECE), std::memory_order_relaxed);
        for (auto & x : next) x.store(0, std::memory_order_relaxed);
        const ggml_tensor * t[2] = { up, gate };
        const int64_t from[2] = { first, first }, many[2] = { cols, cols }, zero = 0, rows = down->ne[1];
        in.plan(chip::FFN_IN, 2, t, from, many, chips ? n : 0, true);
        last.plan(chip::FFN_OUT, 1, &down, &zero, &rows, chips ? n : 0, true);
    }
    float * mid(int64_t b, int64_t v) { return h.data() + (b * pad + v) * QK_K; }

    // round 1: up, gate and swiglu for 64 rows; whoever completes a block of 256 also quantises it
    template <typename Barrier> void round1(int ith, const Barrier & barrier) {
        share_step(in, act, next, lots, in.here(0), in.take[0], ith, barrier, [&](int64_t lot, int64_t at, bool its) {
            const int64_t v0 = lot * LOT, nv = std::min(LOT, n - v0);
            const char * a = act + (size_t) (v0 * up->ne[0] / QK_K) * sizeof(block_q8_K);
            float u[LOT * PIECE], g[LOT * PIECE];
            if (its) {
                at += in.here(0);
                in.get(0, v0, nv, at, PIECE, u, PIECE);
                in.get(1, v0, nv, at, PIECE, g, PIECE);
            } else {
                sse2net_mul(up, a, nv, u, PIECE, first + at, PIECE);
                sse2net_mul(gate, a, nv, g, PIECE, first + at, PIECE);
            }
            const int64_t b = at / QK_K;
            for (int64_t v = 0; v < nv; v++) ggml_vec_swiglu_f32((int) PIECE, mid(b, v0 + v) + at % QK_K, g + v * PIECE, u + v * PIECE);
            if (left[lot * blocks + b].fetch_sub(1, std::memory_order_acq_rel) != 1) return;
            const size_t row = (size_t) blocks * sizeof(block_q8_K);
            for (int64_t v = v0; v < v0 + nv; v += 4) pack(mid(b, v), QK_K, std::min<int64_t>(4, v0 + nv - v), q.data() + (size_t) v * row, (size_t) b, QK_K);
        });
    }

    // round 2: 64 rows of down
    template <typename Barrier> void round2(int ith, const Barrier & barrier) {
        share_step(last, q.data(), next + 2, lots, last.here(0), last.take[0], ith, barrier, [&](int64_t lot, int64_t r, bool its) {
            const int64_t v0 = lot * LOT, nv = std::min(LOT, n - v0), rows = down->ne[1];
            if (its) r += last.here(0);
            if (its) last.get(0, v0, nv, r, PIECE, out + v0 * rows + r, rows);
            else sse2net_mul(down, q.data() + (size_t) (v0 * blocks) * sizeof(block_q8_K), nv, out + v0 * rows + r, rows, r, PIECE);
            parts.done(out, rows, v0, nv, r);
        });
    }
};

} // namespace sse2ffn
