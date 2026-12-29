// One slice of a feed-forward block (up, gate, swiglu, then the matching columns of down), run the same way on every machine.
// Each machine returns its part of the sum behind the down matrix, so the block needs one round trip instead of two.
#pragma once
#include "split-proto.h"
#include <atomic>
#include <cstring>
#include <functional>
#include <memory>
#include <vector>

extern "C" bool sse2net_mul(const struct ggml_tensor * t, const void * act, int64_t n, float * out, int64_t stride, int64_t first, int64_t count);
extern "C" void ggml_vec_swiglu_f32(const int n, float * y, const float * x, const float * g);

namespace sse2ffn {

static const int64_t PIECE = 64, LOT = 32; // rows and vectors handled at a time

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

struct job {
    const ggml_tensor * up, * gate, * down; // down holds only the columns of this slice
    int64_t first, cols, n;                 // rows [first, first+cols) of up and gate, for n vectors
    const char * act;
    float * out;                            // n x down rows
    std::vector<float> h;
    std::vector<char> q;
    std::unique_ptr<std::atomic<int>[]> left;
    int64_t blocks, lots, pad, room = 0;
    int64_t down_rows() const { return down->ne[1]; }
    // a helper can send the first half of the sums while the second half is still being computed
    std::function<void()> half;
    std::atomic<int64_t> half_left{0};
    void half_done(int64_t r) { if (half && r < down_rows() / 2 && half_left.fetch_sub(PIECE, std::memory_order_acq_rel) == PIECE) half(); }

    // one thread, before the two rounds
    void prepare() {
        half_left = down_rows() / 2;
        blocks = cols / QK_K; lots = (n + LOT - 1) / LOT; pad = split_vectors(n);
        h.resize((size_t) (pad * cols));
        q.resize((size_t) (pad * blocks) * sizeof(block_q8_K));
        if (room < lots * blocks) { room = lots * blocks; left.reset(new std::atomic<int>[(size_t) room]); }
        for (int64_t i = 0; i < lots * blocks; i++) left[i].store((int) (QK_K / PIECE), std::memory_order_relaxed);
    }
    float * mid(int64_t b, int64_t v) { return h.data() + (b * pad + v) * QK_K; }

    // round 1: up, gate and swiglu for 64 rows; whoever completes a block of 256 also quantises it
    int64_t units1() const { return lots * blocks * (QK_K / PIECE); }
    void run1(int64_t unit) {
        const int64_t per = blocks * (QK_K / PIECE), lot = unit / per, b = unit % per / (QK_K / PIECE), at = unit % (QK_K / PIECE) * PIECE;
        const int64_t v0 = lot * LOT, nv = std::min(LOT, n - v0);
        const char * a = act + (size_t) (v0 * up->ne[0] / QK_K) * sizeof(block_q8_K);
        float u[LOT * PIECE], g[LOT * PIECE];
        sse2net_mul(up, a, nv, u, PIECE, first + b * QK_K + at, PIECE);
        sse2net_mul(gate, a, nv, g, PIECE, first + b * QK_K + at, PIECE);
        for (int64_t v = 0; v < nv; v++) ggml_vec_swiglu_f32((int) PIECE, mid(b, v0 + v) + at, g + v * PIECE, u + v * PIECE);
        if (left[lot * blocks + b].fetch_sub(1, std::memory_order_acq_rel) != 1) return;
        const size_t row = (size_t) blocks * sizeof(block_q8_K);
        for (int64_t v = v0; v < v0 + nv; v += 4) pack(mid(b, v), QK_K, std::min<int64_t>(4, v0 + nv - v), q.data() + (size_t) v * row, (size_t) b, QK_K);
    }

    // round 2, after all of round 1: 64 rows of down
    int64_t units2() const { return lots * (down->ne[1] / PIECE); }
    void run2(int64_t unit) {
        const int64_t per = down->ne[1] / PIECE, v0 = unit / per * LOT, r = unit % per * PIECE;
        sse2net_mul(down, q.data() + (size_t) (v0 * blocks) * sizeof(block_q8_K), std::min(LOT, n - v0), out + v0 * down->ne[1] + r, down->ne[1], r, PIECE);
        half_done(r);
    }
};

} // namespace sse2ffn
