// One machine's heads of a normal attention layer, run the same way everywhere: their rows of q and the output gate, the keys and values
// those heads read, norms, rotation, the look back over earlier tokens, the gate, then the matching columns of the output matrix.
// Every machine keeps the keys and values it reads: as plain floats, or with GGML_SPLIT_PAST=8 in 8 bits, a quarter of the memory.
// Rounds exactly like llama.cpp's own steps do for fewer than 64 tokens at a time.
#pragma once
#include "sse2-ffn.h"
#include <sys/mman.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <type_traits>

extern "C" void sse2attn_rope_table(const int32_t * op_params, int64_t dim, const int32_t * pos, int64_t stride, float * table); // in ops.cpp

namespace sse2attn {

using sse2ffn::PIECE;
using sse2ffn::LOT;

static const int64_t MAX_DIM = 1024, CELLS = 16; // largest head, earlier tokens handled at a time: few enough for the first cache

// Hadamard rotation, its own inverse: spreads a few large numbers over all, so that 8 bits are enough. Leaves products of two rotated vectors as they were. d: a power of 2
static inline void spread(float * x, int64_t d) {
    for (int64_t i = 0; i < d; i += 4) {
        const __m128 v = _mm_loadu_ps(x + i), a = _mm_add_ps(_mm_shuffle_ps(v, v, 0xA0), _mm_xor_ps(_mm_shuffle_ps(v, v, 0xF5), _mm_setr_ps(0.0f, -0.0f, 0.0f, -0.0f)));
        _mm_storeu_ps(x + i, _mm_add_ps(_mm_movelh_ps(a, a), _mm_xor_ps(_mm_movehl_ps(a, a), _mm_setr_ps(0.0f, 0.0f, -0.0f, -0.0f))));
    }
    for (int64_t h = 4; h < d; h *= 2) for (int64_t i = 0; i < d; i += 2 * h) for (int64_t j = i; j < i + h; j += 4) {
        const __m128 a = _mm_loadu_ps(x + j), b = _mm_loadu_ps(x + j + h);
        _mm_storeu_ps(x + j, _mm_add_ps(a, b)); _mm_storeu_ps(x + j + h, _mm_sub_ps(a, b));
    }
    const __m128 s = _mm_set1_ps(1.0f / sqrtf((float) d));
    for (int64_t i = 0; i < d; i += 4) _mm_storeu_ps(x + i, _mm_mul_ps(_mm_loadu_ps(x + i), s));
}

// 8-bit whole numbers and the size of one, which it returns
static inline float shrink(const float * x, int8_t * o, int64_t d) {
    const __m128 plus = _mm_castsi128_ps(_mm_set1_epi32(0x7fffffff));
    __m128 m = _mm_setzero_ps();
    for (int64_t i = 0; i < d; i += 4) m = _mm_max_ps(m, _mm_and_ps(_mm_loadu_ps(x + i), plus));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m)); m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    const float most = _mm_cvtss_f32(m);
    const __m128 a = _mm_set1_ps(most > 0 ? 127.0f / most : 0.0f);
    const auto four = [&](int64_t i) { return _mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(x + i), a)); };
    for (int64_t i = 0; i < d; i += 16) _mm_storeu_si128((__m128i *) (o + i), _mm_packs_epi16(_mm_packs_epi32(four(i), four(i + 4)), _mm_packs_epi32(four(i + 8), four(i + 12))));
    return most / 127.0f;
}
// for tests with plain floats: GGML_SPLIT_ROUND=<bits of keys>,<bits of values>,<numbers per size> rounds as if stored that way, 0 bits: exact
static inline void rough(float * x, int64_t d, int what) {
    static const std::vector<int> set = [] { std::vector<int> o(3, 0); if (const char * e = getenv("GGML_SPLIT_ROUND")) sscanf(e, "%d,%d,%d", &o[0], &o[1], &o[2]); return o; }();
    if (!set[(size_t) what] || set[2] <= 0) return;
    const float top = (float) ((1 << (set[(size_t) what] - 1)) - 1);
    spread(x, d);
    for (int64_t g = 0; g < d; g += set[2]) {
        float most = 0;
        for (int64_t i = g; i < g + set[2]; i++) most = std::max(most, std::fabs(x[i]));
        if (most > 0) for (int64_t i = g; i < g + set[2]; i++) x[i] = nearbyintf(x[i] * (top / most)) * (most / top);
    }
    spread(x, d);
}
static inline void grow(const int8_t * x, float * o, int64_t d) {
    for (int64_t i = 0; i < d; i += 16) {
        const __m128i v = _mm_loadu_si128((const __m128i *) (x + i)), a = _mm_unpacklo_epi8(v, v), b = _mm_unpackhi_epi8(v, v);
        _mm_storeu_ps(o + i,      _mm_cvtepi32_ps(_mm_srai_epi32(_mm_unpacklo_epi16(a, a), 24)));
        _mm_storeu_ps(o + i + 4,  _mm_cvtepi32_ps(_mm_srai_epi32(_mm_unpackhi_epi16(a, a), 24)));
        _mm_storeu_ps(o + i + 8,  _mm_cvtepi32_ps(_mm_srai_epi32(_mm_unpacklo_epi16(b, b), 24)));
        _mm_storeu_ps(o + i + 12, _mm_cvtepi32_ps(_mm_srai_epi32(_mm_unpackhi_epi16(b, b), 24)));
    }
}

struct layer {
    const ggml_tensor * q = nullptr, * k = nullptr, * v = nullptr; // q: rows of each head, then of its gate
    int64_t q_first = 0;                             // the head q starts with
    int64_t all = 0, kv_all = 0, dim = 0, cells = 0; // heads, key heads, numbers per head, most tokens remembered
    int32_t rope[16] = {};                           // settings of llama.cpp's rotation step
    float eps = 0, scale = 0;
    const float * q_norm = nullptr, * k_norm = nullptr;
    bool small = false;                              // rotated, 8 bits and one size per key or value
    std::vector<std::shared_ptr<char>> past;         // per key head: all keys, all values, then their sizes; only touched pages take memory

    int64_t ratio() const { return all / kv_all; }
    int64_t turned() const { return rope[1]; }       // the first numbers of a head carry the position
    size_t step() const { return (size_t) dim * (small ? 1 : sizeof(float)); }
    char * at(int64_t kv, int64_t what, int64_t cell) const { return past[(size_t) kv].get() + (size_t) (what * cells + cell) * step(); } // what: 0 key, 1 value
    float & size_at(int64_t kv, int64_t what, int64_t cell) const { return ((float *) at(kv, 2, 0))[2 * cell + what]; }
    float size_of(int64_t kv, int64_t what, int64_t cell) const { return small ? size_at(kv, what, cell) : 1.0f; }
    // a key and its value, as plain floats one after the other
    void put(int64_t kv, int64_t cell, const float * x) const {
        for (int64_t what = 0; what < 2; what++, x += dim) {
            if (small) { float r[MAX_DIM]; memcpy(r, x, (size_t) dim * sizeof(float)); spread(r, dim); size_at(kv, what, cell) = shrink(r, (int8_t *) at(kv, what, cell), dim); }
            else { memcpy(at(kv, what, cell), x, step()); rough((float *) at(kv, what, cell), dim, (int) what); }
        }
    }
    // keys or values of n cells without their sizes, in place or in room
    const float * get(int64_t kv, int64_t what, int64_t cell, int64_t n, float * room) const {
        if (!small) return (const float *) at(kv, what, cell);
        grow((const int8_t *) at(kv, what, cell), room, n * dim);
        return room;
    }
    bool make_room(int64_t kv) {
        past.resize((size_t) kv_all);
        if (past[(size_t) kv]) return true;
        const char * bits = getenv("GGML_SPLIT_PAST");
        if (std::all_of(past.begin(), past.end(), [](const std::shared_ptr<char> & p) { return !p; })) small = bits && atoi(bits) == 8 && dim >= 16 && (dim & (dim - 1)) == 0;
        const size_t bytes = (size_t) (cells * 2) * (step() + (small ? sizeof(float) : 0)) + 64; // the last sizes are read in fours
        void * p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (p == MAP_FAILED) return false;
        madvise(p, bytes, MADV_HUGEPAGE);
        past[(size_t) kv] = std::shared_ptr<char>((char *) p, [bytes](char * x) { munmap(x, bytes); });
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

// weights below e^-FAR of the largest one seen so far are left out: with a million earlier tokens they could add up to 1 part in 70,000
static const float FAR = getenv("GGML_SPLIT_FAR") ? (float) atof(getenv("GGML_SPLIT_FAR")) : 25.0f;

// plain keys and values of the few cells in work; a value is only fetched if some token needs it
struct near {
    std::vector<float> keys, values;
    const float * key = nullptr, * value[CELLS];
    int64_t kv = 0, c0 = 0;
    void go(const layer & l, int64_t head, int64_t from, int64_t to) {
        kv = head; c0 = from;
        keys.resize((size_t) (CELLS * l.dim)); values.resize((size_t) (CELLS * l.dim));
        key = l.get(kv, 0, from, to - from, keys.data());
        std::fill(value, value + CELLS, nullptr);
    }
    const float * value_of(const layer & l, int64_t c) {
        const float *& v = value[c - c0];
        if (!v) v = l.get(kv, 1, c, 1, values.data() + (c - c0) * l.dim);
        return v;
    }
};

// cells [from, to) of one key head, first all scores, then the values one after the other
static inline void look_back(const layer & l, near & x, int64_t from, int64_t to, const float * q, float * acc, look & s) {
    const int64_t d = l.dim;
    float scores[CELLS];
    for (int64_t c = from; c < to; c++) scores[c - from] = dot(x.key + (c - x.c0) * d, q, d) * (l.scale * l.size_of(x.kv, 0, c));
    for (int64_t c = from; c < to; c++) {
        const float score = scores[c - from];
        if (score - s.most < -FAR) continue;
        const float * value = x.value_of(l, c);
        const __m128 size = _mm_set1_ps(l.size_of(x.kv, 1, c));
        if (score > s.most) {
            const float less = expf(s.most - score);
            const __m128 a = _mm_set1_ps(less);
            s.most = score;
            for (int64_t i = 0; i < d; i += 4) _mm_storeu_ps(acc + i, _mm_add_ps(_mm_mul_ps(_mm_loadu_ps(value + i), size), _mm_mul_ps(_mm_loadu_ps(acc + i), a)));
            s.sum = s.sum * less + 1.0f;
        } else {
            const float part = expf(score - s.most);
            const __m128 a = _mm_mul_ps(_mm_set1_ps(part), size);
            for (int64_t i = 0; i < d; i += 4) _mm_storeu_ps(acc + i, _mm_add_ps(_mm_mul_ps(_mm_loadu_ps(value + i), a), _mm_loadu_ps(acc + i)));
            s.sum = s.sum + part;
        }
    }
}

// The same with keys and values in 8 bits, in whole numbers: 4 scores at a time, then 16 values at a time.
struct near8 {
#ifndef LOOK_AHEAD
#define LOOK_AHEAD 512
#endif
    static const int64_t AHEAD = LOOK_AHEAD;      // bytes fetched ahead of use: a page boundary stops the processor's own fetching
    std::vector<int16_t> room;                    // [cells][key], then for each two cells their values, taken alternately
    int64_t kv = 0, c0 = 0;
    int16_t * key(int64_t i, int64_t d) { return room.data() + i * d; }
    int16_t * pair(int64_t i, int64_t d) { return room.data() + (CELLS + 2 * i) * d; }
    static void wide(__m128i a, __m128i b, int16_t * o) { // two cells' bytes to pairs of 16 bits
        const __m128i lo = _mm_unpacklo_epi8(a, b), hi = _mm_unpackhi_epi8(a, b);
        _mm_store_si128((__m128i *) o,        _mm_srai_epi16(_mm_unpacklo_epi8(lo, lo), 8));
        _mm_store_si128((__m128i *) (o + 8),  _mm_srai_epi16(_mm_unpackhi_epi8(lo, lo), 8));
        _mm_store_si128((__m128i *) (o + 16), _mm_srai_epi16(_mm_unpacklo_epi8(hi, hi), 8));
        _mm_store_si128((__m128i *) (o + 24), _mm_srai_epi16(_mm_unpackhi_epi8(hi, hi), 8));
    }
    void go(const layer & l, int64_t head, int64_t from, int64_t to) {
        const int64_t d = l.dim, n = to - from;
        kv = head; c0 = from;
        room.resize((size_t) (2 * CELLS * d));
        const __m128i * k = (const __m128i *) l.at(kv, 0, from);
        for (int64_t i = 0; i < n * d; i += 16, k++) {
            if (i % 64 == 0) _mm_prefetch((const char *) k + AHEAD, _MM_HINT_T0);
            const __m128i x = _mm_load_si128(k);
            _mm_store_si128((__m128i *) (room.data() + i),     _mm_srai_epi16(_mm_unpacklo_epi8(x, x), 8));
            _mm_store_si128((__m128i *) (room.data() + i + 8), _mm_srai_epi16(_mm_unpackhi_epi8(x, x), 8));
        }
        for (int64_t c = 0; c < n; c += 2) {
            const __m128i * a = (const __m128i *) l.at(kv, 1, from + c), * b = c + 1 < n ? (const __m128i *) l.at(kv, 1, from + c + 1) : a; // without a second one its weight is 0
            for (int64_t i = 0; i < d; i += 16) {
                if (i % 64 == 0) { _mm_prefetch((const char *) a + AHEAD, _MM_HINT_T0); _mm_prefetch((const char *) b + AHEAD, _MM_HINT_T0); }
                wide(_mm_load_si128(a++), _mm_load_si128(b++), pair(c / 2, d) + 2 * i);
            }
        }
    }
};

// 16-bit whole numbers and the size of one, which it returns
static inline float shrink16(const float * x, int16_t * o, int64_t d) {
    float most = 0;
    for (int64_t i = 0; i < d; i++) most = std::max(most, std::fabs(x[i]));
    const __m128 a = _mm_set1_ps(most > 0 ? 32767.0f / most : 0.0f);
    for (int64_t i = 0; i < d; i += 8) _mm_storeu_si128((__m128i *) (o + i), _mm_packs_epi32(_mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(x + i), a)), _mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(x + i + 4), a))));
    return most / 32767.0f;
}

// e^x for x <= 0, right to about 7 digits
static inline __m128 exp4(__m128 x) {
    x = _mm_max_ps(x, _mm_set1_ps(-87.0f));
    const __m128i n = _mm_cvtps_epi32(_mm_mul_ps(x, _mm_set1_ps(1.44269504f)));
    const __m128 f = _mm_cvtepi32_ps(n), r = _mm_add_ps(_mm_sub_ps(x, _mm_mul_ps(f, _mm_set1_ps(0.693359375f))), _mm_mul_ps(f, _mm_set1_ps(2.12194440e-4f)));
    __m128 p = _mm_set1_ps(1.9875691500e-4f);
    for (float c : { 1.3981999507e-3f, 8.3334519073e-3f, 4.1665795894e-2f, 1.6666665459e-1f, 5.0000001201e-1f, 1.0f, 1.0f }) p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(c));
    return _mm_castsi128_ps(_mm_add_epi32(_mm_castps_si128(p), _mm_slli_epi32(n, 23)));
}

// cells [from, to) of the few in x
static inline void look_back8(const layer & l, near8 & x, int64_t from, int64_t to, const int16_t * q, float q_size, float * acc, look & s) {
    const int64_t d = l.dim, a = from - x.c0, b = to - x.c0;
    alignas(16) float score[CELLS], part[CELLS] = {};
    const __m128 size = _mm_set1_ps(q_size * l.scale);
    for (int64_t c = a / 4 * 4; c < b; c += 4) { // cells after the last one hold old numbers, they are left out below
        const int16_t * k0 = x.key(c, d), * k1 = k0 + d, * k2 = k1 + d, * k3 = k2 + d;
        __m128i s0 = _mm_setzero_si128(), s1 = s0, s2 = s0, s3 = s0;
        for (int64_t i = 0; i < d; i += 8) {
            const __m128i v = _mm_load_si128((const __m128i *) (q + i));
            s0 = _mm_add_epi32(s0, _mm_madd_epi16(v, _mm_load_si128((const __m128i *) (k0 + i))));
            s1 = _mm_add_epi32(s1, _mm_madd_epi16(v, _mm_load_si128((const __m128i *) (k1 + i))));
            s2 = _mm_add_epi32(s2, _mm_madd_epi16(v, _mm_load_si128((const __m128i *) (k2 + i))));
            s3 = _mm_add_epi32(s3, _mm_madd_epi16(v, _mm_load_si128((const __m128i *) (k3 + i))));
        }
        const __m128i t0 = _mm_add_epi32(_mm_unpacklo_epi32(s0, s1), _mm_unpackhi_epi32(s0, s1)), t1 = _mm_add_epi32(_mm_unpacklo_epi32(s2, s3), _mm_unpackhi_epi32(s2, s3));
        const __m128i sum = _mm_add_epi32(_mm_unpacklo_epi64(t0, t1), _mm_unpackhi_epi64(t0, t1));
        const __m128 z0 = _mm_loadu_ps(&l.size_at(x.kv, 0, x.c0 + c)), z1 = _mm_loadu_ps(&l.size_at(x.kv, 0, x.c0 + c + 2)); // sizes of key, value, key, value
        _mm_store_ps(score + c, _mm_mul_ps(_mm_mul_ps(_mm_cvtepi32_ps(sum), size), _mm_shuffle_ps(z0, z1, 0x88)));
        _mm_store_ps(part + c, _mm_shuffle_ps(z0, z1, 0xDD));
    }
    float most = score[a];
    for (int64_t c = a + 1; c < b; c++) most = std::max(most, score[c]);
    if (most - s.most < -FAR) return;
    if (most > s.most) {
        const float less = s.sum > 0 ? expf(s.most - most) : 0.0f;
        const __m128 z = _mm_set1_ps(less);
        if (s.sum > 0) for (int64_t i = 0; i < d; i += 4) _mm_store_ps(acc + i, _mm_mul_ps(_mm_load_ps(acc + i), z));
        s.sum *= less;
        s.most = most;
    }
    for (int64_t c = 0; c < CELLS; c++) if (c < a || c >= b) { score[c] = -1e9f; part[c] = 0.0f; }
    const __m128 top = _mm_set1_ps(s.most);
    __m128 all = _mm_setzero_ps(), high = all;
    for (int64_t c = 0; c < CELLS; c += 4) {
        const __m128 ours = _mm_cmpgt_ps(_mm_load_ps(score + c), _mm_set1_ps(-1e8f)), e = _mm_and_ps(ours, exp4(_mm_sub_ps(_mm_load_ps(score + c), top))), w = _mm_mul_ps(e, _mm_load_ps(part + c));
        all = _mm_add_ps(all, e); high = _mm_max_ps(high, w);
        _mm_store_ps(part + c, w);
    }
    alignas(16) float four[4];
    _mm_store_ps(four, all); s.sum += (four[0] + four[1]) + (four[2] + four[3]);
    _mm_store_ps(four, high); const float largest = std::max(std::max(four[0], four[1]), std::max(four[2], four[3]));
    if (!(largest > 0)) return;
    // weights as whole numbers too; pairs of cells that round to nothing are left out
    alignas(16) int16_t w[CELLS];
    const __m128 up = _mm_set1_ps(32767.0f / largest), down = _mm_set1_ps(largest / 32767.0f);
    for (int64_t c = 0; c < CELLS; c += 8) _mm_store_si128((__m128i *) (w + c), _mm_packs_epi32(_mm_cvtps_epi32(_mm_mul_ps(_mm_load_ps(part + c), up)), _mm_cvtps_epi32(_mm_mul_ps(_mm_load_ps(part + c + 4), up))));
    const int16_t * v[CELLS / 2]; __m128i f[CELLS / 2]; int n = 0;
    for (int64_t c = 0; c < CELLS; c += 2) if (int32_t both; memcpy(&both, w + c, 4), both) { v[n] = x.pair(c / 2, d); f[n++] = _mm_set1_epi32(both); }
    const auto add = [&](auto count) {
        constexpr int N = decltype(count)::value;
        const __m128i f0 = f[0], f1 = f[N > 1 ? 1 : 0], f2 = f[N > 2 ? 2 : 0], f3 = f[N > 3 ? 3 : 0], f4 = f[N > 4 ? 4 : 0], f5 = f[N > 5 ? 5 : 0], f6 = f[N > 6 ? 6 : 0], f7 = f[N > 7 ? 7 : 0];
        const int16_t * v0 = v[0], * v1 = v[N > 1 ? 1 : 0], * v2 = v[N > 2 ? 2 : 0], * v3 = v[N > 3 ? 3 : 0], * v4 = v[N > 4 ? 4 : 0], * v5 = v[N > 5 ? 5 : 0], * v6 = v[N > 6 ? 6 : 0], * v7 = v[N > 7 ? 7 : 0];
        const auto two = [](const int16_t * p, int64_t at, __m128i by) { return _mm_madd_epi16(by, _mm_load_si128((const __m128i *) (p + at))); };
        for (int64_t i = 0; i < d; i += 4) {
            __m128i a = two(v0, 2 * i, f0), b = _mm_setzero_si128(); // two sums, so an addition needn't wait for the one before
            if (N > 1) b = two(v1, 2 * i, f1);
            if (N > 2) a = _mm_add_epi32(a, two(v2, 2 * i, f2));
            if (N > 3) b = _mm_add_epi32(b, two(v3, 2 * i, f3));
            if (N > 4) a = _mm_add_epi32(a, two(v4, 2 * i, f4));
            if (N > 5) b = _mm_add_epi32(b, two(v5, 2 * i, f5));
            if (N > 6) a = _mm_add_epi32(a, two(v6, 2 * i, f6));
            if (N > 7) b = _mm_add_epi32(b, two(v7, 2 * i, f7));
            if (N > 1) a = _mm_add_epi32(a, b);
            _mm_store_ps(acc + i, _mm_add_ps(_mm_mul_ps(_mm_cvtepi32_ps(a), down), _mm_load_ps(acc + i)));
        }
    };
    switch (n) {
        case 1: add(std::integral_constant<int, 1>()); break;
        case 2: add(std::integral_constant<int, 2>()); break;
        case 3: add(std::integral_constant<int, 3>()); break;
        case 4: add(std::integral_constant<int, 4>()); break;
        case 5: add(std::integral_constant<int, 5>()); break;
        case 6: add(std::integral_constant<int, 6>()); break;
        case 7: add(std::integral_constant<int, 7>()); break;
        case 8: add(std::integral_constant<int, 8>()); break;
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
            ggml_cpu_fp16_to_fp32(h, x, 2 * d);
            l->put(kv0 + kv, p->cell[t0 + t], x);
            if (save) save(kv0 + kv, t0 + t, h);
        }
    }

    // 256 columns of what goes into the output matrix, for up to 32 wanted tokens from w1 on
    void block(int64_t b, int64_t w1) {
        const int64_t d = l->dim, share = QK_K / d, nw = std::min(LOT, m - w1);
        static thread_local std::vector<float> qs, acc;
        static thread_local std::vector<look> st;
        static thread_local near few;
        static thread_local near8 few8;
        static thread_local std::vector<int16_t> q16;
        static thread_local std::vector<float> q_size;
        if (l->small) { q16.resize((size_t) (nw * QK_K)); q_size.resize((size_t) (nw * share)); }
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
                if (l->small) spread(x, d);
                if (l->small) q_size[(size_t) (w * share + i)] = shrink16(x, q16.data() + w * QK_K + i * d, d);
            }
            for (int64_t r = p->at[(size_t) t]; r < p->at[(size_t) t + 1]; r++) { lo = std::min<int64_t>(lo, p->run[2 * r]); hi = std::max<int64_t>(hi, p->run[2 * r + 1]); }
        }
        for (int64_t c = lo; c < hi; c += CELLS) for (int64_t i = 0; i < share; i++) { // a few cells for every token, so they are read from memory once
            const int64_t head = (first + b * share + i) / l->ratio();
            if (l->small) few8.go(*l, head, c, std::min(c + CELLS, hi)); else few.go(*l, head, c, std::min(c + CELLS, hi));
            for (int64_t w = 0; w < nw; w++) {
                const int64_t t = p->want[w0 + w1 + w];
                for (int64_t r = p->at[(size_t) t]; r < p->at[(size_t) t + 1]; r++) {
                    const int64_t from = std::max<int64_t>(c, p->run[2 * r]), to = std::min<int64_t>(c + CELLS, p->run[2 * r + 1]);
                    if (from < to && l->small) look_back8(*l, few8, from, to, q16.data() + w * QK_K + i * d, q_size[(size_t) (w * share + i)], acc.data() + w * QK_K + i * d, st[(size_t) (w * share + i)]);
                    else if (from < to) look_back(*l, few, from, to, qs.data() + w * QK_K + i * d, acc.data() + w * QK_K + i * d, st[(size_t) (w * share + i)]);
                }
            }
        }
        for (int64_t w = 0; w < nw; w++) for (int64_t i = 0; i < share; i++) {
            const float sum = st[(size_t) (w * share + i)].sum, a = sum == 0.0f ? 0.0f : 1.0f / sum;
            if (l->small) spread(acc.data() + w * QK_K + i * d, d);
            const float * x = acc.data() + w * QK_K + i * d, * g = raw_q.data() + (p->want[w0 + w1 + w] - t0) * qrows + (b * share + i) * 2 * d + d;
            float * o = mid(b, w1 + w) + i * d;
            for (int64_t j = 0; j < d; j++) o[j] = x[j] * a * (1.f / (1.f + expf(-g[j])));
        }
        const size_t row = (size_t) blocks * sizeof(block_q8_K);
        for (int64_t w = w1; w < w1 + nw; w += 4) sse2ffn::pack(mid(b, w), QK_K, std::min<int64_t>(4, w1 + nw - w), q8.data() + (size_t) w * row, (size_t) b, QK_K);
    }
};

} // namespace sse2attn
