// Finds the best rows of a large Q6_K output table without reading all of it: a coarse copy with 2 bits per weight ranks the rows, the best few hundred are then scored exactly.
// The 256 columns that differ most between rows keep 4 bits. Nothing but the table is needed to make the copy. The scores returned are the full ones, bit for bit;
// only a row that the coarse pass ranks hundreds of places too low could be missed. GGML_SPLIT_SKIM = rows scored exactly per machine and token (0 = off, all rows).
// Included by sse2-gpu.h. GGML_SPLIT_SKIM_VERIFY=1 also scores all rows and reports every difference.
#pragma once
#include <atomic>
#include <numeric>

namespace sse2skim {

static const int64_t COLS = 2048, FINE = 256, MAIN = COLS - FINE, BLOCKS = COLS / QK_K;
static const int64_t STEPS = (COLS + FINE) / 4, TILE = 16, TILES = STEPS / TILE, PANEL = 2048; // a step is a byte, four digits, of each row; rows of a panel
static const int64_t PART = 256, TOKENS = 32; // the chip's rows are a multiple of PART, but for the last ones

struct alignas(16) plain { int8_t q[COLS]; int8_t s[COLS / 16]; float d[BLOCKS]; }; // a row in the order of its columns
struct hit { uint32_t row; float score; };

static int64_t keep() { static const char * e = getenv("GGML_SPLIT_SKIM"); return e ? atoll(e) : 0; } // rows to score exactly for each token

template <typename T> static T * room(int64_t n) { return (T *) aligned_alloc(64, ((size_t) n * sizeof(T) + 63) / 64 * 64); }

struct token {
    alignas(16) int16_t a[COLS];           // activations times 256, in the table's order
    float d[BLOCKS];
    int16_t q[COLS];                       // coarse ones, by place
    int32_t sum[2];                        // of them: of the main columns and of the fine ones
    std::vector<uint32_t> rows;            // the ones to score exactly
    std::vector<float> score, top16;
};

struct table {
    const ggml_tensor * t = nullptr;       // rows [first, first + rows) of it
    int64_t first = 0, rows = 0, panels = 0;
    uint16_t order[COLS] = {};             // the column at each place; the fine ones come last
    float inv[COLS] = {};
    uint8_t * cheap = nullptr;             // [panels][TILES][PANEL][TILE]
    float * nums = nullptr;                // [2][rows]: scales of the main and of the fine columns
    plain * exact = nullptr;
    unsigned buf[2] = {}, tex[2] = {};
    bool chip = false;
#ifdef SSE2G_DIRECT
    sse2g::direct::recipe four, two;
#endif
    double share[3] = { 0.6, 0.6, 0.6 };   // the chip's, for one vector, two, and more
    // the current job
    int64_t n = 0, keep = 0, top = 0, take = 0;
    token tok[TOKENS];
    std::vector<float> score, spare;       // [n][rows - take], the processor's; the chip's, should it fail
    const float * from[TOKENS] = {};       // the chip's
    std::atomic<int64_t> next[4];
    std::chrono::steady_clock::time_point t0;
    struct { int64_t n, one, near, forty, all, bits; } told = {}; // by verify
};

// one row of the repacked table, its columns in order
static void row_of(const ggml_tensor * t, int64_t r, plain & o) {
    const sse2r_q6x8 * x = (const sse2r_q6x8 *) t->data + r / 8 * BLOCKS;
    const int64_t c = r % 8, at = c / 2 * 32 + c % 2 * 8;
    for (int64_t b = 0; b < BLOCKS; b++) {
        for (int k = 0; k < 16; k++) for (int hi = 0; hi < 2; hi++) memcpy(o.q + b * QK_K + k / 8 * 128 + k % 8 * 8 + hi * 64, x[b].q + k * 128 + at + hi * 16, 8);
        for (int i = 0; i < 16; i++) o.s[b * 16 + i] = x[b].scales[8 * i + c];
        o.d[b] = GGML_CPU_FP16_TO_FP32(x[b].d[c]);
    }
}

static void to_floats(const plain & p, float * w) {
    for (int64_t g = 0; g < COLS / 16; g++) {
        const __m128 s = _mm_set1_ps(p.d[g / 16] * (float) p.s[g]);
        const __m128i x = _mm_load_si128((const __m128i *) (p.q + g * 16)), lo = _mm_srai_epi16(_mm_unpacklo_epi8(x, x), 8), hi = _mm_srai_epi16(_mm_unpackhi_epi8(x, x), 8);
        _mm_store_ps(w + g * 16,      _mm_mul_ps(s, _mm_cvtepi32_ps(_mm_srai_epi32(_mm_unpacklo_epi16(lo, lo), 16))));
        _mm_store_ps(w + g * 16 + 4,  _mm_mul_ps(s, _mm_cvtepi32_ps(_mm_srai_epi32(_mm_unpackhi_epi16(lo, lo), 16))));
        _mm_store_ps(w + g * 16 + 8,  _mm_mul_ps(s, _mm_cvtepi32_ps(_mm_srai_epi32(_mm_unpacklo_epi16(hi, hi), 16))));
        _mm_store_ps(w + g * 16 + 12, _mm_mul_ps(s, _mm_cvtepi32_ps(_mm_srai_epi32(_mm_unpackhi_epi16(hi, hi), 16))));
    }
}

static inline float add4(__m128 x) { x = _mm_add_ps(x, _mm_movehl_ps(x, x)); return _mm_cvtss_f32(_mm_add_ss(x, _mm_shuffle_ps(x, x, 1))); }

// the scale with which steps of `half` levels on each side of 0 come closest to v
static float fit(const float * v, int64_t n, int half) {
    const __m128 sign = _mm_set1_ps(-0.0f), one = _mm_set1_ps(0.5f), most = _mm_set1_ps((float) half - 1);
    __m128 q = _mm_setzero_ps();
    for (int64_t i = 0; i < n; i += 4) q = _mm_add_ps(q, _mm_mul_ps(_mm_load_ps(v + i), _mm_load_ps(v + i)));
    float s = std::sqrt(add4(q) / (float) n) * (half == 2 ? 1.0f : 0.335f);
    for (int r = 0; r < 2 && s > 0; r++) {
        const __m128 by = _mm_set1_ps(1 / s);
        __m128 a = _mm_setzero_ps(), b = a;
        for (int64_t i = 0; i < n; i += 4) {
            const __m128 x = _mm_andnot_ps(sign, _mm_load_ps(v + i)), l = _mm_add_ps(one, _mm_cvtepi32_ps(_mm_cvttps_epi32(_mm_min_ps(most, _mm_mul_ps(x, by)))));
            a = _mm_add_ps(a, _mm_mul_ps(x, l)); b = _mm_add_ps(b, _mm_mul_ps(l, l));
        }
        s = add4(a) / add4(b);
    }
    return s;
}

#ifdef SSE2G_DIRECT
static unsigned prog[2] = {}; // for four vectors and for two

// the coarse scores of V = 4 or 2 vectors; two vectors in each number, 16 bits apart. M is one instruction, see layer_text_whole
static int64_t text_steps(int V) { return (COLS + FINE) * V / 2; }
static std::string text(int V) {
    char t[1600];
    snprintf(t, sizeof(t), "#version 430\nlayout(local_size_x = 64) in;\nlayout(binding = 0) uniform usamplerBuffer wt;\nlayout(binding = 1) uniform usamplerBuffer dt;\n"
        "layout(std140, binding = 0) uniform A { uvec4 a[%d]; ivec4 k1, k2; };\nlayout(std430, binding = 2) writeonly buffer O { float o[]; };\n"
        "layout(location = 0) uniform uint nrows;\nlayout(location = 1) uniform uint start;\nlayout(location = 2) uniform uint at;\nlayout(location = 3) uniform uint zero;\n"
        "#define M(x, y, z) (((x) & (y)) | (~(x) & (z)))\n"
        "void main() {\n  uint gid = gl_GlobalInvocationID.x;\n  if (gid >= nrows) return;\n  int lane = int(gid & 63u), base = int(start + gid) - lane, wp = base * %d + lane;\n"
        "  uvec4 f, w, p, q; uvec%d s0 = uvec%d(zero), s1 = s0;\n", 256 * V, (int) (STEPS / 16), V, V);
    std::string s = t;
    const int texels = (int) (STEPS / 16), fine = (int) (MAIN / 64), high = (int) (COLS / 64);
    for (int from = 0; from < texels;) {
        const int end = from < fine ? fine : from < high ? high : texels, to = std::min(end, from + 5); // 5 texels fit into 16 bits
        s += "  p = uvec4(zero); q = uvec4(zero);\n";
        for (int x = from; x < to; x++) {
            snprintf(t, sizeof(t), "  f = texelFetch(wt, wp + %d);\n", x * 64); s += t;
            for (int i = 0; i < 16; i++) {
                const int k = ((x < high ? x : x - high + fine) * 16 + i) * V / 2;
                snprintf(t, sizeof(t), i == 0 ? "  w = f & 3u;" : i == 15 ? "  w = f >> 30u;" : "  w = bitfieldExtract(f, %d, 2);", 2 * i); s += t;
                snprintf(t, sizeof(t), V == 4 ? " p = M(w, a[%d], p); q = M(w, a[%d], q);\n" : " p = M(w, a[%d], p);\n", k, k + 1); s += t;
            }
        }
        const char * sum = from < fine ? "s0" : "s1";
        s += V == 4 ? "  w = p & 65535u; f = p >> 16u; p = q & 65535u; q = q >> 16u; w = uvec4((w.x + w.y) + (w.z + w.w), (f.x + f.y) + (f.z + f.w), (p.x + p.y) + (p.z + p.w), (q.x + q.y) + (q.z + q.w));\n"
                    : "  w = p & 65535u; f = p >> 16u; w.xy = uvec2((w.x + w.y) + (w.z + w.w), (f.x + f.y) + (f.z + f.w));\n";
        snprintf(t, sizeof(t), "  %s += w%s%s;\n", sum, V == 4 ? "" : ".xy", from >= high ? " << 2u" : ""); s += t;
        from = to;
    }
    const char * xy = V == 4 ? "" : ".xy";
    snprintf(t, sizeof(t), "  uvec4 d = texelFetch(dt, int(start + gid));\n  vec%d r = uintBitsToFloat(d.x) * vec%d(ivec%d(s0 * 2u) - int(d.z) * 256 - k1%s) + uintBitsToFloat(d.y) * vec%d(ivec%d(s1 * 2u) - int(d.w) * 256 - k2%s);\n"
        "  o[at + gid] = r.x; o[at + nrows + gid] = r.y;", V, V, V, xy, V, V, xy);
    return s + t + (V == 4 ? " o[at + 2u * nrows + gid] = r.z; o[at + 3u * nrows + gid] = r.w;\n}\n" : "\n}\n");
}

// thread 0, with a context: keeps the driver's commands for one small job, as layer_record does
static bool record(table & T, int V, sse2g::direct::recipe & r) {
    using namespace sse2g;
    std::vector<direct::recording> tapes;
    for (int i = 0; i < 2; i++) {
        glFinish();
        glBindBufferBase(0x90D2, 2, L.tape_out);
        glBindBufferBase(0x8A11, 0, L.tape_in[0]);
        for (int j = 0; j < 2; j++) { glActiveTexture(0x84C0 + j); glBindTexture(0x8C2A, T.tex[j]); }
        glUseProgram(prog[V == 2]);
        glUniform1ui(0, 64); glUniform1ui(1, 0); glUniform1ui(2, 0);
        tapes.clear();
        direct::tape = &tapes;
        glDispatchCompute(1, 1, 1);
        glMemoryBarrier(0xFFFFFFFFu);
        glFlush();
        direct::tape = nullptr;
    }
    const bool good = direct::learn(tapes, r);
    glFinish();
    static bool whole[2] = {}; // the programs serve every table, but their instructions are exchanged once
    return good && (whole[V == 2] || (whole[V == 2] = direct::multiply(r, text_steps(V))));
}

// what the chip's program needs to know about V vectors
static void describe(const token * k, int V, int real, uint32_t * o) {
    for (int pair = 0; pair < V / 2; pair++) {
        const int16_t * x = k[std::min(2 * pair, real - 1)].q, * y = k[std::min(2 * pair + 1, real - 1)].q;
        for (int64_t t = 0; t < COLS / 64; t++) for (int c = 0; c < 4; c++) for (int i = 0; i < 16; i++) {
            const int64_t p = t * 64 + c * 16 + i;
            o[((t * 16 + i) * (V / 2) + pair) * 4 + c] = (uint32_t) (x[p] + 128) | (uint32_t) (y[p] + 128) << 16;
        }
    }
    int32_t * s = (int32_t *) (o + 256 * V * 4);
    for (int v = 0; v < 4; v++) { s[v] = 3 * k[std::min(v, real - 1)].sum[0]; s[4 + v] = 15 * k[std::min(v, real - 1)].sum[1]; }
}
#endif

// the coarse activations of vector v
static void prepare(table & T, const void * act, int64_t v) {
    token & k = T.tok[v];
    const int64_t n = T.n, m = v % 4;
    const bool four = v / 4 * 4 + 1 < n; // a last one by itself is stored by itself
    const char * at = (const char *) act + (size_t) (v / 4 * 4 * BLOCKS) * sizeof(block_q8_K);
    alignas(16) int8_t q[COLS];
    for (int64_t b = 0; b < BLOCKS; b++) {
        if (four) {
            const block_q8_Kx4 & x = ((const block_q8_Kx4 *) at)[b];
            for (int i = 0; i < 32; i++) memcpy(q + b * QK_K + i * 8, x.qs + i * 32 + m * 8, 8);
            k.d[b] = x.d[m];
        } else {
            const block_q8_K & x = ((const block_q8_K *) at)[b];
            memcpy(q + b * QK_K, x.qs, QK_K);
            k.d[b] = x.d;
        }
    }
    const __m128i no = _mm_setzero_si128();
    for (int64_t i = 0; i < COLS; i += 16) {
        const __m128i x = _mm_load_si128((const __m128i *) (q + i));
        _mm_store_si128((__m128i *) (k.a + i), _mm_unpacklo_epi8(no, x)); _mm_store_si128((__m128i *) (k.a + i + 8), _mm_unpackhi_epi8(no, x));
    }
    alignas(16) float y[COLS];
    for (int64_t p = 0; p < COLS; p++) { const int c = T.order[p]; y[p] = k.d[c / QK_K] * (float) q[c] * T.inv[p]; }
    __m128 sq = _mm_setzero_ps();
    for (int64_t p = 0; p < COLS; p += 4) sq = _mm_add_ps(sq, _mm_mul_ps(_mm_load_ps(y + p), _mm_load_ps(y + p)));
    const float size = std::sqrt(add4(sq) / (float) COLS), by = size > 0 ? 8 / (3 * size) : 0;
    k.sum[0] = k.sum[1] = 0;
    for (int64_t p = 0; p < COLS; p++) {
        const int u = (int) std::min(255.0f, std::max(0.0f, y[p] * by + 128.5f)) - 128;
        k.q[p] = (int16_t) u;
        k.sum[p >= MAIN] += u;
    }
}

// The coarse scores of rows [first, first + rows), within a panel, for V vectors, 1 to 4. Four digits, a byte, choose one of 256 sums of products that wait in a table;
// a number of 64 bits holds the sums for four vectors. A digit d stands for 2 d - 3, so that the sums are small: |sum| <= 3 * sum of |q| < 32768.
static void scan(const table & T, int64_t first, int64_t rows, const token * k, int V, float * const * out) {
    static const uint64_t HALF = 0x8000800080008000u;
    alignas(4096) static thread_local uint64_t tab[TILE][256];
    alignas(64) static thread_local uint64_t sum[3][PANEL];
    for (auto & s : sum) std::fill(s, s + rows, HALF);
    const uint8_t * w0 = T.cheap + first / PANEL * STEPS * PANEL + first % PANEL * TILE;
    for (int64_t t = 0; t < TILES; t++) {
        const int64_t main = MAIN / 64, high = COLS / 64, x = t < main ? t : main + (t - main) / 2; // each of the last tables serves the low and the high digits of the fine columns
        const int64_t at = t < main ? t : (t - main) % 2 ? x - main + high : x;
        if (t <= main || (t - main) % 2 == 0) for (int64_t i = 0; i < TILE; i++) {
            uint64_t d[4][4];
            for (int j = 0; j < 4; j++) {
                uint64_t one = 0;
                for (int v = 0; v < V; v++) one += (uint64_t) (int64_t) k[v].q[(x * TILE + i) * 4 + j] << (16 * v);
                d[j][0] = 0 - 3 * one; d[j][1] = 0 - one; d[j][2] = one; d[j][3] = 3 * one;
            }
            alignas(16) uint64_t low[16];
            for (int l = 0; l < 16; l++) low[l] = d[0][l & 3] + d[1][l >> 2];
            for (int h = 0; h < 16; h++) {
                const __m128i a = _mm_set1_epi64x((long long) (d[2][h & 3] + d[3][h >> 2]));
                for (int l = 0; l < 16; l += 2) _mm_store_si128((__m128i *) &tab[i][h * 16 + l], _mm_add_epi64(a, _mm_load_si128((const __m128i *) (low + l))));
            }
        }
        const uint8_t * w = w0 + at * PANEL * TILE;
        uint64_t * s = sum[t < main ? 0 : (t - main) % 2 + 1];
        for (int64_t r = 0; r < rows; r++, w += TILE) {
            if (r % 4 == 0) _mm_prefetch((const char *) w + 512, _MM_HINT_NTA);
            uint64_t a = s[r];
            #pragma GCC unroll 16
            for (int i = 0; i < TILE; i++) { a += tab[i][w[i]]; __asm__("" : "+r"(a)); }
            s[r] = a;
        }
    }
    const __m128i flip = _mm_set1_epi16((short) 0x8000);
    const float * s0 = T.nums + first, * s1 = s0 + T.rows;
    for (int64_t r = 0; r < rows; r += 4) {
        __m128i x[3][2];
        for (int i = 0; i < 3; i++) { // four rows of four fields: the rows of each field together
            const __m128i a = _mm_load_si128((const __m128i *) (sum[i] + r)), b = _mm_load_si128((const __m128i *) (sum[i] + r + 2));
            const __m128i c = _mm_unpacklo_epi16(a, b), d = _mm_unpackhi_epi16(a, b);
            x[i][0] = _mm_xor_si128(_mm_unpacklo_epi16(c, d), flip); x[i][1] = _mm_xor_si128(_mm_unpackhi_epi16(c, d), flip);
        }
        for (int v = 0; v < V; v++) {
            const auto wide = [&](int i) { const __m128i y = x[i][v / 2]; return _mm_srai_epi32(v % 2 ? _mm_unpackhi_epi16(y, y) : _mm_unpacklo_epi16(y, y), 16); };
            const __m128i fine = _mm_add_epi32(wide(1), _mm_slli_epi32(wide(2), 2));
            _mm_storeu_ps(out[v] + r, _mm_add_ps(_mm_mul_ps(_mm_load_ps(s0 + r), _mm_cvtepi32_ps(wide(0))), _mm_mul_ps(_mm_load_ps(s1 + r), _mm_cvtepi32_ps(fine))));
        }
    }
}

// any rows for all vectors, out as [n][stride]
static void scan_rows(const table & T, int64_t first, int64_t rows, float * out, int64_t stride) {
    for (int64_t some; rows > 0; first += some, out += some, rows -= some) {
        some = std::min(rows, PANEL - first % PANEL);
        for (int64_t v = 0; v < T.n; v += 4) {
            float * o[4] = { out + v * stride, out + (v + 1) * stride, out + (v + 2) * stride, out + (v + 3) * stride };
            scan(T, first, some, T.tok + v, (int) std::min<int64_t>(4, T.n - v), o);
        }
    }
}

// the full score of a row, summed in the same order as sse2r_q6 does
static float score_of(const plain & p, const token & k) {
    __m128 sum = _mm_setzero_ps();
    const __m128i no = _mm_setzero_si128();
    for (int64_t b = 0; b < BLOCKS; b++) {
        __m128i all = no;
        for (int g = 0; g < 16; g++) {
            const __m128i x = _mm_load_si128((const __m128i *) (p.q + b * QK_K + g * 16));
            const __m128i * a = (const __m128i *) (k.a + b * QK_K + g * 16);
            const __m128i t = _mm_add_epi16(_mm_mulhi_epi16(_mm_unpacklo_epi8(no, x), a[0]), _mm_mulhi_epi16(_mm_unpackhi_epi8(no, x), a[1]));
            all = _mm_add_epi32(all, _mm_madd_epi16(t, _mm_set1_epi16(p.s[b * 16 + g])));
        }
        all = _mm_add_epi32(all, _mm_shuffle_epi32(all, 0x4E)); all = _mm_add_epi32(all, _mm_shuffle_epi32(all, 0xB1));
        sum = _mm_add_ss(sum, _mm_mul_ss(_mm_cvtepi32_ps(all), _mm_mul_ss(_mm_set_ss(p.d[b]), _mm_set_ss(k.d[b]))));
    }
    return _mm_cvtss_f32(sum);
}

#ifdef SSE2G_DIRECT
static int64_t chip_most(const table & T) { return T.chip ? std::min(T.rows, sse2g::direct::OUT / 4 / ((T.n + 3) / 4 * 4) / PART * PART) : 0; }
static bool chip_begin(table & T) {
    using namespace sse2g::direct;
    if (!T.take || !D.on || D.failed) return false;
    step s[TOKENS / 4];
    int c = 0;
    int64_t at = 0;
    for (int64_t v = 0; v < T.n; v += 4) {
        const int real = (int) std::min<int64_t>(4, T.n - v), V = real > 2 ? 4 : 2;
        const int64_t input = AT_INPUTS + v / 4 * FULL;
        describe(T.tok + v, V, real, (uint32_t *) (D.mem + input));
        for (int i = 0; i < real; i++) T.from[v + i] = D.sums + at + i * T.take;
        s[c++] = { V == 4 ? &T.four : &T.two, (uint32_t) T.take, (uint32_t) (T.rows - T.take), (uint32_t) at, input };
        at += V * T.take;
    }
    return send(s, c);
}
#else
static int64_t chip_most(const table &) { return 0; }
static bool chip_begin(table &) { return false; }
#endif

static int64_t own(const table & T) { return T.rows - T.take; } // rows for the processor

// thread 0: starts a job, rows [0, rows) of the table for n vectors
static void begin(table & T, const void * act, int64_t n, int64_t top) {
    T.t0 = std::chrono::steady_clock::now();
    T.n = n; T.keep = std::max(std::min(keep(), T.rows / 48), top); T.top = top;
    for (auto & x : T.next) x.store(0, std::memory_order_relaxed);
    for (int64_t v = 0; v < n; v++) prepare(T, act, v);
    const int64_t odd = T.rows % PART, most = chip_most(T);
    T.take = most < PART + odd ? 0 : std::min((most - odd) / PART, std::max<int64_t>(1, (int64_t) (T.share[n > 2 ? 2 : n - 1] * (double) T.rows) / PART)) * PART + odd;
    if (!chip_begin(T)) T.take = 0;
    const size_t want = (size_t) (n * own(T));
    if (T.score.size() < want) T.score.resize(want);
}

// any number of threads, then a barrier: an even number of equal pieces, none longer than a panel
static void scan_all(table & T) {
    const int64_t all = own(T), pieces = (all + 2 * PANEL - 1) / (2 * PANEL) * 2, each = pieces ? (all + pieces * 64 - 1) / (pieces * 64) * 64 : 0;
    for (int64_t p; (p = T.next[0].fetch_add(1, std::memory_order_relaxed)) < pieces;) if (p * each < all) scan_rows(T, p * each, std::min(each, all - p * each), T.score.data() + p * each, all);
}

// thread 0, before that barrier: waits for the chip; its rows are done here if it doesn't answer
static void finish_scan(table & T) {
#ifdef SSE2G_DIRECT
    if (!T.take) return;
    const auto t1 = std::chrono::steady_clock::now();
    if (!sse2g::direct::wait()) {
        T.chip = false;
        T.spare.resize((size_t) (T.n * T.take));
        scan_rows(T, own(T), T.take, T.spare.data(), T.take);
        for (int64_t v = 0; v < T.n; v++) T.from[v] = T.spare.data() + v * T.take;
        return;
    }
    const double cpu = std::chrono::duration<double, std::milli>(t1 - T.t0).count(), wait = sse2g::layer_ms(t1);
    double & share = T.share[T.n > 2 ? 2 : T.n - 1];
    if (wait > 0.1 && T.take < T.rows) { const double rc = (double) (T.rows - T.take) / cpu, rg = (double) T.take / (cpu + wait); share = 0.7 * share + 0.3 * rg / (rg + rc); }
    else if (wait <= 0.1) share *= 1.02;
    share = std::min(1.0, std::max(0.05, share));
    static struct { int n; double cpu, wait, part; } sum[3] = {};
    auto & x = sum[T.n > 2 ? 2 : T.n - 1];
    x.cpu += cpu; x.wait += wait; x.part += (double) T.take / (double) T.rows;
    if (++x.n % 32 == 0 && sse2g::layer_log()) { fprintf(stderr, "skim: %d vectors, chip took %.0f %% of rows; own rows %.2f ms, waiting %.2f\n", (int) T.n, 100 * x.part / 32, x.cpu / 32, x.wait / 32); x = {}; }
#endif
}

// any number of threads, then a barrier: which rows to score exactly
static void choose(table & T) {
    for (int64_t v; (v = T.next[1].fetch_add(1, std::memory_order_relaxed)) < T.n;) {
        token & k = T.tok[v];
        const int64_t cut = T.rows - T.take, lots = T.rows / 16;
        const float * mine = T.score.data() + v * own(T), * its = T.from[v] - cut;
        k.top16.resize((size_t) (lots + 3) / 4 * 4);
        std::fill(k.top16.end() - 4, k.top16.end(), -INFINITY);
        for (int64_t l = 0; l < lots; l++) { // the best of 16 at a time
            const float * s = (l * 16 < cut ? mine : its) + l * 16;
            __m128 m = _mm_max_ps(_mm_max_ps(_mm_loadu_ps(s), _mm_loadu_ps(s + 4)), _mm_max_ps(_mm_loadu_ps(s + 8), _mm_loadu_ps(s + 12)));
            m = _mm_max_ps(m, _mm_movehl_ps(m, m)); m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
            _mm_store_ss(&k.top16[(size_t) l], m);
        }
        const auto above = [&](float x) { // how many are
            const __m128 y = _mm_set1_ps(x); __m128i c = _mm_setzero_si128();
            for (size_t i = 0; i < k.top16.size(); i += 4) c = _mm_sub_epi32(c, _mm_castps_si128(_mm_cmpge_ps(_mm_loadu_ps(&k.top16[i]), y)));
            alignas(16) int32_t o[4]; _mm_store_si128((__m128i *) o, c);
            return (int64_t) o[0] + o[1] + o[2] + o[3];
        };
        float high = *std::max_element(k.top16.begin(), k.top16.end()), low = high, step = std::fabs(high) * 0.1f + 1e-6f;
        const int64_t want = std::min(T.keep, lots);
        while (above(low) < want && step < 1e30f) { high = low; low -= step; step *= 2; }
        for (int i = 0; i < 12; i++) { const float mid = (low + high) / 2; if (above(mid) < want) high = mid; else low = mid; }
        k.rows.clear();
        for (int64_t l = 0; l < lots; l++) if (k.top16[(size_t) l] >= low) {
            const float * s = (l * 16 < cut ? mine : its) + l * 16;
            for (int i = 0; i < 16; i++) if (s[i] >= low) k.rows.push_back((uint32_t) (l * 16 + i));
        }
        k.score.resize(k.rows.size());
    }
}

// any number of threads, then a barrier: their full scores
static void rescore(table & T) {
    const int64_t LOT = 32;
    for (int64_t i; (i = T.next[2].fetch_add(1, std::memory_order_relaxed)) >= 0;) {
        int64_t v = 0;
        for (; v < T.n; v++) { const int64_t lots = ((int64_t) T.tok[v].rows.size() + LOT - 1) / LOT; if (i < lots) break; i -= lots; }
        if (v == T.n) return;
        token & k = T.tok[v];
        const size_t end = std::min(k.rows.size(), (size_t) (i + 1) * LOT);
        for (size_t r = (size_t) (i * LOT); r < end; r++) {
            for (size_t ahead = r + 1; ahead < std::min(end, r + 3); ahead++) for (int l = 0; l < (ahead == r + 1 ? 0 : 8); l++) _mm_prefetch((const char *) &T.exact[k.rows[ahead]] + 64 * l, _MM_HINT_T0);
            k.score[r] = score_of(T.exact[k.rows[r]], k);
        }
    }
}

// any number of threads, then a barrier: the best `top` of them, best first, into [n][top]; row numbers start at `lead`
static void best(table & T, hit * out, int64_t lead) {
    for (int64_t v; (v = T.next[3].fetch_add(1, std::memory_order_relaxed)) < T.n;) {
        token & k = T.tok[v];
        std::vector<hit> h(k.rows.size());
        for (size_t i = 0; i < h.size(); i++) h[i] = { k.rows[i] + (uint32_t) lead, k.score[i] };
        std::partial_sort(h.begin(), h.begin() + (ptrdiff_t) T.top, h.end(), [](const hit & a, const hit & b) { return a.score != b.score ? a.score > b.score : a.row < b.row; });
        std::copy(h.begin(), h.begin() + (ptrdiff_t) T.top, out + v * T.top);
    }
}

// any number of threads, then a barrier: all the full scores into [n][stride], `other` for the rows without one
static void spread(table & T, float * out, int64_t stride, float other) {
    for (int64_t v; (v = T.next[3].fetch_add(1, std::memory_order_relaxed)) < T.n;) {
        const token & k = T.tok[v];
        std::fill(out + v * stride, out + v * stride + T.rows, other);
        for (size_t i = 0; i < k.rows.size(); i++) out[v * stride + k.rows[i]] = k.score[i];
    }
}

// one vector's scored rows, in order
static int64_t list(const table & T, int64_t v, hit * out, uint32_t first) {
    const token & k = T.tok[v];
    for (size_t i = 0; i < k.rows.size(); i++) out[i] = { (uint32_t) k.rows[i] + first, k.score[i] };
    return (int64_t) k.rows.size();
}

// one thread, after that: scores all rows and reports what was missed
static void verify(table & T, const void * act) {
    auto & c = T.told;
    const int64_t top = std::max<int64_t>(T.top, 40);
    std::vector<float> all((size_t) (T.n * T.rows));
    std::vector<uint32_t> by((size_t) T.rows);
    sse2net_mul(T.t, act, T.n, all.data(), T.rows, T.first, T.rows);
    for (int64_t v = 0; v < T.n; v++) {
        const float * s = all.data() + v * T.rows;
        const token & k = T.tok[v];
        std::iota(by.begin(), by.end(), 0);
        std::partial_sort(by.begin(), by.begin() + (ptrdiff_t) top, by.end(), [&](uint32_t a, uint32_t b) { return s[a] != s[b] ? s[a] > s[b] : a < b; });
        bool gone[3] = {};
        for (int64_t i = 0; i < top; i++) {
            if (std::binary_search(k.rows.begin(), k.rows.end(), by[(size_t) i])) continue; // they are in order
            gone[0] |= i == 0; gone[1] |= s[by[(size_t) i]] >= s[by[0]] - 3; gone[2] |= i < 40;
            c.all++;
        }
        for (size_t i = 0; i < k.rows.size(); i++) c.bits += memcmp(&k.score[i], s + k.rows[i], sizeof(float)) != 0;
        c.one += gone[0]; c.near += gone[1]; c.forty += gone[2];
        if (++c.n % 100 == 0) fprintf(stderr, "skim verify: %lld tokens, %lld rows, %lld scored: the best row missed %lld times, one within 3 of the best %lld, one of the best 40 %lld; %lld of the best %d missed in all; %lld scores with other bits\n",
            (long long) c.n, (long long) T.rows, (long long) k.rows.size(), (long long) c.one, (long long) c.near, (long long) c.forty, (long long) c.all, (int) top, (long long) c.bits);
    }
}

static void upload(table & T, const std::vector<uint8_t> & w, const std::vector<uint32_t> & d) {
#ifdef SSE2G_DIRECT
    using namespace sse2g;
    if (!direct::wanted() || L.failed || layer_most() <= 0 || !context()) return;
    layer_tape();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 2; i++) {
        const char * why = prog[i] ? nullptr : build(text(i ? 2 : 4).c_str(), prog[i]);
        if (why) { fprintf(stderr, "skim: not on the chip, %s\n", why); prog[i] = 0; return; }
    }
    glGenBuffers(2, T.buf); glGenTextures(2, T.tex);
    for (int i = 0; i < 2; i++) {
        glBindBuffer(0x8C2A, T.buf[i]); glBufferData(0x8C2A, i ? (long) (d.size() * 4) : (long) w.size(), i ? (const void *) d.data() : (const void *) w.data(), 0x88E4);
        glActiveTexture(0x84C0 + i); glBindTexture(0x8C2A, T.tex[i]); glTexBuffer(0x8C2A, 0x8D70, T.buf[i]);
    }
    glFinish();
    if (glGetError() || !record(T, 4, T.four) || !record(T, 2, T.two)) { fprintf(stderr, "skim: not on the chip\n"); return; }
    // both kinds of programs against the processor on made-up vectors
    std::vector<float> f((size_t) (4 * COLS));
    uint32_t dice = 11;
    for (float & v : f) { dice = dice * 1664525 + 1013904223; v = (float) (int32_t) dice / (float) (1u << 31) * (dice % 61 == 0 ? 6.0f : 1.0f); }
    std::vector<char> act((size_t) BLOCKS * sizeof(block_q8_Kx4));
    ggml_quantize_mat_q8_K_4x8(f.data(), act.data(), COLS);
    double worst = 0, big = 0;
    std::vector<float> mine((size_t) (4 * PART));
    for (int n = 4; n >= 2; n -= 2) {
        T.n = n; T.take = PART;
        for (int v = 0; v < n; v++) prepare(T, act.data(), v);
        T.chip = chip_begin(T) && direct::wait();
        if (!T.chip) return;
        scan_rows(T, own(T), PART, mine.data(), PART);
        for (int v = 0; v < n; v++) for (int64_t r = 0; r < PART; r++) { worst = std::max(worst, (double) std::fabs(mine[(size_t) (v * PART + r)] - T.from[v][r])); big = std::max(big, (double) std::fabs(T.from[v][r])); }
    }
    T.chip = worst <= 1e-4 * big && big > 0;
    if (layer_log() || !T.chip) fprintf(stderr, "skim: on the chip after %.0f ms, largest difference %.2g of %.3g%s\n", layer_ms(t0), worst, big, T.chip ? "" : ", not used");
    leave();
#else
    (void) T; (void) w; (void) d;
#endif
}

// the thread that uses the chip: makes the coarse copy of rows [first, first + rows)
static table * make(const ggml_tensor * t, int64_t first, int64_t rows) {
    if (t->type != GGML_TYPE_Q6_K || t->ne[0] != COLS || rows % 64 || rows < 4 * PART || first + rows > t->ne[1]) return nullptr;
    const auto t0 = std::chrono::steady_clock::now();
    table * T = new table;
    T->t = t; T->first = first; T->rows = rows; T->panels = (rows + PANEL - 1) / PANEL;
    T->cheap = room<uint8_t>(T->panels * PANEL * STEPS); T->nums = room<float>(rows * 2); T->exact = room<plain>(rows);
    GGML_ASSERT(T->cheap && T->nums && T->exact);
    alignas(16) float w[COLS], v[COLS], mean[COLS], var[COLS], sum[COLS] = {}, sq[COLS] = {};
    for (int64_t r = 0; r < rows; r++) {
        row_of(t, first + r, T->exact[r]);
        to_floats(T->exact[r], w);
        for (int64_t i = 0; i < COLS; i++) { sum[i] += w[i]; sq[i] += w[i] * w[i]; }
    }
    for (int64_t i = 0; i < COLS; i++) { mean[i] = sum[i] / (float) rows; var[i] = std::max(1e-12f, sq[i] / (float) rows - mean[i] * mean[i]); }
    std::vector<int> by(COLS); std::iota(by.begin(), by.end(), 0);
    std::nth_element(by.begin(), by.begin() + FINE, by.end(), [&](int a, int b) { return var[a] > var[b]; });
    std::sort(by.begin(), by.begin() + FINE); std::sort(by.begin() + FINE, by.end());
    std::rotate(by.begin(), by.begin() + FINE, by.end());
    alignas(16) float times[COLS], less[COLS];
    for (int64_t p = 0; p < COLS; p++) { const int c = by[(size_t) p]; T->order[p] = (uint16_t) c; T->inv[p] = std::sqrt(std::sqrt(var[c])); times[p] = 1 / T->inv[p]; less[p] = mean[c]; }
    std::vector<uint8_t> chip((size_t) (rows * STEPS)); std::vector<uint32_t> d((size_t) (rows * 4));
    uint8_t digit[COLS + FINE];
    for (int64_t r = 0; r < rows; r++) {
        to_floats(T->exact[r], w);
        for (int64_t p = 0; p < COLS; p++) v[p] = (w[T->order[p]] - less[p]) * times[p];
        const float s0 = fit(v, MAIN, 2), s1 = fit(v + MAIN, FINE, 8), b0 = s0 > 0 ? 1 / s0 : 0, b1 = s1 > 0 ? 1 / s1 : 0;
        int32_t n0 = 0, n1 = 0;
        for (int64_t p = 0; p < MAIN; p++) { const int x = (int) std::min(3.0f, std::max(0.0f, v[p] * b0 + 2)); digit[p] = (uint8_t) x; n0 += x; }
        for (int64_t p = MAIN; p < COLS; p++) { const int x = (int) std::min(15.0f, std::max(0.0f, v[p] * b1 + 8)); digit[p] = (uint8_t) (x & 3); digit[p + FINE] = (uint8_t) (x >> 2); n1 += x; }
        uint8_t * o = T->cheap + r / PANEL * PANEL * STEPS, * c = &chip[(size_t) (r * STEPS)];
        for (int64_t i = 0; i < STEPS; i++) {
            c[i] = (uint8_t) (digit[4 * i] | digit[4 * i + 1] << 2 | digit[4 * i + 2] << 4 | digit[4 * i + 3] << 6);
            o[(i / TILE * PANEL + r % PANEL) * TILE + i % TILE] = c[i];
        }
        const float half[2] = { s0 / 2, s1 / 2 }; // of the scales: a digit stands for 2 d - 3
        T->nums[r] = half[0]; T->nums[rows + r] = half[1];
        memcpy(&d[(size_t) (4 * r)], half, sizeof(half)); d[(size_t) (4 * r + 2)] = (uint32_t) n0; d[(size_t) (4 * r + 3)] = (uint32_t) n1;
    }
    const double made = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    sse2g::weave(chip.data(), rows, STEPS / 16);
    upload(*T, chip, d);
    if (sse2g::layer_log()) fprintf(stderr, "skim: coarse copy of %lld rows made in %.0f ms, %s the chip\n", (long long) rows, made, T->chip ? "shared with" : "without");
    return T;
}

// the coarse copies made so far, one for each range of rows; nullptr stands for a range that can't have one
static struct made { const void * data; int64_t first, rows; table * T; } ALL[8];
static int64_t many = 0;

static table * of(const ggml_tensor * t, int64_t first, int64_t rows) {
    if (keep() <= 0) return nullptr;
    for (int64_t i = 0; i < many; i++) if (ALL[i].data == t->data && ALL[i].first == first && ALL[i].rows == rows) return ALL[i].T;
    if (many == 8) return nullptr;
    ALL[many] = { t->data, first, rows, make(t, first, rows) };
    return ALL[many++].T;
}

// the thread that uses the chip: the tables are about to go
static void clear() {
    for (int64_t i = 0; i < many; i++) if (table * T = ALL[i].T) {
#ifdef SSE2G_DIRECT
        sse2g::direct::forget(T->four); sse2g::direct::forget(T->two);
#endif
        if (T->tex[0] && sse2g::context()) { sse2g::glDeleteTextures(2, T->tex); sse2g::glDeleteBuffers(2, T->buf); }
        free(T->cheap); free(T->nums); free(T->exact);
        delete T;
    }
    many = 0;
}

} // namespace sse2skim

extern "C" void * sse2skim_of(const struct ggml_tensor * t, int64_t first, int64_t rows) { return sse2skim::of(t, first, rows); }
extern "C" void sse2skim_clear();
extern "C" void sse2skim_clear() { sse2skim::clear(); }
extern "C" void sse2skim_begin(void * T, const void * act, int64_t n, int64_t top) { sse2skim::begin(*(sse2skim::table *) T, act, n, top); }
extern "C" void sse2skim_scan(void * T, bool chip) { sse2skim::scan_all(*(sse2skim::table *) T); if (chip) sse2skim::finish_scan(*(sse2skim::table *) T); }
extern "C" void sse2skim_choose(void * T) { sse2skim::choose(*(sse2skim::table *) T); }
extern "C" void sse2skim_rescore(void * T) { sse2skim::rescore(*(sse2skim::table *) T); }
extern "C" void sse2skim_best(void * T, void * hits, int64_t lead) { sse2skim::best(*(sse2skim::table *) T, (sse2skim::hit *) hits, lead); }
extern "C" void sse2skim_spread(void * T, float * out, int64_t stride, float other) { sse2skim::spread(*(sse2skim::table *) T, out, stride, other); }
extern "C" int64_t sse2skim_list(const void * T, int64_t v, void * out, uint32_t first) { return sse2skim::list(*(const sse2skim::table *) T, v, (sse2skim::hit *) out, first); }
extern "C" void sse2skim_verify(void * T, const void * act) { static const bool on = getenv("GGML_SPLIT_SKIM_VERIFY") != nullptr; if (on) sse2skim::verify(*(sse2skim::table *) T, act); }
