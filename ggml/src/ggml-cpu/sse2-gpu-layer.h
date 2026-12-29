// The chip's part of layer matrices (Q4_K, Q5_K, Q6_K) for batches; included by sse2-gpu.h, needs sse2-repack.h.
// Whole sums are rounded back to integers and floats are added in the processor's order, so its numbers are the processor's, bit for bit.
// Off unless GGML_GPU_LAYERS = the largest part of each matrix the chip gets a copy of (0 to 1). GGML_GPU_LAYERS_VERIFY=1 compares with the processor, _CLOCK=1 prints where the time goes.
#pragma once

namespace sse2g {

struct table {
    int kind = 0;                          // 4, 5 or 6 bits per weight
    int64_t blocks = 0, first = 0, cap = 0; // rows [first, first+cap) are on the chip
    unsigned buf[3] = {}, tex[3] = {};
    uint64_t mark = 0;                     // tells whether the memory still holds the same matrix
};

static const int64_t LN = 512; // most vectors at a time
static const int64_t LFOUR = 2048 + 128 + 8; // vec4 numbers that describe four vectors: activations, their sums, scales

static struct {
    std::unordered_map<const void *, table> all;
    unsigned prog[7][9] = {}, ubo[LN / 4] = {}, out = 0;
    int64_t room = 0;                      // numbers the output buffer holds
    bool failed = false;
    int64_t at[5] = {}, bytes = 0;         // where each matrix's sums start
    int count = 0;
    double upload = 0;
    unsigned query[2] = {}; long long begun = 0;
    double spent = 0;
    std::vector<float> back;
} L;

// a shader for four vectors with every activation at a fixed place
static std::string layer_text(int kind, int blocks) {
    char t[1200];
    std::string s = "#version 430\nlayout(local_size_x = 64) in;\n"
        "layout(binding = 0) uniform usamplerBuffer wt;\nlayout(binding = 1) uniform usamplerBuffer st;\nlayout(binding = 2) uniform samplerBuffer dt;\n"
        "layout(std140, binding = 0) uniform A { vec4 a[2048]; vec4 s[128]; vec4 ad[8]; };\n"
        "layout(std430, binding = 2) writeonly buffer O { float o[]; };\n"
        "layout(location = 0) uniform uint nrows;\nlayout(location = 1) uniform uint start;\nlayout(location = 2) uniform uint at;\n"
        "void main() {\n  uint gid = gl_GlobalInvocationID.x;\n  if (gid >= nrows) return;\n  int row = int(start + gid);\n"
        "  uvec4 u, h, sw; vec4 x, y, z, w, X, Y, Z, W, c0, c1, c2, c3, dd; precise vec4 is, im, sumf = vec4(0.0), summ = vec4(0.0);\n";
    const auto dots = [&](const char * names, int k) { // names of 4 or 8 registers of weights, first activation
        std::string d;
        for (int i = 0; names[i]; i++) {
            snprintf(t, sizeof(t), "%svec4(dot(%c, a[%d]), dot(%c, a[%d]), dot(%c, a[%d]), dot(%c, a[%d]))", i ? " + " : "",
                names[i], k + i / 4 * 16 + i % 4, names[i], k + i / 4 * 16 + i % 4 + 4, names[i], k + i / 4 * 16 + i % 4 + 8, names[i], k + i / 4 * 16 + i % 4 + 12);
            d += t;
        }
        return d;
    };
    const int texels = blocks * (kind == 4 ? 8 : 16);
    for (int b = 0; b < blocks; b++) {
        snprintf(t, sizeof(t), "  sw = texelFetch(st, row * %d + %d);\n  c0 = roundEven(unpackUnorm4x8(sw.x) * 255.0); c1 = roundEven(unpackUnorm4x8(sw.y) * 255.0); c2 = roundEven(unpackUnorm4x8(sw.z) * 255.0); c3 = roundEven(unpackUnorm4x8(sw.w) * 255.0);\n  is = vec4(0.0);\n", blocks, b);
        s += t;
        for (int g = 0; g < 16; g++) {
            const int k = (b * 16 + g) * 16; // vec4 index of the first of 16 activations of vector 0
            if (kind == 4) {
                if (g % 2) continue;
                snprintf(t, sizeof(t), "  u = texelFetch(wt, row * %d + %d); h = (u >> 4u) & 0x0F0F0F0Fu; u &= 0x0F0F0F0Fu;\n  x = unpackUnorm4x8(u.x); y = unpackUnorm4x8(u.y); z = unpackUnorm4x8(u.z); w = unpackUnorm4x8(u.w);\n"
                    "  X = unpackUnorm4x8(h.x); Y = unpackUnorm4x8(h.y); Z = unpackUnorm4x8(h.z); W = unpackUnorm4x8(h.w);\n", texels, b * 8 + g / 2);
                s += t;
                const std::string d = dots("xyzwXYZW", k);
                snprintf(t, sizeof(t), "  is += c%d[%d] * roundEven((", g / 8, g / 2 % 4);
                s += t + d + ") * 255.0);\n";
            } else {
                snprintf(t, sizeof(t), "  u = texelFetch(wt, row * %d + %d); x = unpackUnorm4x8(u.x); y = unpackUnorm4x8(u.y); z = unpackUnorm4x8(u.z); w = unpackUnorm4x8(u.w);\n", texels, b * 16 + g);
                s += t;
                const std::string d = dots("xyzw", k);
                if (kind == 5) snprintf(t, sizeof(t), "  is += c%d[%d] * roundEven((", g / 8, g / 2 % 4);
                else snprintf(t, sizeof(t), "  is += (c%d[%d] - 128.0) * (roundEven((", g / 4, g % 4);
                s += t + d + ") * 255.0)";
                if (kind == 6) { snprintf(t, sizeof(t), " - s[%d])", b * 16 + g); s += t; }
                s += ";\n";
            }
        }
        if (b % 2 == 0) { snprintf(t, sizeof(t), "  dd = texelFetch(dt, row * %d + %d);\n", (blocks + 1) / 2, b / 2); s += t; }
        snprintf(t, sizeof(t), "  sumf += is * (dd.%c * ad[%d]);\n", b % 2 ? 'z' : 'x', b);
        s += t;
        if (kind == 6) continue;
        s += "  im = ";
        for (int i = 0; i < 8; i++) { snprintf(t, sizeof(t), "%sc%d[%d] * s[%d]", i ? " + " : "", 2 + i / 4, i % 4, b * 8 + i); s += t; }
        snprintf(t, sizeof(t), ";\n  summ += im * (dd.%c * ad[%d]);\n", b % 2 ? 'w' : 'y', b);
        s += t;
    }
    return s + "  sumf = sumf - summ;\n  o[at + gid] = sumf.x; o[at + nrows + gid] = sumf.y; o[at + 2u * nrows + gid] = sumf.z; o[at + 3u * nrows + gid] = sumf.w;\n}\n";
}

static bool layer_clock() { static const bool on = getenv("GGML_GPU_LAYERS_CLOCK") != nullptr; return on; }
static bool layer_log() { static const bool on = getenv("GGML_GPU_SCORE_LOG") != nullptr; return on; }
static double layer_ms(std::chrono::steady_clock::time_point t0) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); }

static double layer_most() {
    static const char * e = getenv("GGML_GPU_LAYERS");
    static const double most = e ? std::min(1.0, atof(e)) : 0;
    return most;
}

// the shader for matrices like this one; false if the chip can't have a part of it
static bool layer_shader(const ggml_tensor * t, int & kind) {
    kind = t->type == GGML_TYPE_Q4_K ? 4 : t->type == GGML_TYPE_Q5_K ? 5 : t->type == GGML_TYPE_Q6_K ? 6 : 0;
    const int64_t blocks = t->ne[0] / QK_K;
    if (L.failed || layer_most() <= 0 || !kind || blocks < 1 || blocks > 8) return false;
    unsigned & prog = L.prog[kind][blocks];
    if (prog) return true;
    if (!context()) { L.failed = true; return false; }
    const auto t0 = std::chrono::steady_clock::now();
    const char * why = build(layer_text(kind, (int) blocks).c_str(), prog);
    if (layer_log()) fprintf(stderr, "gpu-layers: shader for q%d, %d blocks after %.0f ms\n", kind, (int) blocks, layer_ms(t0));
    if (why) { fprintf(stderr, "gpu-layers: off, %s\n", why); L.failed = true; }
    leave();
    return !why;
}

static void layer_drop(table & o) {
    glDeleteTextures(3, o.tex);
    glDeleteBuffers(3, o.buf);
}

static void layer_clear() {
    if (L.all.empty() || !context()) return;
    for (auto & o : L.all) layer_drop(o.second);
    L.all.clear();
    L.bytes = 0;
}

// a few words of rows [begin, begin+rows)
static uint64_t layer_mark(const ggml_tensor * t, int64_t begin, int64_t rows) {
    const size_t group = (size_t) (t->ne[0] / QK_K) * (t->type == GGML_TYPE_Q4_K ? sizeof(block_q4_Kx8) : t->type == GGML_TYPE_Q5_K ? sizeof(sse2r_q5x8) : sizeof(sse2r_q6x8));
    uint64_t mark = (uint64_t) t->type * 64 + (uint64_t) t->ne[0], x;
    for (int i = 0; i < 4; i++) {
        memcpy(&x, (const char *) t->data + (size_t) (begin / 8 + (rows / 8 - 1) * i / 3) * group + group / 2, sizeof(x));
        mark = (mark ^ x) * 0x9E3779B97F4A7C15u;
    }
    return mark;
}

// the name of a copy: of one range of rows, or of several ranges joined to one matrix
static const void * layer_key(const ggml_tensor * t, int64_t begin, bool joined) { return (const char *) t->data + begin + (joined ? 1 : 0); }

// thread 0: copies the last rows of one range, or all rows of several ranges as one matrix, to the chip, once; returns how many it has
static int64_t layer_stage(const ggml_tensor * const * ts, const int64_t * from, const int64_t * many, int parts) {
    if (L.failed || layer_most() <= 0) return 0;
    const ggml_tensor * t = ts[0];
    const int64_t begin = from[0], rows = many[0];
    uint64_t mark = 0;
    for (int i = 0; i < parts; i++) mark = mark * 31 + layer_mark(ts[i], from[i], many[i]);
    const void * key = layer_key(t, begin, parts > 1);
    const auto known = L.all.find(key);
    if (known != L.all.end()) {
        if (known->second.mark == mark) return known->second.cap;
        if (context()) layer_drop(known->second);
        L.all.erase(known);
    }
    int kind;
    const int64_t blocks = t->ne[0] / QK_K, part = parts > 1 ? rows : (int64_t) (layer_most() * (double) rows) / 64 * 64, first = begin + rows - part;
    int64_t count = part;
    for (int i = 0; i < parts; i++) {
        if (i) count += many[i];
        if (from[i] % 8 || many[i] % 64 || many[i] < 64 || from[i] + many[i] > ts[i]->ne[1] || ts[i]->type != t->type || ts[i]->ne[0] != t->ne[0]) {
            static bool told = false;
            if (layer_log() && !told) fprintf(stderr, "gpu-layers: not for %d parts like %s (%s) and %s (%s)\n", parts, t->name, ggml_type_name(t->type), ts[i]->name, ggml_type_name(ts[i]->type));
            told = true;
            return 0;
        }
    }
    if (part < 64 || !layer_shader(t, kind) || !context()) return 0;
    const auto t0 = std::chrono::steady_clock::now();
    const int64_t line = blocks * (kind == 4 ? 128 : 256);
    std::vector<uint8_t> w((size_t) (count * line)), sc((size_t) (count * blocks * 16));
    std::vector<float> d((size_t) (count * ((blocks + 1) / 2) * 4));
    for (int64_t r = 0, i = 0, before = 0; r < count; r++) for (int64_t b = 0; b < blocks; b++) {
        if (b == 0 && r - before == (i ? many[i] : part)) { before = r; i++; }
        const int64_t row = (i ? from[i] : first) + r - before, group = row / 8 * blocks + b, c = row % 8, p = c / 2, odd = c % 2;
        const void * data = ts[i]->data;
        uint8_t * o = &w[(size_t) (r * line + b * (line / blocks))], * s = &sc[(size_t) ((r * blocks + b) * 16)];
        float * f = &d[(size_t) (r * ((blocks + 1) / 2) * 4 + b * 2)];
        const auto scales = [&](const uint8_t * from) { for (int i = 0; i < 8; i++) { uint8_t v[16]; _mm_storeu_si128((__m128i *) v, sse2r_scales(from + 12 * i)); s[i] = v[c]; s[8 + i] = v[8 + c]; } };
        if (kind == 4) {
            const block_q4_Kx8 & x = ((const block_q4_Kx8 *) data)[group];
            for (int k = 0; k < 16; k++) for (int j = 0; j < 8; j++) { // low halves are weights 0 to 31 of 64, high halves the next 32
                const uint8_t v = x.qs[k * 64 + c * 8 + j]; const int at = k % 4 * 8 + j;
                for (int hi = 0; hi < 2; hi++) o[k / 4 * 32 + hi * 16 + at % 16] |= (uint8_t) ((hi ? v >> 4 : v & 15) << (at < 16 ? 0 : 4));
            }
            scales(x.scales);
            f[0] = GGML_CPU_FP16_TO_FP32(x.d[c]); f[1] = GGML_CPU_FP16_TO_FP32(x.dmin[c]);
        } else if (kind == 5) {
            const sse2r_q5x8 & x = ((const sse2r_q5x8 *) data)[group];
            for (int k = 0; k < 16; k++) for (int j = 0; j < 8; j++) for (int hi = 0; hi < 2; hi++) o[k / 4 * 64 + hi * 32 + k % 4 * 8 + j] = x.q[k * 128 + p * 32 + hi * 16 + odd * 8 + j];
            scales(x.scales);
            f[0] = GGML_CPU_FP16_TO_FP32(x.d[c]); f[1] = GGML_CPU_FP16_TO_FP32(x.dmin[c]);
        } else {
            const sse2r_q6x8 & x = ((const sse2r_q6x8 *) data)[group];
            for (int k = 0; k < 16; k++) for (int j = 0; j < 8; j++) for (int hi = 0; hi < 2; hi++) o[k / 8 * 128 + k % 8 * 8 + hi * 64 + j] = (uint8_t) (x.q[k * 128 + p * 32 + hi * 16 + odd * 8 + j] + 32);
            for (int i = 0; i < 16; i++) s[i] = (uint8_t) (x.scales[8 * i + c] + 128);
            f[0] = GGML_CPU_FP16_TO_FP32(x.d[c]); f[1] = 0;
        }
    }
    table & o = L.all[key];
    o.kind = kind; o.blocks = blocks; o.first = first; o.cap = count; o.mark = mark;
    const void * data[3]  = { w.data(), sc.data(), d.data() };
    const long bytes[3]   = { (long) w.size(), (long) sc.size(), (long) (d.size() * sizeof(float)) };
    const unsigned fmt[3] = { 0x8D70, 0x8D70, 0x8814 }; // RGBA32UI, RGBA32UI, RGBA32F
    glGenBuffers(3, o.buf); glGenTextures(3, o.tex);
    for (int i = 0; i < 3; i++) {
        glBindBuffer(0x8C2A, o.buf[i]); glBufferData(0x8C2A, bytes[i], data[i], 0x88E4);
        glActiveTexture(0x84C0 + i); glBindTexture(0x8C2A, o.tex[i]); glTexBuffer(0x8C2A, fmt[i], o.buf[i]);
        L.bytes += bytes[i];
    }
    glFinish();
    const bool bad = glGetError() != 0;
    if (bad) { fprintf(stderr, "gpu-layers: off, no memory for %s\n", t->name); L.failed = true; o.cap = 0; }
    leave();
    L.spent += layer_ms(t0);
    if (layer_log() && L.all.size() % 20 == 1) fprintf(stderr, "gpu-layers: %zu parts of matrices copied, %.0f MB in %.0f ms\n", L.all.size(), (double) L.bytes / 1e6, L.spent);
    return o.cap;
}

static void layer_describe(const block_q8_Kx4 * a, int64_t blocks, int kind, float * u) {
    for (int64_t t = 0; t < blocks * 16; t++) for (int m = 0; m < 4; m++) { // 16 activations of each vector in turn
        const int8_t * q = a[t / 16].qs + (t % 16) * 64 + m * 8;
        float * to = u + (t * 4 + m) * 16;
        for (int i = 0; i < 2; i++) { // 8 bytes, the next 8 are 32 further on
            const __m128i x = _mm_loadl_epi64((const __m128i *) (q + 32 * i)), y = _mm_srai_epi16(_mm_unpacklo_epi8(x, x), 8);
            _mm_storeu_ps(to + 8 * i,     _mm_cvtepi32_ps(_mm_srai_epi32(_mm_unpacklo_epi16(y, y), 16)));
            _mm_storeu_ps(to + 8 * i + 4, _mm_cvtepi32_ps(_mm_srai_epi32(_mm_unpackhi_epi16(y, y), 16)));
        }
    }
    float * s = u + 4 * 2048, * d = s + 4 * 128;
    for (int64_t b = 0; b < blocks; b++) for (int m = 0; m < 4; m++) {
        d[b * 4 + m] = a[b].d[m];
        if (kind == 6) for (int g = 0; g < 16; g++) s[(b * 16 + g) * 4 + m] = 32.0f * (float) a[b].bsums[g / 4 * 16 + m * 4 + g % 4];
        else for (int i = 0; i < 8; i++) s[(b * 8 + i) * 4 + m] = (float) sse2r_bsum(a[b], i, m);
    }
}

// thread 0: the chip computes the last take[i] of rows [first[i], first[i]+rows[i]) of each matrix, for n vectors (a multiple of 4) with the same activations
static bool layer_begin(const ggml_tensor * const * t, const int64_t * first, const int64_t * take, int count, const void * act, int64_t n, bool joined = false) {
    if (L.failed || n % 4 || n > LN || !context()) return false;
    alignas(16) float u[LFOUR * 4];
    const auto t0 = std::chrono::steady_clock::now();
    L.upload = 0;
    L.count = count;
    L.at[0] = 0;
    for (int i = 0; i < count; i++) L.at[i + 1] = L.at[i] + n * take[i];
    if (!L.out) glGenBuffers(1, &L.out);
    if (L.room < L.at[count]) {
        L.room = L.at[count];
        glBindBuffer(0x90D2, L.out);
        glBufferData(0x90D2, (long) (L.room * 4), nullptr, 0x88E9);
        L.back.resize((size_t) L.room);
    }
    glBindBufferBase(0x90D2, 2, L.out);
    if (layer_clock()) {
        if (!L.query[0]) glGenQueries(2, L.query);
        glGetInteger64v(0x8E28, &L.begun);
        glQueryCounter(L.query[0], 0x8E28);
    }
    bool ready[2] = {}; // the activations' sums differ for 6 bits
    for (int i = 0; i < count; i++) {
        if (!take[i]) continue;
        const table & x = L.all.find(layer_key(t[i], first[i], joined))->second;
        for (int j = 0; j < 3; j++) { glActiveTexture(0x84C0 + j); glBindTexture(0x8C2A, x.tex[j]); }
        glUseProgram(L.prog[x.kind][x.blocks]);
        glUniform1ui(0, (unsigned) take[i]);
        glUniform1ui(1, (unsigned) (x.cap - take[i]));
        const bool six = x.kind == 6;
        for (int64_t v = 0; v < n; v += 4) {
            unsigned & b = L.ubo[v / 4];
            if (!ready[six]) {
                if (!b) { glGenBuffers(1, &b); glBindBuffer(0x8A11, b); glBufferData(0x8A11, LFOUR * 16, nullptr, 0x88E8); }
                const auto t1 = std::chrono::steady_clock::now();
                layer_describe((const block_q8_Kx4 *) act + v / 4 * x.blocks, x.blocks, x.kind, u);
                glBindBuffer(0x8A11, b);
                glBufferSubData(0x8A11, 0, LFOUR * 16, u);
                L.upload += layer_ms(t1);
            }
            glBindBufferBase(0x8A11, 0, b);
            glUniform1ui(2, (unsigned) (L.at[i] + v * take[i]));
            glDispatchCompute((unsigned) (take[i] / 64), 1, 1);
        }
        ready[six] = true; ready[!six] = false;
    }
    glMemoryBarrier(0xFFFFFFFFu);
    if (layer_clock()) glQueryCounter(L.query[1], 0x8E28);
    const auto t2 = std::chrono::steady_clock::now();
    glFlush();
    if (layer_clock()) {
        static double sum[3] = {}; static int k = 0;
        const double all = layer_ms(t0), last = layer_ms(t2);
        sum[0] += L.upload; sum[1] += all - last - L.upload; sum[2] += last;
        if (++k == 300) { fprintf(stderr, "gpu-layers: hand-over: inputs %.3f, calls %.3f, submission %.3f ms\n", sum[0] / k, sum[1] / k, sum[2] / k); k = 0; sum[0] = sum[1] = sum[2] = 0; }
    }
    return true;
}

// thread 0: waits for the chip and returns how many ms; the sums of matrix i: [n][take]
static double layer_finish(const float ** sums) {
    using clock = std::chrono::steady_clock;
    const auto t0 = clock::now();
    glFinish();
    const double ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count();
    if (layer_clock()) {
        static double sum[3] = {}; static int k = 0;
        unsigned long long from = 0, to = 0; long long now = 0;
        glGetQueryObjectui64v(L.query[0], 0x8866, &from); glGetQueryObjectui64v(L.query[1], 0x8866, &to); glGetInteger64v(0x8E28, &now);
        sum[0] += (double) from - (double) L.begun; sum[1] += (double) to - (double) from; sum[2] += (double) now - (double) to;
        if (++k == 300) { fprintf(stderr, "gpu-layers: by the chip's clock: starts after %.2f ms, works %.2f ms, %.2f ms before the sums are fetched\n", sum[0] / k / 1e6, sum[1] / k / 1e6, sum[2] / k / 1e6); k = 0; sum[0] = sum[1] = sum[2] = 0; }
    }
    glBindBuffer(0x90D2, L.out);
    glGetBufferSubData(0x90D2, 0, (long) (L.at[L.count] * 4), L.back.data());
    for (int i = 0; i < L.count; i++) sums[i] = L.back.data() + L.at[i];
    leave();
    return ms;
}

} // namespace sse2g

extern "C" bool sse2gpu_layer_warm(const struct ggml_tensor * t) { int kind; return t->ne[0] > 8 * QK_K || t->ne[1] >= 40000 || sse2g::layer_shader(t, kind); }
extern "C" void sse2gpu_layer_clear() { sse2g::layer_clear(); }
extern "C" int64_t sse2gpu_layer_stage(const struct ggml_tensor * const * t, const int64_t * first, const int64_t * rows, int parts) { return sse2g::layer_stage(t, first, rows, parts); }
extern "C" bool sse2gpu_layer_begin(const struct ggml_tensor * const * t, const int64_t * first, const int64_t * take, int count, const void * act, int64_t n, bool joined) { return sse2g::layer_begin(t, first, take, count, act, n, joined); }
extern "C" double sse2gpu_layer_finish(const float ** sums) { return sse2g::layer_finish(sums); }
