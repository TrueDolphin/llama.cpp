// The chip's part of layer matrices (Q4_K, Q5_K, Q6_K) for batches; included by sse2-gpu.h, needs sse2-repack.h.
// Whole sums are rounded back to integers and floats are added in the processor's order, so its numbers are the processor's, bit for bit.
// Off unless GGML_GPU_LAYERS = the largest part of each matrix the chip gets a copy of (0 to 1). GGML_GPU_LAYERS_VERIFY=1 compares with the processor, _CLOCK=1 prints where the time goes.
#pragma once
#include "sse2-gpu-direct.h"

namespace sse2g {

struct table {
    int kind = 0;                          // 4, 5 or 6 bits per weight
    int64_t blocks = 0, first = 0, cap = 0; // rows [first, first+cap) are on the chip
    unsigned buf[3] = {}, tex[3] = {};
    uint64_t mark = 0;                     // tells whether the memory still holds the same matrix
#ifdef SSE2G_DIRECT
    direct::recipe four, one, two;         // the driver's commands for four vectors, for a single one and for two (laid out like four)
#endif
};

static const int64_t LN = 512; // most vectors at a time
static const int64_t LFOUR = 2048 + 128 + 8; // vec4 numbers that describe four vectors: activations, their sums, scales; as many single ones describe one

static struct {
    std::unordered_map<const void *, table> all;
    unsigned prog[3][7][9] = {}, ubo[LN / 4] = {}, out = 0;
    bool pair = true;                      // every matrix so far has a program for two vectors
    int whole[7][9] = {};                  // programs for four and two vectors that calculate in whole numbers: 0 not tried, 1 built, 2 checked, -1 not possible
    int64_t room = 0;                      // numbers the output buffer holds
    bool failed = false;
    int64_t at[5] = {}, bytes = 0;         // where each matrix's sums start
    int count = 0;
    double upload = 0;
    unsigned query[2] = {}; long long begun = 0;
    double spent = 0;
    std::vector<float> back;
    unsigned tape_in[2] = {}, tape_out = 0; // buffers for recordings
    bool direct = false;                   // the current job went straight to the kernel
    std::chrono::steady_clock::time_point sent;
} L;

// a shader for V = 4 or 2 vectors with every activation at a fixed place. Bytes become floats by a plain conversion: a fifth faster than unpackUnorm4x8 and rounding
static std::string layer_text(int kind, int blocks, int V = 4) {
    char t[1600];
    const char * xy = V == 4 ? "" : ".xy";
    const int texels = blocks * (kind == 4 ? 8 : 16);
    snprintf(t, sizeof(t), "#version 430\nlayout(local_size_x = 64) in;\n"
        "layout(binding = 0) uniform usamplerBuffer wt;\nlayout(binding = 1) uniform usamplerBuffer st;\nlayout(binding = 2) uniform usamplerBuffer dt;\n"
        "layout(std140, binding = 0) uniform A { vec4 a[2048]; vec4 s[128]; vec4 ad[8]; };\n"
        "layout(std430, binding = 2) writeonly buffer O { float o[]; };\n"
        "layout(location = 0) uniform uint nrows;\nlayout(location = 1) uniform uint start;\nlayout(location = 2) uniform uint at;\n"
        "#define B(v) vec4(uvec4((v), (v) >> 8u, (v) >> 16u, (v) >> 24u) & 255u)\n"
        "#define L(v) vec4(uvec4((v), (v) >> 8u, (v) >> 16u, (v) >> 24u) & 15u)\n"
        "#define H(v) vec4(uvec4((v) >> 4u, (v) >> 12u, (v) >> 20u, (v) >> 28u) & 15u)\n"
        "void main() {\n  uint gid = gl_GlobalInvocationID.x;\n  if (gid >= nrows) return;\n  int lane = int(gid & 63u), base = int(start + gid) - lane;\n"
        "  int wp = base * %d + lane, sp = base * %d + lane, dp = base * %d + lane;\n"
        "  uvec4 f, hh; vec4 x, y, z, w, X, Y, Z, W, c0, c1, c2, c3, dd; precise vec%d is, im, sumf = vec%d(0.0), summ = vec%d(0.0);\n", texels, blocks, (blocks + 1) / 2, V, V, V);
    std::string s = t;
    const auto dots = [&](const char * names, int k) { // names of 4 or 8 registers of weights, their first activation
        std::string d;
        for (int i = 0; names[i]; i++) {
            const int q = k + i / 4 * 16 + i % 4; const char c = names[i];
            if (V == 4) snprintf(t, sizeof(t), "%svec4(dot(%c, a[%d]), dot(%c, a[%d]), dot(%c, a[%d]), dot(%c, a[%d]))", i ? " + " : "", c, q, c, q + 4, c, q + 8, c, q + 12);
            else snprintf(t, sizeof(t), "%svec2(dot(%c, a[%d]), dot(%c, a[%d]))", i ? " + " : "", c, q, c, q + 4);
            d += t;
        }
        return d;
    };
    const int per = kind == 6 ? 1 : 2; // times 16 weights with one scale together
    for (int b = 0; b < blocks; b++) {
        snprintf(t, sizeof(t), "  f = texelFetch(st, sp + %d); c0 = B(f.x); c1 = B(f.y); c2 = B(f.z); c3 = B(f.w); is = vec%d(0.0);\n", b * 64, V);
        s += t;
        for (int g = 0; g < 16; g += kind == 4 ? 2 : 1) {
            const int k = (b * 16 + g) * 16, sum = g / per; // vec4 index of the first of 16 activations of vector 0
            snprintf(t, sizeof(t), "  f = texelFetch(wt, wp + %d);", (b * 16 + g) / (kind == 4 ? 2 : 1) * 64);
            s += t;
            s += kind == 4 ? " x = L(f.x); y = L(f.y); z = L(f.z); w = L(f.w); X = H(f.x); Y = H(f.y); Z = H(f.z); W = H(f.w);\n" : " x = B(f.x); y = B(f.y); z = B(f.z); w = B(f.w);\n";
            snprintf(t, sizeof(t), kind == 6 ? "  is += (c%d[%d] - 128.0) * ((" : "  is += c%d[%d] * (", sum / 4, sum % 4);
            s += t; // dots() writes to t too
            s += dots(kind == 4 ? "xyzwXYZW" : "xyzw", k) + ")";
            if (kind == 6) { snprintf(t, sizeof(t), " - s[%d]%s)", b * 16 + g, xy); s += t; }
            s += ";\n";
        }
        snprintf(t, sizeof(t), b % 2 ? "  dd.zw = unpackHalf2x16(hh.z);\n" : "  hh = texelFetch(dt, dp + %d); dd.xy = unpackHalf2x16(hh.x);\n", b / 2 * 64); s += t;
        snprintf(t, sizeof(t), "  sumf += is * (dd.%c * ad[%d]%s);\n", b % 2 ? 'z' : 'x', b, xy);
        s += t;
        if (kind == 6) continue;
        s += "  im = ";
        for (int i = 0; i < 8; i++) { snprintf(t, sizeof(t), "%sc%d[%d] * s[%d]%s", i ? " + " : "", 2 + i / 4, i % 4, b * 8 + i, xy); s += t; }
        snprintf(t, sizeof(t), ";\n  summ += im * (dd.%c * ad[%d]%s);\n", b % 2 ? 'w' : 'y', b, xy);
        s += t;
    }
    return s + "  sumf = sumf - summ;\n  o[at + gid] = sumf.x; o[at + nrows + gid] = sumf.y;" + (V == 4 ? " o[at + 2u * nrows + gid] = sumf.z; o[at + 3u * nrows + gid] = sumf.w;\n}\n" : "\n}\n");
}

// the same for one vector: four sums of 16 or 32 of its own weights side by side instead of one sum for four vectors
static std::string layer_text1(int kind, int blocks) {
    char t[1600];
    const int texels = blocks * (kind == 4 ? 8 : 16);
    snprintf(t, sizeof(t), "#version 430\nlayout(local_size_x = 64) in;\n"
        "layout(binding = 0) uniform usamplerBuffer wt;\nlayout(binding = 1) uniform usamplerBuffer st;\nlayout(binding = 2) uniform usamplerBuffer dt;\n"
        "layout(std140, binding = 0) uniform A { vec4 a[512]; vec4 s[32]; vec4 ad[2]; };\n"
        "layout(std430, binding = 2) writeonly buffer O { float o[]; };\n"
        "layout(location = 0) uniform uint nrows;\nlayout(location = 1) uniform uint start;\nlayout(location = 2) uniform uint at;\n"
        "#define B(v) vec4(uvec4((v), (v) >> 8u, (v) >> 16u, (v) >> 24u) & 255u)\n"
        "#define L(v) vec4(uvec4((v), (v) >> 8u, (v) >> 16u, (v) >> 24u) & 15u)\n"
        "#define H(v) vec4(uvec4((v) >> 4u, (v) >> 12u, (v) >> 20u, (v) >> 28u) & 15u)\n"
        "void main() {\n  uint gid = gl_GlobalInvocationID.x;\n  if (gid >= nrows) return;\n  int lane = int(gid & 63u), base = int(start + gid) - lane;\n"
        "  int wp = base * %d + lane, sp = base * %d + lane, dp = base * %d + lane;\n"
        "  uvec4 f, hh; vec4 D, c0, c1, c2, c3, dd; precise float is, im, sumf = 0.0, summ = 0.0;\n", texels, blocks, (blocks + 1) / 2);
    std::string s = t;
    const int per = kind == 6 ? 1 : 2, step = kind == 4 ? 2 : 1; // times 16 weights with one scale together, and in one texel
    for (int b = 0; b < blocks; b++) {
        snprintf(t, sizeof(t), "  f = texelFetch(st, sp + %d); c0 = B(f.x); c1 = B(f.y); c2 = B(f.z); c3 = B(f.w); is = 0.0;\n", b * 64);
        s += t;
        for (int g = 0; g < 16; g += step) {
            const int k = (b * 16 + g) * 4, sum = g / per; // the first of 4 activations each
            const char lane = "xyzw"[sum % 4];
            if (kind == 4) snprintf(t, sizeof(t), "  f = texelFetch(wt, wp + %d); D.%c = dot(L(f.x), a[%d]) + dot(L(f.y), a[%d]) + dot(L(f.z), a[%d]) + dot(L(f.w), a[%d]) + dot(H(f.x), a[%d]) + dot(H(f.y), a[%d]) + dot(H(f.z), a[%d]) + dot(H(f.w), a[%d]);\n",
                (b * 16 + g) / 2 * 64, lane, k, k + 1, k + 2, k + 3, k + 4, k + 5, k + 6, k + 7);
            else snprintf(t, sizeof(t), "  f = texelFetch(wt, wp + %d); D.%c %s dot(B(f.x), a[%d]) + dot(B(f.y), a[%d]) + dot(B(f.z), a[%d]) + dot(B(f.w), a[%d]);\n",
                (b * 16 + g) * 64, lane, g % per ? "+=" : "=", k, k + 1, k + 2, k + 3);
            s += t;
            if ((g + step) % (4 * per)) continue; // four sums at a time
            if (kind == 6) snprintf(t, sizeof(t), "  is += dot(c%d - 128.0, D - s[%d]);\n", sum / 4, b * 4 + sum / 4);
            else snprintf(t, sizeof(t), "  is += dot(c%d, D);\n", sum / 4);
            s += t;
        }
        snprintf(t, sizeof(t), b % 2 ? "  dd.zw = unpackHalf2x16(hh.z);\n" : "  hh = texelFetch(dt, dp + %d); dd.xy = unpackHalf2x16(hh.x);\n", b / 2 * 64); s += t;
        snprintf(t, sizeof(t), "  sumf += is * (dd.%c * ad[%d][%d]);\n", b % 2 ? 'z' : 'x', b / 4, b % 4);
        s += t;
        if (kind == 6) continue;
        snprintf(t, sizeof(t), "  im = dot(c2, s[%d]) + dot(c3, s[%d]);\n  summ += im * (dd.%c * ad[%d][%d]);\n", b * 2, b * 2 + 1, b % 2 ? 'w' : 'y', b / 4, b % 4);
        s += t;
    }
    return s + "  o[at + gid] = sumf - summ;\n}\n";
}

// For V = 4 or 2 vectors in whole numbers, two vectors in each: their activations + 128 are 16 bits apart and 8 products of 4 or 5 bits fit between them.
// M stands for x * y + z of numbers below 2^24: the driver makes one instruction of it, which direct::multiply then exchanges. 40 % shorter for 4 bits, a quarter for 5.
static int64_t whole_steps(int blocks, int V) { return blocks * 8 * (16 + 1) * V; }
static std::string layer_text_whole(int kind, int blocks, int V = 4) {
    char t[1600];
    const char * xy = V == 4 ? "" : ".xy";
    const bool q4 = kind == 4;
    snprintf(t, sizeof(t), "#version 430\nlayout(local_size_x = 64) in;\n"
        "layout(binding = 0) uniform usamplerBuffer wt;\nlayout(binding = 1) uniform usamplerBuffer st;\nlayout(binding = 2) uniform usamplerBuffer dt;\n"
        "layout(std140, binding = 0) uniform A { uvec4 a[1024]; vec4 s[128]; vec4 ad[8]; };\n"
        "layout(std430, binding = 2) writeonly buffer O { float o[]; };\n"
        "layout(location = 0) uniform uint nrows;\nlayout(location = 1) uniform uint start;\nlayout(location = 2) uniform uint at;\nlayout(location = 3) uniform uint zero;\n"
        "#define B(v) vec4(uvec4((v), (v) >> 8u, (v) >> 16u, (v) >> 24u) & 255u)\n"
        "#define M(x, y, z) (((x) & (y)) | (~(x) & (z)))\n"
        "void main() {\n  uint gid = gl_GlobalInvocationID.x;\n  if (gid >= nrows) return;\n  int lane = int(gid & 63u), base = int(start + gid) - lane;\n"
        "  int wp = base * %d + lane, sp = base * %d + lane, dp = base * %d + lane;\n"
        "  uvec4 f, w, p, q, dd, S; uvec2 u, v; uvec%d is; vec4 c2, c3; precise vec%d im, sumf = vec%d(0.0), summ = vec%d(0.0);\n", blocks * (q4 ? 8 : 16), blocks, (blocks + 1) / 2, V, V, V, V);
    std::string s = t;
    for (int b = 0; b < blocks; b++) {
        if (b % 2 == 0) { snprintf(t, sizeof(t), "  dd = texelFetch(dt, dp + %d);\n", b / 2 * 64); s += t; }
        snprintf(t, sizeof(t), "  S = texelFetch(st, sp + %d); is = uvec%d(dd.%c); c2 = B(S.z); c3 = B(S.w);\n", b * 64, V, "yw"[b % 2]); // starts with what the 128s add, negative
        s += t;
        for (int g = 0; g < 8; g++) { // 32 weights with one scale
            s += "  p = uvec4(zero); q = uvec4(zero);\n";
            for (int h = 0; h < 2; h++) {
                if (h == 0 || !q4) { snprintf(t, sizeof(t), "  f = texelFetch(wt, wp + %d);\n", (q4 ? b * 8 + g : b * 16 + 2 * g + h) * 64); s += t; }
                for (int i = 0; i < 4; i++) {
                    const int shift = 8 * i + (q4 ? 4 * h : 0), k = ((b * 8 + g) * 2 + h) * 8 + i;
                    snprintf(t, sizeof(t), V == 4 ? "  w = (f >> %du) & %du; p = M(w, a[%d], p); q = M(w, a[%d], q);\n" : "  w = (f >> %du) & %du; p = M(w, a[%d], p);\n", shift, q4 ? 15 : 255, k, k + 4);
                    s += t;
                }
            }
            if (V == 2) snprintf(t, sizeof(t), q4 ? "  u = p.xy + p.zw; v = uvec2((u.x & 65535u) + (u.y & 65535u), (u.x >> 16u) + (u.y >> 16u));\n" : "  w = p & 65535u; f = p >> 16u; v = uvec2((w.x + w.y) + (w.z + w.w), (f.x + f.y) + (f.z + f.w));\n");
            else if (q4) snprintf(t, sizeof(t), "  u = p.xy + p.zw; v = q.xy + q.zw; w = uvec4((u.x & 65535u) + (u.y & 65535u), (u.x >> 16u) + (u.y >> 16u), (v.x & 65535u) + (v.y & 65535u), (v.x >> 16u) + (v.y >> 16u));\n");
            else snprintf(t, sizeof(t), "  w = p & 65535u; f = p >> 16u; p = q & 65535u; q = q >> 16u; w = uvec4((w.x + w.y) + (w.z + w.w), (f.x + f.y) + (f.z + f.w), (p.x + p.y) + (p.z + p.w), (q.x + q.y) + (q.z + q.w));\n");
            s += t;
            snprintf(t, sizeof(t), "  is = M(uvec%d((S.%c >> %du) & 255u), %c, is);\n", V, "xy"[g / 4], g % 4 * 8, V == 4 ? 'w' : 'v');
            s += t;
        }
        snprintf(t, sizeof(t), "  { vec2 d = unpackHalf2x16(dd.%c); sumf += vec%d(ivec%d(is)) * (d.x * ad[%d]%s);\n  im = ", "xz"[b % 2], V, V, b, xy);
        s += t;
        for (int i = 0; i < 8; i++) { snprintf(t, sizeof(t), "%sc%d[%d] * s[%d]%s", i ? " + " : "", 2 + i / 4, i % 4, b * 8 + i, xy); s += t; }
        snprintf(t, sizeof(t), ";\n  summ += im * (d.y * ad[%d]%s); }\n", b, xy);
        s += t;
    }
    return s + "  sumf = sumf - summ;\n  o[at + gid] = sumf.x; o[at + nrows + gid] = sumf.y;" + (V == 4 ? " o[at + 2u * nrows + gid] = sumf.z; o[at + 3u * nrows + gid] = sumf.w;\n}\n" : "\n}\n");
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
static const char * layer_build(int kind, int blocks, int n, bool whole) { // the program for 4, 1 or 2 vectors
    return build((n == 1 ? layer_text1(kind, blocks) : whole ? layer_text_whole(kind, blocks, n) : layer_text(kind, blocks, n)).c_str(), L.prog[n % 4][kind][blocks]);
}
static bool layer_shader(const ggml_tensor * t, int & kind, int n = 4) {
    kind = t->type == GGML_TYPE_Q4_K ? 4 : t->type == GGML_TYPE_Q5_K ? 5 : t->type == GGML_TYPE_Q6_K ? 6 : 0;
    const int64_t blocks = t->ne[0] / QK_K;
    if (L.failed || layer_most() <= 0 || !kind || blocks < 1 || blocks > 8) return false;
    unsigned & prog = L.prog[n % 4][kind][blocks];
    if (prog) return true;
    if (!context()) { L.failed = true; return false; }
    const auto t0 = std::chrono::steady_clock::now();
    const char * why = nullptr;
#ifdef SSE2G_DIRECT
    int & whole = L.whole[kind][blocks];
    static const char * plain = getenv("GGML_GPU_WHOLE"); // 0 = all programs calculate with floats
    if (n == 4 && kind != 6 && !whole && direct::wanted() && !(plain && plain[0] == '0')) {
        why = layer_build(kind, (int) blocks, 4, true);
        whole = why ? -1 : 1;
        if (why) prog = 0;
    }
    if (n == 2 && whole > 0) why = layer_build(kind, (int) blocks, 2, true);
#endif
    if (!prog) why = layer_build(kind, (int) blocks, n, false);
    if (layer_log()) fprintf(stderr, "gpu-layers: shader for q%d, %d blocks, %d vectors after %.0f ms\n", kind, (int) blocks, n, layer_ms(t0));
    if (why) { fprintf(stderr, "gpu-layers: off, %s\n", why); L.failed = true; }
    leave();
    return !why;
}

static void layer_drop(table & o) {
#ifdef SSE2G_DIRECT
    direct::forget(o.four); direct::forget(o.one); direct::forget(o.two);
#endif
    glDeleteTextures(3, o.tex);
    glDeleteBuffers(3, o.buf);
}

static void layer_upload(table & o, const void * const * data, const long * bytes) {
    glGenBuffers(3, o.buf); glGenTextures(3, o.tex);
    for (int i = 0; i < 3; i++) {
        glBindBuffer(0x8C2A, o.buf[i]); glBufferData(0x8C2A, bytes[i], data[i], 0x88E4);
        glActiveTexture(0x84C0 + i); glBindTexture(0x8C2A, o.tex[i]); glTexBuffer(0x8C2A, 0x8D70, o.buf[i]); // RGBA32UI
        L.bytes += bytes[i];
    }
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

#ifdef SSE2G_DIRECT
static void layer_tape() {
    if (L.tape_out) return;
    glGenBuffers(2, L.tape_in);
    for (int i = 0; i < 2; i++) { glBindBuffer(0x8A11, L.tape_in[i]); glBufferData(0x8A11, LFOUR * (i ? 4 : 16), nullptr, 0x88E8); }
    glGenBuffers(1, &L.tape_out); glBindBuffer(0x90D2, L.tape_out); glBufferData(0x90D2, direct::OUT, nullptr, 0x88E9);
}

// thread 0, with a context: runs one small job on a matrix, for four vectors, two or one, and keeps the driver's commands
static void layer_record(table & x, int n) {
    const bool one = n == 1;
    if (!direct::wanted()) return;
    layer_tape();
    std::vector<direct::recording> tapes;
    for (int i = 0; i < 2; i++) { // the first time the driver may still move things around
        glFinish();
        glBindBufferBase(0x90D2, 2, L.tape_out);
        glBindBufferBase(0x8A11, 0, L.tape_in[one]);
        for (int j = 0; j < 3; j++) { glActiveTexture(0x84C0 + j); glBindTexture(0x8C2A, x.tex[j]); }
        glUseProgram(L.prog[n % 4][x.kind][x.blocks]);
        glUniform1ui(0, 64); glUniform1ui(1, 0); glUniform1ui(2, 0);
        tapes.clear();
        direct::tape = &tapes;
        glDispatchCompute(1, 1, 1);
        glMemoryBarrier(0xFFFFFFFFu);
        glFlush();
        direct::tape = nullptr;
    }
    const bool good = direct::learn(tapes, one ? x.one : n == 2 ? x.two : x.four);
    glFinish();
    static bool told = false;
    if (layer_log() && !told) fprintf(stderr, "gpu-direct: %s\n", good ? "jobs go straight to the kernel" : tapes.empty() ? "the driver's commands can't be seen, OpenGL is used" : "the driver's commands aren't understood, OpenGL is used");
    told = true;
}
#endif

// what a program needs to know about four vectors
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

// the same for programs that calculate in whole numbers
static void layer_describe_whole(const block_q8_Kx4 * a, int64_t blocks, float * u) {
    const __m128i flip = _mm_set1_epi8((char) 0x80);
    __m128i * to = (__m128i *) u;
    for (int64_t t = 0; t < blocks * 16; t++) for (int pair = 0; pair < 4; pair += 2, to += 4) { // 16 activations of two vectors
        const int8_t * q = a[t / 16].qs + (t % 16) * 64 + pair * 8;
        const __m128i x = _mm_loadu_si128((const __m128i *) q), y = _mm_loadu_si128((const __m128i *) (q + 32)); // 8 of one, 8 of the other
        const __m128i m = _mm_xor_si128(_mm_unpacklo_epi64(x, y), flip), n = _mm_xor_si128(_mm_unpackhi_epi64(x, y), flip), no = _mm_setzero_si128();
        const __m128i m0 = _mm_unpacklo_epi8(m, no), m1 = _mm_unpackhi_epi8(m, no), n0 = _mm_unpacklo_epi8(n, no), n1 = _mm_unpackhi_epi8(n, no);
        __m128 r0 = _mm_castsi128_ps(_mm_unpacklo_epi16(m0, n0)), r1 = _mm_castsi128_ps(_mm_unpackhi_epi16(m0, n0)), r2 = _mm_castsi128_ps(_mm_unpacklo_epi16(m1, n1)), r3 = _mm_castsi128_ps(_mm_unpackhi_epi16(m1, n1));
        _MM_TRANSPOSE4_PS(r0, r1, r2, r3); // every fourth activation together
        _mm_storeu_ps((float *) to, r0); _mm_storeu_ps((float *) (to + 1), r1); _mm_storeu_ps((float *) (to + 2), r2); _mm_storeu_ps((float *) (to + 3), r3);
    }
    float * s = u + 4 * 1024, * d = s + 4 * 128;
    for (int64_t b = 0; b < blocks; b++) for (int m = 0; m < 4; m++) {
        d[b * 4 + m] = a[b].d[m];
        for (int i = 0; i < 8; i++) s[(b * 8 + i) * 4 + m] = (float) sse2r_bsum(a[b], i, m);
    }
}

// how the inputs of a matrix's program look: 0 floats, 1 floats for 6 bits, whose sums differ, 2 whole numbers
static int layer_form(const table & x, int64_t n) { return x.kind == 6 ? 1 : n > 1 && L.whole[x.kind][x.blocks] > 0 ? 2 : 0; }

// four vectors as the program for this matrix wants them
static void layer_describe4(const block_q8_Kx4 * a, const table & x, float * u) {
    if (layer_form(x, 4) == 2) layer_describe_whole(a, x.blocks, u); else layer_describe(a, x.blocks, x.kind, u);
}

// the same for one vector
static void layer_describe1(const block_q8_K * a, int64_t blocks, int kind, float * u) {
    float * s = u + 2048, * d = s + 128;
    for (int64_t b = 0; b < blocks; b++) {
        for (int i = 0; i < QK_K; i += 8) {
            const __m128i x = _mm_loadl_epi64((const __m128i *) (a[b].qs + i)), y = _mm_srai_epi16(_mm_unpacklo_epi8(x, x), 8);
            _mm_storeu_ps(u + b * QK_K + i,     _mm_cvtepi32_ps(_mm_srai_epi32(_mm_unpacklo_epi16(y, y), 16)));
            _mm_storeu_ps(u + b * QK_K + i + 4, _mm_cvtepi32_ps(_mm_srai_epi32(_mm_unpackhi_epi16(y, y), 16)));
        }
        d[b] = a[b].d;
        if (kind == 6) for (int g = 0; g < 16; g++) s[b * 16 + g] = 32.0f * (float) a[b].bsums[g];
        else for (int i = 0; i < 8; i++) s[b * 8 + i] = (float) (a[b].bsums[2 * i] + a[b].bsums[2 * i + 1]);
    }
}

#ifdef SSE2G_DIRECT
// exchanges the instructions of the program this matrix was recorded with, and compares its first 64 rows, which start at `row` of t, with the processor's
static bool layer_check(table & x, const ggml_tensor * t, int64_t row, int n) {
    using namespace direct;
    recipe & r = n == 2 ? x.two : x.four;
    if (!r.good || !multiply(r, whole_steps((int) x.blocks, n))) return false;
    const int64_t cols = x.blocks * QK_K;
    std::vector<float> f((size_t) (4 * cols));
    uint32_t dice = 7;
    for (float & v : f) { dice = dice * 1664525 + 1013904223; v = (float) (int32_t) dice / (float) (1u << 31) * (dice % 61 == 0 ? 6.0f : 1.0f); }
    std::vector<char> act((size_t) x.blocks * sizeof(block_q8_Kx4));
    ggml_quantize_mat_q8_K_4x8(f.data(), act.data(), cols);
    float own[4 * 64];
    sse2net_mul(t, act.data(), 4, own, 64, row, 64);
    layer_describe_whole((const block_q8_Kx4 *) act.data(), x.blocks, (float *) (D.mem + AT_INPUTS));
    const step s = { &r, 64, 0, 0, AT_INPUTS };
    const bool same = send(&s, 1) && wait() && memcmp(D.sums, own, (size_t) (n * 64) * sizeof(float)) == 0;
    if (layer_log() || !same) fprintf(stderr, "gpu-layers: q%d, %d blocks, %d vectors: whole numbers %s\n", x.kind, (int) x.blocks, n, same ? "give the processor's sums" : "give other sums than the processor, not used");
    return same;
}
#endif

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
    if (part < 64 || !layer_shader(t, kind) || !layer_shader(t, kind, 1) || !layer_shader(t, kind, 2) || !context()) return 0;
    const auto t0 = std::chrono::steady_clock::now();
    const int64_t line = blocks * (kind == 4 ? 128 : 256);
    const auto excess = [&](const uint8_t * o, const uint8_t * s) { // of one block
        int32_t all = 0;
        for (int g = 0; g < 8; g++) {
            int32_t sum = 0;
            if (kind == 4) for (int i = 0; i < 16; i++) sum += (o[g * 16 + i] & 15) + (o[g * 16 + i] >> 4);
            else for (int i = 0; i < 32; i++) sum += o[g * 32 + i];
            all += sum * s[g];
        }
        return (uint32_t) (-128 * all);
    };
    std::vector<uint8_t> w((size_t) (count * line)), sc((size_t) (count * blocks * 16));
    std::vector<uint32_t> d((size_t) (count * ((blocks + 1) / 2) * 4)); // per block: d and dmin as halves, then -128 times the scaled sum of its weights
    for (int64_t r = 0, i = 0, before = 0; r < count; r++) for (int64_t b = 0; b < blocks; b++) {
        if (b == 0 && r - before == (i ? many[i] : part)) { before = r; i++; }
        const int64_t row = (i ? from[i] : first) + r - before, group = row / 8 * blocks + b, c = row % 8, p = c / 2, odd = c % 2;
        const void * data = ts[i]->data;
        uint8_t * o = &w[(size_t) (r * line + b * (line / blocks))], * s = &sc[(size_t) ((r * blocks + b) * 16)];
        uint32_t * f = &d[(size_t) (r * ((blocks + 1) / 2) * 4 + b * 2)];
        const auto scales = [&](const uint8_t * from) { for (int i = 0; i < 8; i++) { uint8_t v[16]; _mm_storeu_si128((__m128i *) v, sse2r_scales(from + 12 * i)); s[i] = v[c]; s[8 + i] = v[8 + c]; } };
        if (kind == 4) {
            const block_q4_Kx8 & x = ((const block_q4_Kx8 *) data)[group];
            for (int k = 0; k < 16; k++) for (int j = 0; j < 8; j++) { // low halves are weights 0 to 31 of 64, high halves the next 32
                const uint8_t v = x.qs[k * 64 + c * 8 + j]; const int at = k % 4 * 8 + j;
                for (int hi = 0; hi < 2; hi++) o[k / 4 * 32 + hi * 16 + at % 16] |= (uint8_t) ((hi ? v >> 4 : v & 15) << (at < 16 ? 0 : 4));
            }
            scales(x.scales);
            f[0] = x.d[c] | (uint32_t) x.dmin[c] << 16; f[1] = excess(o, s);
        } else if (kind == 5) {
            const sse2r_q5x8 & x = ((const sse2r_q5x8 *) data)[group];
            for (int k = 0; k < 16; k++) for (int j = 0; j < 8; j++) for (int hi = 0; hi < 2; hi++) o[k / 4 * 64 + hi * 32 + k % 4 * 8 + j] = x.q[k * 128 + p * 32 + hi * 16 + odd * 8 + j];
            scales(x.scales);
            f[0] = x.d[c] | (uint32_t) x.dmin[c] << 16; f[1] = excess(o, s);
        } else {
            const sse2r_q6x8 & x = ((const sse2r_q6x8 *) data)[group];
            for (int k = 0; k < 16; k++) for (int j = 0; j < 8; j++) for (int hi = 0; hi < 2; hi++) o[k / 8 * 128 + k % 8 * 8 + hi * 64 + j] = (uint8_t) (x.q[k * 128 + p * 32 + hi * 16 + odd * 8 + j] + 32);
            for (int i = 0; i < 16; i++) s[i] = (uint8_t) (x.scales[8 * i + c] + 128);
            f[0] = x.d[c];
        }
    }
    weave(w.data(), count, line / 16); weave(sc.data(), count, blocks); weave(d.data(), count, (blocks + 1) / 2);
    table & o = L.all[key];
    o.kind = kind; o.blocks = blocks; o.first = first; o.cap = count; o.mark = mark;
    const void * data[3]  = { w.data(), sc.data(), d.data() };
    const long bytes[3]   = { (long) w.size(), (long) sc.size(), (long) (d.size() * sizeof(uint32_t)) };
    layer_upload(o, data, bytes);
    glFinish();
    const bool bad = glGetError() != 0;
    if (bad) { fprintf(stderr, "gpu-layers: off, no memory for %s\n", t->name); L.failed = true; o.cap = 0; }
#ifdef SSE2G_DIRECT
    else {
        for (int n : { 4, 1, 2 }) layer_record(o, n);
        int & whole = L.whole[kind][blocks];
        if (whole == 1) {
            whole = layer_check(o, t, first, 4) && layer_check(o, t, first, 2) ? 2 : -1;
            if (whole < 0) for (int n : { 4, 2 }) { L.prog[n % 4][kind][blocks] = 0; if (layer_shader(t, kind, n)) layer_record(o, n); } // the matrix is stored the same way for both
        }
        L.pair = L.pair && o.two.good;
    }
#endif
    leave();
    L.spent += layer_ms(t0);
    if (layer_log() && L.all.size() % 20 == 1) fprintf(stderr, "gpu-layers: %zu parts of matrices copied, %.0f MB in %.0f ms\n", L.all.size(), (double) L.bytes / 1e6, L.spent);
    return o.cap;
}

#ifdef SSE2G_DIRECT
// the same as layer_begin, without the driver; false if that isn't possible
static bool layer_direct(const ggml_tensor * const * t, const int64_t * first, const int64_t * take, int count, const void * act, int64_t n, bool joined) {
    using namespace direct;
    if (!D.on || D.failed || L.at[count] * 4 > OUT || count * (n + 3) / 4 > MOST || n / 4 > 16) return false;
    const auto t0 = std::chrono::steady_clock::now();
    step steps[MOST];
    int k = 0;
    bool ready[3] = {};
    for (int i = 0; i < count; i++) {
        if (!take[i]) continue;
        const table & x = L.all.find(layer_key(t[i], first[i], joined))->second;
        if (n == 1 ? !x.one.good : n == 2 ? !x.two.good : !x.four.good) return false;
        const int form = layer_form(x, n);
        if (n == 1) {
            const int64_t input = AT_INPUTS + form * FULL;
            if (!ready[form]) layer_describe1((const block_q8_K *) act, x.blocks, x.kind, (float *) (D.mem + input));
            steps[k++] = { &x.one, (uint32_t) take[i], (uint32_t) (x.cap - take[i]), (uint32_t) L.at[i], input };
        } else
        for (int64_t v = 0; v < n; v += 4) {
            const int64_t input = AT_INPUTS + (v / 4 + form * 16) * FULL;
            if (!ready[form]) layer_describe4((const block_q8_Kx4 *) act + v / 4 * x.blocks, x, (float *) (D.mem + input));
            steps[k++] = { n == 2 ? &x.two : &x.four, (uint32_t) take[i], (uint32_t) (x.cap - take[i]), (uint32_t) (L.at[i] + v * take[i]), input };
        }
        ready[form] = true;
    }
    if (!k) return false;
    const auto t1 = std::chrono::steady_clock::now();
    if (!send(steps, k)) return false;
    L.sent = std::chrono::steady_clock::now();
    if (layer_clock()) {
        static double sum[2] = {}; static int c = 0;
        const double last = layer_ms(t1);
        sum[0] += layer_ms(t0) - last; sum[1] += last;
        if (++c == 300) { fprintf(stderr, "gpu-direct: hand-over: inputs %.3f, submission %.3f ms\n", sum[0] / c, sum[1] / c); c = 0; sum[0] = sum[1] = 0; }
    }
    return true;
}
#endif

// thread 0: the chip computes the last take[i] of rows [first[i], first[i]+rows[i]) of each matrix, for n vectors (1, 2 or a multiple of 4) with the same activations
static bool layer_begin(const ggml_tensor * const * t, const int64_t * first, const int64_t * take, int count, const void * act, int64_t n, bool joined = false) {
    if (L.failed || (n % 4 && n > 2) || n > LN) return false;
    const auto t0 = std::chrono::steady_clock::now();
    L.upload = 0;
    L.count = count;
    L.at[0] = 0;
    for (int i = 0; i < count; i++) L.at[i + 1] = L.at[i] + n * take[i];
#ifdef SSE2G_DIRECT
    L.direct = layer_direct(t, first, take, count, act, n, joined);
    if (L.direct) return true;
#endif
    if (n < 4 || !context()) return false; // the driver takes longer than one vector is worth
    alignas(16) float u[LFOUR * 4];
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
    int ready = -1; // the form of the inputs in the buffers
    for (int i = 0; i < count; i++) {
        if (!take[i]) continue;
        const table & x = L.all.find(layer_key(t[i], first[i], joined))->second;
        for (int j = 0; j < 3; j++) { glActiveTexture(0x84C0 + j); glBindTexture(0x8C2A, x.tex[j]); }
        glUseProgram(L.prog[0][x.kind][x.blocks]);
        glUniform1ui(0, (unsigned) take[i]);
        glUniform1ui(1, (unsigned) (x.cap - take[i]));
        const int form = layer_form(x, n);
        for (int64_t v = 0; v < n; v += 4) {
            unsigned & b = L.ubo[v / 4];
            if (ready != form) {
                if (!b) { glGenBuffers(1, &b); glBindBuffer(0x8A11, b); glBufferData(0x8A11, LFOUR * 16, nullptr, 0x88E8); }
                const auto t1 = std::chrono::steady_clock::now();
                layer_describe4((const block_q8_Kx4 *) act + v / 4 * x.blocks, x, u);
                glBindBuffer(0x8A11, b);
                glBufferSubData(0x8A11, 0, LFOUR * 16, u);
                L.upload += layer_ms(t1);
            }
            glBindBufferBase(0x8A11, 0, b);
            glUniform1ui(2, (unsigned) (L.at[i] + v * take[i]));
            glDispatchCompute((unsigned) (take[i] / 64), 1, 1);
        }
        ready = form;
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

// thread 0: waits for the chip and returns how many ms, or -1 if it doesn't answer; the sums of matrix i: [n][take]
static double layer_finish(const float ** sums) {
    using clock = std::chrono::steady_clock;
    const auto t0 = clock::now();
#ifdef SSE2G_DIRECT
    if (L.direct) {
        if (!direct::wait()) return -1;
        for (int i = 0; i < L.count; i++) sums[i] = direct::D.sums + L.at[i];
        if (layer_clock()) {
            static double sum = 0; static int c = 0;
            sum += layer_ms(L.sent);
            if (++c == 300) { fprintf(stderr, "gpu-direct: from submission to all results seen %.3f ms\n", sum / c); c = 0; sum = 0; }
        }
        return layer_ms(t0);
    }
#endif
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

extern "C" bool sse2gpu_layer_warm(const struct ggml_tensor * t);
extern "C" void sse2gpu_layer_clear();
extern "C" bool sse2gpu_layer_warm(const struct ggml_tensor * t) { int kind; return t->ne[0] > 8 * QK_K || t->ne[1] >= 40000 || sse2g::layer_shader(t, kind); }
extern "C" bool sse2gpu_layer_single() { // can it do a single vector?
#ifdef SSE2G_DIRECT
    return sse2g::direct::D.on && !sse2g::direct::D.failed;
#else
    return false;
#endif
}
extern "C" bool sse2gpu_layer_pair() { return sse2gpu_layer_single() && sse2g::L.pair; } // and two without padding?
extern "C" void sse2gpu_layer_clear() { sse2g::layer_clear(); }
extern "C" int64_t sse2gpu_layer_stage(const struct ggml_tensor * const * t, const int64_t * first, const int64_t * rows, int parts) { return sse2g::layer_stage(t, first, rows, parts); }
extern "C" bool sse2gpu_layer_begin(const struct ggml_tensor * const * t, const int64_t * first, const int64_t * take, int count, const void * act, int64_t n, bool joined) { return sse2g::layer_begin(t, first, take, count, act, n, joined); }
extern "C" double sse2gpu_layer_finish(const float ** sums) { return sse2g::layer_finish(sums); }
