// Runs the last rows of a large Q6_K output table on an old Radeon through OpenGL compute, with no display.
// Off unless GGML_GPU_SCORE=1. The main node uses it for its own share and each helper for its block; the split follows measured speed.
// GGML_GPU_SCORE_MAX = most rows copied to the chip (fraction of the block), _VERIFY=1 compares with the CPU, _LOG=1 prints timings.
#pragma once
#if defined(SSE2_REPACK) && defined(__linux__)
#define SSE2_GPU 1
#include <dlfcn.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

extern "C" bool sse2net_gemv(const struct ggml_tensor * t, const void * act, float * out, int64_t first, int64_t count);

namespace sse2g {

static const int64_t NCOL = 2048;  // the only row width handled
static const int64_t MAXR = 65536; // most rows one texture buffer can address

static int64_t rows = 0; // trailing rows of the current multiplication done by the chip, read by all CPU threads

static struct {
    const void * matrix = nullptr; // repacked data of the table that was copied
    int64_t nrow = 0, cap = 0, pool = 0;
    double  split = 0;
    bool    fresh = false, failed = false; // fresh = copied but not yet uploaded
    std::vector<uint8_t> w, s;
    std::vector<float>   d, tmp;
    unsigned buf[3] = {}, tex[3] = {}, prog = 0, ubo = 0, out = 0;
    void * dpy = nullptr, * ctx = nullptr;
    const struct ggml_tensor * t = nullptr;
    const void * act = nullptr;
    std::chrono::steady_clock::time_point t0;
    int     calls = 0;
    double  sum_cpu = 0, sum_wait = 0, sum_rows = 0;
} S;

static inline int envi(const char * name) { const char * v = getenv(name); return v ? atoi(v) : 0; }

// copy the table's last rows into a plain layout: weights as bytes 0..63 (true value + 32), scales + 128, one float per 256
static void stage(const void * matrix, const block_q6_K * src, int64_t nrow, int64_t nblocks) {
    if (!envi("GGML_GPU_SCORE") || nblocks * QK_K != NCOL || nrow < 40000) return;
    const char * share = getenv("GGML_GPU_SCORE_MAX");
    S.matrix = matrix;
    S.nrow   = nrow;
    S.cap    = std::min(MAXR, (int64_t) (nrow * (share ? atof(share) : 0.75))) / 64 * 64;
    S.split  = 0;
    S.fresh  = true;
    S.w.resize(S.cap * NCOL);
    S.s.resize(S.cap * NCOL / 16);
    S.d.resize(S.cap * nblocks);
    const block_q6_K * from = src + (nrow - S.cap) * nblocks;
    for (int64_t r = 0; r < S.cap; r++) {
        for (int64_t b = 0; b < nblocks; b++) {
            const block_q6_K & x = from[r * nblocks + b];
            uint8_t * w = &S.w[r * NCOL + b * QK_K];
            for (int h = 0; h < 2; h++) {
                const uint8_t * ql = x.ql + 64 * h, * qh = x.qh + 32 * h;
                for (int l = 0; l < 32; l++) {
                    w[128 * h + l]      = (uint8_t) (((ql[l] & 15)      | (((qh[l] >> 0) & 3) << 4)));
                    w[128 * h + l + 32] = (uint8_t) (((ql[l + 32] & 15) | (((qh[l] >> 2) & 3) << 4)));
                    w[128 * h + l + 64] = (uint8_t) (((ql[l] >> 4)      | (((qh[l] >> 4) & 3) << 4)));
                    w[128 * h + l + 96] = (uint8_t) (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)));
                }
            }
            for (int i = 0; i < QK_K / 16; i++) S.s[(r * nblocks + b) * 16 + i] = (uint8_t) (x.scales[i] + 128);
            S.d[r * nblocks + b] = GGML_CPU_FP16_TO_FP32(x.d);
        }
    }
}

static const char * SHADER = R"(#version 430
layout(local_size_x = 64) in;
layout(binding = 0) uniform usamplerBuffer wt;
layout(binding = 1) uniform usamplerBuffer st;
layout(binding = 2) uniform samplerBuffer dt;
layout(std140, binding = 0) uniform A { vec4 a[512]; vec4 asum[32]; vec4 ad[2]; }; // asum undoes the +32 on the weights
layout(std430, binding = 2) writeonly buffer O { float o[]; };
layout(location = 0) uniform uint nrows;
layout(location = 1) uniform uint start;
void main() {
  uint out_row = gl_GlobalInvocationID.x;
  if (out_row >= nrows) return;
  uint row = start + out_row;
  vec4 d0 = texelFetch(dt, int(row * 2u)) * ad[0];
  vec4 d1 = texelFetch(dt, int(row * 2u + 1u)) * ad[1];
  float total = 0.0;
  for (uint b = 0u; b < 8u; b++) {
    uvec4 sw = texelFetch(st, int(row * 8u + b));
    float sum = 0.0;
    for (uint i = 0u; i < 4u; i++) {
      vec4 sc = unpackUnorm4x8(sw[i]) * 255.0 - 128.0;
      for (uint j = 0u; j < 4u; j++) {
        uint t = b * 16u + i * 4u + j;
        uvec4 u = texelFetch(wt, int(row * 128u + t));
        sum += sc[j] * (dot(unpackUnorm4x8(u.x), a[t * 4u])      + dot(unpackUnorm4x8(u.y), a[t * 4u + 1u])
                      + dot(unpackUnorm4x8(u.z), a[t * 4u + 2u]) + dot(unpackUnorm4x8(u.w), a[t * 4u + 3u]) - asum[t >> 2u][t & 3u]);
      }
    }
    total += sum * (b < 4u ? d0[b] : d1[b - 4u]);
  }
  o[out_row] = total * 255.0;
}
)";

// the few EGL and GL entry points used, looked up at run time so nothing new is needed to build
#define SSE2G_GL(X) \
    X(unsigned, glCreateShader, (unsigned)) X(void, glShaderSource, (unsigned, int, const char * const *, const int *)) \
    X(void, glCompileShader, (unsigned)) X(void, glGetShaderiv, (unsigned, unsigned, int *)) \
    X(void, glGetShaderInfoLog, (unsigned, int, int *, char *)) X(unsigned, glCreateProgram, (void)) \
    X(void, glAttachShader, (unsigned, unsigned)) X(void, glLinkProgram, (unsigned)) X(void, glGetProgramiv, (unsigned, unsigned, int *)) \
    X(void, glUseProgram, (unsigned)) X(void, glGenBuffers, (int, unsigned *)) X(void, glBindBuffer, (unsigned, unsigned)) \
    X(void, glBufferData, (unsigned, long, const void *, unsigned)) X(void, glBufferSubData, (unsigned, long, long, const void *)) \
    X(void, glGetBufferSubData, (unsigned, long, long, void *)) X(void, glBindBufferBase, (unsigned, unsigned, unsigned)) \
    X(void, glGenTextures, (int, unsigned *)) X(void, glBindTexture, (unsigned, unsigned)) X(void, glActiveTexture, (unsigned)) \
    X(void, glTexBuffer, (unsigned, unsigned, unsigned)) X(void, glUniform1ui, (int, unsigned)) \
    X(void, glDeleteBuffers, (int, const unsigned *)) X(void, glDeleteTextures, (int, const unsigned *)) \
    X(void, glDispatchCompute, (unsigned, unsigned, unsigned)) X(void, glMemoryBarrier, (unsigned)) \
    X(void, glFlush, (void)) X(void, glFinish, (void)) \
    X(unsigned, glGetError, (void))

#define SSE2G_DECL(r, name, args) static r (*name) args;
SSE2G_GL(SSE2G_DECL)
static int (*eglMakeCurrent_)(void *, void *, void *, void *);

// context and shader, once per program
static const char * init() {
    void * lib = dlopen("libEGL.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib) return "libEGL.so.1 not found";
    auto proc = (void * (*) (const char *)) dlsym(lib, "eglGetProcAddress");
    if (!proc) return "no eglGetProcAddress";
    auto getdisplay = (void * (*) (unsigned, void *, const void *)) proc("eglGetPlatformDisplay");
    auto initialize = (int (*) (void *, int *, int *)) proc("eglInitialize");
    auto bindapi    = (int (*) (unsigned)) proc("eglBindAPI");
    auto create     = (void * (*) (void *, void *, void *, const int *)) proc("eglCreateContext");
    eglMakeCurrent_ = (int (*) (void *, void *, void *, void *)) proc("eglMakeCurrent");
    S.dpy = getdisplay(0x31DD, nullptr, nullptr); // surfaceless
    if (!S.dpy || !initialize(S.dpy, nullptr, nullptr)) return "no EGL display";
    bindapi(0x30A2);
    const int attribs[] = { 0x3098, 4, 0x30FB, 3, 0x30FD, 1, 0x3038 };
    S.ctx = create(S.dpy, nullptr, nullptr, attribs);
    if (!S.ctx || !eglMakeCurrent_(S.dpy, nullptr, nullptr, S.ctx)) return "no OpenGL 4.3 context";
#define SSE2G_LOAD(r, name, args) name = (r (*) args) proc(#name); if (!name) return "missing " #name;
    SSE2G_GL(SSE2G_LOAD)

    const unsigned sh = glCreateShader(0x91B9);
    glShaderSource(sh, 1, &SHADER, nullptr);
    glCompileShader(sh);
    int ok = 0;
    glGetShaderiv(sh, 0x8B81, &ok);
    if (!ok) {
        static char log[2000];
        glGetShaderInfoLog(sh, sizeof(log), nullptr, log);
        return log;
    }
    S.prog = glCreateProgram();
    glAttachShader(S.prog, sh);
    glLinkProgram(S.prog);
    glGetProgramiv(S.prog, 0x8B82, &ok);
    if (!ok) return "shader link failed";
    glGenBuffers(1, &S.out);
    glBindBuffer(0x90D2, S.out);
    glBufferData(0x90D2, MAXR * 4, nullptr, 0x88E9); // GL_DYNAMIC_READ
    glGenBuffers(1, &S.ubo);
    glBindBuffer(0x8A11, S.ubo);
    glBufferData(0x8A11, (2048 + 128 + 8) * 4, nullptr, 0x88E8);
    return nullptr;
}

// the copied rows, again whenever a new table has been staged
static const char * upload() {
    const void * data[3]   = { S.w.data(), S.s.data(), S.d.data() };
    const long bytes[3]    = { (long) S.w.size(), (long) S.s.size(), (long) (S.d.size() * sizeof(float)) };
    const unsigned fmt[3]  = { 0x8D70, 0x8D70, 0x8814 }; // RGBA32UI, RGBA32UI, RGBA32F
    if (S.tex[0]) { glDeleteTextures(3, S.tex); glDeleteBuffers(3, S.buf); }
    glGenBuffers(3, S.buf);
    glGenTextures(3, S.tex);
    for (int i = 0; i < 3; i++) {
        glBindBuffer(0x8C2A, S.buf[i]);
        glBufferData(0x8C2A, bytes[i], data[i], 0x88E4);
        glActiveTexture(0x84C0 + i);
        glBindTexture(0x8C2A, S.tex[i]);
        glTexBuffer(0x8C2A, fmt[i], S.buf[i]);
    }
    glFinish();
    if (glGetError()) return "could not create the GPU buffers";
    S.fresh = false;
    std::vector<uint8_t>().swap(S.w);
    std::vector<uint8_t>().swap(S.s);
    std::vector<float>().swap(S.d);
    fprintf(stderr, "gpu-score: last %lld of %lld rows copied to the GPU\n", (long long) S.cap, (long long) S.nrow);
    return nullptr;
}

// make the chip usable from this thread
static bool ready() {
    if (S.failed || !S.matrix) return false;
    const char * why = nullptr;
    if (!S.ctx) why = init();
    else eglMakeCurrent_(S.dpy, nullptr, nullptr, S.ctx);
    if (!why && S.fresh) why = upload();
    if (why) {
        fprintf(stderr, "gpu-score: off, %s\n", why);
        S.failed = true;
        return false;
    }
    return true;
}

// thread 0 only: start the chip on the last rows; pool = how many trailing rows are this machine's to do
static void begin(const struct ggml_tensor * t, const void * activations, int64_t pool) {
    rows = 0;
    if (!S.matrix || t->data != S.matrix) return;
    const int64_t most = std::min(S.cap, pool / 64 * 64);
    if (most < 64 || !ready()) return;
    if (S.split <= 0) S.split = 0.4 * (double) pool;
    int64_t take = (int64_t) S.split / 64 * 64;
    take = take < 64 ? 64 : take > most ? most : take;

    const block_q8_K * a = (const block_q8_K *) activations;
    float u[2048 + 128 + 8];
    for (int i = 0; i < 2048; i++) u[i] = a[i / QK_K].qs[i % QK_K];
    for (int g = 0; g < 128; g++) {
        float sum = 0;
        for (int i = 0; i < 16; i++) sum += u[g * 16 + i];
        u[2048 + g] = sum * (32.0f / 255.0f);
    }
    for (int b = 0; b < 8; b++) u[2048 + 128 + b] = a[b].d;
    glBindBuffer(0x8A11, S.ubo);
    glBufferSubData(0x8A11, 0, sizeof(u), u);
    glUseProgram(S.prog);
    glBindBufferBase(0x8A11, 0, S.ubo);
    glBindBufferBase(0x90D2, 2, S.out);
    for (int i = 0; i < 3; i++) {
        glActiveTexture(0x84C0 + i);
        glBindTexture(0x8C2A, S.tex[i]);
    }
    glUniform1ui(0, (unsigned) take);
    glUniform1ui(1, (unsigned) (S.cap - take));
    glDispatchCompute((unsigned) (take / 64), 1, 1);
    glMemoryBarrier(0xFFFFFFFFu);
    glFlush();
    S.t    = t;
    S.act  = activations;
    S.pool = pool;
    S.t0   = std::chrono::steady_clock::now();
    rows   = take;
}

static void verify(const float * gpu) {
    S.tmp.resize(rows);
    sse2net_gemv(S.t, S.act, S.tmp.data(), S.nrow - rows, rows);
    double diff = 0, big = 0;
    int64_t a = 0, b = 0;
    for (int64_t i = 0; i < rows; i++) {
        diff = std::fmax(diff, std::fabs((double) gpu[i] - S.tmp[i]));
        big  = std::fmax(big, std::fabs((double) S.tmp[i]));
        if (gpu[i] > gpu[a]) a = i;
        if (S.tmp[i] > S.tmp[b]) b = i;
    }
    fprintf(stderr, "gpu-score verify: %lld rows, largest difference %.2e (largest value %.2f), top row %s\n",
            (long long) rows, diff, big, a == b ? "same" : "DIFFERENT");
}

// thread 0 only, after the CPU rows: wait for the chip, put its rows at the end of dst and adjust the split
static void finish(float * dst) {
    using clock = std::chrono::steady_clock;
    const auto t1 = clock::now();
    glFinish(); // fences take 500 ms on this driver
    const auto t2 = clock::now();
    float * at = dst + S.nrow - rows;
    glBindBuffer(0x90D2, S.out);
    glGetBufferSubData(0x90D2, 0, rows * 4, at);
    // balance on wall-clock time
    const double cpu = std::chrono::duration<double>(t1 - S.t0).count(), wait = std::chrono::duration<double>(t2 - t1).count();
    if (wait > 0.0008 && cpu > 0) {
        const double rc = (S.pool - rows) / cpu, rg = rows / (cpu + wait);
        S.split = 0.6 * S.split + 0.4 * (S.pool * rg / (rg + rc));
    } else {
        S.split *= 1.04; // the chip was already done, so give it more
    }
    S.split = std::min(S.split, (double) std::min(S.cap, S.pool));
    S.sum_cpu  += cpu;
    S.sum_wait += wait;
    S.sum_rows += (double) rows / S.pool;
    if (++S.calls == 16) {
        if (envi("GGML_GPU_SCORE_LOG")) {
            fprintf(stderr, "gpu-score: GPU took %.0f %% of rows; ms per token: cpu rows %.1f, then waiting %.1f\n",
                    100 * S.sum_rows / S.calls, 1e3 * S.sum_cpu / S.calls, 1e3 * S.sum_wait / S.calls);
        }
        S.calls = 0;
        S.sum_cpu = S.sum_wait = S.sum_rows = 0;
    }
    if (envi("GGML_GPU_SCORE_VERIFY")) verify(at);
    eglMakeCurrent_(S.dpy, nullptr, nullptr, nullptr);
}

} // namespace sse2g

// for split-helper.cpp, which links llama.cpp's CPU library
extern "C" int64_t sse2gpu_begin(const struct ggml_tensor * t, const void * act, int64_t pool) { sse2g::begin(t, act, pool); return sse2g::rows; }
extern "C" void sse2gpu_finish(float * dst) { sse2g::finish(dst); }
extern "C" void sse2gpu_warm() { if (sse2g::ready()) sse2g::eglMakeCurrent_(sse2g::S.dpy, nullptr, nullptr, nullptr); }
#endif
