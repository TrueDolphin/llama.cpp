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
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

extern "C" bool sse2net_mul(const struct ggml_tensor * t, const void * act, int64_t n, float * out, int64_t stride, int64_t first, int64_t count);

namespace sse2g {

static const int64_t NCOL = 2048;  // the only row width handled
static const int64_t MAXR = 65536; // most rows one texture buffer can address
static const int64_t MAXN = 32;    // most vectors at once, four per pass of the shader
static const int64_t ONE = 2048 + 128 + 8; // floats that describe one vector: activations, their sums, scales

static int64_t rows = 0; // trailing rows of the current multiplication done by the chip, read by all CPU threads

static struct {
    const void * matrix = nullptr; // repacked data of the table that was copied
    int64_t nrow = 0, cap = 0, pool = 0;
    double  split[3] = {}; // rows the chip gets, for one vector, for several and for two
    int64_t n = 0, room = 0; // vectors of this call; floats the output buffer holds
    bool    fresh = false, failed = false; // fresh = copied but not yet uploaded
    std::vector<uint8_t> w, s;
    std::vector<uint32_t> d;
    std::vector<float>   tmp;
    unsigned ubo[MAXN / 4] = {}, out = 0;
    bool    direct = false; // the current job went straight to the kernel
    void * dpy = nullptr, * ctx = nullptr;
    const struct ggml_tensor * t = nullptr;
    const void * act = nullptr;
    std::chrono::steady_clock::time_point t0;
} S;

static inline int envi(const char * name) { const char * v = getenv(name); return v ? atoi(v) : 0; }

// 64 rows at a time side by side: 64 neighbouring threads then read neighbouring numbers of 16 bytes, not each its own cache line
static void weave(void * data, int64_t rows, int64_t row) {
    struct cell { char x[16]; };
    std::vector<cell> was((size_t) (64 * row));
    for (cell * at = (cell *) data; rows > 0; rows -= 64, at += 64 * row) {
        memcpy(was.data(), at, was.size() * sizeof(cell));
        for (int64_t r = 0; r < 64; r++) for (int64_t i = 0; i < row; i++) at[i * 64 + r] = was[(size_t) (r * row + i)];
    }
}

// copy the table's last rows into a plain layout: weights as bytes 0..63 (true value + 32), scales + 128, one float per 256
static void stage(const void * matrix, const block_q6_K * src, int64_t nrow, int64_t nblocks) {
    if (!envi("GGML_GPU_SCORE") || envi("GGML_SPLIT_SKIM") > 0 || nblocks * QK_K != NCOL || nrow < 40000) return;
    const char * share = getenv("GGML_GPU_SCORE_MAX");
    S.matrix = matrix;
    S.nrow   = nrow;
    S.cap    = std::min(MAXR, (int64_t) (nrow * (share ? atof(share) : 0.75))) / 64 * 64;
    S.split[0] = S.split[1] = S.split[2] = 0;
    S.fresh  = true;
    S.w.resize(S.cap * NCOL);
    S.s.resize(S.cap * NCOL / 16);
    S.d.assign((size_t) (S.cap * nblocks * 2), 0); // the second number of each pair is for other types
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
            S.d[(r * nblocks + b) * 2] = x.d;
        }
    }
    weave(S.w.data(), S.cap, NCOL / 16); weave(S.s.data(), S.cap, nblocks); weave(S.d.data(), S.cap, nblocks / 2);
}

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
    X(void, glGenQueries, (int, unsigned *)) X(void, glQueryCounter, (unsigned, unsigned)) X(void, glGetQueryObjectui64v, (unsigned, unsigned, unsigned long long *)) X(void, glGetInteger64v, (unsigned, long long *)) \
    X(void, glDeleteShader, (unsigned)) X(void, glGetIntegerv, (unsigned, int *)) X(unsigned, glGetError, (void))

#define SSE2G_DECL(r, name, args) static r (*name) args;
SSE2G_GL(SSE2G_DECL)
static int (*eglMakeCurrent_)(void *, void *, void *, void *);

static const char * build(const char * text, unsigned & prog) {
    const unsigned sh = glCreateShader(0x91B9);
    glShaderSource(sh, 1, &text, nullptr);
    glCompileShader(sh);
    int ok = 0;
    glGetShaderiv(sh, 0x8B81, &ok);
    if (!ok) {
        static char log[2000];
        glGetShaderInfoLog(sh, sizeof(log), nullptr, log);
        return log;
    }
    prog = glCreateProgram();
    glAttachShader(prog, sh);
    glLinkProgram(prog);
    glGetProgramiv(prog, 0x8B82, &ok);
    glDeleteShader(sh);
    return ok ? nullptr : "shader link failed";
}

// context and shaders, once per program
static const char * init() {
    setenv("RADEON_THREAD", "0", 0); // the driver's own thread would wait for a core while all of them calculate, so the caller submits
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

    int room = 0;
    glGetIntegerv(0x8A30, &room); // largest uniform block
    return room < (int) (4 * ONE * 4) ? "uniform blocks are too small" : nullptr;
}

// make the chip usable from this thread, and give it up again
static bool context() {
    static bool failed = false;
    const char * why = nullptr;
    if (failed) return false;
    static thread_local bool mine = false; // it stays with the thread that used it first, changing hands costs time at every step
    if (mine) return true;
    if (!S.ctx) why = init();
    else if (!eglMakeCurrent_(S.dpy, nullptr, nullptr, S.ctx)) why = "another thread has the chip";
    mine = !why;
    if (why) fprintf(stderr, "gpu-score: off, %s\n", why);
    failed = why != nullptr;
    return !failed;
}
static void leave() {}

} // namespace sse2g

#include "sse2-gpu-layer.h"

namespace sse2g {

static table T; // the table's rows on the chip

// the copied rows, again whenever a new table has been staged
static const char * upload() {
    const auto t0 = std::chrono::steady_clock::now();
    for (int n : { 4, 1, 2 }) {
        const char * why = L.prog[n % 4][6][NCOL / QK_K] ? nullptr : layer_build(6, NCOL / QK_K, n, false);
        if (why) return why;
    }
    if (!S.out) {
        glGenBuffers(1, &S.out);
        glGenBuffers((int) (MAXN / 4), S.ubo);
        for (unsigned u : S.ubo) { glBindBuffer(0x8A11, u); glBufferData(0x8A11, 4 * ONE * 4, nullptr, 0x88E8); }
    }
    if (T.tex[0]) layer_drop(T);
    T = {};
    T.kind = 6; T.blocks = NCOL / QK_K; T.first = S.nrow - S.cap; T.cap = S.cap;
    const void * data[3] = { S.w.data(), S.s.data(), S.d.data() };
    const long bytes[3]  = { (long) S.w.size(), (long) S.s.size(), (long) (S.d.size() * sizeof(uint32_t)) };
    layer_upload(T, data, bytes);
    glFinish();
    if (glGetError()) return "could not create the GPU buffers";
#ifdef SSE2G_DIRECT
    for (int n : { 4, 1, 2 }) layer_record(T, n);
#endif
    S.fresh = false;
    std::vector<uint8_t>().swap(S.w);
    std::vector<uint8_t>().swap(S.s);
    std::vector<uint32_t>().swap(S.d);
    fprintf(stderr, "gpu-score: last %lld of %lld rows copied to the GPU in %.0f ms\n", (long long) S.cap, (long long) S.nrow, layer_ms(t0));
    return nullptr;
}

static bool ready() {
    if (S.failed || !S.matrix) return false;
    if (!context()) { S.failed = true; return false; }
    const char * why = S.fresh ? upload() : nullptr;
    if (why) {
        fprintf(stderr, "gpu-score: off, %s\n", why);
        S.failed = true;
        return false;
    }
    return true;
}

// what the shaders need to know about vector v and the three after it, or about a single one
static void describe(const void * activations, int64_t v, bool four, float * u) {
    const char * a = (const char *) activations + (size_t) (v * T.blocks) * sizeof(block_q8_K);
    if (four) layer_describe((const block_q8_Kx4 *) a, T.blocks, 6, u); else layer_describe1((const block_q8_K *) a, T.blocks, 6, u);
}

// straight to the kernel; false if that isn't possible
static bool begin_direct(const void * activations, int64_t take, int64_t n) {
#ifdef SSE2G_DIRECT
    using namespace direct;
    if (!D.on || D.failed || take * ((n + 3) / 4 * 4) * 4 > OUT || !T.four.good || !T.one.good || !T.two.good) return false;
    step steps[MAXN / 4];
    int k = 0;
    for (int64_t v = 0; v < n; v += 4) {
        const bool four = n - v > 1;
        const int64_t input = AT_INPUTS + v / 4 * FULL;
        describe(activations, v, four, (float *) (D.mem + input));
        steps[k++] = { n - v == 2 ? &T.two : four ? &T.four : &T.one, (uint32_t) take, (uint32_t) (S.cap - take), (uint32_t) (v * take), input };
    }
    return send(steps, k);
#else
    return false;
#endif
}

// thread 0 only: start the chip on the last rows for n vectors; pool = how many trailing rows are this machine's to do
static void begin(const struct ggml_tensor * t, const void * activations, int64_t pool, int64_t n) {
    rows = 0;
    if (!S.matrix || t->data != S.matrix || n < 1 || n > MAXN) return;
    const int64_t most = std::min(S.cap, pool / 64 * 64);
    if (most < 64 || !ready()) return;
    double & split = S.split[n == 2 ? 2 : n > 1];
    if (split <= 0) split = (n > 1 ? 0.7 : 0.62) * (double) pool; // about what it settles at
    int64_t take = (int64_t) split / 64 * 64;
    take = take < 64 ? 64 : take > most ? most : take;

    S.direct = begin_direct(activations, take, n);
    if (!S.direct) {
        const int64_t want = take * ((n + 3) / 4 * 4);
        glBindBuffer(0x90D2, S.out);
        if (S.room < want) { glBufferData(0x90D2, (long) (want * 4), nullptr, 0x88E9); S.room = want; }
        glBindBufferBase(0x90D2, 2, S.out);
        for (int i = 0; i < 3; i++) { glActiveTexture(0x84C0 + i); glBindTexture(0x8C2A, T.tex[i]); }
        alignas(16) float u[4 * ONE];
        for (int64_t v = 0; v < n; v += 4) { // a tail of one vector is stored by itself
            const bool four = n - v > 1;
            describe(activations, v, four, u);
            glBindBuffer(0x8A11, S.ubo[v / 4]);
            glBufferSubData(0x8A11, 0, (four ? 4 : 1) * ONE * 4, u);
            glUseProgram(L.prog[four ? 0 : 1][6][T.blocks]);
            glBindBufferBase(0x8A11, 0, S.ubo[v / 4]);
            glUniform1ui(0, (unsigned) take);
            glUniform1ui(1, (unsigned) (S.cap - take));
            glUniform1ui(2, (unsigned) (v * take));
            glDispatchCompute((unsigned) (take / 64), 1, 1);
        }
        glMemoryBarrier(0xFFFFFFFFu);
        glFlush();
    }
    S.t    = t;
    S.act  = activations;
    S.pool = pool;
    S.n    = n;
    S.t0   = std::chrono::steady_clock::now();
    rows   = take;
}

static void verify(const float * gpu, int64_t stride) {
    S.tmp.resize((size_t) (S.n * rows));
    sse2net_mul(S.t, S.act, S.n, S.tmp.data(), rows, S.nrow - rows, rows);
    double diff = 0, big = 0;
    bool same = true;
    for (int64_t v = 0; v < S.n; v++) {
        const float * g = gpu + v * stride, * c = S.tmp.data() + v * rows;
        int64_t a = 0, b = 0;
        for (int64_t i = 0; i < rows; i++) {
            diff = std::fmax(diff, std::fabs((double) g[i] - c[i]));
            big  = std::fmax(big, std::fabs((double) c[i]));
            if (g[i] > g[a]) a = i;
            if (c[i] > c[b]) b = i;
        }
        same = same && a == b;
    }
    fprintf(stderr, "gpu-score verify: %lld vectors, %lld rows, largest difference %.2e (largest value %.2f), top row %s\n",
            (long long) S.n, (long long) rows, diff, big, same ? "same" : "DIFFERENT");
}

// thread 0 only, after the CPU rows: wait for the chip, put its rows at the end of each vector of dst and adjust the split
static void finish(float * dst, int64_t stride) {
    using clock = std::chrono::steady_clock;
    const auto t1 = clock::now();
    float * at = dst + S.nrow - rows;
    bool done = false;
#ifdef SSE2G_DIRECT
    done = S.direct && direct::wait();
#endif
    if (S.direct && !done) { sse2net_mul(S.t, S.act, S.n, at, stride, S.nrow - rows, rows); return; } // never seen, but then it is done here
    if (!S.direct) glFinish(); // fences take 500 ms on this driver
    const auto t2 = clock::now();
#ifdef SSE2G_DIRECT
    if (S.direct) for (int64_t v = 0; v < S.n; v++) memcpy(at + v * stride, direct::D.sums + v * rows, (size_t) rows * sizeof(float));
#endif
    if (!S.direct) {
        glBindBuffer(0x90D2, S.out);
        for (int64_t v = 0; v < S.n; v++) glGetBufferSubData(0x90D2, (long) (v * rows * 4), (long) (rows * 4), at + v * stride);
    }
    // balance on wall-clock time
    double & split = S.split[S.n == 2 ? 2 : S.n > 1];
    const double cpu = std::chrono::duration<double>(t1 - S.t0).count(), wait = std::chrono::duration<double>(t2 - t1).count();
    if (wait > (S.direct ? 0.0003 : 0.0008) && cpu > 0) {
        const double rc = (double) (S.pool - rows) / cpu, rg = (double) rows / (cpu + wait);
        split = 0.6 * split + 0.4 * ((double) S.pool * rg / (rg + rc));
    } else {
        split *= 1.02; // the chip was already done, so give it more
    }
    split = std::min(split, (double) std::min(S.cap, S.pool));
    static struct { int calls; double cpu, wait, rows, n; } sum[2] = {}; // for one vector and for several
    auto & l = sum[S.n > 1];
    l.cpu += cpu; l.wait += wait; l.rows += (double) rows / (double) S.pool; l.n += (double) S.n;
    if (++l.calls == 16) {
        if (envi("GGML_GPU_SCORE_LOG")) {
            fprintf(stderr, "gpu-score: %.1f vectors, GPU took %.0f %% of rows; ms per call: cpu rows %.1f, then waiting %.1f\n", l.n / 16, 100 * l.rows / 16, 1e3 * l.cpu / 16, 1e3 * l.wait / 16);
        }
        l = {};
    }
    if (envi("GGML_GPU_SCORE_VERIFY")) verify(at, stride);
    leave();
}

} // namespace sse2g

#include "sse2-skim.h"

// for split-helper.cpp, which links llama.cpp's CPU library
extern "C" int64_t sse2gpu_begin(const struct ggml_tensor * t, const void * act, int64_t pool, int64_t n);
extern "C" void sse2gpu_finish(float * dst, int64_t stride);
extern "C" int64_t sse2gpu_begin(const struct ggml_tensor * t, const void * act, int64_t pool, int64_t n) { sse2g::begin(t, act, pool, n); return sse2g::rows; }
extern "C" void sse2gpu_finish(float * dst, int64_t stride) { sse2g::finish(dst, stride); }
extern "C" void sse2gpu_warm() { if (sse2g::ready()) sse2g::leave(); }
#endif
