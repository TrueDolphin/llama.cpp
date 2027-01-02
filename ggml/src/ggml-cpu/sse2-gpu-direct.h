// Sends the chip's jobs straight to the kernel (radeon, Evergreen chips): 0.02 ms per job instead of 0.2 to 0.35 through OpenGL.
// The driver runs one small job per matrix; its commands are recorded on their way to the kernel and sent again later with other inputs, places and row counts.
// The kernel checks each job as before. Anything unknown in a recording leaves that matrix to OpenGL. GGML_GPU_DIRECT=0 turns it off.
#pragma once
#if __has_include(<drm/radeon_drm.h>)
#define SSE2G_DIRECT 1
#include <drm/radeon_drm.h>
#include <emmintrin.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <cstdarg>

namespace sse2g { namespace direct {

struct recording {
    int fd = -1;
    std::vector<uint32_t> words, flags;
    std::vector<drm_radeon_cs_reloc> relocs;
};
static thread_local std::vector<recording> * tape = nullptr; // set while this thread's submissions are recorded

static void listen(int fd, const drm_radeon_cs * c) {
    recording r;
    r.fd = fd;
    for (uint32_t i = 0; i < c->num_chunks; i++) {
        const drm_radeon_cs_chunk * k = (const drm_radeon_cs_chunk *) (uintptr_t) ((const uint64_t *) (uintptr_t) c->chunks)[i];
        const uint32_t * d = (const uint32_t *) (uintptr_t) k->chunk_data;
        if (k->chunk_id == RADEON_CHUNK_ID_IB) r.words.assign(d, d + k->length_dw);
        if (k->chunk_id == RADEON_CHUNK_ID_FLAGS) r.flags.assign(d, d + k->length_dw);
        if (k->chunk_id == RADEON_CHUNK_ID_RELOCS) r.relocs.assign((const drm_radeon_cs_reloc *) d, (const drm_radeon_cs_reloc *) (d + k->length_dw));
    }
    tape->push_back(std::move(r));
}

// where a buffer number in the commands leads: to one of the driver's buffers, or to a place of ours
enum role { KEEP, PARAMS, INPUTS, DRIVER, SPARE, RESULTS };

// one matrix's commands for one or for four vectors
struct recipe {
    std::vector<uint32_t> head, body, tail, flags;  // set-up, one calculation, clean-up
    struct place { int at; role what; drm_radeon_cs_reloc keep; };
    std::vector<place> buffers;                     // in the body
    std::vector<std::pair<int, role>> bytes, pages; // addresses in the body, in bytes and in units of 256
    int groups = -1;                                // the word that says how many times 64 rows
    int64_t consts = 0;                             // the driver's own numbers for this matrix, in our buffer
    uint32_t code = 0; int64_t code_at = 0;         // the buffer that holds the program, and where in it
    bool good = false;
};

static const int64_t OUT = 4 << 20;       // bytes for results
static const int64_t PAGE = 256;          // the chip wants its inputs at multiples of this
static const int64_t FULL = 35072;        // inputs of four vectors, rounded up
static const int64_t MOST = 64;           // calculations in one job
static const int64_t CONSTS = 4096;       // recipes at most
static const int64_t AT_SPARE = 4096, AT_PARAMS = AT_SPARE + 65536, AT_INPUTS = AT_PARAMS + MOST * PAGE, AT_CONSTS = AT_INPUTS + 48 * FULL, IO = AT_CONSTS + CONSTS * PAGE;

static struct {
    bool on = false, failed = false;
    int fd = -1;
    uint32_t io = 0, out = 0, turn = 0;   // buffer numbers; number of the last job
    char * mem = nullptr;                 // io, seen from here; its first word tells the last finished job
    const float * sums = nullptr;         // out, seen from here
    int64_t used = 0;                     // recipes with numbers in io
    std::vector<int64_t> back;            // places of dropped recipes
    std::vector<uint32_t> words;
    std::vector<drm_radeon_cs_reloc> relocs;
} D;

static bool wanted() { static const char * e = getenv("GGML_GPU_DIRECT"); return !D.failed && (!e || e[0] != '0'); }
static long call(int fd, unsigned long req, void * arg) { return syscall(SYS_ioctl, fd, req, arg); }

static void * view(int fd, uint32_t handle, int64_t size) {
    drm_radeon_gem_mmap m = {};
    m.handle = handle; m.size = (uint64_t) size;
    if (call(fd, DRM_IOCTL_RADEON_GEM_MMAP, &m)) return nullptr;
    void * p = mmap(nullptr, (size_t) size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t) m.addr_ptr);
    return p == MAP_FAILED ? nullptr : p;
}

static bool fail(const char * why) {
    if (!D.failed) fprintf(stderr, "gpu-direct: off, %s\n", why);
    D.failed = true; D.on = false;
    return false;
}

// our two buffers, in ordinary memory that both sides see through the processor's caches
static bool open(int fd) {
    if (D.on) return fd == D.fd;
    uint32_t handle[2];
    const int64_t size[2] = { IO, OUT };
    void * at[2];
    for (int i = 0; i < 2; i++) {
        drm_radeon_gem_create m = {};
        m.size = (uint64_t) size[i]; m.alignment = 4096; m.initial_domain = RADEON_GEM_DOMAIN_GTT;
        if (call(fd, DRM_IOCTL_RADEON_GEM_CREATE, &m)) return fail("no buffer");
        handle[i] = m.handle;
        if (!(at[i] = view(fd, m.handle, size[i]))) return fail("buffer can't be seen");
        memset(at[i], 0, (size_t) size[i]);
    }
    D.fd = fd; D.io = handle[0]; D.out = handle[1]; D.mem = (char *) at[0]; D.sums = (const float *) at[1];
    return D.on = true;
}

// takes a recording apart; false if there is something in it that isn't understood
static bool learn(const std::vector<recording> & tapes, recipe & r) {
    if (tapes.size() != 1) return false;
    const recording & t = tapes[0];
    const std::vector<uint32_t> & w = t.words;
    const auto length = [&](size_t i) { return (w[i] >> 30) == 3 ? (size_t) ((w[i] >> 16) & 0x3FFF) + 2 : (w[i] >> 30) == 2 ? (size_t) 1 : (size_t) 0; };
    const auto op = [&](size_t i) { return (w[i] >> 30) == 3 ? (int) ((w[i] >> 8) & 0xFF) : -1; };
    size_t from = 0, to = 0, run = 0;
    for (size_t i = 0; i < w.size(); i += length(i)) { // the calculation starts by waiting for the one before (event 407) and ends with a cache flush (43)
        if (!length(i) || i + length(i) > w.size()) return false;
        if (!run && op(i) == 0x46 && w[i + 1] == 0x407) from = i;
        if (op(i) == 0x15) { if (run) return false; run = i; }
        if (run && !to && op(i) == 0x43) to = i + length(i);
    }
    if (!from || !run || !to) return false;
    r.head.assign(w.begin(), w.begin() + (long) from); r.body.assign(w.begin() + (long) from, w.begin() + (long) to); r.tail.assign(w.begin() + (long) to, w.end());
    r.flags = t.flags;
    r.groups = (int) (run - from) + 1;
    uint32_t numbers = 0; int64_t numbers_at = 0, numbers_size = 0; // the driver's own numbers
    for (size_t i = 0, last = 0; i < w.size(); i += length(i)) {
        const bool inside = i >= from && i < to;
        if (op(i) != 0x10) { last = i; continue; }
        if (!inside || length(i) != 2 || w[i + 1] / 4 >= t.relocs.size()) return false;
        const drm_radeon_cs_reloc & b = t.relocs[w[i + 1] / 4];
        const int kind = op(last), reg = (int) w[last + 1], value = (int) (last - from) + 2;
        role what;
        if (kind == 0x69 && (reg == 0x3D0 || reg == 0x3D1 || reg == 0x3DF)) { // places of constants
            what = reg == 0x3D0 ? PARAMS : reg == 0x3D1 ? INPUTS : DRIVER;
            r.pages.push_back({ value, what });
            if (what == DRIVER) { numbers = b.handle; numbers_at = (int64_t) w[last + 2] * PAGE; }
        } else if (kind == 0x6D && (reg == 0x1980 || reg == 0x1988 || reg == 0x19F8)) { // the same as buffers
            what = reg == 0x1980 ? PARAMS : reg == 0x1988 ? INPUTS : DRIVER;
            r.bytes.push_back({ value, what });
            if (what == DRIVER) numbers_size = (int64_t) w[last + 3] + 1;
        } else if (kind == 0x6D && reg == 0x1E80) { what = SPARE; r.bytes.push_back({ value, what });
        } else if (kind == 0x69 && reg == 0x2E7)  { what = SPARE; r.pages.push_back({ value, what });
        } else if (kind == 0x6D && reg == 0x1EC0) { what = RESULTS; if (w[last + 2]) return false;
        } else if (kind == 0x69 && reg == 0x318)  { what = RESULTS; if (w[last + 2]) return false;
        } else if (kind == 0x6D && (reg == 0x1A10 || reg == 0x1A18 || reg == 0x1A20)) { what = KEEP; // the matrix
        } else if (kind == 0x69 && reg == 0x234)  { what = KEEP; r.code = b.handle; r.code_at = (int64_t) w[last + 2] * PAGE; // the program
        } else { if (getenv("GGML_GPU_SCORE_LOG")) fprintf(stderr, "gpu-direct: unknown buffer for %x %x\n", (unsigned) kind, (unsigned) reg); return false; }
        r.buffers.push_back({ (int) (i - from) + 1, what, b });
    }
    if (!open(t.fd)) return false;
    if (!r.consts) {
        static const int64_t most = getenv("GGML_GPU_PLACES") ? std::min(CONSTS, (int64_t) atoll(getenv("GGML_GPU_PLACES"))) : CONSTS; // fewer only for tests
        if (!D.back.empty()) {
            r.consts = D.back.back();
            D.back.pop_back();
        } else if (D.used < most) {
            r.consts = AT_CONSTS + D.used++ * PAGE;
        } else {
            static bool told = false;
            if (!told) fprintf(stderr, "gpu-direct: off for more matrices, all %lld places are taken\n", (long long) most);
            told = true;
            return false;
        }
    }
    if (numbers) { // they are in a buffer the driver will use for other things
        if (numbers_size <= 0 || numbers_size > PAGE) return false;
        const int64_t whole = (numbers_at + numbers_size + 4095) / 4096 * 4096;
        const char * p = (const char *) view(t.fd, numbers, whole);
        if (!p) return false;
        memcpy(D.mem + r.consts, p + numbers_at, (size_t) numbers_size);
        munmap(const_cast<char *>(p), (size_t) whole);
    }
    return r.good = true;
}

// the matrix is about to go; the chip has finished with it
static void forget(recipe & r) {
    if (r.consts) D.back.push_back(r.consts);
    r = recipe();
}

// Turns every BFI_INT of a program, (a & b) | (~a & c), into MULADD_UINT24, a * b + c of whole numbers below 2^24, which no shader language offers.
// Both read the same three registers and run on the same four units. Nothing is changed unless there are exactly as many as the text has.
static bool multiply(const recipe & r, int64_t many) {
    static const int64_t MAX = 1 << 20;
    std::vector<uint32_t> w;
    uint32_t * at = nullptr;
    int64_t size = 0;
    const auto have = [&](int64_t words) { // the length is only known from the program itself
        if (words <= (int64_t) w.size()) return true;
        if (words * 4 > MAX) return false;
        if (at) munmap(at, (size_t) (r.code_at + size));
        size = (words * 4 + 4095) / 4096 * 4096;
        char * p = (char *) view(D.fd, r.code, r.code_at + size);
        at = nullptr;
        if (!p) return false;
        at = (uint32_t *) p;
        w.assign((const uint32_t *) (p + r.code_at), (const uint32_t *) (p + r.code_at + size));
        return true;
    };
    std::vector<int64_t> found;
    bool good = true, end = false;
    for (int64_t cf = 0; good && !end; cf += 2) {
        if (!(good = have(cf + 2))) break;
        const uint32_t w0 = w[(size_t) cf], w1 = w[(size_t) cf + 1];
        if (!(w1 >> 29 & 1)) { end = w1 >> 21 & 1; continue; } // not a list of calculations
        const int kind = (int) (w1 >> 26 & 15);
        if (kind == 12) continue; // only says which constants the next list reads
        const int64_t from = (int64_t) (w0 & 0x3FFFFF) * 2, to = from + ((w1 >> 18 & 127) + 1) * 2;
        if (!(good = have(to))) break;
        int numbers = 0; // written after a group, two to a slot
        for (int64_t i = from; i < to; i += 2) {
            const uint32_t a = w[(size_t) i], b = w[(size_t) i + 1];
            const bool three = b >> 15 & 7;
            const auto literal = [&](uint32_t sel, uint32_t chan) { if (sel == 253) numbers = std::max(numbers, (int) chan + 1); };
            literal(a & 511, a >> 10 & 3); literal(a >> 13 & 511, a >> 23 & 3);
            if (three) literal(b & 511, b >> 10 & 3);
            if (three && (b >> 13 & 31) == 6) {
                if (a >> 12 & 1 || a >> 25 & 1 || b >> 12 & 1 || b >> 31) good = false; // signs and limits mean something else for numbers with a point
                found.push_back(i + 1);
            }
            if (a >> 31) { i += (numbers + 1) / 2 * 2; numbers = 0; }
        }
    }
    good = good && (int64_t) found.size() == many;
    if (good) {
        uint32_t * o = (uint32_t *) ((char *) at + r.code_at);
        for (int64_t i : found) o[i] = (w[(size_t) i] & ~(31u << 13)) | 16u << 13;
        for (int64_t i : found) good = good && (o[i] >> 13 & 31) == 16;
    }
    if (at) munmap(at, (size_t) (r.code_at + size));
    if (getenv("GGML_GPU_SCORE_LOG")) fprintf(stderr, "gpu-direct: %lld whole-number steps of %lld %s\n", (long long) found.size(), (long long) many, good ? "switched on" : "found, not used");
    return good;
}

// one job of several calculations: rows [start, start + 64 groups) of a matrix for the vectors described at `input`, results from number `at` on
struct step { const recipe * r; uint32_t rows, start, at; int64_t input; };

static uint32_t number(const drm_radeon_cs_reloc & b) { // of a buffer in this job's list
    for (size_t i = 0; i < D.relocs.size(); i++) if (D.relocs[i].handle == b.handle) return (uint32_t) i * 4;
    D.relocs.push_back(b);
    return (uint32_t) (D.relocs.size() - 1) * 4;
}

static bool submit(const recipe & r) {
    drm_radeon_cs_chunk k[3] = {
        { RADEON_CHUNK_ID_IB,     (uint32_t) D.words.size(),        (uint64_t) (uintptr_t) D.words.data() },
        { RADEON_CHUNK_ID_RELOCS, (uint32_t) (D.relocs.size() * 4), (uint64_t) (uintptr_t) D.relocs.data() },
        { RADEON_CHUNK_ID_FLAGS,  (uint32_t) r.flags.size(),        (uint64_t) (uintptr_t) r.flags.data() } };
    const uint64_t list[3] = { (uint64_t) (uintptr_t) &k[0], (uint64_t) (uintptr_t) &k[1], (uint64_t) (uintptr_t) &k[2] };
    drm_radeon_cs c = {};
    c.num_chunks = r.flags.empty() ? 2 : 3; c.chunks = (uint64_t) (uintptr_t) list;
    return call(D.fd, DRM_IOCTL_RADEON_CS, &c) == 0 || fail("the kernel refused a job");
}

static bool send(const step * s, int count) {
    const drm_radeon_cs_reloc io = { D.io, RADEON_GEM_DOMAIN_GTT, RADEON_GEM_DOMAIN_GTT, 0 }, out = { D.out, RADEON_GEM_DOMAIN_GTT, RADEON_GEM_DOMAIN_GTT, 0 };
    D.relocs.assign({ io, out });
    std::vector<uint32_t> & w = D.words;
    w = s[0].r->head;
    for (int i = 0; i < count; i++) {
        const recipe & r = *s[i].r;
        const size_t base = w.size();
        const int64_t params = AT_PARAMS + i * PAGE;
        const uint32_t p[16] = { s[i].rows, 0, 0, 0, s[i].start, 0, 0, 0, s[i].at };
        memcpy(D.mem + params, p, sizeof(p));
        const auto where = [&](role what) { return (uint32_t) (what == PARAMS ? params : what == INPUTS ? s[i].input : what == DRIVER ? r.consts : AT_SPARE); };
        w.insert(w.end(), r.body.begin(), r.body.end());
        uint32_t * b = w.data() + base;
        for (const auto & x : r.bytes) b[x.first] = where(x.second);
        for (const auto & x : r.pages) b[x.first] = where(x.second) / PAGE;
        for (const auto & x : r.buffers) b[x.at] = x.what == KEEP ? number(x.keep) : x.what == RESULTS ? 4 : 0;
        b[r.groups] = s[i].rows / 64;
    }
    w.insert(w.end(), s[0].r->tail.begin(), s[0].r->tail.end());
    // event 14 (index 5): once all results are in memory, the job's number is written to the first word of io
    const uint32_t mark[8] = { 0xC0044700u, 0x14u | 5u << 8, 0, 1u << 29, ++D.turn, 0, 0xC0001000u, 0 };
    w.insert(w.end(), mark, mark + 8);
    return submit(*s[0].r);
}

// false if the chip doesn't answer
static bool wait() {
    const volatile uint32_t * done = (const volatile uint32_t *) D.mem;
    for (int64_t i = 0, until = 0; *done != D.turn; i++) {
        _mm_pause();
        if (i % 4096 != 4095) continue;
        if (!until) until = ggml_time_us() + 3000000;
        else if (ggml_time_us() > until) return fail("no answer from the chip");
    }
    return true;
}

}} // namespace sse2g::direct

// the driver's calls to the kernel pass here: this definition is found before the C library's
extern "C" int ioctl(int fd, unsigned long req, ...) noexcept;
extern "C" int ioctl(int fd, unsigned long req, ...) noexcept {
    va_list l;
    va_start(l, req);
    void * arg = va_arg(l, void *);
    va_end(l);
    if (sse2g::direct::tape && req == DRM_IOCTL_RADEON_CS) sse2g::direct::listen(fd, (const drm_radeon_cs *) arg);
    return (int) syscall(SYS_ioctl, fd, req, arg);
}
#endif
