// All layers of a model for a few tokens, computed by several machines that exchange directly. Each machine keeps some rows of the running sum:
// it adds up everyone's 16-bit sums for those rows, normalises and quantises them, and sends the result to all others as their next input.
// So a block costs two short exchanges between all machines instead of a round trip through the main one.
// Every number is computed the same way whoever does it, so the results don't depend on who takes part.
#pragma once
#include "sse2-attn.h"
#include "sse2-dnet.h"
#include <poll.h>
#include <atomic>

extern "C" bool sse2net_mul(const struct ggml_tensor * t, const void * act, int64_t n, float * out, int64_t stride, int64_t first, int64_t count);

extern "C" void * sse2skim_of(const struct ggml_tensor * t, int64_t first, int64_t rows);
extern "C" void sse2skim_begin(void * T, const void * act, int64_t n, int64_t top);
extern "C" void sse2skim_scan(void * T, bool chip);
extern "C" void sse2skim_choose(void * T);
extern "C" void sse2skim_rescore(void * T);
extern "C" void sse2skim_best(void * T, void * hits, int64_t lead);
extern "C" void sse2skim_verify(void * T, const void * act);

namespace sse2mesh {

using sse2ffn::PIECE;

static const int MOST = 16;                    // machines
static const int64_t TOKENS = SPLIT_SLICED;    // at a time

struct layer {
    bool linear = false;                       // delta-net, or attention
    float eps = 0;                             // of both norms
    const float * norm[2] = {};                // weights before the mixer and before the feed-forward block
    const sse2dnet::gates * gates = nullptr;   // delta-net only
};

// how a program finds its share of a layer; called by one thread
struct machine {
    virtual ~machine() {}
    enum { INPUT, OUTPUT };
    // where a part's rows of the input or output matrix are
    virtual const ggml_tensor * rows(int which, int part, int64_t & first, int64_t & count) { (void) which; (void) part; first = count = 0; return nullptr; }
    // jobs without input, sums and prepare(); gb: gates then betas of all heads, [n][heads] each
    virtual sse2ffn::job  & ffn (int64_t il, int part, int64_t n) = 0;
    virtual sse2dnet::job & dnet(int64_t il, int part, int64_t n, const float * gb) = 0;
    virtual sse2attn::job & attn(int64_t il, int part, int64_t n) = 0;
    virtual void heads(int64_t il, int part, int64_t & first, int64_t & count) = 0; // of a delta-net layer
    virtual void input(int64_t il, const std::vector<char> & act, const std::vector<float> & raw) { (void) il; (void) act; (void) raw; } // of a delta-net layer; raw: sums behind the gates
    // new keys and values that a part sends to the main machine: how many bytes, where they are, and that they have arrived
    virtual size_t keys(int64_t il, int part) { (void) il; (void) part; return 0; }
    virtual char * keys_at(int64_t il, int part) { (void) il; (void) part; return nullptr; }
    virtual void keys_here(int64_t il, int part) { (void) il; (void) part; }
};

// where the time of one thread goes, by kind of block
struct watch {
    bool on = false;
    std::vector<float> t[5][6];
    std::chrono::steady_clock::time_point last;
    void start() { if (on) last = std::chrono::steady_clock::now(); }
    void mark(int kind, int what) {
        if (!on) return;
        const auto now = std::chrono::steady_clock::now();
        t[kind][what].push_back(std::chrono::duration<float, std::milli>(now - last).count());
        last = now;
    }
    void print(const char * who) {
        static const char * kinds[5] = { "delta-net", "attention", "feed-forward", "scoring", "input matrix" }, * what[6] = { "own input", "sending it", "others' input", "calculating", "sending sums", "others' sums" };
        for (int k = 0; k < 5; k++) {
            if (t[k][3].empty()) continue;
            fprintf(stderr, "%s: mesh, %s: mean/median ms:", who, kinds[k]);
            double all = 0;
            for (int i = 0; i < 6; i++) {
                if (t[k][i].empty()) continue;
                std::sort(t[k][i].begin(), t[k][i].end());
                double sum = 0;
                for (float x : t[k][i]) sum += x;
                all += sum / (double) t[k][i].size();
                fprintf(stderr, " %s %.2f/%.2f,", what[i], sum / (double) t[k][i].size(), t[k][i][t[k][i].size() / 2]);
            }
            fprintf(stderr, " all %.2f\n", all);
            for (auto & x : t[k]) x.clear();
        }
    }
};

struct inbox { int fd; iovec v[2 + TOKENS], * at; int count; }; // what is still to come from one machine

struct pass {
    // the same for every pass
    int parts = 0, me = 0;                     // the last part is the main machine
    int fd[MOST];                              // by part, not used for this one
    int64_t wide = 0, heads = 0;               // numbers of the running sum, heads of a delta-net layer
    const layer * layers = nullptr;
    int64_t count = 0;                         // layers
    machine * m = nullptr;
    double awake = 1;                          // ms to wait without sleeping
    int64_t wide_in = 0;                       // if set, a matrix makes the running sum from vectors this long
    void * skim = nullptr;                     // a coarse copy of this machine's rows of the output matrix, see sse2-skim.h
    int64_t top = 0;                           // if set, `last` normalises the result, a matrix scores it, and every part names its best rows
    layer last;                                // only its first norm
    watch time;
    int64_t time_n = 0;                        // tokens of the passes to time

    // this pass
    int64_t n = 0;                             // tokens, fewer once only the wanted ones are left
    bool all = false;                          // every part is computed here
    bool lost = false;                         // a machine didn't answer
    int who = 0;                               // which
    int64_t done = 0;                          // blocks whose own sums are already in `own`
    bool some = false;                         // only the wanted tokens go through the last feed-forward block
    std::vector<int32_t> want;                 // which, in order
    std::vector<float> x;                      // [n][wide]; only this machine's rows are kept up to date, all of them at the end on the main one

    std::vector<std::vector<split_short>> own; // this machine's sums: by block on the main machine, which may need them again
    std::vector<split_short> other[MOST];      // the others' for the rows kept here, or all of theirs when computed here
    std::vector<char> act0;                    // the input, if a matrix comes first
    std::vector<float> scores;                 // of one part
    std::vector<split_hit> hits[MOST];         // [n][top] per part, best first; rows count from the part's first
    std::vector<char> act, head[MOST];         // next input; per part: sums of squares, then the sums behind the gates
    std::vector<float> z, sums, gb, raw;
    std::vector<block_q8_0> q8;
    std::vector<float> q8_scale;
    std::atomic<int64_t> next;
    sse2ffn::job * jf = nullptr;
    sse2dnet::job * jd = nullptr;
    sse2attn::job * ja = nullptr;
    sse2ffn::chip chips;                       // for the output matrix
    std::atomic<int64_t> piece[2];
    inbox in[MOST];

    int64_t from(int p) const { return wide / QK_K * p / parts * QK_K; } // rows kept by part p
    int64_t to(int p) const { return from(p + 1); }
    int64_t vectors(int64_t k) const { return split_vectors(k); }
    size_t act0_bytes() const { return (size_t) (vectors(n) * (wide_in / QK_K)) * sizeof(block_q8_K); }
    size_t vec() const { return (size_t) (wide / QK_K) * sizeof(block_q8_K); }
    bool main() const { return me == parts - 1; }
    bool here(int p) const { return all || p == me; }
    split_short * box(int q, int64_t b) { return q == me ? own[main() ? (size_t) b : 0].data() : other[q].data(); }
    size_t head_bytes(bool linear) const { return (size_t) n * (sizeof(double) + (linear ? 2 * (size_t) heads * sizeof(float) : 0)); }

    void start(int64_t tokens) {
        n = tokens; lost = false; done = 0;
        x.resize((size_t) (n * wide));
        z.resize((size_t) (vectors(n) * wide));
        sums.resize((size_t) (n * wide));
        act.resize((size_t) vectors(n) * vec());
        gb.resize((size_t) (2 * n * heads));
        raw.resize((size_t) (2 * n * heads));
        own.resize(main() ? (size_t) (2 * count) : 1);
        const size_t pieces = (size_t) (n * wide / PIECE);
        for (auto & o : own) if (o.size() < pieces) o.resize(pieces);
        for (int p = 0; p < parts; p++) {
            if (p != me && other[p].size() < pieces) other[p].resize(pieces);
            head[p].resize(head_bytes(true));
        }
        act0.resize(act0_bytes());
        for (int p = 0; p < parts; p++) hits[p].resize((size_t) (n * top));
        q8.resize((size_t) (n * wide / QK8_0));
        q8_scale.resize(q8.size());
        time.on = time_n == n;
    }

    // ---- network, one thread ----

    void fail(int p) { if (!lost) who = p; lost = true; }

    // everything in in[]; whoever sends first is read first
    void collect(int k) {
        using clock = std::chrono::steady_clock;
        int open = 0;
        for (int i = 0; i < k; i++) {
            in[i].at = in[i].v;
            while (in[i].count > 0 && in[i].at->iov_len == 0) { in[i].at++; in[i].count--; }
            open += in[i].count > 0;
        }
        unsigned tries = 0;
        bool sleep = false;
        clock::time_point until;
        while (open) {
            bool got = false;
            for (int i = 0; i < k; i++) if (in[i].count > 0) {
                msghdr h = {};
                h.msg_iov = in[i].at; h.msg_iovlen = (size_t) in[i].count;
                const ssize_t r = recvmsg(in[i].fd, &h, MSG_DONTWAIT);
                if (r < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
                if (r <= 0) { if (r == 0) errno = ECONNRESET; fail(i < me ? i : i + 1); return; }
                got = true;
                split_advance(in[i].at, in[i].count, (size_t) r);
                while (in[i].count > 0 && in[i].at->iov_len == 0) { in[i].at++; in[i].count--; }
                open -= in[i].count == 0;
            }
            if (got) { tries = 0; continue; }
            if (++tries == 32) until = clock::now() + std::chrono::microseconds((int64_t) (awake * 1e3));
            else if (tries % 32 == 0 || awake <= 0) sleep = awake <= 0 || clock::now() > until;
            if (!sleep) continue;
            pollfd p[MOST];
            int c = 0, first = -1;
            for (int i = 0; i < k; i++) if (in[i].count > 0) { p[c++] = { in[i].fd, POLLIN, 0 }; if (first < 0) first = i; }
            const int r = poll(p, (nfds_t) c, 5000);
            if (r == 0) { errno = ETIMEDOUT; fail(first < me ? first : first + 1); return; }
        }
    }
    int other_part(int i) const { return i < me ? i : i + 1; } // the i-th of the others
    // sends to the others, beginning with the next one, so no port gets everything at once; fill(part, buffers) returns how many
    template <typename Fill> void send(const Fill & fill) {
        for (int k = 1; k < parts && !lost; k++) {
            const int p = (me + k) % parts;
            iovec v[2 + TOKENS];
            if (!split_send_all(fd[p], v, fill(p, v))) fail(p);
        }
    }

    // the blocks of 256 of part p in the input, a piece for each group of vectors
    int input_pieces(int p, iovec * v) {
        const size_t at = (size_t) (from(p) / QK_K), blocks = (size_t) ((to(p) - from(p)) / QK_K);
        int c = 0;
        for (int64_t g = 0; g < n; g += 4) {
            const size_t one = n - g == 1 ? sizeof(block_q8_K) : 4 * sizeof(block_q8_K);
            v[c++] = { act.data() + (size_t) g * vec() + at * one, blocks * one };
        }
        return c;
    }

    // ---- steps ----

    // one thread: the rows of part p, normalised except for the common factor
    void normalise(int p, const layer & l, bool ffn) {
        const float * w = l.norm[ffn] + from(p);
        const int64_t k = to(p) - from(p);
        double * squares = (double *) head[p].data();
        for (int64_t v = 0; v < n; v++) {
            const float * a = x.data() + v * wide + from(p);
            float * o = z.data() + n * from(p) + v * k;
            __m128d s = _mm_setzero_pd();
            for (int64_t i = 0; i < k; i += 4) {
                const __m128 e = _mm_loadu_ps(a + i), e2 = _mm_mul_ps(e, e);
                s = _mm_add_pd(s, _mm_add_pd(_mm_cvtps_pd(e2), _mm_cvtps_pd(_mm_movehl_ps(e2, e2))));
                _mm_storeu_ps(o + i, _mm_mul_ps(e, _mm_loadu_ps(w + i)));
            }
            squares[v] = _mm_cvtsd_f64(s) + _mm_cvtsd_f64(_mm_unpackhi_pd(s, s));
        }
    }
    // any number of threads: quantise those rows, and for a delta-net layer their part of the sums behind the gates
    void quantise(const layer & l, bool linear) {
        const int64_t groups = (n + 3) / 4, tasks = groups + (linear ? n : 0);
        for (int64_t i; (i = next.fetch_add(1, std::memory_order_relaxed)) < tasks * (all ? parts : 1);) {
            const int p = all ? (int) (i / tasks) : me;
            const int64_t k = to(p) - from(p), t = i % tasks;
            const float * a = z.data() + n * from(p);
            if (t < groups) {
                sse2ffn::pack(a + 4 * t * k, k, std::min<int64_t>(4, n - 4 * t), act.data() + (size_t) (4 * t) * vec(), (size_t) (from(p) / QK_K), k);
                continue;
            }
            const int64_t v = t - groups, b0 = from(p) / QK8_0, b1 = to(p) / QK8_0;
            block_q8_0 * q = q8.data() + v * wide / QK8_0;
            float * d = q8_scale.data() + v * wide / QK8_0;
            ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(a + v * k, q + b0, k);
            for (int64_t b = b0; b < b1; b++) d[b] = ggml_fp16_to_fp32(q[b].d);
            l.gates->part(q, d, b0, b1, (float *) (head[p].data() + (size_t) n * sizeof(double)) + v * 2 * heads);
        }
    }
    // one thread: everyone's rows, then the common factor
    void exchange_input(int64_t il, const layer & l, bool linear, int kind) {
        time.mark(kind, 0);
        const size_t bytes = head_bytes(linear);
        if (!all) {
            send([&](int, iovec * v) { v[0] = { head[me].data(), bytes }; return 1 + input_pieces(me, v + 1); });
            time.mark(kind, 1);
            if (lost) return;
            for (int i = 0; i < parts - 1; i++) {
                const int p = other_part(i);
                in[i].fd = fd[p];
                in[i].v[0] = { head[p].data(), bytes };
                in[i].count = 1 + input_pieces(p, in[i].v + 1);
            }
            collect(parts - 1);
            if (lost) return;
        }
        for (int64_t v = 0; v < n; v++) {
            double sum = 0;
            for (int p = 0; p < parts; p++) sum += ((const double *) head[p].data())[v];
            const float f = 1.0f / sqrtf((float) (sum / (double) wide) + l.eps);
            const bool one = n % 4 == 1 && v == n - 1;
            char * a = act.data() + (size_t) (v / 4 * 4) * vec();
            for (int64_t b = 0; b < wide / QK_K; b++) {
                if (one) ((block_q8_K *) a)[b].d *= f;
                else ((block_q8_Kx4 *) a)[b].d[v % 4] *= f;
            }
            if (!linear) continue;
            float * r = raw.data() + v * 2 * heads;
            for (int64_t h = 0; h < 2 * heads; h++) {
                float s = 0;
                for (int p = 0; p < parts; p++) s += ((const float *) (head[p].data() + (size_t) n * sizeof(double)))[v * 2 * heads + h];
                r[h] = s * f;
            }
            for (int p = 0; p < parts; p++) if (here(p)) {
                int64_t first, some;
                m->heads(il, p, first, some);
                l.gates->finish(r, first, some, gb.data() + v * heads, gb.data() + (n + v) * heads);
            }
        }
        if (linear) m->input(il, act, raw);
        time.mark(kind, all ? 1 : 2);
    }
    // one thread: a part's calculation is ready to start
    void prepare(int64_t il, bool ffn, bool linear, int p, int64_t b) {
        sse2ffn::slicer * s;
        if (ffn)         { jf = &m->ffn (il, p, n);            jf->act = act.data(); jf->out = sums.data(); s = &jf->parts; }
        else if (linear) { jd = &m->dnet(il, p, n, gb.data()); jd->act = act.data(); jd->sum = sums.data(); s = &jd->parts; }
        else             { ja = &m->attn(il, p, n);            ja->act = act.data(); ja->sum = sums.data(); s = &ja->parts; }
        s->box = box(p, b); s->k = n; s->ready = nullptr;
        if (ffn) jf->prepare(); else if (linear) jd->prepare(); else ja->prepare();
    }
    // one thread: everyone's sums for the rows kept here, added in the same order everywhere
    void exchange_sums(int64_t il, bool attention, int64_t b, int kind) {
        time.mark(kind, 3);
        if (!all) {
            const size_t mine = attention ? m->keys(il, me) : 0;
            send([&](int p, iovec * v) {
                v[0] = { box(me, b) + from(p) / PIECE * n, (size_t) ((to(p) - from(p)) / PIECE * n) * sizeof(split_short) };
                v[1] = { mine ? m->keys_at(il, me) : nullptr, p == parts - 1 ? mine : 0 };
                return 2;
            });
            time.mark(kind, 4);
            if (lost) return;
            for (int i = 0; i < parts - 1; i++) {
                const int p = other_part(i);
                const size_t keys = attention && main() ? m->keys(il, p) : 0;
                in[i].fd = fd[p];
                in[i].v[0] = { other[p].data(), (size_t) ((to(me) - from(me)) / PIECE * n) * sizeof(split_short) };
                in[i].v[1] = { keys ? m->keys_at(il, p) : nullptr, keys };
                in[i].count = 2;
            }
            collect(parts - 1);
            if (lost) return;
            for (int p = 0; attention && main() && p < parts - 1; p++) if (m->keys(il, p)) m->keys_here(il, p);
        }
        for (int p = 0; p < parts; p++) if (here(p)) for (int64_t v = 0; v < n; v++) for (int64_t r = from(p); r < to(p); r += PIECE) {
            alignas(16) float s[PIECE], t[PIECE];
            for (int q = 0; q < parts; q++) {
                const int64_t at = (here(q) ? r : r - from(p)) / PIECE * n + v;
                sse2ffn::lengthen(box(q, b)[at], q ? t : s);
                if (q) for (int i = 0; i < PIECE; i += 4) _mm_store_ps(s + i, _mm_add_ps(_mm_load_ps(s + i), _mm_load_ps(t + i)));
            }
            float * o = x.data() + v * wide + r;
            for (int i = 0; i < PIECE; i += 4) _mm_storeu_ps(o + i, _mm_add_ps(_mm_load_ps(s + i), _mm_loadu_ps(o + i)));
        }
        time.mark(kind, all ? 4 : 5);
    }
    // one thread: only the wanted tokens go on
    void crop() {
        for (size_t w = 0; w < want.size(); w++) if (want[w] != (int32_t) w) memmove(x.data() + (int64_t) w * wide, x.data() + want[w] * wide, (size_t) wide * sizeof(float));
        n = (int64_t) want.size();
    }
    // one thread: all rows to the main machine
    void bring_home() {
        if (all || n == 0) return;
        if (!main()) {
            iovec v[2 + TOKENS];
            for (int64_t t = 0; t < n; t++) v[t] = { x.data() + t * wide + from(me), (size_t) (to(me) - from(me)) * sizeof(float) };
            v[n] = { hits[me].data(), (size_t) (n * top) * sizeof(split_hit) };
            if (!split_send_all(fd[parts - 1], v, (int) n + 1)) fail(parts - 1);
            return;
        }
        for (int i = 0; i < parts - 1; i++) {
            in[i].fd = fd[i];
            for (int64_t t = 0; t < n; t++) in[i].v[t] = { x.data() + t * wide + from(i), (size_t) (to(i) - from(i)) * sizeof(float) };
            in[i].v[n] = { hits[i].data(), (size_t) (n * top) * sizeof(split_hit) };
            in[i].count = (int) n + 1;
        }
        collect(parts - 1);
    }
    // any number of threads: a part's rows of a matrix, out as [n][stride]
    void multiply(const ggml_tensor * t, const void * a, float * out, int64_t stride, int64_t first, int64_t count) {
        const int64_t piece = 256;
        for (int64_t i; (i = next.fetch_add(piece, std::memory_order_relaxed)) < count;) sse2net_mul(t, a, n, out + i, stride, first + i, std::min(piece, count - i));
    }
    // one thread: the best rows of a part
    void pick(int p, int64_t count) {
        const auto better = [](const split_hit & a, const split_hit & b) { return a.score != b.score ? a.score > b.score : a.row < b.row; };
        for (int64_t v = 0; v < n; v++) {
            const float * s = scores.data() + v * count;
            split_hit * h = hits[p].data() + v * top;
            for (int64_t i = 0; i < top; i++) h[i] = { (uint32_t) i, s[i] };
            std::make_heap(h, h + top, better); // the worst of them in front
            for (int64_t i = top; i < count; i++) if (s[i] > h->score) {
                std::pop_heap(h, h + top, better);
                h[top - 1] = { (uint32_t) i, s[i] };
                std::push_heap(h, h + top, better);
            }
            std::sort(h, h + top, better);
        }
    }

    // any number of threads: the best of this machine's rows without scoring all of them
    template <typename Barrier> void skim_rows(int ith, const Barrier & barrier, const ggml_tensor * t, int64_t first, int64_t lead) {
        if (ith == 0) sse2skim_begin(skim, act.data(), n, top);
        barrier();
        sse2skim_scan(skim, ith == 0);
        barrier();
        if (ith == 0) time.mark(3, 0);
        sse2skim_choose(skim);
        barrier();
        sse2skim_rescore(skim);
        barrier();
        sse2skim_best(skim, hits[me].data(), lead);
        barrier();
        if (ith) return;
        sse2skim_verify(skim, act.data());
        if (!lead) return;
        scores.resize((size_t) (n * lead)); // the few rows before a multiple of 64
        sse2net_mul(t, act.data(), n, scores.data(), lead, first, lead);
        for (int64_t v = 0; v < n; v++) for (int64_t r = 0; r < lead; r++) {
            split_hit * h = hits[me].data() + v * top, x = { (uint32_t) r, scores[(size_t) (v * lead + r)] };
            if (x.score < h[top - 1].score) continue;
            int64_t i = top - 1;
            for (; i > 0 && h[i - 1].score <= x.score; i--) h[i] = h[i - 1];
            h[i] = x;
        }
    }
    // the thread that uses the chip: copies this machine's rows of the output matrix to it, so that the first pass doesn't have to
    void warm() {
        if (!top) return;
        int64_t first, some;
        const ggml_tensor * t = m->rows(machine::OUTPUT, me, first, some);
        first += some % PIECE; some -= some % PIECE;
        skim = sse2skim_of(t, first, some);
        if (!skim) sse2gpu_layer_stage(&t, &first, &some, 1);
    }

    // any number of threads, the barrier is theirs; false if a machine is lost, `done` says how far this one came
    template <typename Barrier> bool run(int ith, const Barrier & barrier) {
        for (int p = all ? 0 : me; wide_in && p < (all ? parts : me + 1); p++) {
            if (ith == 0) { time.start(); next.store(0, std::memory_order_relaxed); }
            barrier();
            int64_t first, some;
            const ggml_tensor * t = m->rows(machine::INPUT, p, first, some);
            multiply(t, act0.data(), x.data() + from(p), wide, first, some);
            barrier();
            if (ith == 0) time.mark(4, 3);
        }
        for (int64_t b = 0; b < 2 * count; b++) {
            const int64_t il = b / 2;
            const layer & l = layers[il];
            const bool ffn = b & 1, linear = !ffn && l.linear;
            const int kind = ffn ? 2 : linear ? 0 : 1;
            if (ith == 0) {
                time.start();
                for (int p = 0; p < parts; p++) if (here(p)) normalise(p, l, ffn);
                next.store(0, std::memory_order_relaxed);
            }
            barrier();
            if (n == 0) break;
            quantise(l, linear);
            barrier();
            if (ith == 0) exchange_input(il, l, linear, kind);
            barrier();
            if (lost) return false;
            for (int p = all ? 0 : me; p < (all ? parts : me + 1); p++) {
                if (p == me && b < done) continue; // from before a machine was lost
                if (ith == 0) prepare(il, ffn, linear, p, b);
                barrier();
                if (ffn)         { jf->round1(ith, barrier); jf->round2(ith, barrier); }
                else if (linear) { jd->round1(ith, barrier); jd->round2(); barrier(); jd->round3(ith, barrier); }
                else             { ja->round1(ith, barrier); ja->round2(); barrier(); ja->round3(ith, barrier); }
            }
            if (ith == 0) {
                if (!all) done = b + 1;
                exchange_sums(il, !ffn && !linear, b, kind);
                if (b == 2 * count - 2 && !lost && some) crop();
            }
            barrier();
            if (lost) return false;
        }
        if (top && n) {
            if (ith == 0) {
                time.start();
                for (int p = 0; p < parts; p++) if (here(p)) normalise(p, last, false);
                next.store(0, std::memory_order_relaxed);
            }
            barrier();
            quantise(last, false);
            barrier();
            if (ith == 0) exchange_input(count, last, false, 3);
            barrier();
            if (lost) return false;
            for (int p = all ? 0 : me; p < (all ? parts : me + 1); p++) {
                int64_t first, some;
                const ggml_tensor * t = m->rows(machine::OUTPUT, p, first, some);
                const int64_t lead = some % PIECE; // the chip takes rows by 64
                if (p == me && skim) { skim_rows(ith, barrier, t, first, lead); continue; }
                if (ith == 0) {
                    if (scores.size() < (size_t) (n * some)) scores.resize((size_t) (n * some));
                    for (auto & x : piece) x.store(0, std::memory_order_relaxed);
                    const int64_t begin = first + lead, many = some - lead;
                    chips.plan(sse2ffn::chip::SCORES, 1, &t, &begin, &many, p == me ? n : 0, true);
                    if (lead) sse2net_mul(t, act.data(), n, scores.data(), some, first, lead);
                }
                barrier();
                static_assert(TOKENS <= sse2ffn::LOT, "one lot of vectors");
                sse2ffn::share_step(chips, act.data(), piece, 1, chips.here(0), chips.take[0], ith, barrier, [&](int64_t, int64_t r, bool its) {
                    if (its) r += chips.here(0);
                    float * o = scores.data() + lead + r;
                    if (its) chips.get(0, 0, n, r, PIECE, o, some);
                    else sse2net_mul(t, act.data(), n, o, some, first + lead + r, PIECE);
                });
                barrier();
                if (ith == 0) pick(p, some);
            }
            if (ith == 0) time.mark(3, 3);
        }
        if (ith == 0) bring_home();
        barrier();
        return !lost;
    }
};

} // namespace sse2mesh
