// Main machine's side of whole delta-net layers (see sse2-dnet.h); included by sse2-net.h.
// Each helper keeps the running state of its own heads. This machine holds an older copy of it in llama.cpp's memory and the inputs
// since then, so it can rebuild the state exactly when a helper is lost. GGML_SPLIT_KEEP = tokens between copies.
// GGML_SPLIT_GDN=0 shares these layers matrix by matrix, 2 uses this path without helpers too, GGML_SPLIT_OWN_GDN = share kept here.
#pragma once
#include "ggml-split-dnet.h"
#include "sse2-dnet.h"

namespace sse2net {

struct step { // one input of a layer
    int64_t n, n_rep;
    bool keep;
    std::vector<char> act;
    std::vector<float> gb; // gates then betas, [n][heads] each
    bool raw = false;      // only the sums behind them so far, [n][2 * heads]
};

struct dnet {
    sse2dnet::layer l;       // all heads, in llama.cpp's own memory
    const ggml_tensor * in, * z, * out; // z is in itself where one matrix holds all four
    std::vector<float> ker;
    sse2dnet::gates gates;
    bool own_gates = false;  // computed inside the op, not by the graph
    int64_t each = 0;        // heads per helper
    uint32_t id;
    bool told = false;       // the helpers have the small weights
    bool theirs = false;     // the helpers' state is up to date; if not, the copy here is
    std::vector<step> log;   // log[0, logged) lead from the copy here to the helpers' state
    size_t logged = 0;
    int64_t tokens = 0;      // in the log
    long long runs = 0;
};
struct use { dnet * d; bool clear; };

static struct {
    std::vector<std::unique_ptr<dnet>> all;
    std::vector<std::unique_ptr<use>> uses;
    sse2dnet::job job, other;              // this machine's heads; a helper's heads when they have to be computed here
    step now;
    std::vector<std::vector<float>> part;  // the helpers' sums in order, then this machine's
    std::vector<float> box, theirs;
    std::vector<char> head;
    std::vector<block_q8_0> x8;            // a token's input as the gates' matrices need it
    std::vector<float> x8_scale;
    std::atomic<int64_t> next;
    bool here = false, check = false;      // compute the helpers' heads here: instead of them, or to compare
} N;

static trace TN = { "delta-net layer", { "input, gates", "send", "q k v z", "heads", "output", "wait for helpers", "add up" } };

static void empty_log(dnet & d) { d.logged = 0; d.tokens = 0; }

// forget everything, here
static void dnet_empty(dnet & d) {
    memset(d.l.s, 0, (size_t) (d.l.wide() * d.l.dim) * sizeof(float));
    memset(d.l.hist, 0, (size_t) (d.l.times() * 3 * d.l.wide()) * sizeof(float));
    if (d.l.pend) {
        memset(d.l.pk,  0, (size_t) (d.l.pend * d.l.wide()) * sizeof(float));
        memset(d.l.pv,  0, (size_t) (d.l.pend * d.l.wide()) * sizeof(float));
        memset(d.l.pgb, 0, (size_t) (2 * d.l.pend * d.l.all) * sizeof(float));
    }
    empty_log(d);
}

static int64_t dnet_first(const dnet & d, size_t part) { return (int64_t) part * d.each; }

// a helper's state laid out as it travels
static sse2dnet::layer boxed(const dnet & d) {
    sse2dnet::layer b = d.l;
    b.all = d.each;
    N.box.resize(b.floats());
    b.place(N.box.data());
    return b;
}

static bool dnet_ask(const peer & p, const dnet & d, uint32_t kind) {
    split_msg m = {};
    m.magic = SPLIT_MAGIC; m.kind = kind; m.id = d.id;
    return split_send(p.fd, &m, sizeof(m));
}

// the small weights, once
static void dnet_tell(dnet & d) {
    const int64_t w = d.each * d.l.dim;
    for (size_t i = 0; i < S.peers.size(); i++) {
        split_msg m = {};
        m.magic = SPLIT_MAGIC; m.kind = SPLIT_DNET_SET; m.id = d.id; m.first = S.map.find(d.in->data)->second.id; m.first2 = S.map.find(d.z->data)->second.id; m.count = S.map.find(d.out->data)->second.id;
        m.n = (uint32_t) d.each; m.top = (uint32_t) d.l.dim; m.also = (uint32_t) d.l.taps; m.unused = (uint32_t) d.l.pend;
        std::vector<float> f(1, d.l.eps);
        f.insert(f.end(), d.l.norm, d.l.norm + d.l.dim);
        for (int64_t k = 0; k < d.l.taps; k++) for (int64_t p = 0; p < 3; p++) {
            const float * from = d.l.ker + (k * 3 + p) * d.l.wide() + (int64_t) i * w;
            f.insert(f.end(), from, from + w);
        }
        if (!split_send2(S.peers[i].fd, &m, sizeof(m), f.data(), f.size() * sizeof(float))) { drop("send failed", S.peers[i].name); return; }
    }
    d.told = true;
    d.theirs = false;
}

// the copy here to the helpers
static void dnet_push(dnet & d) {
    const sse2dnet::layer b = boxed(d);
    for (size_t i = 0; i < S.peers.size(); i++) {
        sse2dnet::copy_heads(b, 0, d.l, dnet_first(d, i), d.each);
        if (!dnet_ask(S.peers[i], d, SPLIT_DNET_PUT) || !split_send(S.peers[i].fd, N.box.data(), N.box.size() * sizeof(float))) { drop("send failed", S.peers[i].name); return; }
    }
    d.theirs = true;
    empty_log(d);
}

// the helpers' state to the copy here, or only compare the two; false if a helper is lost, the copy is then as old as before
static bool dnet_pull(dnet & d, bool compare = false) {
    if (S.pending) { drain(); if (S.off) return false; }
    const sse2dnet::layer b = boxed(d);
    std::vector<float> got(N.box.size() * S.peers.size());
    for (auto & p : S.peers) if (!dnet_ask(p, d, SPLIT_DNET_GET)) { drop("send failed", p.name); return false; }
    for (size_t i = 0; i < S.peers.size(); i++) {
        split_head h = {};
        if (!split_recv(S.peers[i].fd, &h, sizeof(h), S.spin) || h.n != N.box.size() || !split_recv(S.peers[i].fd, got.data() + i * N.box.size(), N.box.size() * sizeof(float))) {
            drop("no state", S.peers[i].name);
            return false;
        }
    }
    for (size_t i = 0; i < S.peers.size(); i++) {
        const float * from = got.data() + i * N.box.size();
        if (compare) {
            sse2dnet::copy_heads(b, 0, d.l, dnet_first(d, i), d.each);
            long long bad = 0;
            for (size_t k = 0; k < N.box.size(); k++) bad += memcmp(from + k, N.box.data() + k, sizeof(float)) != 0;
            S.checked += (long long) N.box.size();
            S.differ  += bad;
            if (bad) fprintf(stderr, "split: delta-net layer %u, %s: %lld of %zu numbers of the state differ\n", d.id, S.peers[i].name.c_str(), bad, N.box.size());
        } else {
            memcpy(N.box.data(), from, N.box.size() * sizeof(float));
            sse2dnet::copy_heads(d.l, dnet_first(d, i), b, 0, d.each);
        }
    }
    if (!compare) empty_log(d);
    return true;
}

// a job for the heads of one part, with input s
static void dnet_job(dnet & d, sse2dnet::job & j, size_t part, const step & s, bool last) {
    j.l = &d.l;
    j.first = dnet_first(d, part);
    j.heads = part == S.helpers ? d.l.all - j.first : d.each;
    j.out   = columns(d.out, j.first * d.l.dim, j.heads * d.l.dim);
    j.n = s.n; j.n_rep = s.n_rep; j.keep = s.keep; j.last = last;
    j.act  = s.act.data();
    j.step = d.l.all;
    j.gate = s.gb.data() + j.first;
    j.beta = j.gate + s.n * d.l.all;
    j.sum  = N.part[part].data();
    j.chips = part == S.helpers;
    j.parts.box = nullptr;
    j.prepare();
}

// the gates and betas of a step that only has the sums behind them
static void dnet_settle(const dnet & d, step & s) {
    if (!s.raw) return;
    const std::vector<float> sums(s.gb);
    const int64_t H = d.l.all;
    for (int64_t v = 0; v < s.n; v++) d.gates.finish(sums.data() + v * 2 * H, 0, H, s.gb.data() + v * H, s.gb.data() + (s.n + v) * H);
    s.raw = false;
}

// the helpers' heads computed here, by all threads: the inputs in the log, then (now) the present one, whose sums are kept
template <typename Barrier>
static void dnet_replay(dnet & d, int ith, bool now, const Barrier & barrier) {
    const size_t steps = d.logged + now;
    for (size_t i = 0; i < S.helpers; i++) for (size_t k = 0; k < steps; k++) {
        const bool last = k == d.logged;
        if (ith == 0 && !last) dnet_settle(d, d.log[k]);
        if (ith == 0) dnet_job(d, N.other, i, last ? N.now : d.log[k], last);
        barrier();
        N.other.round1(ith, barrier);
        N.other.round2(); barrier();
        N.other.round3(ith, barrier);
    }
}

// everything here is up to date afterwards; called outside of a calculation
static void dnet_fetch(const ggml_tensor * s) {
    for (auto & d : N.all) if (d->l.s && d->l.s == s->data && d->logged) {
        if (!S.off && dnet_pull(*d)) return;
        dnet_replay(*d, 0, false, [] {});
        empty_log(*d);
    }
}
static void dnet_changed(const ggml_tensor * s) {
    for (auto & d : N.all) if (d->l.s && d->l.s == s->data) { d->theirs = false; empty_log(*d); }
}
static void dnet_release(const ggml_tensor * s) {
    for (auto & d : N.all) if (d->l.s && d->l.s == s->data) { d->l.s = nullptr; d->theirs = false; empty_log(*d); }
}

static void dnet_mark(ggml_tensor *, int, int, void *) { GGML_ABORT("the CPU backend runs this op itself"); }

// this layer, or null if it can't be shared as a whole; cols: numbers of its input
static dnet * dnet_find(const ggml_split_dnet_layer * a, int64_t cols) {
    static const int mode = (int) env("GGML_SPLIT_GDN", 1);
    const ggml_tensor * z_in = a->z ? a->z : a->qkv;
    if (mode == 0 || !a->qkv->data || !z_in->data || !a->out->data || !a->s->data) return nullptr;
    const auto in = S.map.find(a->qkv->data), z = S.map.find(z_in->data), out = S.map.find(a->out->data);
    const bool held = in != S.map.end() && z != S.map.end() && out != S.map.end() && in->second.whole && z->second.whole && out->second.whole;
    if (!held && (mode != 2 || S.tried)) {
        static bool said = false;
        if (!said && S.helpers > 0) not_whole("delta-net", "the helpers don't hold their matrices in blocks of 256 columns: too small, or this many machines need a larger GGML_SPLIT_OWN_GDN");
        said = said || S.helpers > 0;
        return nullptr;
    }
    const int64_t wide = a->out->ne[0], heads = a->n_head, dim = wide / heads, taps = a->conv->ne[0], pend = a->pk ? a->pk->ne[0] / wide : 0;
    const char * why = nullptr;
    if (a->s->ne[1] != 1 || a->r->ne[1] != 1) why = "there is more than one sequence";
    else if (dim * heads != wide || QK_K % dim || dim % 32 || a->qkv->ne[1] != (a->z ? 3 : 4) * wide || (a->z && (a->z->ne[1] != wide || a->z->ne[0] != a->qkv->ne[0])) || a->conv->ne[1] != 3 * wide || a->s->ne[0] != wide * dim ||
             a->r->ne[0] != 3 * wide * (taps - 1 + pend) || a->out->ne[1] % sse2ffn::PIECE || (held && (in->second.each[0] != out->second.each[0] || z->second.each[0] != out->second.each[0]))) why = "of its shape";
    else if (a->conv->type != GGML_TYPE_F32 || a->norm->type != GGML_TYPE_F32 || a->s->type != GGML_TYPE_F32 || a->r->type != GGML_TYPE_F32 ||
             (pend && (a->pk->type != GGML_TYPE_F32 || a->pv->type != GGML_TYPE_F32 || a->pgb->type != GGML_TYPE_F32))) why = "of its number types";
    if (!why && !held && !(packed(a->qkv) && packed(z_in) && packed(a->out))) why = "of the types of its matrices";
    dnet * d = nullptr;
    for (auto & k : N.all) if (k->in->data == a->qkv->data) d = k.get();
    if (!why && d && d->l.s && d->l.s != a->s->data) why = "another context uses the helpers";
    if (why) {
        static bool said = false;
        if (!said) fprintf(stderr, "split: delta-net layers are not shared because %s; GGML_SPLIT_GDN=0 shares their matrices one by one\n", why);
        said = true;
        return nullptr;
    }
    if (!d) {
        N.all.emplace_back(d = new dnet);
        d->id   = (uint32_t) N.all.size() - 1;
        d->in   = held ? in->second.t : a->qkv;
        d->z    = held ? z->second.t : z_in;
        d->out  = held ? out->second.t : a->out;
        d->each = held ? in->second.each[0] / dim : 0;
        d->ker.resize((size_t) (taps * 3 * wide));
        for (int64_t c = 0; c < 3 * wide; c++) for (int64_t k = 0; k < taps; k++) d->ker[(size_t) (k * 3 * wide + c)] = ((const float *) a->conv->data)[c * taps + k];
        d->l.in = d->in; d->l.z = d->z; d->l.ker = d->ker.data(); d->l.norm = (const float *) a->norm->data;
        d->l.all = heads; d->l.dim = dim; d->l.taps = taps; d->l.eps = a->eps;
        static const bool inside = env("GGML_SPLIT_GATES", 1) != 0;
        d->own_gates = inside && a->alpha && a->alpha->ne[1] == heads && a->alpha->ne[0] == cols && d->gates.set(a->alpha, a->beta, a->dt, a->a);
    }
    if (!d->l.s) {
        if (d->l.pend != pend) d->told = false;
        d->l.pend = pend;
        d->l.by_channel = pend == 0;
        d->l.s = (float *) a->s->data; d->l.hist = (float *) a->r->data;
        if (pend) { d->l.pk = (float *) a->pk->data; d->l.pv = (float *) a->pv->data; d->l.pgb = (float *) a->pgb->data; }
    }
    return d;
}

static ggml_tensor * dnet_build(ggml_context * ctx, const ggml_split_dnet_layer * a, ggml_tensor * x, ggml_tensor * gate, ggml_tensor * beta, ggml_tensor * n_rep, bool clear) {
    dnet * d = dnet_find(a, x->ne[0]);
    if (!d) return nullptr;
    use * u = nullptr;
    for (auto & k : N.uses) if (k->d == d && k->clear == clear) u = k.get();
    if (!u) N.uses.emplace_back(u = new use { d, clear });
    ggml_tensor * args[4] = { x };
    int count = 1;
    if (!d->own_gates) { args[count++] = gate; args[count++] = beta; }
    if (n_rep) args[count++] = n_rep;
    return ggml_custom_4d(ctx, GGML_TYPE_F32, a->out->ne[1], x->ne[1], 1, 1, args, count, dnet_mark, GGML_N_TASKS_MAX, u);
}

// thread 0: bring the helpers' state up to date if need be
static void dnet_ready(dnet & d, bool clear) {
    static const int64_t most = (int64_t) env("GGML_SPLIT_KEEP", 256);
    if (!d.told) { dnet_tell(d); if (S.off) return; }
    if (clear) { d.theirs = true; empty_log(d); }
    else if (!d.theirs) dnet_push(d);
    else if (d.tokens >= most) dnet_pull(d);
}

// thread 0: the same, then the input to each of them
static void dnet_send(dnet & d, bool clear) {
    if (!S.synced) { sync(); if (S.off) return; }
    if (S.pending) { drain(); if (S.off) return; }
    dnet_ready(d, clear);
    if (S.off) return;
    const step & s = N.now;
    for (auto & p : S.peers) split_window(p.fd, s.n);
    const size_t vec = (size_t) (d.in->ne[0] / QK_K) * sizeof(block_q8_K), bytes = (size_t) split_vectors(s.n) * vec, group = (size_t) split_dnet_group(s.n, s.keep) * vec;
    split_msg m = {};
    m.magic = SPLIT_MAGIC; m.kind = SPLIT_DNET; m.type = !S.exact; m.id = d.id; m.n = (uint32_t) s.n; m.first = (uint32_t) s.n_rep; m.top = (s.keep ? 1 : 0) | (clear ? 2 : 0);
    const size_t row = (size_t) d.each * sizeof(float);
    N.head.resize(sizeof(m) + 2 * (size_t) s.n * row);
    memcpy(N.head.data(), &m, sizeof(m));
    for (size_t i = 0; i < S.peers.size(); i++) {
        for (int64_t t = 0; t < 2 * s.n; t++) memcpy(N.head.data() + sizeof(m) + (size_t) t * row, s.gb.data() + t * d.l.all + dnet_first(d, i), row);
        if (!split_send2(S.peers[i].fd, N.head.data(), N.head.size(), s.act.data(), std::min(group, bytes))) { drop("send failed", S.peers[i].name); return; }
    }
    for (size_t at = group; at < bytes; at += group) {
        for (auto & p : S.peers) if (!split_send(p.fd, s.act.data() + at, std::min(group, bytes - at))) { drop("send failed", p.name); return; }
    }
    S.t0 = std::chrono::steady_clock::now();
}

// thread 0: the helpers' sums; sets N.here if their heads have to be computed here
static void dnet_finish(dnet & d) {
    const auto t1 = std::chrono::steady_clock::now();
    const step & s = N.now;
    const size_t count = (size_t) (s.n * d.out->ne[1]);
    std::string who;
    float ms = 0;
    N.here = S.off && S.helpers > 0;
    for (size_t i = 0; i < S.peers.size() && who.empty(); i++) {
        split_head h = {};
        errno = 0;
        if (!split_recv(S.peers[i].fd, &h, sizeof(h), S.spin) || h.n != count || !receive_sums(S.peers[i].fd, N.part[i].data(), s.n, s.n, split_dnet_group(s.n, s.keep), d.out->ne[1])) who = S.peers[i].name;
        ms = std::max(ms, h.ms);
    }
    if (!who.empty()) { drop("no reply", who); N.here = true; }
    if (N.here || S.peers.empty()) return;
    S.calls++; S.ops++;
    S.batches += s.n > 1;
    S.own    += std::chrono::duration<double>(t1 - S.t0).count();
    S.wait   += std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    S.helper += ms;
    static const bool check = getenv("GGML_SPLIT_VERIFY") != nullptr;
    if ((N.check = check)) { // recompute every helper's sums; the copy here then stays up to date
        N.theirs.resize(S.peers.size() * count);
        for (size_t i = 0; i < S.peers.size(); i++) memcpy(N.theirs.data() + i * count, N.part[i].data(), count * sizeof(float));
        return;
    }
    if (d.log.size() == d.logged) d.log.emplace_back();
    step & to = d.log[d.logged++];
    to.n = s.n; to.n_rep = s.n_rep; to.keep = s.keep; to.raw = false;
    to.act.assign(s.act.begin(), s.act.end());
    to.gb.assign(s.gb.begin(), s.gb.end());
    d.tokens += s.n;
}

// thread 0, GGML_SPLIT_VERIFY=1: what the helpers sent against what came out here
static void dnet_compare(dnet & d) {
    const size_t count = (size_t) (N.now.n * d.out->ne[1]);
    for (size_t i = 0; i < S.helpers; i++) for (size_t k = 0; k < count; k++) {
        const float there = N.theirs[i * count + k], here = N.part[i][k];
        if (memcmp(&there, &here, sizeof(float)) == 0) continue;
        if (S.differ++ % 1000 < 3) fprintf(stderr, "split: %s, %s: token %zu of %d, row %zu: %.9g there, %.9g here\n", d.out->name, S.peers[i].name.c_str(), k / (size_t) d.out->ne[1], (int) N.now.n, k % (size_t) d.out->ne[1], there, here);
        S.worst = std::fmax(S.worst, std::fabs((double) there - here));
    }
    S.checked += (long long) (S.helpers * count);
    if (++d.runs % 16 == 0) dnet_pull(d, true);
}

} // namespace sse2net
#include "sse2-net-mesh.h"

extern "C" const struct ggml_split_dnet * sse2dnet_api(void); // for ggml-cpu.cpp
extern "C" bool sse2dnet_compute(const struct ggml_compute_params * params, struct ggml_tensor * dst); // for ggml-cpu.c
extern "C" const struct ggml_split_dnet * sse2dnet_api(void) {
    static const ggml_split_dnet api = { sse2net::dnet_build, sse2net::dnet_fetch, sse2net::dnet_changed, sse2net::dnet_release, sse2net::attn_build, sse2net::attn_changed, sse2net::attn_release, sse2net::mesh_build };
    return &api;
}

// all threads: one delta-net or attention layer; false if the op is something else
extern "C" bool sse2dnet_compute(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    using namespace sse2net;
    ggml_custom_op_params op;
    memcpy(&op, dst->op_params, sizeof(op));
    if (op.fun == attn_mark) return attn_compute(params, dst, *(attn *) op.userdata);
    if (op.fun == mesh_mark) return mesh_compute(params, dst, *(const mesh_use *) op.userdata);
    if (op.fun != dnet_mark) return false;
    const use & u = *(const use *) op.userdata;
    dnet & d = *u.d;
    const ggml_tensor * x = dst->src[0];
    const int ith = params->ith;
    const int64_t n = x->ne[1], cols = x->ne[0], rows_out = d.out->ne[1], H = d.l.all;
    const size_t vec = (size_t) (cols / QK_K) * sizeof(block_q8_K);
    const auto barrier = [&] { ggml_barrier(params->threadpool); };
    const bool one = ith == 0 && n == trace_n;
    if (one) TN.start();
    if (ith == 0) {
        const ggml_tensor * gate = d.own_gates ? nullptr : dst->src[1], * beta = d.own_gates ? nullptr : dst->src[2], * n_rep = dst->src[d.own_gates ? 1 : 3];
        GGML_ASSERT(d.l.s && ggml_is_contiguous(x) && ggml_nrows(x) == n && (!gate || (ggml_is_contiguous(gate) && ggml_is_contiguous(beta))));
        N.part.resize(S.helpers + 1);
        for (auto & p : N.part) if (p.size() < (size_t) (n * rows_out)) p.resize((size_t) (n * rows_out));
        step & s = N.now;
        s.n     = n;
        s.n_rep = n_rep && !u.clear ? *(const int32_t *) n_rep->data : 0;
        s.keep  = n >= 2 && n <= d.l.pend; // the rule of llama_memory_recurrent::find_slot
        s.act.resize((size_t) split_vectors(n) * vec);
        s.gb.resize((size_t) (2 * n * H));
        if (gate) {
            memcpy(s.gb.data(), gate->data, (size_t) (n * H) * sizeof(float));
            memcpy(s.gb.data() + n * H, beta->data, (size_t) (n * H) * sizeof(float));
        }
        const size_t blocks = (size_t) (cols / QK8_0);
        N.x8.resize((size_t) params->nth * blocks);
        N.x8_scale.resize((size_t) params->nth * blocks);
        N.next.store(0, std::memory_order_relaxed);
        GGML_ASSERT(s.n_rep >= 0 && s.n_rep <= d.l.pend);
        if (u.clear) dnet_empty(d);
        N.here = N.check = false;
        dnet_job(d, N.job, S.helpers, s, true);
    }
    barrier();
    const auto quantise = [&](int64_t v, int slot) { // for the gates
        const size_t blocks = (size_t) (cols / QK8_0);
        block_q8_0 * q = N.x8.data() + (size_t) slot * blocks;
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float((const float *) x->data + v * cols, q, cols);
        for (size_t b = 0; b < blocks; b++) N.x8_scale[(size_t) slot * blocks + b] = ggml_fp16_to_fp32(q[b].d);
    };
    const auto gates = [&](int64_t v, int slot, int64_t from, int64_t to) {
        const size_t at = (size_t) slot * (size_t) (cols / QK8_0);
        d.gates.run(N.x8.data() + at, N.x8_scale.data() + at, from, to, N.now.gb.data() + v * H, N.now.gb.data() + (n + v) * H);
    };
    const bool both = n == 1 && d.own_gates && params->nth == 2; // a single token: one thread per format, then the gates' rows shared out
    for (int64_t v = 4 * ith; v < n; v += 4 * params->nth) {
        sse2ffn::pack((const float *) x->data + v * cols, cols, std::min<int64_t>(4, n - v), N.now.act.data() + (size_t) v * vec, 0, cols);
    }
    if (both) {
        if (ith == 1) quantise(0, 0);
        barrier();
        for (int64_t i; (i = N.next.fetch_add(4, std::memory_order_relaxed)) < 2 * H;) gates(0, 0, i, std::min(i + 4, 2 * H));
    } else if (d.own_gates) {
        for (int64_t v; (v = N.next.fetch_add(1, std::memory_order_relaxed)) < n;) { quantise(v, ith); gates(v, ith, 0, 2 * H); }
    }
    barrier();
    if (one) TN.mark(0);
    if (ith == 0 && !S.peers.empty()) dnet_send(d, u.clear);
    if (one) TN.mark(1);
    N.job.round1(ith, barrier);
    if (one) TN.mark(2);
    N.job.round2(); barrier();
    if (one) TN.mark(3);
    N.job.round3(ith, barrier);
    if (one) TN.mark(4);
    if (ith == 0) dnet_finish(d);
    if (one) TN.mark(5);
    barrier();
    if (N.here || N.check) {
        dnet_replay(d, ith, true, barrier);
        if (ith == 0) {
            for (size_t i = 0; i < S.helpers; i++) round_sums(N.part[i], n, rows_out);
            if (N.check) dnet_compare(d); else { empty_log(d); d.theirs = false; }
        }
        barrier();
    }
    add_parts(params, N.part, dst, n, rows_out);
    if (one) TN.mark(6);
    return true;
}
