// Main machine's side of passes in which the machines exchange directly (see sse2-mesh.h); included by sse2-net-dnet.h.
// Uses the layers and the bookkeeping of sse2-net-dnet.h and sse2-net-attn.h, so passes of either kind can follow each other.
// If a machine is lost in the middle, this one still has its own sums of that pass and repeats only the others' share.
// The draft layer is a second set of its own, with the matrix before it and the scoring after it.
// GGML_SPLIT_MESH=0 switches it off. For tests: GGML_SPLIT_DROP=n loses a helper in the n-th pass at layer GGML_SPLIT_DROP_AT, GGML_SPLIT_SUM=1 prints a checksum of all results.
#pragma once
#include "sse2-mesh.h"
extern "C" void sse2gpu_warm();
#include <arpa/inet.h>
#include <sched.h>

namespace sse2net {

struct mesh_item { dnet * d; attn * a; const ggml_tensor * up, * gate, * down; int64_t each; uint32_t ids[3]; };
struct mesh : sse2mesh::machine {
    using item = mesh_item;
    const matrix * before = nullptr, * after = nullptr; // around the layers
    const ggml_tensor * ids = nullptr;
    uint32_t id = 0;
    std::vector<item> l;
    std::vector<sse2mesh::layer> plain;
    sse2mesh::pass p;
    bool told = false;       // the helpers know it and are connected
    bool keep = false;
    int64_t n_rep = 0;
    std::vector<ggml_fp16_t> box[sse2mesh::MOST];
    long long passes = 0;
    uint64_t sum = 14695981039346656037ull;

    ~mesh() override {
        p.time.print("split");
        if (getenv("GGML_SPLIT_SUM")) fprintf(stderr, "split: mesh %u, %lld passes, checksum %016llx\n", id, passes, (unsigned long long) sum);
    }

    const ggml_tensor * rows(int which, int part, int64_t & first, int64_t & count) override {
        const matrix & x = which == INPUT ? *before : *after;
        first = part * x.each[1]; // the division for batches
        count = part == (int) S.helpers ? x.t->ne[1] - first : x.each[1];
        return x.t;
    }
    // for tests: loses a helper in the middle of a pass
    void lose(int64_t il) {
        static const long long at = (long long) env("GGML_SPLIT_DROP", 0), layer = (long long) env("GGML_SPLIT_DROP_AT", 0);
        if (at && !p.all && passes + 1 == at && il == layer) shutdown(S.peers[S.peers.size() / 2].fd, SHUT_RDWR);
    }
    sse2ffn::job & ffn(int64_t il, int part, int64_t n) override {
        lose(il);
        const item & i = l[(size_t) il];
        const bool mine = part == (int) S.helpers;
        sse2ffn::job & j = F.job;
        j.up = i.up; j.gate = i.gate; j.n = n; j.first = part * i.each;
        j.cols  = mine ? i.up->ne[1] - j.first : i.each;
        j.down  = columns(i.down, j.first, j.cols);
        j.chips = mine;
        return j;
    }
    sse2dnet::job & dnet(int64_t il, int part, int64_t n, const float * gb) override {
        struct dnet & d = *l[(size_t) il].d;
        const bool mine = part == (int) S.helpers;
        sse2dnet::job & j = mine ? N.job : N.other;
        j.l = &d.l;
        heads(il, part, j.first, j.heads);
        j.out = columns(d.out, j.first * d.l.dim, j.heads * d.l.dim);
        j.n = n; j.n_rep = n_rep; j.keep = keep; j.last = true;
        j.step = d.l.all;
        j.gate = gb + j.first;
        j.beta = j.gate + n * d.l.all;
        j.chips = mine;
        return j;
    }
    sse2attn::job & attn(int64_t il, int part, int64_t n) override {
        struct attn & a = *l[(size_t) il].a;
        const bool mine = part == (int) S.helpers;
        if (!p.all || part == 0) {
            A.done.assign((size_t) a.l.kv_all, 0);
            for (auto & h : a.here) for (int64_t t = 0; t < n; t++) h[(size_t) A.plan.cell[t]] = 0; // these cells get new contents
        }
        sse2attn::job & j = mine ? A.job : A.other;
        attn_part(a, j, (size_t) part);
        return j;
    }
    void heads(int64_t il, int part, int64_t & first, int64_t & count) override {
        const struct dnet & d = *l[(size_t) il].d;
        first = dnet_first(d, (size_t) part);
        count = part == (int) S.helpers ? d.l.all - first : d.each;
    }
    // for the copy of the helpers' state; counts once the pass is through
    void input(int64_t il, const std::vector<char> & act, const std::vector<float> & raw) override {
        if (p.all) return;
        struct dnet & d = *l[(size_t) il].d;
        if (d.log.size() == d.logged) d.log.emplace_back();
        step & to = d.log[d.logged];
        to.n = p.n; to.n_rep = n_rep; to.keep = keep; to.raw = true;
        to.act.assign(act.begin(), act.end());
        to.gb.assign(raw.begin(), raw.begin() + (ptrdiff_t) (2 * p.n * d.l.all));
    }
    size_t keys(int64_t il, int part) override {
        const struct attn & a = *l[(size_t) il].a;
        return part == (int) S.helpers ? 0 : (size_t) (p.n * (a.ret1[(size_t) part] - a.ret0[(size_t) part]) * 2 * a.l.dim) * sizeof(ggml_fp16_t);
    }
    char * keys_at(int64_t il, int part) override {
        box[part].resize(keys(il, part) / sizeof(ggml_fp16_t));
        return (char *) box[part].data();
    }
    void keys_here(int64_t il, int part) override {
        struct attn & a = *l[(size_t) il].a;
        const int64_t from = a.ret0[(size_t) part], ret = a.ret1[(size_t) part] - from;
        for (int64_t t = 0; t < p.n; t++) for (int64_t kv = 0; kv < ret; kv++) attn_save(a, from + kv, t, box[part].data() + (t * ret + kv) * 2 * a.l.dim);
    }
};
struct mesh_use { mesh * m; bool clear, some, rep; };

static struct {
    std::vector<std::unique_ptr<mesh>> all;
    std::vector<std::unique_ptr<mesh_use>> uses;
} M;

static void mesh_mark(ggml_tensor *, int, int, void *) { GGML_ABORT("the CPU backend runs this op itself"); }

// once: what the helpers need, and their connections to each other; false if one can't
static bool mesh_tell(mesh & m) {
    if (!S.synced) { sync(); if (S.off) return false; }
    if (S.pending) { drain(); if (S.off) return false; }
    for (auto & i : m.l) {
        if (i.d && !i.d->told) dnet_tell(*i.d);
        if (!S.off && i.a && !i.a->told) attn_tell(*i.a);
        if (S.off) return false;
    }
    std::vector<split_address> where;
    for (auto & q : S.peers) {
        sockaddr_in a = {};
        socklen_t size = sizeof(a);
        if (getpeername(q.fd, (sockaddr *) &a, &size) != 0 || a.sin_family != AF_INET) return false;
        where.push_back({ a.sin_addr.s_addr, a.sin_port });
    }
    std::vector<char> all;
    const auto put = [&](const void * x, size_t bytes) { all.insert(all.end(), (const char *) x, (const char *) x + bytes); };
    put(where.data(), where.size() * sizeof(split_address));
    const split_mesh_ends ends = { m.before ? m.before->id + 1 : 0, m.after ? m.after->id + 1 : 0, (uint32_t) m.p.top, m.p.last.eps,
        m.before ? (uint32_t) held_from(m.before->each, 1) : 0, m.before ? (uint32_t) m.before->each[1] : 0, m.after ? (uint32_t) held_from(m.after->each, 1) : 0, m.after ? (uint32_t) m.after->each[1] : 0 };
    put(&ends, sizeof(ends));
    if (m.after) put(m.p.last.norm[0], (size_t) m.p.wide * sizeof(float));
    for (size_t il = 0; il < m.l.size(); il++) {
        const mesh::item & i = m.l[il];
        const sse2mesh::layer & x = m.plain[il];
        const split_mesh_layer head = { x.linear, i.d ? i.d->id : i.a->id, i.ids[0], i.ids[1], i.ids[2], x.eps };
        put(&head, sizeof(head));
        for (const float * w : x.norm) put(w, (size_t) m.p.wide * sizeof(float));
        if (!x.linear) continue;
        const sse2dnet::gates & g = *x.gates;
        put(g.q.data(), g.q.size());
        put(g.scale.data(), g.scale.size() * sizeof(float));
        put(g.bias, (size_t) g.heads * sizeof(float));
        put(g.a,    (size_t) g.heads * sizeof(float));
    }
    split_msg msg = {};
    msg.magic = SPLIT_MAGIC; msg.kind = SPLIT_MESH_SET; msg.n = (uint32_t) m.p.parts; msg.count = (uint32_t) m.l.size(); msg.ncols = (uint64_t) m.p.wide; msg.top = (uint32_t) m.p.heads;
    msg.first = m.id;
    if (m.id == 0) msg.rows = (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count() ^ (uint64_t) getpid() << 40;
    for (size_t i = 0; i < S.peers.size(); i++) {
        msg.id = (uint32_t) i;
        if (!split_send2(S.peers[i].fd, &msg, sizeof(msg), all.data(), all.size())) { drop("send failed", S.peers[i].name); return false; }
    }
    bool good = true;
    for (auto & q : S.peers) {
        timeout(q.fd, 20);
        split_head h = {};
        if (!split_recv(q.fd, &h, sizeof(h))) { drop("no reply", q.name); return false; }
        timeout(q.fd, 5);
        if (h.n != (uint32_t) m.p.parts) { fprintf(stderr, "split: %s can't reach the other helpers; everything goes through this machine\n", q.name.c_str()); good = false; }
    }
    if (good) fprintf(stderr, "split: the %d machines exchange directly for up to %d tokens at a time in %d layers\n", m.p.parts, (int) sse2mesh::TOKENS, (int) m.l.size());
    return good;
}

// GGML_SPLIT_LOG=1 says which condition kept some layers out, once each
static ggml_tensor * mesh_no(int why) {
    static uint64_t said = 0;
    if (T.on && !(said >> why & 1)) fprintf(stderr, "split: no direct exchange, reason %d\n", why);
    said |= 1ull << why;
    return nullptr;
}

static ggml_tensor * mesh_build(ggml_context * ctx, const ggml_split_layer * layers, int n_layers, ggml_tensor * x, ggml_tensor * pos, ggml_tensor * cells, ggml_tensor * mask, ggml_tensor * want, ggml_tensor * n_rep, bool clear, const ggml_split_ends * ends) {
    static const bool on = env("GGML_SPLIT_MESH", 1) != 0;
    static bool refused = false;
    const int64_t wide = ends ? ends->input->ne[1] : x->ne[0], parts = (int64_t) S.helpers + 1;
    if (!on || refused || S.exact || S.helpers == 0 || parts > sse2mesh::MOST || wide % QK_K || wide / QK_K < parts || x->ne[1] > sse2mesh::TOKENS || x->ne[2] * x->ne[3] != 1 || x->type != GGML_TYPE_F32 || (int64_t) S.most < x->ne[1]) return mesh_no(1);
    if (getenv("GGML_SPLIT_VERIFY")) return mesh_no(2); // compares layer by layer
    const matrix * input = nullptr, * output = nullptr;
    if (ends) {
        // the helpers' rows of the input matrix have to be the rows they keep
        const auto i = S.map.find(ends->input->data), o = S.map.find(ends->output->data);
        if (i == S.map.end() || o == S.map.end() || i->second.whole || o->second.whole || !want || !ggml_is_contiguous(x)) return mesh_no(3);
        input = &i->second; output = &o->second;
        if (ends->input->ne[0] != x->ne[0] || x->ne[0] % QK_K || ends->output->ne[0] != wide || ends->ids->type != GGML_TYPE_I32 || ends->ids->ne[0] != ends->output->ne[1] || !ggml_backend_buffer_is_host(ends->ids->buffer) ||
            ends->norm->type != GGML_TYPE_F32 || ends->norm->ne[0] != wide || !ggml_backend_buffer_is_host(ends->norm->buffer) ||
            ends->top < 1 || output->each[1] < ends->top || output->t->ne[1] - output->each[1] * (parts - 1) < ends->top || output->each[1] % 8) return mesh_no(4);
        for (int64_t p = 0; p < parts; p++) if (wide / QK_K * p / parts * QK_K != p * input->each[1]) return mesh_no(5);
    }
    std::vector<mesh::item> l;
    int64_t heads = 0;
    for (int il = 0; il < n_layers; il++) {
        const ggml_split_layer & y = layers[il];
        mesh::item i = {};
        const auto u = S.map.find(y.up->data), g = S.map.find(y.gate->data), d = S.map.find(y.down->data);
        const bool ready = u != S.map.end() && g != S.map.end() && d != S.map.end() && d->second.whole && !u->second.whole && !g->second.whole &&
            u->second.each[0] == d->second.each[0] && u->second.each[1] == d->second.each[0] && g->second.each[0] == d->second.each[0] && g->second.each[1] == d->second.each[0] &&
            ggml_are_same_shape(y.up, y.gate) && y.up->ne[0] == wide && y.up->ne[1] == y.down->ne[0] && y.down->ne[1] == wide;
        for (const ggml_tensor * w : { y.norm, y.ffn_norm }) if (w->type != GGML_TYPE_F32 || w->ne[0] != wide || !ggml_backend_buffer_is_host(w->buffer)) return mesh_no(6);
        if (!ready) return mesh_no(7);
        if (y.dnet) {
            i.d = dnet_find(y.dnet, wide);
            if (!i.d || !i.d->own_gates || i.d->each == 0 || i.d->out->ne[1] != wide || (heads && heads != i.d->l.all)) return mesh_no(8);
            heads = i.d->l.all;
        } else {
            i.a = attn_find(y.attn, cells, mask);
            if (!i.a || i.a->each == 0 || i.a->out->ne[1] != wide || i.a->l.q->ne[0] != wide) return mesh_no(9);
        }
        i.up = u->second.t; i.gate = g->second.t; i.down = d->second.t; i.each = d->second.each[0];
        i.ids[0] = u->second.id; i.ids[1] = g->second.id; i.ids[2] = d->second.id;
        l.push_back(i);
    }
    mesh * m = nullptr;
    for (auto & k : M.all) if (k->before == input && k->after == output && k->l.size() == l.size() && std::equal(l.begin(), l.end(), k->l.begin(), [](const mesh::item & a, const mesh::item & b) { return a.d == b.d && a.a == b.a && a.down == b.down; })) m = k.get();
    if (!m) {
        if (S.off || M.all.size() >= 2) return mesh_no(10); // a model and its draft layer
        for (auto & k : M.all) if ((k->before != nullptr) == (input != nullptr)) return mesh_no(11);
        std::unique_ptr<mesh> made(new mesh);
        made->l = l;
        made->before = input; made->after = output; made->ids = ends ? ends->ids : nullptr;
        made->id = (uint32_t) M.all.size();
        for (int il = 0; il < n_layers; il++) {
            sse2mesh::layer y;
            y.linear = l[(size_t) il].d != nullptr;
            y.eps    = y.linear ? l[(size_t) il].d->l.eps : l[(size_t) il].a->l.eps;
            y.norm[0] = (const float *) layers[il].norm->data; y.norm[1] = (const float *) layers[il].ffn_norm->data;
            y.gates  = y.linear ? &l[(size_t) il].d->gates : nullptr;
            made->plain.push_back(y);
        }
        sse2mesh::pass & p = made->p;
        p.parts = (int) parts; p.me = p.parts - 1; p.wide = wide; p.heads = heads; p.layers = made->plain.data(); p.count = n_layers; p.m = made.get();
        p.awake = S.spin;
        if (ends) {
            p.wide_in = x->ne[0]; p.top = ends->top;
            p.last.eps = made->plain[0].eps; p.last.norm[0] = (const float *) ends->norm->data;
        }
        p.time_n = T.on ? trace_n : 0;
        if (!mesh_tell(*made)) { refused = true; return mesh_no(12); }
        made->told = true;
        p.warm();
        sse2gpu_warm(); // the word list too, not during the first scoring
        for (const auto & x : S.map) skim_of(x.second);
        M.all.push_back(std::move(made));
        m = M.all.back().get();
    }
    const mesh_use now = { m, clear, want != nullptr, n_rep != nullptr };
    mesh_use * u = nullptr;
    for (auto & k : M.uses) if (k->m == m && k->clear == clear && k->some == now.some && k->rep == now.rep) u = k.get();
    if (!u) M.uses.emplace_back(u = new mesh_use(now));
    ggml_tensor * args[6] = { x, pos, cells, mask };
    int count = 4;
    if (want)  args[count++] = want;
    if (n_rep) args[count++] = n_rep;
    const int64_t columns = ends ? want->ne[0] + (want->ne[0] * 2 * ends->top + wide - 1) / wide : x->ne[1];
    return ggml_custom_4d(ctx, GGML_TYPE_F32, wide, std::max<int64_t>(1, columns), 1, 1, args, count, mesh_mark, GGML_N_TASKS_MAX, u);
}

// thread 0: the input of a pass, for the whole of it or to do it again here
static void mesh_input(mesh & m, const ggml_tensor * x) {
    m.p.n = x->ne[1];
    m.p.x.resize((size_t) (m.p.n * m.p.wide));
    if (m.before) {
        const int64_t in = m.p.wide_in;
        for (int64_t v = 0; v < m.p.n; v += 4) sse2ffn::pack((const float *) x->data + v * in, in, std::min<int64_t>(4, m.p.n - v), m.p.act0.data() + (size_t) (v * (in / QK_K)) * sizeof(block_q8_K), 0, in);
        return;
    }
    for (int64_t v = 0; v < m.p.n; v++) memcpy(m.p.x.data() + v * m.p.wide, (const char *) x->data + (size_t) v * x->nb[1], (size_t) m.p.wide * sizeof(float));
}

// thread 0: everything before the first block
static void mesh_begin(mesh & m, const mesh_use & u, const ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0], * want = u.some ? dst->src[4] : nullptr, * n_rep = u.rep ? dst->src[u.some ? 5 : 4] : nullptr;
    sse2mesh::pass & p = m.p;
    const int64_t n = x->ne[1];
    p.start(n);
    p.some = u.some;
    p.want.clear();
    if (want) p.want.assign((const int32_t *) want->data, (const int32_t *) want->data + ggml_nelements(want));
    m.n_rep = n_rep && !u.clear ? *(const int32_t *) n_rep->data : 0;
    m.keep  = false;
    if (!S.off && S.pending) drain();
    N.part.resize(S.helpers + 1);
    A.part.resize(S.helpers + 1);
    bool planned = false;
    for (auto & i : m.l) {
        if (i.d) {
            dnet & d = *i.d;
            GGML_ASSERT(d.l.s && m.n_rep >= 0 && m.n_rep <= d.l.pend);
            m.keep = n >= 2 && n <= d.l.pend; // the rule of llama_memory_recurrent::find_slot
            if (u.clear) dnet_empty(d);
            if (!S.off) dnet_ready(d, u.clear);
        } else {
            GGML_ASSERT(i.a->keys);
            if (!planned) { attn_plan(*i.a, dst->src[1], dst->src[2], dst->src[3], nullptr, n); A.turns.get(i.a->l, A.plan.pos, n); }
            planned = true;
            if (!S.off) attn_ready(*i.a);
        }
    }
    mesh_input(m, x);
    p.all = S.off;
    if (p.all) return;
    split_msg msg = {};
    msg.magic = SPLIT_MAGIC; msg.kind = SPLIT_MESH; msg.id = m.id; msg.n = (uint32_t) n; msg.first = (uint32_t) m.n_rep; msg.top = (m.keep ? 1 : 0) | (u.clear ? 2 : 0);
    msg.count = planned ? (uint32_t) A.plan.raw.size() : 0; msg.first2 = p.some; msg.count2 = (uint32_t) p.want.size();
    for (size_t i = 0; i < S.peers.size(); i++) {
        p.fd[i] = S.peers[i].fd;
        iovec v[3 + sse2mesh::TOKENS];
        v[0] = { &msg, sizeof(msg) };
        v[1] = { A.plan.raw.data(), msg.count * sizeof(int32_t) };
        v[2] = { p.want.data(), p.want.size() * sizeof(int32_t) };
        if (m.before) v[3] = { p.act0.data(), p.act0_bytes() };
        for (int64_t t = 0; !m.before && t < n; t++) v[3 + t] = { p.x.data() + t * p.wide + p.from((int) i), (size_t) (p.to((int) i) - p.from((int) i)) * sizeof(float) };
        if (!split_send_all(S.peers[i].fd, v, (int) (3 + (m.before ? 1 : n)))) { drop("send failed", S.peers[i].name); p.all = true; return; }
    }
}

// thread 0: the normalised result, the best scores of all machines and what they stand for
static void mesh_best(const mesh & m, ggml_tensor * dst) {
    const sse2mesh::pass & p = m.p;
    float * h = (float *) dst->data, * score = h + p.n * p.wide;
    int32_t * id = (int32_t *) (score + p.n * p.top);
    std::vector<std::pair<float, int64_t>> all;
    for (int64_t v = 0; v < p.n; v++) {
        const float * x = p.x.data() + v * p.wide;
        double sum = 0;
        for (int64_t i = 0; i < p.wide; i++) sum += (double) (x[i] * x[i]);
        const float f = 1.0f / sqrtf((float) (sum / (double) p.wide) + p.last.eps);
        for (int64_t i = 0; i < p.wide; i++) h[v * p.wide + i] = x[i] * p.last.norm[0][i] * f;
        all.clear();
        for (int q = 0; q < p.parts; q++) for (int64_t i = 0; i < p.top; i++) {
            const split_hit & a = p.hits[q][(size_t) (v * p.top + i)];
            all.push_back({ -a.score, q * m.after->each[1] + std::min<int64_t>(a.row, m.after->t->ne[1] - 1) }); // sorts by falling score, then by row
        }
        std::partial_sort(all.begin(), all.begin() + (ptrdiff_t) p.top, all.end());
        for (int64_t i = 0; i < p.top; i++) {
            score[v * p.top + i] = -all[(size_t) i].first;
            id[v * p.top + i] = ((const int32_t *) m.ids->data)[std::min(all[(size_t) i].second, m.after->t->ne[1] - 1)];
        }
    }
}

// GGML_SPLIT_URGENT=1: the threads go before ordinary programs during a pass, as the helpers' do; needs CAP_SYS_NICE
static void mesh_urgent(bool on) {
    static const bool wanted = env("GGML_SPLIT_URGENT", 0) != 0;
    static std::atomic<bool> refused { false };
    if (!wanted || refused) return;
    sched_param s = {};
    s.sched_priority = on ? 1 : 0;
    if (sched_setscheduler(0, on ? SCHED_FIFO : SCHED_OTHER, &s) != 0 && !refused.exchange(true)) perror("split: urgent");
}

// all threads: one pass
static bool mesh_compute(const ggml_compute_params * params, ggml_tensor * dst, const mesh_use & u) {
    mesh & m = *u.m;
    sse2mesh::pass & p = m.p;
    const int ith = params->ith;
    const ggml_tensor * x = dst->src[0];
    const auto barrier = [&] { ggml_barrier(params->threadpool); };
    if (ith == 0) mesh_begin(m, u, dst);
    mesh_urgent(true);
    barrier();
    while (true) {
        if (p.all) for (auto & i : m.l) if (i.d) { // without helpers: their state up to this pass
            dnet_replay(*i.d, ith, false, barrier);
            barrier();
            if (ith == 0) { empty_log(*i.d); i.d->theirs = false; }
            barrier();
        }
        if (p.run(ith, barrier)) break;
        if (ith == 0) {
            drop("no reply", S.peers[(size_t) p.who].name);
            mesh_input(m, x);
            p.all = true; p.lost = false; p.time.on = false;
        }
        barrier();
    }
    mesh_urgent(false);
    if (ith != 0) return true;
    if (m.after) mesh_best(m, dst);
    for (int64_t v = 0; !m.after && v < p.n; v++) memcpy((char *) dst->data + (size_t) (p.some ? p.want[(size_t) v] : v) * dst->nb[1], p.x.data() + v * p.wide, (size_t) p.wide * sizeof(float));
    static const bool sum = getenv("GGML_SPLIT_SUM") != nullptr;
    for (int64_t i = 0; sum && i < p.n * p.wide; i++) { uint32_t b; memcpy(&b, &p.x[(size_t) i], 4); m.sum = (m.sum ^ b) * 1099511628211ull; }
    m.passes++;
    if (p.all) return true;
    for (auto & i : m.l) if (i.d) { i.d->logged++; i.d->tokens += x->ne[1]; }
    S.calls++;
    S.batches += x->ne[1] > 1;
    return true;
}

} // namespace sse2net
