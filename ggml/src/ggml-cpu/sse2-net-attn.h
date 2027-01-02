// Main machine's side of whole attention layers (see sse2-attn.h); included by sse2-net.h.
// llama.cpp's own cache here stays complete: helpers send back the keys and values this machine doesn't compute itself. So nothing is
// lost with a helper, and tokens a helper lacks (after loading a saved conversation) are sent to it when they are first read.
// GGML_SPLIT_ATTN=0 shares these layers matrix by matrix, 2 uses this path without helpers too, GGML_SPLIT_OWN_ATTN = share kept here.
#pragma once
#include "ggml-split-dnet.h"
#include "sse2-attn.h"
#include "ggml-quants.h"
#include "quants.h"

namespace sse2net {

struct attn {
    sse2attn::layer l;
    const ggml_tensor * out;
    std::vector<float> norms;           // of q, then of k
    char * keys, * values;              // llama.cpp's cache: [cells][key heads][dim]
    ggml_type type;                     // of its numbers: 16 bits, or 8 bits in blocks of 32 (Q8_0)
    size_t head_bytes() const { return ggml_row_size(type, l.dim); }
    size_t at(int64_t kv, int64_t cell) const { return (size_t) (cell * l.kv_all + kv) * head_bytes(); }
    void put(char * to, const ggml_fp16_t * h) const {
        if (type == GGML_TYPE_F16) { memcpy(to, h, head_bytes()); return; }
        float x[sse2attn::MAX_DIM];
        ggml_cpu_fp16_to_fp32(h, x, l.dim);
        quantize_row_q8_0(x, to, l.dim);
    }
    void get(const char * from, float * x) const {
        if (type == GGML_TYPE_F16) ggml_cpu_fp16_to_fp32((const ggml_fp16_t *) from, x, l.dim);
        else dequantize_row_q8_0((const block_q8_0 *) from, x, l.dim);
    }
    void get16(const char * from, ggml_fp16_t * h) const {
        if (type == GGML_TYPE_F16) { memcpy(h, from, head_bytes()); return; }
        float x[sse2attn::MAX_DIM];
        get(from, x);
        ggml_cpu_fp32_to_fp16(x, h, l.dim);
    }
    uint32_t id, q, k, v, o;            // the layer and its matrices on the helpers
    int64_t each = 0;                   // heads per helper
    bool told = false;                  // the helpers know the layer
    std::vector<uint8_t> there;         // cells the helpers hold as they are here
    std::vector<std::vector<uint8_t>> here; // per key head: cells whose plain copy here is right
    std::vector<int64_t> ret0, ret1;    // key heads each helper sends back
};

static struct {
    std::vector<std::unique_ptr<attn>> all;
    sse2attn::job job, other;           // this machine's heads; a helper's heads when they have to be computed here
    sse2attn::plan plan;
    sse2attn::turns turns;
    std::vector<std::vector<float>> part, theirs; // the helpers' sums in order, then this machine's; what helpers sent, to compare
    std::vector<char> act, head;
    std::vector<ggml_fp16_t> box;
    std::vector<uint8_t> done;          // key heads computed here for the present tokens
    bool repeat = false, check = false; // compute the helpers' heads here: instead of them, or to compare
} A;

static trace TA = { "attention layer", { "input", "send", "q k v", "look back", "output", "wait for helpers", "add up" } };

// new keys and values into llama.cpp's cache, or compared with what is there
static void attn_save(attn & a, int64_t kv, int64_t t, const ggml_fp16_t * h) {
    const size_t at = a.at(kv, A.plan.cell[t]);
    a.put(a.keys + at, h);
    a.put(a.values + at, h + a.l.dim);
}

static bool attn_ask(const peer & p, const attn & a, uint32_t kind, uint32_t n, uint32_t first, uint32_t count) {
    split_msg m = {};
    m.magic = SPLIT_MAGIC; m.kind = kind; m.id = a.id; m.n = n; m.first = first; m.count = count;
    return split_send(p.fd, &m, sizeof(m));
}

static void attn_keys_of(const attn & a, size_t i, int64_t & from, int64_t & to) {
    from = (int64_t) i * a.each / a.l.ratio();
    to   = (((int64_t) i + 1) * a.each - 1) / a.l.ratio() + 1;
}

static void attn_tell(attn & a) {
    for (size_t i = 0; i < S.peers.size(); i++) {
        split_attn s = {};
        s.q = a.q; s.k = a.k; s.v = a.v; s.out = a.o;
        s.first = (int32_t) ((int64_t) i * a.each); s.heads = (int32_t) a.each; s.all = (int32_t) a.l.all; s.kv_all = (int32_t) a.l.kv_all;
        s.dim = (int32_t) a.l.dim; s.cells = (int32_t) a.l.cells; s.ret0 = (int32_t) a.ret0[i]; s.ret1 = (int32_t) a.ret1[i];
        memcpy(s.rope, a.l.rope, sizeof(s.rope));
        s.eps = a.l.eps; s.scale = a.l.scale;
        if (!attn_ask(S.peers[i], a, SPLIT_ATTN_SET, 0, 0, 0) || !split_send2(S.peers[i].fd, &s, sizeof(s), a.norms.data(), a.norms.size() * sizeof(float))) { drop("send failed", S.peers[i].name); return; }
    }
    a.told = true;
    std::fill(a.there.begin(), a.there.end(), (uint8_t) 0);
}

// cells that the present tokens read and `have` lacks, marked as had from now on
static std::vector<int32_t> attn_lacking(std::vector<uint8_t> & have) {
    std::vector<int32_t> cells;
    const sse2attn::plan & p = A.plan;
    for (int64_t t = 0; t < p.n; t++) have[(size_t) p.cell[t]] = 1; // about to be computed
    for (int64_t r = 0; r < p.at[(size_t) p.n]; r++) {
        const uint8_t * c = have.data() + p.run[2 * r], * end = have.data() + p.run[2 * r + 1];
        while (c < end && (c = (const uint8_t *) memchr(c, 0, (size_t) (end - c)))) {
            cells.push_back((int32_t) (c - have.data()));
            have[(size_t) cells.back()] = 1;
            c++;
        }
    }
    return cells;
}

// plain copies of one key head's earlier keys and values, from llama.cpp's cache
static void attn_fill(attn & a, int64_t kv) {
    GGML_ASSERT(a.l.make_room(kv));
    const int64_t d = a.l.dim;
    for (int32_t c : attn_lacking(a.here[(size_t) kv])) {
        const size_t at = a.at(kv, c);
        float x[2 * sse2attn::MAX_DIM];
        a.get(a.keys + at, x);
        a.get(a.values + at, x + d);
        a.l.put(kv, c, x);
    }
}

static void attn_forget(attn & a) {
    std::fill(a.there.begin(), a.there.end(), (uint8_t) 0);
    for (auto & h : a.here) std::fill(h.begin(), h.end(), (uint8_t) 0);
}
static void attn_changed(const ggml_tensor * keys) {
    for (auto & a : A.all) if (a->keys && a->keys == keys->data) attn_forget(*a);
}
static void attn_release(const ggml_tensor * keys) {
    for (auto & a : A.all) if (a->keys && a->keys == keys->data) { attn_forget(*a); a->keys = nullptr; a->told = false; a->l.past.clear(); }
}

// in the layout and of a type that sse2net_mul can take with the 8-bit input of whole layers
static bool packed(const ggml_tensor * t) {
    return t->extra && t->buffer && ggml_backend_buffer_get_type(t->buffer) == ggml_backend_cpu_repack_buffer_type() && ggml_n_dims(t) == 2 && t->ne[0] % QK_K == 0 &&
        (t->type == GGML_TYPE_Q4_K || t->type == GGML_TYPE_Q5_K || t->type == GGML_TYPE_Q6_K);
}

// one line why whole layers of a kind are shared matrix by matrix, if there are helpers at all
static void not_whole(const char * what, const char * why) {
    fprintf(stderr, "split: %s layers are not shared as a whole because %s\n", what, why);
}

static void attn_mark(ggml_tensor *, int, int, void *) { GGML_ABORT("the CPU backend runs this op itself"); }

// this layer, or null if it can't be shared as a whole
static attn * attn_find(const ggml_split_attn_layer * b, const ggml_tensor * cells, const ggml_tensor * mask) {
    static const int mode = (int) env("GGML_SPLIT_ATTN", 1);
    if (mode == 0 || !b->q->data || !b->k->data || !b->v->data || !b->out->data || !b->keys->data || !b->values->data) return nullptr;
    const auto q = S.map.find(b->q->data);
    const auto k = S.extra.find(b->k->data), v = S.extra.find(b->v->data), out = S.extra.find(b->out->data);
    const bool held = q != S.map.end() && k != S.extra.end() && v != S.extra.end() && out != S.extra.end();
    if (!held && (mode != 2 || S.tried)) {
        static bool said = false;
        if (!said && S.helpers > 0) not_whole("attention", "the helpers don't hold their matrices in blocks of 256 columns: too small, or this many machines need a larger GGML_SPLIT_OWN_ATTN");
        said = said || S.helpers > 0;
        return nullptr;
    }
    const int64_t all = b->n_head, kv_all = b->n_head_kv, dim = all > 0 ? b->out->ne[0] / all : 0, size = b->keys->ne[1];
    const int32_t * rope = b->rope->op_params;
    const char * why = nullptr;
    if (all < 1 || kv_all < 1 || all % kv_all || dim * all != b->out->ne[0] || dim % 64 || dim < sse2ffn::PIECE || dim > QK_K || QK_K % dim || b->out->ne[1] % sse2ffn::PIECE ||
        b->q->ne[1] != 2 * dim * all || b->k->ne[1] != dim * kv_all || b->v->ne[1] != dim * kv_all || b->k->ne[0] != b->q->ne[0] || b->v->ne[0] != b->q->ne[0] ||
        b->q_norm->ne[0] != dim || b->k_norm->ne[0] != dim || b->keys->ne[0] != dim * kv_all || !ggml_are_same_shape(b->keys, b->values)) why = "of its shape";
    else if (b->keys->ne[2] != 1 || mask->ne[2] != 1 || mask->ne[3] != 1) why = "there is more than one sequence";
    else if ((b->keys->type != GGML_TYPE_F16 && b->keys->type != GGML_TYPE_Q8_0) || b->values->type != b->keys->type || mask->type != GGML_TYPE_F16 || cells->type != GGML_TYPE_I64 || b->q_norm->type != GGML_TYPE_F32 || b->k_norm->type != GGML_TYPE_F32) why = "of its number types";
    else if (b->rope->op != GGML_OP_ROPE || b->rope->src[2] || rope[1] < 8 || rope[1] > dim || rope[1] % 8 || rope[15] != 0 || rope[2] == GGML_ROPE_TYPE_NORMAL || rope[2] == GGML_ROPE_TYPE_VISION) why = "of its positions";
    else if (held && (q->second.each[0] != q->second.each[1] || q->second.each[0] != 2 * out->second.each[0] || out->second.each[0] % dim)) why = "of how its matrices are divided";
    if (!why && !held && !(packed(b->q) && packed(b->k) && packed(b->v) && packed(b->out))) why = "of the types of its matrices";
    attn * a = nullptr;
    for (auto & i : A.all) if (i->l.q->data == b->q->data) a = i.get();
    if (!why && a && a->keys && a->keys != b->keys->data) why = "another context uses the helpers";
    if (why) {
        static bool said = false;
        if (!said) fprintf(stderr, "split: attention layers are not shared because %s; GGML_SPLIT_ATTN=0 shares their matrices one by one\n", why);
        said = true;
        attn_changed(b->keys); // the usual steps write to the cache
        return nullptr;
    }
    if (!a) {
        A.all.emplace_back(a = new attn);
        a->keys = nullptr;
        a->id   = (uint32_t) A.all.size() - 1;
        a->l.q  = held ? q->second.t : b->q;
        a->l.k  = held ? k->second.t : b->k;
        a->l.v  = held ? v->second.t : b->v;
        a->out  = held ? out->second.t : b->out;
        a->q = held ? q->second.id : 0; a->k = held ? k->second.id : 0; a->v = held ? v->second.id : 0; a->o = held ? out->second.id : 0;
        a->each = held ? out->second.each[0] / dim : 0;
        a->norms.assign((const float *) b->q_norm->data, (const float *) b->q_norm->data + dim);
        a->norms.insert(a->norms.end(), (const float *) b->k_norm->data, (const float *) b->k_norm->data + dim);
        a->l.q_norm = a->norms.data(); a->l.k_norm = a->norms.data() + dim;
        a->l.all = all; a->l.kv_all = kv_all; a->l.dim = dim; a->l.eps = b->eps;
        // each key head that isn't computed here comes back from the first helper that has it
        int64_t next = 0;
        const int64_t mine = held ? (int64_t) S.helpers * a->each / a->l.ratio() : 0;
        for (size_t i = 0; held && i < S.helpers; i++) {
            int64_t from, to;
            attn_keys_of(*a, i, from, to);
            a->ret0.push_back(std::min(std::max(next, from), mine));
            a->ret1.push_back(std::max(a->ret0.back(), std::min(to, mine)));
            next = std::max(next, to);
        }
    }
    if (!a->keys || a->l.scale != b->scale || memcmp(a->l.rope, rope, sizeof(a->l.rope)) != 0) {
        a->keys = (char *) b->keys->data; a->values = (char *) b->values->data; a->type = b->keys->type;
        a->l.cells = size; a->l.scale = b->scale;
        memcpy(a->l.rope, rope, sizeof(a->l.rope));
        a->l.past.clear();
        a->there.assign((size_t) size, 0);
        a->here.assign((size_t) kv_all, std::vector<uint8_t>((size_t) size, 0));
        a->told = false;
    }
    return a;
}

static ggml_tensor * attn_build(ggml_context * ctx, const ggml_split_attn_layer * b, ggml_tensor * x, ggml_tensor * pos, ggml_tensor * cells, ggml_tensor * mask, ggml_tensor * want) {
    attn * a = attn_find(b, cells, mask);
    if (!a) return nullptr;
    ggml_tensor * args[5] = { x, pos, cells, mask, want };
    return ggml_custom_4d(ctx, GGML_TYPE_F32, b->out->ne[1], x->ne[1], 1, 1, args, want ? 5 : 4, attn_mark, GGML_N_TASKS_MAX, a);
}

// the request in words both ends understand
static void attn_plan(const attn & a, const ggml_tensor * pos, const ggml_tensor * cells, const ggml_tensor * mask, const ggml_tensor * want, int64_t n) {
    std::vector<int32_t> & r = A.plan.raw;
    r.clear();
    const int64_t m = want ? ggml_nelements(want) : n;
    r.push_back((int32_t) m);
    for (int64_t i = 0; i < m; i++) r.push_back(want ? ((const int32_t *) want->data)[i] : (int32_t) i);
    for (int64_t t = 0; t < n; t++) r.push_back((int32_t) ((const int64_t *) cells->data)[t]);
    const int64_t kinds = ggml_nelements(pos) / n; // one position per token, or four
    for (int64_t j = 0; j < 4; j++) for (int64_t t = 0; t < n; t++) r.push_back(((const int32_t *) pos->data)[(j < kinds ? j : 0) * n + t]);
    const size_t counts = r.size();
    r.resize(counts + (size_t) n);
    const int64_t width = mask->ne[0];
    for (int64_t t = 0; t < n; t++) { // runs of cells whose mask is 0 instead of minus infinity
        const uint16_t * row = (const uint16_t *) ((const char *) mask->data + (size_t) t * mask->nb[1]);
        int32_t runs = 0;
        uint16_t now = 0xFC00;
        for (int64_t c = 0; c < width; c++) {
            for (const __m128i same = _mm_set1_epi16((short) now); c + 8 <= width && _mm_movemask_epi8(_mm_cmpeq_epi16(_mm_loadu_si128((const __m128i *) (row + c)), same)) == 0xFFFF;) c += 8;
            if (c >= width || row[c] == now) continue;
            GGML_ASSERT(row[c] == 0 || row[c] == 0xFC00);
            now = row[c];
            runs += now == 0;
            r.push_back((int32_t) c);
        }
        if (now == 0) r.push_back((int32_t) width);
        r[counts + (size_t) t] = runs;
    }
    GGML_ASSERT(A.plan.read(n, a.l.cells));
}

// everything of a job but prepare()
static void attn_part(attn & a, sse2attn::job & j, size_t part) {
    const sse2attn::plan & p = A.plan;
    j.l = &a.l; j.p = &p; j.table = A.turns.table.data();
    j.first = (int64_t) part * a.each;
    j.heads = part == S.helpers ? a.l.all - j.first : a.each;
    j.out   = columns(a.out, j.first * a.l.dim, j.heads * a.l.dim);
    j.keys_of_heads();
    for (int64_t kv = j.kv0; kv < j.kv0 + j.kvs; kv++) attn_fill(a, kv);
    while (j.kvs > 0 && A.done[(size_t) j.kv0]) { j.kv0++; j.kvs--; }
    for (int64_t kv = j.kv0; kv < j.kv0 + j.kvs; kv++) A.done[(size_t) kv] = 1;
    j.t0 = 0; j.n = p.n;
    j.act = A.act.data();
    j.sum = A.part[part].data();
    j.chips = part == S.helpers;
    j.save = [&a](int64_t kv, int64_t t, const ggml_fp16_t * h) { attn_save(a, kv, t, h); };
    j.parts.box = nullptr;
}
static void attn_job(attn & a, sse2attn::job & j, size_t part) { attn_part(a, j, part); j.prepare(); }

template <typename Barrier>
static void attn_rounds(sse2attn::job & j, int ith, const Barrier & barrier) {
    j.round1(ith, barrier);
    j.round2(); barrier();
    j.round3(ith, barrier);
}

// thread 0: earlier tokens the helpers lack
static void attn_ready(attn & a) {
    if (!a.told) { attn_tell(a); if (S.off) return; }
    const std::vector<int32_t> lack = attn_lacking(a.there);
    const int64_t d = a.l.dim;
    for (size_t i = 0; !lack.empty() && i < S.peers.size(); i++) {
        int64_t from, to;
        attn_keys_of(a, i, from, to);
        A.box.resize(lack.size() * (size_t) ((to - from) * 2 * d));
        ggml_fp16_t * o = A.box.data();
        for (int32_t c : lack) for (int64_t kv = from; kv < to; kv++, o += 2 * d) {
            const size_t at = a.at(kv, c);
            a.get16(a.keys + at, o);
            a.get16(a.values + at, o + d);
        }
        if (!attn_ask(S.peers[i], a, SPLIT_ATTN_PUT, (uint32_t) lack.size(), (uint32_t) from, (uint32_t) (to - from)) ||
            !split_send2(S.peers[i].fd, lack.data(), lack.size() * sizeof(int32_t), A.box.data(), A.box.size() * sizeof(ggml_fp16_t))) { drop("send failed", S.peers[i].name); return; }
    }
}

// thread 0: the same, then the input to each of them
static void attn_send(attn & a) {
    if (!S.synced) { sync(); if (S.off) return; }
    if (S.pending) { drain(); if (S.off) return; }
    attn_ready(a);
    if (S.off) return;
    const sse2attn::plan & p = A.plan;
    for (auto & q : S.peers) split_window(q.fd, p.n);
    const size_t vec = (size_t) (a.l.q->ne[0] / QK_K) * sizeof(block_q8_K), bytes = (size_t) split_vectors(p.n) * vec, group = (size_t) split_group(p.n) * vec, words = p.raw.size() * sizeof(int32_t);
    split_msg m = {};
    m.magic = SPLIT_MAGIC; m.kind = SPLIT_ATTN; m.type = !S.exact; m.id = a.id; m.n = (uint32_t) p.n; m.count = (uint32_t) p.raw.size();
    A.head.resize(sizeof(m) + words);
    memcpy(A.head.data(), &m, sizeof(m));
    memcpy(A.head.data() + sizeof(m), p.raw.data(), words);
    for (auto & q : S.peers) if (!split_send2(q.fd, A.head.data(), A.head.size(), A.act.data(), std::min(group, bytes))) { drop("send failed", q.name); return; }
    for (size_t at = group; at < bytes; at += group) {
        for (auto & q : S.peers) if (!split_send(q.fd, A.act.data() + at, std::min(group, bytes - at))) { drop("send failed", q.name); return; }
    }
    S.t0 = std::chrono::steady_clock::now();
}

// one helper's sums, and the keys and values it sends back
static bool attn_receive(attn & a, size_t i, float & ms) {
    const sse2attn::plan & p = A.plan;
    const int64_t rows = a.out->ne[1], d = a.l.dim, ret = a.ret1[i] - a.ret0[i], group = split_group(p.n);
    const int fd = S.peers[i].fd;
    split_head h = {};
    errno = 0;
    if (!split_recv(fd, &h, sizeof(h), S.spin) || h.n != (uint64_t) (p.m * rows + p.n * ret * d)) return false;
    ms = std::max(ms, h.ms);
    for (int64_t from = 0; from < p.n; from += group) {
        const int64_t k = std::min(group, p.n - from), w0 = p.first_wanted(from), w1 = p.first_wanted(from + k);
        if (w1 > w0 && !receive_sums(fd, A.part[i].data() + w0 * rows, w1 - w0, p.n, w1 - w0, rows)) return false;
        if (ret == 0) continue;
        A.box.resize((size_t) (k * ret * 2 * d));
        if (!split_recv(fd, A.box.data(), A.box.size() * sizeof(ggml_fp16_t), S.spin)) return false;
        for (int64_t t = 0; t < k; t++) for (int64_t kv = 0; kv < ret; kv++) attn_save(a, a.ret0[i] + kv, from + t, A.box.data() + (t * ret + kv) * 2 * d);
    }
    return true;
}

// thread 0: the helpers' sums; sets A.repeat if their heads have to be computed here
static void attn_finish(attn & a) {
    const auto t1 = std::chrono::steady_clock::now();
    A.repeat = S.off && S.helpers > 0;
    if (S.peers.empty()) return;
    float ms = 0;
    for (size_t i = 0; i < S.peers.size(); i++) if (!attn_receive(a, i, ms)) {
        drop("no reply", S.peers[i].name);
        A.repeat = true;
        return;
    }
    S.calls++; S.ops++;
    S.batches += A.plan.n > 1;
    S.own    += std::chrono::duration<double>(t1 - S.t0).count();
    S.wait   += std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    S.helper += ms;
    static const bool check = getenv("GGML_SPLIT_VERIFY") != nullptr;
    if ((A.check = check)) A.theirs.assign(A.part.begin(), A.part.begin() + (ptrdiff_t) S.helpers);
}

static void attn_differs(const char * what, const attn & a, size_t i, int64_t token, int64_t at, double there, double here) {
    if (S.differ++ % 1000 < 3) fprintf(stderr, "split: %s, %s: %s, token %lld of %lld, number %lld: %.9g there, %.9g here\n", a.out->name, S.peers[i].name.c_str(), what, (long long) token, (long long) A.plan.n, (long long) at, there, here);
    S.worst = std::fmax(S.worst, std::fabs(there - here));
}

// all threads: one attention layer
static bool attn_compute(const ggml_compute_params * params, ggml_tensor * dst, attn & a) {
    const ggml_tensor * x = dst->src[0], * want = dst->src[4];
    const int ith = params->ith;
    const int64_t n = x->ne[1], cols = x->ne[0], rows_out = a.out->ne[1];
    const size_t vec = (size_t) (cols / QK_K) * sizeof(block_q8_K);
    const auto barrier = [&] { ggml_barrier(params->threadpool); };
    const bool one = ith == 0 && n == trace_n;
    if (one) TA.start();
    if (ith == 0) {
        GGML_ASSERT(a.keys && ggml_is_contiguous(x) && ggml_nrows(x) == n);
        attn_plan(a, dst->src[1], dst->src[2], dst->src[3], want, n);
        A.turns.get(a.l, A.plan.pos, n);
        A.part.resize(S.helpers + 1);
        for (auto & p : A.part) if (p.size() < (size_t) (A.plan.m * rows_out)) p.resize((size_t) (A.plan.m * rows_out));
        A.act.resize((size_t) split_vectors(n) * vec);
        A.done.assign((size_t) a.l.kv_all, 0);
        for (auto & h : a.here) for (int64_t t = 0; t < n; t++) h[(size_t) A.plan.cell[t]] = 0; // these cells get new contents
        A.repeat = A.check = false;
        attn_job(a, A.job, S.helpers);
    }
    barrier();
    for (int64_t v = 4 * ith; v < n; v += 4 * params->nth) {
        sse2ffn::pack((const float *) x->data + v * cols, cols, std::min<int64_t>(4, n - v), A.act.data() + (size_t) v * vec, 0, cols);
    }
    barrier();
    if (one) TA.mark(0);
    if (ith == 0 && !S.peers.empty()) attn_send(a);
    if (one) TA.mark(1);
    A.job.round1(ith, barrier);
    if (one) TA.mark(2);
    A.job.round2(); barrier();
    if (one) TA.mark(3);
    A.job.round3(ith, barrier);
    if (one) TA.mark(4);
    if (ith == 0) attn_finish(a);
    if (one) TA.mark(5);
    barrier();
    if (A.repeat || A.check) {
        for (size_t i = 0; i < S.helpers; i++) {
            if (ith == 0) {
                attn_job(a, A.other, i);
                if (A.check) A.other.save = [&a, i](int64_t kv, int64_t t, const ggml_fp16_t * h) { // called by both threads: only counts what differs
                    const int64_t d = a.l.dim;
                    const size_t at = a.at(kv, A.plan.cell[t]);
                    ggml_fp16_t both[2 * sse2attn::MAX_DIM];
                    a.get16(a.keys + at, both);
                    a.get16(a.values + at, both + d);
                    static std::mutex lock;
                    std::lock_guard<std::mutex> hold(lock);
                    S.checked += 2 * d;
                    for (int64_t c = 0; c < 2 * d; c++) {
                        const ggml_fp16_t there = both[c];
                        if (there != h[c]) attn_differs("key or value", a, i, t, c, ggml_fp16_to_fp32(there), ggml_fp16_to_fp32(h[c]));
                    }
                };
            }
            barrier();
            attn_rounds(A.other, ith, barrier);
        }
        for (size_t i = 0; ith == 0 && i < S.helpers; i++) round_sums(A.part[i], A.plan.m, rows_out);
        if (ith == 0 && A.check) for (size_t i = 0; i < S.helpers; i++) {
            const int64_t count = A.plan.m * rows_out;
            for (int64_t c = 0; c < count; c++) {
                const float there = A.theirs[i][(size_t) c], here = A.part[i][(size_t) c];
                if (memcmp(&there, &here, sizeof(float)) != 0) attn_differs("sum", a, i, A.plan.want[c / rows_out], c % rows_out, there, here);
            }
            S.checked += count;
        }
        barrier();
    }
    add_parts(params, A.part, dst, A.plan.m, rows_out, A.plan.want);
    if (one) TA.mark(6);
    return true;
}

} // namespace sse2net
