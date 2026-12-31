// Shares large matrix multiplications with other machines over TCP: each scores a block of rows, this CPU the rest.
// Batches of tokens are shared too: GGML_SPLIT_BATCH = most tokens, GGML_SPLIT_OWN_BATCH and GGML_SPLIT_LAG_BATCH set their division.
// Off unless GGML_SPLIT="host:port,...". GGML_SPLIT_MIN = smallest matrix shared (weights), GGML_SPLIT_OWN = share kept here,
// GGML_SPLIT_FFN=0 shares the feed-forward matrices one by one instead of as a block, GGML_SPLIT_OWN_FFN = share of a block kept here.
// Whole delta-net and attention layers are shared too, see sse2-net-dnet.h and sse2-net-attn.h.
// GGML_SPLIT_TOP = output scores returned per helper (0 = all), GGML_SPLIT_VERIFY=1 recomputes and compares, GGML_SPLIT_LOG=1.
#pragma once
#if defined(SSE2_REPACK) && defined(__linux__)
#define SSE2_NET 1
#include "sse2-ffn.h"
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/time.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

// rows [first, first+count) of a repacked matrix against n quantised vectors; defined in repack.cpp
extern "C" bool sse2net_mul(const struct ggml_tensor * t, const void * act, int64_t n, float * out, int64_t stride, int64_t first, int64_t count);
// see sse2-skim.h
extern "C" void * sse2skim_of(const struct ggml_tensor * t, int64_t first, int64_t rows);
extern "C" void sse2skim_begin(void * T, const void * act, int64_t n, int64_t top);
extern "C" void sse2skim_scan(void * T, bool chip);
extern "C" void sse2skim_choose(void * T);
extern "C" void sse2skim_rescore(void * T);
extern "C" void sse2skim_spread(void * T, float * out, int64_t stride, float other);
extern "C" int64_t sse2skim_list(const void * T, int64_t v, void * out, uint32_t first);
extern "C" void sse2skim_verify(void * T, const void * act);

namespace sse2net {

static int64_t rows = 0; // leading rows of the current multiplication done elsewhere, read by all CPU threads
static void * skim = nullptr; // for the output matrix: the coarse copy that finds the best of this machine's own rows, see sse2-skim.h

struct matrix {
    const ggml_tensor * t;
    uint32_t id;
    int64_t each[2]; // rows per helper: [0] single tokens, [1] batches
    bool output;
    matrix * partner;
    bool whole; // the helpers hold columns, or rows picked by head: usable only in a whole block, not by itself
};
// a helper holds every row it needs for either division
static int64_t held_from(const int64_t each[2], int64_t i) { return i * std::min(each[0], each[1]); }
static int64_t held_to(const int64_t each[2], int64_t i) { return (i + 1) * std::max(each[0], each[1]); }
struct peer { int fd; std::string name; };

static struct {
    bool tried = false, off = false, synced = false;
    std::vector<peer> peers;
    size_t helpers = 0; // as at load; stays the same when one is lost, so blocks are always cut the same way
    std::unordered_map<const void *, matrix> map;
    std::unordered_map<const void *, matrix> extra; // only for whole attention layers: all of k and v, columns of the output matrix
    uint32_t held = 0; // matrices sent to each helper
    const matrix * cur = nullptr;
    const void * act = nullptr;
    matrix * last = nullptr, * asked = nullptr, * pending = nullptr; // last sent, who asked ahead, replies still queued
    std::vector<uint8_t> sent; // the input of the last request
    int64_t n = 0, sent_n = 0, most = 0; // vectors in this multiplication and the last request, most ever shared
    long long reused = 0, wasted = 0;
    int top = 0, spin = 20;
    bool exact = false;
    double own_share = 0.25, own_batch = 0.25, min_weights = 2e6, lag = 0, lag_batch = 0;
    std::vector<float> tmp;
    std::vector<split_hit> hits;
    std::chrono::steady_clock::time_point t0;
    long long calls = 0, checked = 0, differ = 0, passes = 0, batches = 0;
    double own = 0, wait = 0, helper = 0, ops = 0, worst = 0;
} S;

static const float UNSENT = -100.0f; // score given to rows a top-only reply leaves out; far below any candidate

static double env(const char * name, double otherwise) {
    const char * v = getenv(name);
    return v ? atof(v) : otherwise;
}

static void drop(const char * why, const std::string & who) {
    fprintf(stderr, "split: off, %s (%s, errno %d, after %lld shared steps); computing everything here\n", why, who.c_str(), errno, S.calls);
    for (auto & p : S.peers) close(p.fd);
    S.peers.clear();
    S.pending = nullptr;
    S.off = true;
}

static void totals() {
    fprintf(stderr, "split totals: %lld shared multiplications (%lld of batches, %lld without a round trip, %lld guesses wasted), %lld rows compared, %lld different, largest difference %.3g\n",
            S.calls, S.batches, S.reused, S.wasted, S.checked, S.differ, S.worst);
}

static void timeout(int fd, int seconds) {
    const timeval tv = { seconds, 0 };
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
}

static int dial(const std::string & host, const std::string & port) {
    addrinfo hints = {}, * res = nullptr;
    hints.ai_family   = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(host.c_str(), port.c_str(), &hints, &res) != 0) return -1;
    int fd = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
    const int one = 1;
    if (fd >= 0) {
        timeout(fd, 60);
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        split_buffers(fd);
        split_busy(fd);
        if (connect(fd, res->ai_addr, res->ai_addrlen) != 0) { close(fd); fd = -1; }
    }
    freeaddrinfo(res);
    return fd;
}

// matrices shared as part of a whole block, by the name llama.cpp gives them
enum { PLAIN, ROWS, COLUMNS, HEADS, KEYS }; // ROWS: up and gate, q of an attention layer. KEYS: its k and v, held whole. COLUMNS: down, and the output of a delta-net layer. HEADS: its q, k, v and z, in one or two matrices

// rows or columns (of each of its parts for HEADS) every helper gets of such a matrix; 0 = not such a matrix
static int64_t block_share(const ggml_tensor * t, int & kind, int64_t & parts) {
    int layer, used = 0;
    char name[24] = "";
    kind = PLAIN;
    // whole blocks of 256 for each helper, and at least one stays here
    const auto blocks = [](int64_t wide, double own) { return std::min((int64_t) ((double) (wide / QK_K) * (1 - own) / (double) S.peers.size() + 0.5), (wide / QK_K - 1) / (int64_t) S.peers.size()) * QK_K; };
    if (sscanf(t->name, "blk.%d.%23[a-z_].weight%n", &layer, name, &used) != 2 || used == 0 || t->name[used]) return 0;
    parts = !strcmp(name, "attn_qkv_gate") ? 4 : !strcmp(name, "attn_qkv") ? 3 : 1;
    const bool net = parts > 1 || !strcmp(name, "attn_gate") || !strcmp(name, "ssm_out");
    kind = !strcmp(name, "ffn_up") || !strcmp(name, "ffn_gate") ? ROWS : !strcmp(name, "ffn_down") || !strcmp(name, "ssm_out") ? COLUMNS : net ? HEADS : PLAIN;
    static const bool ffn = env("GGML_SPLIT_FFN", 1) != 0, dnet = env("GGML_SPLIT_GDN", 1) != 0, attention = env("GGML_SPLIT_ATTN", 1) != 0;
    if (!strcmp(name, "attn_q") || !strcmp(name, "attn_k") || !strcmp(name, "attn_v") || !strcmp(name, "attn_output")) {
        if (!attention) return 0;
        static const double own = env("GGML_SPLIT_OWN_ATTN", S.own_batch);
        const bool q = !strcmp(name, "attn_q"), out = !strcmp(name, "attn_output");
        const int64_t wide = q ? t->ne[1] / 2 : t->ne[0]; // q has two rows for every column of the output matrix
        if (wide % QK_K || t->ne[1] % 64 || (q && t->ne[1] % 2)) return 0;
        kind = q ? ROWS : out ? COLUMNS : KEYS;
        const int64_t share = blocks(wide, own);
        return q ? 2 * share : out ? share : t->ne[1];
    }
    static const double own_ffn = env("GGML_SPLIT_OWN_FFN", S.own_batch), own_dnet = env("GGML_SPLIT_OWN_GDN", S.own_batch);
    const double own = net ? own_dnet : own_ffn;
    const int64_t wide = kind == COLUMNS ? t->ne[0] : kind == HEADS ? t->ne[1] / parts : t->ne[1], other = kind == COLUMNS ? t->ne[1] : t->ne[0];
    if (kind == PLAIN || !(net ? dnet : ffn) || wide % QK_K || other % QK_K || (kind == HEADS && t->ne[1] % parts)) { kind = PLAIN; return 0; }
    return blocks(wide, own);
}

static void open_peers() {
    S.tried       = true;
    S.own_share   = env("GGML_SPLIT_OWN", -1);
    S.own_batch   = env("GGML_SPLIT_OWN_BATCH", -1);
    S.lag_batch   = env("GGML_SPLIT_LAG_BATCH", 0);
    S.most        = (int64_t) env("GGML_SPLIT_BATCH", 4096);
    S.min_weights = env("GGML_SPLIT_MIN", 2e6);
    S.lag         = env("GGML_SPLIT_LAG", 0); // weights this CPU gets through in one round trip
    S.exact       = env("GGML_SPLIT_EXACT", 0) != 0; // sums of whole blocks in 32 bits instead of 16
    S.top         = std::max(0, (int) env("GGML_SPLIT_TOP", 0));
    S.spin        = (int) env("GGML_SPLIT_SPIN", 20);
    std::string all = getenv("GGML_SPLIT");
    while (!all.empty()) {
        const size_t comma = all.find(',');
        const std::string name = all.substr(0, comma);
        all = comma == std::string::npos ? "" : all.substr(comma + 1);
        if (name.empty()) continue;
        const size_t c = name.rfind(':');
        const int fd = c == std::string::npos ? -1 : dial(name.substr(0, c), name.substr(c + 1));
        if (fd < 0) { drop("cannot connect", name); return; }
        S.peers.push_back({ fd, name });
    }
    if (S.peers.empty()) { S.off = true; return; }
    S.helpers = S.peers.size();
    if (S.own_share < 0) S.own_share = 1.0 / (double) (S.peers.size() + 1);
    if (S.own_batch < 0) S.own_batch = S.own_share;
    atexit(totals);
}

// at load: send each helper all rows of its own columns of a down matrix
static void stage_columns(const ggml_tensor * t, const void * data, int64_t each, std::unordered_map<const void *, matrix> & map) {
    const size_t row = ggml_row_size(t->type, t->ne[0]), part = ggml_row_size(t->type, each);
    std::vector<char> raw(part * (size_t) t->ne[1]);
    for (size_t i = 0; i < S.peers.size(); i++) {
        for (int64_t r = 0; r < t->ne[1]; r++) memcpy(raw.data() + (size_t) r * part, (const char *) data + (size_t) r * row + i * part, part);
        split_msg m = {};
        m.magic = SPLIT_MAGIC; m.kind = SPLIT_LOAD; m.id = S.held; m.type = (uint32_t) t->type;
        m.ncols = (uint64_t) each; m.rows = (uint64_t) t->ne[1];
        if (!split_send(S.peers[i].fd, &m, sizeof(m)) || !split_send(S.peers[i].fd, raw.data(), raw.size())) { drop("sending weights failed", S.peers[i].name); return; }
    }
    map[t->data] = { t, S.held++, { each, each }, false, nullptr, true };
}

// at load: send each helper the rows of its own heads, from each part (q, k, v, z) of the matrix
static void stage_heads(const ggml_tensor * t, const void * data, int64_t each, size_t parts) {
    const size_t row = ggml_row_size(t->type, t->ne[0]), part = (size_t) t->ne[1] / parts * row, piece = (size_t) each * row;
    const uint32_t id = S.held;
    for (size_t i = 0; i < S.peers.size(); i++) {
        split_msg m = {};
        m.magic = SPLIT_MAGIC; m.kind = SPLIT_LOAD; m.id = id; m.type = (uint32_t) t->type;
        m.ncols = (uint64_t) t->ne[0]; m.rows = parts * (uint64_t) each;
        bool ok = split_send(S.peers[i].fd, &m, sizeof(m));
        for (size_t p = 0; ok && p < parts; p++) ok = split_send(S.peers[i].fd, (const char *) data + p * part + i * piece, piece);
        if (!ok) { drop("sending weights failed", S.peers[i].name); return; }
    }
    S.held++;
    S.map[t->data] = { t, id, { each, each }, false, nullptr, true };
}

// at load: send each helper all of a matrix
static void stage_whole(const ggml_tensor * t, const void * data) {
    for (auto & p : S.peers) {
        split_msg m = {};
        m.magic = SPLIT_MAGIC; m.kind = SPLIT_LOAD; m.id = S.held; m.type = (uint32_t) t->type;
        m.ncols = (uint64_t) t->ne[0]; m.rows = (uint64_t) t->ne[1];
        if (!split_send(p.fd, &m, sizeof(m)) || !split_send(p.fd, data, (size_t) t->ne[1] * ggml_row_size(t->type, t->ne[0]))) { drop("sending weights failed", p.name); return; }
    }
    S.extra[t->data] = { t, S.held++, { t->ne[1], t->ne[1] }, false, nullptr, true };
}

// at load: send each helper its raw rows of a large matrix
static void stage(const ggml_tensor * t, const void * data) {
    if (!getenv("GGML_SPLIT") || ggml_n_dims(t) != 2 || t->ne[0] % 256 != 0) return;
    if (t->type != GGML_TYPE_Q4_K && t->type != GGML_TYPE_Q5_K && t->type != GGML_TYPE_Q6_K) return;
    if (!S.tried) open_peers();
    const double weights = (double) t->ne[0] * (double) t->ne[1];
    if (S.peers.empty()) return;
    int kind;
    int64_t parts = 1;
    const int64_t block = block_share(t, kind, parts);
    if (kind == KEYS && block > 0) { stage_whole(t, data); return; }
    if (weights < S.min_weights) return;
    // the smaller the matrix, the more of it stays here, to cover the helpers' network delay
    const int64_t n = (int64_t) S.peers.size();
    const auto divide = [&](double own, double lag) {
        own += (1 - own) * std::min(1.0, lag / weights);
        return std::max<int64_t>(0, (int64_t) ((double) t->ne[1] * (1 - own) / (double) n) / 8 * 8);
    };
    const bool output = t->ne[1] >= 100000;
    int64_t each[2] = { divide(S.own_share, S.lag), S.most > 1 ? divide(S.own_batch, S.lag_batch) : 0 };
    if (output || each[1] == 0) each[1] = each[0]; // the chips need one fixed division of the output matrix
    if (block > 0 && block * n < (kind == COLUMNS ? t->ne[0] : t->ne[1] / parts)) {
        const bool attention = kind == COLUMNS && strstr(t->name, "attn_output"); // its rows too: the draft layer shares it by itself
        if (kind == COLUMNS) { stage_columns(t, data, block, attention ? S.extra : S.map); if (!attention || S.off) return; }
        if (kind == HEADS) { stage_heads(t, data, block, (size_t) parts); return; }
        each[0] = each[1] = block;
    }
    if (each[0] <= 0 || std::max(each[0], each[1]) * n > t->ne[1]) return;
    const uint32_t id = S.held;
    const size_t row = ggml_row_size(t->type, t->ne[0]);
    for (int64_t i = 0; i < n; i++) {
        const int64_t from = held_from(each, i), held = held_to(each, i) - from;
        split_msg m = {};
        m.magic = SPLIT_MAGIC; m.kind = SPLIT_LOAD; m.id = id; m.type = (uint32_t) t->type;
        m.ncols = (uint64_t) t->ne[0]; m.rows = (uint64_t) held;
        if (!split_send(S.peers[i].fd, &m, sizeof(m)) || !split_send(S.peers[i].fd, (const char *) data + (size_t) from * row, (size_t) held * row)) {
            drop("sending weights failed", S.peers[i].name);
            return;
        }
    }
    S.held++;
    S.map[t->data] = { t, id, { each[0], each[1] }, output, nullptr, false };
}

static void sync() {
    for (auto & p : S.peers) {
        split_msg m = {};
        m.magic = SPLIT_MAGIC; m.kind = SPLIT_SYNC;
        split_head h = {};
        if (!split_send(p.fd, &m, sizeof(m)) || !split_recv(p.fd, &h, sizeof(h)) || h.n != S.held) { drop("helper did not load", p.name); return; }
    }
    for (auto & p : S.peers) timeout(p.fd, 5);
    S.synced = true;
    fprintf(stderr, "split: %zu helpers hold %u matrices\n", S.peers.size(), S.held);
}

// read and throw away replies that were asked for ahead of time but not wanted
static void drain() {
    const matrix & m = *S.pending;
    S.pending = nullptr;
    S.wasted++;
    S.asked->partner = nullptr;
    const size_t count = (size_t) (S.sent_n * m.each[S.sent_n > 1]);
    S.tmp.resize(count);
    for (auto & p : S.peers) {
        split_head h;
        if (!split_recv(p.fd, &h, sizeof(h)) || h.n != count || !split_recv(p.fd, S.tmp.data(), count * sizeof(float))) {
            drop("no reply", p.name);
            return;
        }
    }
}

// thread 0 only: hand the quantised activations to the helpers
// the coarse copy of this machine's rows of the output matrix, made on first use
static void * skim_of(const matrix & m) {
    return m.output && S.top > 0 ? sse2skim_of(m.t, m.each[1] * (int64_t) S.peers.size(), m.t->ne[1] - m.each[1] * (int64_t) S.peers.size()) : nullptr;
}

static void begin(const ggml_tensor * src0, const void * act, int64_t n) {
    rows = 0;
    skim = nullptr;
    S.cur = nullptr;
    if (S.off || S.peers.empty() || n > S.most) return;
    const auto it = S.map.find(src0->data);
    if (it == S.map.end()) return;
    if (it->second.whole) {
        static bool said = false;
        if (!said) fprintf(stderr, "split: %s is held for whole blocks only and is computed here; GGML_SPLIT_GDN=0 and GGML_SPLIT_FFN=0 share matrices one by one\n", src0->name);
        said = true;
        return;
    }
    if (!S.synced) { sync(); if (S.off) return; }
    matrix & m = it->second;
    if (src0->ne[0] != m.t->ne[0] || src0->ne[1] != m.t->ne[1]) return; // a slice of a weight stays here
    const size_t bytes = (size_t) split_vectors(n) * (size_t) (m.t->ne[0] / QK_K) * sizeof(block_q8_K);
    const bool same = S.sent_n == n && S.sent.size() == bytes && memcmp(act, S.sent.data(), bytes) == 0;
    const bool ready = S.pending == &m && same; // already on its way from the helpers
    if (ready) {
        S.pending = nullptr;
        S.reused++;
    } else {
        if (S.pending) { drain(); if (S.off) return; }
        // two matrices fed the same input one after the other are asked for together from now on
        if (same && S.last && S.last != &m && !m.output && !S.last->output) S.last->partner = &m;
        matrix * p = m.partner;
        const size_t group = (size_t) split_group(n) * (size_t) (m.t->ne[0] / QK_K) * sizeof(block_q8_K);
        split_msg msg = {};
        msg.magic = SPLIT_MAGIC; msg.kind = SPLIT_RUN; msg.id = m.id; msg.n = (uint32_t) n;
        msg.top   = (uint32_t) (m.output ? S.top : 0);
        msg.also  = p ? p->id + 1 : 0;
        for (size_t i = 0; i < S.peers.size(); i++) {
            const auto & peer = S.peers[i];
            const int64_t k = (int64_t) i, each = m.each[n > 1];
            msg.first = (uint32_t) (k * each - held_from(m.each, k));
            msg.count = (uint32_t) each;
            if (p) {
                msg.first2 = (uint32_t) (k * p->each[n > 1] - held_from(p->each, k));
                msg.count2 = (uint32_t) p->each[n > 1];
            }
            if (!split_send2(peer.fd, &msg, sizeof(msg), act, std::min(group, bytes))) { drop("send failed", peer.name); return; }
        }
        for (size_t at = group; at < bytes; at += group) { // the rest of a batch, a group for every helper in turn
            for (auto & peer : S.peers) {
                if (!split_send(peer.fd, (const char *) act + at, std::min(group, bytes - at))) { drop("send failed", peer.name); return; }
            }
        }
        S.sent.assign((const uint8_t *) act, (const uint8_t *) act + bytes);
        S.sent_n  = n;
        S.last    = &m;
        S.asked   = &m;
        S.pending = p;
    }
    S.cur = &m;
    S.act = act;
    S.n   = n;
    S.t0  = std::chrono::steady_clock::now();
    rows  = m.each[n > 1] * (int64_t) S.peers.size();
    if (n <= 32 && (skim = skim_of(m)) != nullptr) sse2skim_begin(skim, act, n, S.top);
}

// a row of scores that only lists the real ones
static split_list * list_of(float * row) { return (split_list *) row; }
static split_hit  * end_of(split_list * l) { return (split_hit *) (l + 1) + l->count; }

// may the scores of this tensor be lists?
static bool lists_ok(const ggml_tensor * dst) {
    static const bool on = env("GGML_SPLIT_LISTS", 1) > 0 && !getenv("GGML_SPLIT_VERIFY") && !getenv("GGML_SPLIT_SKIM_VERIFY");
    return on && ggml_get_op_params_i32(dst, GGML_MAX_OP_PARAMS / (int) sizeof(int32_t) - 1) == SPLIT_LIST_OK && dst->ne[0] >= 40000;
}

// one helper's reply into its rows of dst, stride floats apart per vector, or behind the lists there, its rows starting at `first`; ms keeps the slowest helper's computing time
static bool receive(const peer & p, float * out, int64_t stride, int64_t count, int top, float & ms, bool lists = false, int64_t first = 0) {
    split_head h;
    if (!split_recv(p.fd, &h, sizeof(h), S.spin)) return false;
    ms = std::max(ms, h.ms);
    if (!top && S.n == 1) return h.n == (uint64_t) count && split_recv(p.fd, out, (size_t) count * sizeof(float), S.spin);
    if (!top) {
        S.tmp.resize((size_t) (S.n * count));
        if (h.n != S.tmp.size() || !split_recv(p.fd, S.tmp.data(), S.tmp.size() * sizeof(float), S.spin)) return false;
        for (int64_t j = 0; j < S.n; j++) memcpy(out + j * stride, S.tmp.data() + j * count, (size_t) count * sizeof(float));
        return true;
    }
    const size_t k = (size_t) std::min<int64_t>(top, count);
    S.hits.resize((size_t) S.n * k);
    if (h.n != S.hits.size() || !split_recv(p.fd, S.hits.data(), S.hits.size() * sizeof(split_hit), S.spin)) return false;
    if (lists) {
        for (int64_t j = 0; j < S.n; j++) {
            split_list * l = list_of(out + j * stride);
            split_hit * from = S.hits.data() + (size_t) j * k, * to = end_of(l);
            std::sort(from, from + k, [](const split_hit & a, const split_hit & b) { return a.row < b.row; });
            if (from[k - 1].row >= (uint64_t) count) return false;
            for (size_t i = 0; i < k; i++) to[i] = { from[i].row + (uint32_t) first, from[i].score };
            l->count += (uint32_t) k;
        }
        return true;
    }
    for (int64_t j = 0; j < S.n; j++) {
        std::fill(out + j * stride, out + j * stride + count, UNSENT);
        for (size_t i = 0; i < k; i++) {
            const split_hit & x = S.hits[(size_t) j * k + i];
            if (x.row >= (uint64_t) count) return false;
            out[j * stride + x.row] = x.score;
        }
    }
    return true;
}

// one helper's sums for n vectors of a request for total, which come a group at a time
static bool receive_sums(int fd, float * out, int64_t n, int64_t total, int64_t group, int64_t rows) {
    if (S.exact && split_slices(total, rows) == 1) return split_recv(fd, out, (size_t) (n * rows) * sizeof(float), S.spin);
    static std::vector<split_short> box;
    for (int64_t from = 0; from < n; from += group) {
        const int64_t k = std::min(group, n - from), pieces = rows / sse2ffn::PIECE;
        if (S.exact) {
            if (!split_recv_sums(fd, out + from * rows, k, total, rows, S.spin)) return false;
            continue;
        }
        if (box.size() < (size_t) (k * pieces)) box.resize((size_t) (k * pieces));
        if (!split_recv(fd, box.data(), (size_t) (k * pieces) * sizeof(split_short), S.spin)) return false;
        for (int64_t v = 0; v < k; v++) for (int64_t p = 0; p < pieces; p++) sse2ffn::lengthen(box[(size_t) (p * k + v)], out + (from + v) * rows + p * sse2ffn::PIECE);
    }
    return true;
}

// a helper's sums that were computed here get the rounding of the network, so losing a helper changes nothing
static void round_sums(std::vector<float> & x, int64_t n, int64_t rows) {
    split_short o;
    for (int64_t i = 0; !S.exact && i < n * rows; i += sse2ffn::PIECE) { sse2ffn::shorten(x.data() + i, o); sse2ffn::lengthen(o, x.data() + i); }
}

// scores that differ from a local recomputation; unsent rows must not beat the lowest one sent
static void verify(const matrix & m, const float * all, int64_t stride, int top) {
    const int64_t each = m.each[S.n > 1], remote = each * (int64_t) S.peers.size();
    S.tmp.resize((size_t) (S.n * remote));
    sse2net_mul(m.t, S.act, S.n, S.tmp.data(), remote, 0, remote);
    for (int64_t j = 0; j < S.n; j++) for (int64_t first = 0; first < remote; first += each) {
        const float * dst = all + j * stride;
        float low = INFINITY;
        for (int64_t i = first; i < first + each; i++) if (!top || dst[i] != UNSENT) low = std::fmin(low, dst[i]);
        for (int64_t i = first; i < first + each; i++) {
            const float mine = S.tmp[(size_t) (j * remote + i)];
            const bool sent = !top || dst[i] != UNSENT;
            if (sent ? memcmp(&dst[i], &mine, sizeof(float)) != 0 : mine > low) {
                if (S.differ++ % 1000 < 3) fprintf(stderr, "split: %s, helper %d: vector %d of %d, row %d: %.9g there, %.9g here\n", m.t->name, (int) (first / each), (int) j, (int) S.n, (int) i, sent ? dst[i] : low, mine);
                S.worst = std::fmax(S.worst, std::fabs((double) (sent ? dst[i] : low) - mine));
            }
        }
    }
    S.checked += S.n * remote;
}

// GGML_SPLIT_SKIM_VERIFY=1: the merged scores against a full scoring of all rows here
static void verify_best(const matrix & m, const float * all, int64_t stride) {
    static struct { int64_t n, one, near, forty; double lost, most; } c = {};
    const int64_t rows = m.t->ne[1], top = 40;
    std::vector<float> full((size_t) (S.n * rows));
    std::vector<uint32_t> by((size_t) rows);
    #pragma omp parallel for num_threads(2) schedule(dynamic, 1)
    for (int64_t r = 0; r < rows; r += 2048) sse2net_mul(m.t, S.act, S.n, full.data() + r, rows, r, std::min<int64_t>(2048, rows - r));
    for (int64_t v = 0; v < S.n; v++) {
        const float * s = full.data() + v * rows, * o = all + v * stride;
        for (size_t i = 0; i < by.size(); i++) by[i] = (uint32_t) i;
        std::partial_sort(by.begin(), by.begin() + top, by.end(), [&](uint32_t a, uint32_t b) { return s[a] > s[b]; });
        bool gone[3] = {};
        for (int64_t i = 0; i < top; i++) if (memcmp(&s[by[(size_t) i]], &o[by[(size_t) i]], sizeof(float))) { gone[0] |= i == 0; gone[1] |= s[by[(size_t) i]] >= s[by[0]] - 3; gone[2] = true; }
        double sum = 0, lost = 0;
        for (int64_t r = 0; r < rows; r++) { const double p = std::exp((double) s[r] - s[by[0]]); sum += p; if (o[r] == UNSENT) lost += p; }
        c.n++; c.one += gone[0]; c.near += gone[1]; c.forty += gone[2]; c.lost += lost / sum; c.most = std::max(c.most, lost / sum);
        if (c.n % 50 == 0) fprintf(stderr, "skim verify, all machines: %lld tokens; the best word missed %lld times, one within 3 of the best %lld, one of the best 40 %lld; probability without a score %.2g on average, %.2g at most\n",
            (long long) c.n, (long long) c.one, (long long) c.near, (long long) c.forty, c.lost / (double) c.n, c.most);
    }
}

// thread 0 only, after its own rows: collect the helpers' rows, or compute them here if one is lost
static void finish(float * dst, int64_t stride, bool lists = false) {
    using clock = std::chrono::steady_clock;
    const auto t1 = clock::now();
    const matrix & m = *S.cur;
    const int top = m.output ? S.top : 0;
    bool lost = false;
    std::string who;
    float ms = 0;
    for (int64_t j = 0; lists && j < S.n; j++) *list_of(dst + j * stride) = { { SPLIT_LIST[0], SPLIT_LIST[1] }, 0, UNSENT };
    for (size_t i = 0; i < S.peers.size(); i++) {
        const int64_t each = m.each[S.n > 1], first = (int64_t) i * each;
        if (!lost && !receive(S.peers[i], lists ? dst : dst + first, stride, each, top, ms, lists, first)) {
            lost = true; who = S.peers[i].name;
            if (lists) { // full rows after all
                sse2skim_spread(skim, dst + (int64_t) S.peers.size() * each, stride, UNSENT);
                if (first) sse2net_mul(m.t, S.act, S.n, dst, stride, 0, first);
            }
        }
        if (lost) sse2net_mul(m.t, S.act, S.n, dst + first, stride, first, each);
    }
    if (lost) { fprintf(stderr, "split: lost at %s for %d vectors\n", m.t->name, (int) S.n); drop("no reply", who); return; }
    for (int64_t j = 0; lists && j < S.n; j++) {
        split_list * l = list_of(dst + j * stride);
        l->count += (uint32_t) sse2skim_list(skim, j, end_of(l), (uint32_t) rows);
    }
    const auto t2 = clock::now();
    S.calls++;
    S.batches += S.n > 1;
    S.ops++;
    S.own    += std::chrono::duration<double>(t1 - S.t0).count();
    S.wait   += std::chrono::duration<double>(t2 - t1).count();
    S.helper += ms;
    if (m.output && ++S.passes % 16 == 0) { // the output matrix ends each pass
        if (getenv("GGML_SPLIT_LOG")) {
            fprintf(stderr, "split: per pass: %.0f shared, own rows %.1f ms, waiting %.1f ms, slowest helper computing %.1f ms\n",
                    S.ops / 16, 1e3 * S.own / 16, 1e3 * S.wait / 16, S.helper / 16);
        }
        S.own = S.wait = S.helper = S.ops = 0;
    }
    if (getenv("GGML_SPLIT_VERIFY")) verify(m, dst, stride, top);
    if (m.output && m.t->ne[1] >= 40000 && getenv("GGML_SPLIT_SKIM_VERIFY")) verify_best(m, dst, stride);
}

// ---- whole feed-forward blocks ----

// a compact copy of some columns of a repacked matrix, made on first use
static const ggml_tensor * columns(const ggml_tensor * t, int64_t from, int64_t cols) {
    static std::unordered_map<const void *, std::vector<ggml_tensor *>> made;
    std::vector<ggml_tensor *> & all = made[t->data];
    const size_t slot = (size_t) (from / QK_K);
    if (all.size() <= slot) all.resize(slot + 1, nullptr);
    if (all[slot]) return all[slot];
    const size_t group = sse2r_offset(t, 8), block = group / (size_t) (t->ne[0] / QK_K), part = block * (size_t) (cols / QK_K);
    ggml_tensor * s = new ggml_tensor(*t);
    s->ne[0] = cols;
    s->nb[1] = ggml_row_size(t->type, cols);
    s->nb[2] = s->nb[3] = s->nb[1] * (size_t) t->ne[1];
    s->data  = aligned_alloc(64, (part * (size_t) (t->ne[1] / 8) + 63) / 64 * 64);
    GGML_ASSERT(s->data);
    for (int64_t g = 0; g < t->ne[1] / 8; g++) memcpy((char *) s->data + (size_t) g * part, (const char *) t->data + (size_t) g * group + slot * block, part);
    return all[slot] = s;
}

// GGML_SPLIT_LOG=1: where the time inside blocks of GGML_SPLIT_LOG_N tokens (default 1) goes, printed at exit
static const int64_t trace_n = (int64_t) env("GGML_SPLIT_LOG_N", 1);
struct trace {
    const char * what, * name[8];
    std::vector<float> t[8] = {};
    std::chrono::steady_clock::time_point last = {};
    const bool on = env("GGML_SPLIT_LOG", 0) != 0;
    void start() { if (on) last = std::chrono::steady_clock::now(); }
    void mark(int i) {
        if (!on) return;
        const auto now = std::chrono::steady_clock::now();
        t[i].push_back(std::chrono::duration<float, std::milli>(now - last).count());
        last = now;
    }
    ~trace() {
        for (int i = 0; i < 8; i++) if (!t[i].empty()) {
            std::sort(t[i].begin(), t[i].end());
            double sum = 0;
            for (float x : t[i]) sum += x;
            const size_t c = t[i].size();
            fprintf(stderr, "split: %s: %-16s mean %.2f, median %.2f, 90%% %.2f, 99%% %.2f ms\n", what, name[i], sum / (double) c, t[i][c / 2], t[i][c * 9 / 10], t[i][c * 99 / 100]);
        }
    }
};
static trace T = { "feed-forward block", { "input", "send", "up, gate", "down", "wait for helpers", "add up" } };

static bool block_ready(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * down, const ggml_tensor * x) {
    if (S.map.empty()) return false;
    const auto u = S.map.find(up->data), g = S.map.find(gate->data), d = S.map.find(down->data);
    if (u == S.map.end() || g == S.map.end() || d == S.map.end() || !d->second.whole || u->second.whole || g->second.whole) return false;
    const int64_t each = d->second.each[0];
    return u->second.each[0] == each && u->second.each[1] == each && g->second.each[0] == each && g->second.each[1] == each &&
           ggml_are_same_shape(up, gate) && up->ne[1] == down->ne[0] && down->ne[1] % sse2ffn::PIECE == 0 &&
           x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) && x->ne[1] > 0 && x->ne[1] <= S.most && x->ne[2] * x->ne[3] == 1;
}

// all threads: the machines' sums, always added in the same order, so the result doesn't depend on who was faster; at: columns of dst they belong to, or null for the first n
static void add_parts(const ggml_compute_params * params, const std::vector<std::vector<float>> & part, ggml_tensor * dst, int64_t n, int64_t rows_out, const int32_t * at = nullptr) {
    const int64_t ith = params->ith, nth = params->nth;
    const int64_t from = rows_out * ith / nth / 4 * 4, to = ith + 1 == nth ? rows_out : rows_out * (ith + 1) / nth / 4 * 4;
    for (int64_t v = 0; v < n; v++) {
        float * out = (float *) ((char *) dst->data + (size_t) (at ? at[v] : v) * dst->nb[1]);
        for (int64_t i = from; i < to; i += 4) {
            __m128 s = _mm_loadu_ps(part[0].data() + v * rows_out + i);
            for (size_t p = 1; p < part.size(); p++) s = _mm_add_ps(s, _mm_loadu_ps(part[p].data() + v * rows_out + i));
            _mm_storeu_ps(out + i, s);
        }
    }
}

static struct {
    sse2ffn::job job;
    std::vector<char> act;
    std::vector<std::vector<float>> part; // the helpers' sums in order, then this machine's
    int64_t todo; // parts to compute here: 1, or all of them once a helper is lost
    const matrix * m;
} F;

static void block_own(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * down, int64_t part, int64_t n) {
    const int64_t each = F.m->each[0], peers = (int64_t) F.part.size() - 1;
    sse2ffn::job & j = F.job;
    j.up = up; j.gate = gate; j.n = n; j.act = F.act.data();
    j.first = part * each;
    j.cols  = part == peers ? up->ne[1] - peers * each : each;
    j.down  = columns(down, j.first, j.cols);
    j.out   = F.part[(size_t) part].data();
    j.chips = part == peers;
    j.parts.box = nullptr;
    j.prepare();
}

// thread 0: the input to every helper, the first group with the request, the rest a group for each in turn
static void block_send(const matrix & u, const matrix & g, int64_t n, int64_t cols) {
    if (!S.synced) { sync(); if (S.off) return; }
    if (S.pending) { drain(); if (S.off) return; }
    const size_t vec = (size_t) (cols / QK_K) * sizeof(block_q8_K), bytes = (size_t) split_vectors(n) * vec, group = (size_t) split_group(n) * vec;
    for (auto & p : S.peers) split_window(p.fd, n);
    split_msg msg = {};
    msg.magic = SPLIT_MAGIC; msg.kind = SPLIT_FFN; msg.type = !S.exact; msg.id = F.m->id; msg.first = u.id; msg.count = g.id; msg.n = (uint32_t) n;
    for (auto & p : S.peers) if (!split_send2(p.fd, &msg, sizeof(msg), F.act.data(), std::min(group, bytes))) { drop("send failed", p.name); return; }
    for (size_t at = group; at < bytes; at += group) {
        for (auto & p : S.peers) if (!split_send(p.fd, F.act.data() + at, std::min(group, bytes - at))) { drop("send failed", p.name); return; }
    }
    S.t0 = std::chrono::steady_clock::now();
}

// thread 0: the helpers' sums, or compute them here if one is lost
static void block_finish(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * down, int64_t n) {
    const auto t1 = std::chrono::steady_clock::now();
    const size_t count = (size_t) (n * down->ne[1]);
    const auto alone = [&](size_t i) {
        block_own(up, gate, down, (int64_t) i, n);
        F.job.round1(0, [] {});
        F.job.round2(0, [] {});
        round_sums(F.part[i], n, down->ne[1]);
    };
    bool lost = S.off;
    std::string who;
    float ms = 0;
    const size_t peers = F.part.size() - 1;
    for (size_t i = 0; i < peers; i++) {
        split_head h = {};
        if (!lost) {
            errno = 0;
            lost = !split_recv(S.peers[i].fd, &h, sizeof(h), S.spin) || h.n != count || !receive_sums(S.peers[i].fd, F.part[i].data(), n, n, split_group(n), down->ne[1]);
            if (lost) fprintf(stderr, "split: %s for %d vectors: reply of %u, expected %zu\n", down->name, (int) n, h.n, count);
            if (lost) who = S.peers[i].name; else ms = std::max(ms, h.ms);
        }
        if (lost) alone(i);
    }
    if (lost) { if (!S.off) drop("no reply", who); return; }
    S.calls++; S.ops++;
    S.batches += n > 1;
    S.own    += std::chrono::duration<double>(t1 - S.t0).count();
    S.wait   += std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    S.helper += ms;
    if (!getenv("GGML_SPLIT_VERIFY")) return;
    for (size_t i = 0; i < peers; i++) { // recompute every helper's sums and compare
        const std::vector<float> theirs(F.part[i].begin(), F.part[i].begin() + (ptrdiff_t) count);
        alone(i);
        for (size_t k = 0; k < count; k++) if (memcmp(&theirs[k], &F.part[i][k], sizeof(float)) != 0) {
            if (S.differ++ % 1000 < 3) fprintf(stderr, "split: %s, %s: vector %zu of %d, row %zu: %.9g there, %.9g here\n", down->name, S.peers[i].name.c_str(), k / (size_t) down->ne[1], (int) n, k % (size_t) down->ne[1], theirs[k], F.part[i][k]);
            S.worst = std::fmax(S.worst, std::fabs((double) theirs[k] - F.part[i][k]));
        }
    }
    S.checked += (long long) (peers * count);
}

} // namespace sse2net

// for ggml-cpu.c
extern "C" bool sse2ffn_ready(const struct ggml_tensor * up, const struct ggml_tensor * gate, const struct ggml_tensor * down, const struct ggml_tensor * x);
extern "C" void sse2ffn_compute(const struct ggml_compute_params * params, const struct ggml_tensor * up, const struct ggml_tensor * gate, const struct ggml_tensor * down, const struct ggml_tensor * x, struct ggml_tensor * dst);

extern "C" bool sse2ffn_ready(const struct ggml_tensor * up, const struct ggml_tensor * gate, const struct ggml_tensor * down, const struct ggml_tensor * x) {
    return sse2net::block_ready(up, gate, down, x);
}

// all threads: x through up and gate, swiglu and down into dst
extern "C" void sse2ffn_compute(const struct ggml_compute_params * params, const struct ggml_tensor * up, const struct ggml_tensor * gate, const struct ggml_tensor * down, const struct ggml_tensor * x, struct ggml_tensor * dst) {
    using namespace sse2net;
    const int ith = params->ith, nth = params->nth;
    const int64_t n = x->ne[1], cols = x->ne[0], rows_out = down->ne[1];
    const size_t vec = (size_t) (cols / QK_K) * sizeof(block_q8_K);
    const bool one = ith == 0 && n == trace_n;
    if (one) T.start();
    if (ith == 0) {
        F.m = &S.map.find(down->data)->second;
        F.part.resize(S.helpers + 1);
        for (auto & p : F.part) if (p.size() < (size_t) (n * rows_out)) p.resize((size_t) (n * rows_out));
        F.act.resize((size_t) split_vectors(n) * vec);
        F.todo = S.off ? (int64_t) F.part.size() : 1;
        block_own(up, gate, down, (int64_t) F.part.size() - 1, n);
    }
    ggml_barrier(params->threadpool);
    for (int64_t v = 4 * ith; v < n; v += 4 * nth) {
        sse2ffn::pack((const float *) x->data + v * cols, cols, std::min<int64_t>(4, n - v), F.act.data() + (size_t) v * vec, 0, cols);
    }
    ggml_barrier(params->threadpool);
    const int64_t todo = F.todo;
    const auto barrier = [&] { ggml_barrier(params->threadpool); };
    if (one) T.mark(0);
    if (ith == 0 && todo == 1) block_send(S.map.find(up->data)->second, S.map.find(gate->data)->second, n, cols);
    if (one) T.mark(1);
    for (int64_t k = 0; k < todo; k++) {
        if (k > 0) {
            if (ith == 0) block_own(up, gate, down, k - 1, n);
            ggml_barrier(params->threadpool);
        }
        F.job.round1(ith, barrier);
        if (one && k == 0) T.mark(2);
        F.job.round2(ith, barrier); // the check and the fallback reuse the job afterwards
    }
    if (todo > 1) {
        if (ith == 0) for (size_t i = 0; i + 1 < F.part.size(); i++) round_sums(F.part[i], n, rows_out);
        ggml_barrier(params->threadpool);
    }
    if (todo == 1) {
        if (one) T.mark(3);
        if (ith == 0) block_finish(up, gate, down, n);
        if (one) T.mark(4);
        ggml_barrier(params->threadpool);
    }
    add_parts(params, F.part, dst, n, rows_out);
    if (one) T.mark(5);
}
#include "sse2-net-attn.h"
#include "sse2-net-dnet.h"
#endif
