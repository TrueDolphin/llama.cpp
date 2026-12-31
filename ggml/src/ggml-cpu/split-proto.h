// Wire format shared by sse2-net.h (main machine) and split-helper.cpp. Little-endian, both ends x86.
#pragma once
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

static const uint32_t SPLIT_MAGIC = 0x42545053; // "SPTB"

enum { SPLIT_LOAD = 1, SPLIT_SYNC = 2, SPLIT_RUN = 3, SPLIT_FFN = 4, SPLIT_DNET_SET = 5, SPLIT_DNET = 6, SPLIT_DNET_GET = 7, SPLIT_DNET_PUT = 8,
       SPLIT_ATTN_SET = 9, SPLIT_ATTN = 10, SPLIT_ATTN_PUT = 11, SPLIT_MESH_SET = 12, SPLIT_MESH_HELLO = 13, SPLIT_MESH = 14 };

// every message from main starts with this; LOAD is followed by the raw rows, RUN by the quantised activations
struct split_msg {
    uint32_t magic, kind, id, type, top, also;       // also: second matrix id + 1, same input
    uint32_t n, unused, first, count, first2, count2; // RUN: input vectors, rows wanted from this block and from the second one
    uint64_t ncols, rows;                             // FFN: id = down (this helper's columns only), first = up, count = gate
};
// DNET_SET: delta-net layer id with matrices first (q, k, v), first2 (z, or first again) and count (out), n heads of top numbers, also taps, unused tokens that can be undone; then eps, norm, convolution
// DNET: input n for layer id, first pending tokens to keep, top = 1 may be undone + 2 start empty; then gates, betas, activations. GET and PUT: its whole state
// ATTN_SET: attention layer id, followed by split_attn and the weights of the q and k norms
// ATTN: input n for layer id, count numbers of its plan (sse2-attn.h), then activations; the reply has the sums, then the keys and values asked for, group by group
// ATTN_PUT: n cells for layer id: their numbers, then keys and values of key heads first to first+count in 16 bits
// MESH_SET: what a helper needs for passes through all layers in which the machines exchange directly (sse2-mesh.h): id = its part, n = parts, count = layers, ncols = width of the input,
//   top = heads of a delta-net layer, first = which set of layers, rows = a number the helpers show each other (0 = they are connected already); then the address of every helper, split_mesh_ends,
//   its norm's weights if there is an output matrix, then per layer a split_mesh_layer, both norms' weights and for delta-net its gates. The reply has n = parts if it is connected to all others
// MESH_HELLO: the first message from one helper to another: id = its part, rows = that number
// MESH: a pass for n tokens through set id: first and top as for DNET, count numbers of the plan as for ATTN, first2 = 1 if only the count2 wanted tokens go through the last feed-forward block;
//   then the plan, the wanted tokens, and this helper's rows of the input, or for a set with an input matrix all of that one's quantised input.
//   The reply is its rows of the result, without a head, and with an output matrix a split_hit for each of its best rows
struct split_address { uint32_t ip, port; }; // in network byte order
struct split_mesh_layer { uint32_t linear, id, up, gate, down; float eps; };
struct split_mesh_ends { uint32_t input, output, top; float eps; uint32_t in_low, in_each, out_low, out_each; }; // matrices + 1, or 0; helper i holds rows from i * low and computes `each` from i * each
struct split_attn {
    uint32_t q, k, v, out;                      // matrices
    int32_t first, heads, all, kv_all, dim, cells; // this helper's heads of all, key heads, numbers per head, room for tokens
    int32_t ret0, ret1;                         // key heads [ret0, ret1) go back to the main machine
    int32_t rope[16];
    float eps, scale;
};
struct split_head { uint32_t n; float ms; };       // starts each reply: entries that follow (SYNC: matrices held)
struct split_hit  { uint32_t row; float score; };  // one entry of a top-only reply
// a row of scores may hold just the real ones, in order of their rows: this head, then `count` entries; no score has the bits of `magic`
struct split_list { uint32_t magic[2]; uint32_t count; float other; };
static const uint32_t SPLIT_LIST[2] = { 0x7fa0f5e1u, 0xffb1c3d7u };
static const int SPLIT_LIST_OK = 0x4c495354; // in the last parameter of a tensor whose only reader knows such rows
// FFN, DNET, ATTN with type = 1: the sums come in 16 bits, 64 rows at a time, each time for all vectors of the group; type = 0: in 32 bits
struct split_short { float scale; int16_t x[64]; };

// vectors stored for n inputs: groups of 4 are interleaved, a tail of 2 or 3 is padded to 4, a tail of 1 stays single
static inline int64_t split_vectors(int64_t n) { return n % 4 >= 2 ? n + 4 - n % 4 : n; }

// a batch travels and is computed in groups of this many vectors, so a helper can start before all of it has arrived
static inline int64_t split_group(int64_t n) { return n <= 32 ? 4 : n / 32 * 4; }
// tokens that may be undone stay together in a delta-net layer
static inline int64_t split_dnet_group(int64_t n, bool keep) { return keep ? split_vectors(n) : split_group(n); }

// room for a whole batch each way, so neither end waits for the other to read; before connect or listen. GGML_SPLIT_BUFFER = MB, 0 = leave to Linux
// needs CAP_NET_ADMIN; without it Linux starts small and grows, and long prompts right after the start read about a third slower
static inline bool split_buffers(int fd) {
    const char * v = getenv("GGML_SPLIT_BUFFER");
    const int bytes = (v ? atoi(v) : 4) * 1024 * 1024; // Linux doubles this for its own overhead
    if (bytes <= 0) return true;
    const bool out = setsockopt(fd, SOL_SOCKET, SO_SNDBUFFORCE, &bytes, sizeof(bytes)) == 0;
    return setsockopt(fd, SOL_SOCKET, SO_RCVBUFFORCE, &bytes, sizeof(bytes)) == 0 && out;
}

// a program that waits for this socket asks the network card itself for so many microseconds instead of waiting for its interrupt; needs CAP_NET_ADMIN, 0 = off
// GGML_SPLIT_BUSY sets it on either side
static inline void split_busy(int fd) {
    const char * v = getenv("GGML_SPLIT_BUSY");
    const int us = v ? atoi(v) : 0, budget = 8, yes = 1;
    if (us <= 0) return;
    if (setsockopt(fd, SOL_SOCKET, SO_BUSY_POLL, &us, sizeof(us)) != 0) perror("split: asking the network card directly");
#ifdef SO_PREFER_BUSY_POLL
    if (getenv("GGML_SPLIT_PREFER")) { setsockopt(fd, SOL_SOCKET, SO_PREFER_BUSY_POLL, &yes, sizeof(yes)); setsockopt(fd, SOL_SOCKET, SO_BUSY_POLL_BUDGET, &budget, sizeof(budget)); }
#endif
    (void) budget; (void) yes;
}

// While nobody reads, Linux acknowledges at once only if the window it offers stays the same; a window as large as the buffer shrinks with every packet,
// so long answers would crawl in until this machine has finished its own part. Before every batch: Linux forgets it when the size of the packets changes
static inline void split_window(int fd, int64_t n) {
    static const int bytes = (getenv("GGML_SPLIT_WINDOW") ? atoi(getenv("GGML_SPLIT_WINDOW")) : 128) * 1024; // KB, 0 = leave it to Linux
    if (n > 4 && bytes > 0) setsockopt(fd, IPPROTO_TCP, TCP_WINDOW_CLAMP, &bytes, sizeof(bytes));
}

// k bytes of the buffers in v are done
static inline void split_advance(iovec *& v, int & count, size_t k) {
    for (; count > 0 && k >= v->iov_len; v++, count--) k -= v->iov_len;
    if (count > 0) { v->iov_base = (char *) v->iov_base + k; v->iov_len -= k; }
}

static inline bool split_send(int fd, const void * p, size_t n) {
    const char * c = (const char *) p;
    while (n) {
        const ssize_t k = send(fd, c, n, MSG_NOSIGNAL);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) return false;
        c += k; n -= (size_t) k;
    }
    return true;
}

// several buffers in one packet where they fit; while the socket is full, more of the request is read into in[have, need)
static inline bool split_send_all(int fd, iovec * v, int count, char * in = nullptr, size_t * have = nullptr, size_t need = 0) {
    while (count > 0) {
        if (v->iov_len == 0) { v++; count--; continue; }
        msghdr h = {};
        h.msg_iov    = v;
        h.msg_iovlen = (size_t) count;
        const bool more = in && *have < need;
        ssize_t k = sendmsg(fd, &h, MSG_NOSIGNAL | (more ? MSG_DONTWAIT : 0));
        if (k > 0) { split_advance(v, count, (size_t) k); continue; }
        if (k < 0 && errno == EINTR) continue;
        if (!more || k == 0 || (errno != EAGAIN && errno != EWOULDBLOCK)) return false;
        k = recv(fd, in + *have, need - *have, MSG_DONTWAIT);
        if (k > 0) { *have += (size_t) k; continue; }
        if (k == 0 || (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) return false;
        pollfd p = { fd, POLLIN | POLLOUT, 0 };
        if (poll(&p, 1, 5000) <= 0) return false;
    }
    return true;
}

static inline bool split_send2(int fd, const void * a, size_t an, const void * b, size_t bn, char * in = nullptr, size_t * have = nullptr, size_t need = 0) {
    iovec v[2] = { { const_cast<void *>(a), an }, { const_cast<void *>(b), bn } };
    return split_send_all(fd, v, 2, in, have, need);
}

// polls without sleeping for spin_ms first, which avoids the wake-up delay between matrices, then blocks
static inline bool split_recv_all(int fd, iovec * v, int count, int spin_ms = 0) {
    using clock = std::chrono::steady_clock;
    bool spin = spin_ms > 0;
    unsigned tries = 0;
    clock::time_point until; // set late and checked rarely: reading the clock is slow on these machines
    while (count > 0) {
        if (v->iov_len == 0) { v++; count--; continue; }
        msghdr h = {};
        h.msg_iov    = v;
        h.msg_iovlen = (size_t) count;
        const ssize_t k = recvmsg(fd, &h, spin ? MSG_DONTWAIT : 0);
        if (k < 0 && errno == EINTR) continue;
        if (k < 0 && spin && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            if (++tries == 64) until = clock::now() + std::chrono::milliseconds(spin_ms);
            else if (tries % 64 == 0) spin = clock::now() < until;
            continue;
        }
        if (k <= 0) return false;
        split_advance(v, count, (size_t) k);
    }
    return true;
}

static inline bool split_recv(int fd, void * p, size_t n, int spin_ms = 0) {
    iovec v = { p, n };
    return split_recv_all(fd, &v, 1, spin_ms);
}

// The sums of a group of vectors travel in slices of rows, each slice for all its vectors, so a helper can send one while it computes the next.
// In memory they stay vector by vector on both sides. A single vector goes in halves, long batches are not sliced: their groups overlap already.
static const int SPLIT_SLICES = 4, SPLIT_SLICED = 32; // most slices, most vectors
static inline int64_t split_slices(int64_t total, int64_t rows) { return rows % 256 || total > SPLIT_SLICED ? 1 : total == 1 ? 2 : SPLIT_SLICES; }

// the pieces of slices [from, to) for k vectors of rows numbers, in the order they travel; returns how many
static inline int split_pieces(iovec * v, float * sums, int64_t k, int64_t rows, int64_t slices, int64_t from, int64_t to) {
    if (slices == 1 || k == 1) { // in one go
        v[0] = { sums + from * (rows / slices), (size_t) ((to - from) * (rows / slices) * k) * sizeof(float) };
        return 1;
    }
    int c = 0;
    for (int64_t s = from; s < to; s++) for (int64_t i = 0; i < k; i++) v[c++] = { sums + i * rows + s * (rows / slices), (size_t) (rows / slices) * sizeof(float) };
    return c;
}

// the sums of k vectors of a request for total
static inline bool split_recv_sums(int fd, float * sums, int64_t k, int64_t total, int64_t rows, int spin_ms) {
    iovec v[SPLIT_SLICES * SPLIT_SLICED];
    const int64_t slices = split_slices(total, rows);
    return split_recv_all(fd, v, split_pieces(v, sums, k, rows, slices, 0, slices), spin_ms);
}
