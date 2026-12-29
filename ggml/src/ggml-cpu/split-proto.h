// Wire format shared by sse2-net.h (main machine) and split-helper.cpp. Little-endian, both ends x86.
#pragma once
#include <poll.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

static const uint32_t SPLIT_MAGIC = 0x38545053; // "SPT8"

enum { SPLIT_LOAD = 1, SPLIT_SYNC = 2, SPLIT_RUN = 3, SPLIT_FFN = 4, SPLIT_DNET_SET = 5, SPLIT_DNET = 6, SPLIT_DNET_GET = 7, SPLIT_DNET_PUT = 8,
       SPLIT_ATTN_SET = 9, SPLIT_ATTN = 10, SPLIT_ATTN_PUT = 11 };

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
struct split_attn {
    uint32_t q, k, v, out;                      // matrices
    int32_t first, heads, all, kv_all, dim, cells; // this helper's heads of all, key heads, numbers per head, room for tokens
    int32_t ret0, ret1;                         // key heads [ret0, ret1) go back to the main machine
    int32_t rope[16];
    float eps, scale;
};
struct split_head { uint32_t n; float ms; };       // starts each reply: entries that follow (SYNC: matrices held)
struct split_hit  { uint32_t row; float score; };  // one entry of a top-only reply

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

// two buffers in one packet where they fit; while the socket is full, more of the request is read into in[have, need)
static inline bool split_send2(int fd, const void * a, size_t an, const void * b, size_t bn, char * in = nullptr, size_t * have = nullptr, size_t need = 0) {
    size_t done = 0;
    while (done < an + bn) {
        iovec v[2] = { { (char *) a + (done < an ? done : an), done < an ? an - done : 0 }, { (char *) b + (done > an ? done - an : 0), done > an ? an + bn - done : bn } };
        msghdr h = {};
        h.msg_iov    = v;
        h.msg_iovlen = 2;
        const bool more = in && *have < need;
        ssize_t k = sendmsg(fd, &h, MSG_NOSIGNAL | (more ? MSG_DONTWAIT : 0));
        if (k > 0) { done += (size_t) k; continue; }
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

// polls without sleeping for spin_ms first, which avoids the wake-up delay between matrices, then blocks
static inline bool split_recv(int fd, void * p, size_t n, int spin_ms = 0) {
    using clock = std::chrono::steady_clock;
    char * c = (char *) p;
    bool spin = spin_ms > 0;
    unsigned tries = 0;
    clock::time_point until; // set late and checked rarely: reading the clock is slow on these machines
    while (n) {
        const ssize_t k = recv(fd, c, n, spin ? MSG_DONTWAIT : 0);
        if (k < 0 && errno == EINTR) continue;
        if (k < 0 && spin && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            if (++tries == 64) until = clock::now() + std::chrono::milliseconds(spin_ms);
            else if (tries % 64 == 0) spin = clock::now() < until;
            continue;
        }
        if (k <= 0) return false;
        c += k; n -= (size_t) k;
    }
    return true;
}
