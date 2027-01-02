// Holds blocks of rows of a llama.cpp model's matrices and multiplies them for the main machine (see sse2-net.h).
// usage: split-helper port      (weights arrive from the main machine; SPLIT_SPIN_MS sets the polling time)
// No authentication: listen only on a private network.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "repack.h"
#include "sse2-attn.h"
#include "sse2-dnet.h"
#include "sse2-mesh.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <unistd.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>
#include <omp.h>
#include <sched.h>

extern "C" bool sse2net_mul(const struct ggml_tensor * t, const void * act, int64_t n, float * out, int64_t stride, int64_t first, int64_t count);
// graphics chip, in sse2-gpu.h: begin returns how many of the last rows it took (0 unless this is the output block)
extern "C" int64_t sse2gpu_begin(const struct ggml_tensor * t, const void * act, int64_t pool, int64_t n);
extern "C" void sse2gpu_finish(float * dst, int64_t stride);
extern "C" void sse2gpu_warm();
extern "C" bool sse2gpu_layer_warm(const struct ggml_tensor * t);
extern "C" void sse2gpu_layer_clear();
extern "C" void sse2skim_clear();

struct held { ggml_context * ctx; ggml_backend_buffer_t buf; ggml_tensor * t; };

static int spin_ms = 20;
static int door = -1; // the socket that takes calls
static int answer_door();
static int64_t log_n = 1; // SPLIT_LOG_N: requests for this many vectors are timed, each group by itself

// read one matrix block and let ggml reorder it exactly as llama.cpp does at load
static bool load(int fd, const split_msg & m, std::vector<held> & mats) {
    const size_t row = ggml_row_size((ggml_type) m.type, (int64_t) m.ncols);
    std::vector<uint8_t> raw((size_t) m.rows * row);
    if (m.id != mats.size() || !split_recv(fd, raw.data(), raw.size())) return false;
    ggml_init_params ip = { 2 * ggml_tensor_overhead(), nullptr, true };
    held h = {};
    h.ctx = ggml_init(ip);
    h.t   = ggml_new_tensor_2d(h.ctx, (ggml_type) m.type, (int64_t) m.ncols, (int64_t) m.rows);
    h.buf = ggml_backend_alloc_ctx_tensors_from_buft(h.ctx, ggml_backend_cpu_repack_buffer_type());
    if (!h.buf) return false;
    ggml_backend_tensor_set(h.t, raw.data(), 0, raw.size());
    mats.push_back(h);
    return true;
}

// some rows of one block for n vectors, in small pieces so an interrupted thread doesn't hold up the reply
static void score(const held & h, const void * act, int64_t n, float * out, int64_t first, int64_t rows) {
    const int64_t gpu = first + rows == h.t->ne[1] ? sse2gpu_begin(h.t, act, rows, n) : 0;
    const int64_t count = rows - gpu, piece = std::max<int64_t>(8, count / 16 / 8 * 8);
    #pragma omp parallel for schedule(dynamic, 1) num_threads(2)
    for (int64_t a = 0; a < count; a += piece) {
        sse2net_mul(h.t, act, n, out + a, rows, first + a, std::min(piece, count - a));
    }
    if (gpu) sse2gpu_finish(out - first, rows);
}

static void all_here() {
    #pragma omp barrier
}

// the best rows of the output matrix without scoring all of them
static void skim_best(void * skim, const void * act, int64_t n, int64_t top, std::vector<split_hit> & h) {
    h.resize((size_t) (n * top));
    sse2skim_begin(skim, act, n, top);
    #pragma omp parallel num_threads(2)
    {
        sse2skim_scan(skim, omp_get_thread_num() == 0);
        all_here();
        sse2skim_choose(skim);
        all_here();
        sse2skim_rescore(skim);
        all_here();
        sse2skim_best(skim, h.data(), 0);
    }
    sse2skim_verify(skim, act);
}

// this helper's slice of a whole feed-forward block for n vectors
static void ffn_slice(sse2ffn::job & j, const held & up, const held & gate, const held & down, const char * act, int64_t n, float * out) {
    j.up = up.t; j.gate = gate.t; j.down = down.t; j.first = 0; j.cols = down.t->ne[0]; j.n = n; j.act = act; j.out = out; j.chips = true;
    j.prepare();
    #pragma omp parallel num_threads(2)
    {
        const int ith = omp_get_thread_num();
        j.round1(ith, all_here);
        j.round2(ith, all_here);
    }
}

// this helper's heads of a delta-net layer, with their running state
struct dnet {
    sse2dnet::layer l;
    uint32_t in, z, out;
    std::vector<float> small, state; // eps, norm and convolution weights
};

static bool dnet_set(int fd, const split_msg & m, const std::vector<held> & mats, std::vector<dnet> & nets) {
    const int64_t heads = m.n, dim = m.top, taps = m.also, pend = m.unused, wide = heads * dim;
    if (m.id > nets.size() || m.first >= mats.size() || m.first2 >= mats.size() || m.count >= mats.size() || heads < 1 || heads > 4096 || dim < 32 || dim > QK_K || QK_K % dim || taps < 1 || taps > 64 || pend > 4096) return false;
    const bool one = m.first2 == m.first; // q, k, v and z in one matrix
    if (mats[m.first].t->ne[1] != (one ? 4 : 3) * wide || (!one && (mats[m.first2].t->ne[1] != wide || mats[m.first2].t->ne[0] != mats[m.first].t->ne[0])) || mats[m.count].t->ne[0] != wide || mats[m.count].t->ne[1] % sse2ffn::PIECE) return false;
    if (m.id == nets.size()) nets.emplace_back();
    dnet & d = nets[m.id];
    d.in = m.first; d.z = m.first2; d.out = m.count;
    d.small.resize((size_t) (1 + dim + taps * 3 * wide));
    if (!split_recv(fd, d.small.data(), d.small.size() * sizeof(float))) return false;
    d.l.eps = d.small[0]; d.l.norm = d.small.data() + 1; d.l.ker = d.l.norm + dim;
    d.l.all = heads; d.l.dim = dim; d.l.taps = taps; d.l.pend = pend;
    d.state.assign(d.l.floats(), 0.0f);
    d.l.place(d.state.data());
    return true;
}

template <typename Job>
static void rounds(Job & j) {
    j.chips = true;
    j.prepare();
    #pragma omp parallel num_threads(2)
    {
        const int ith = omp_get_thread_num();
        j.round1(ith, all_here);
        j.round2();
        all_here();
        j.round3(ith, all_here);
    }
}

// this helper's heads of an attention layer, with the keys and values they read
struct attn {
    sse2attn::layer l;
    split_attn s;
    std::vector<float> norms;
};

static bool attn_set(int fd, const split_msg & m, const std::vector<held> & mats, std::vector<std::unique_ptr<attn>> & layers) {
    std::unique_ptr<attn> a(new attn);
    split_attn & s = a->s;
    if (m.id > layers.size() || !split_recv(fd, &s, sizeof(s))) return false;
    if (std::max({ s.q, s.k, s.v, s.out }) >= mats.size() || s.kv_all < 1 || s.all < 1 || s.all > 4096 || s.all % s.kv_all || s.dim < 64 || s.dim % 64 || s.dim > QK_K || QK_K % s.dim ||
        s.heads < 1 || s.first < 0 || s.heads > s.all - s.first || s.heads * s.dim % QK_K || s.cells < 1 || s.cells > 1 << 24 || s.ret0 < 0 || s.ret0 > s.ret1 || s.ret1 > s.kv_all ||
        s.rope[1] < 8 || s.rope[1] > s.dim || s.rope[1] % 8) return false;
    const ggml_tensor * q = mats[s.q].t, * k = mats[s.k].t, * v = mats[s.v].t, * out = mats[s.out].t;
    if (q->ne[1] != 2 * s.heads * s.dim || k->ne[1] != s.kv_all * s.dim || v->ne[1] != k->ne[1] || k->ne[0] != q->ne[0] || v->ne[0] != q->ne[0] || out->ne[0] != s.heads * s.dim || out->ne[1] % sse2ffn::PIECE) return false;
    a->norms.resize((size_t) (2 * s.dim));
    if (!split_recv(fd, a->norms.data(), a->norms.size() * sizeof(float))) return false;
    a->l.q_first = s.first; a->l.all = s.all; a->l.kv_all = s.kv_all; a->l.dim = s.dim; a->l.cells = s.cells;
    a->l.eps = s.eps; a->l.scale = s.scale; a->l.q_norm = a->norms.data(); a->l.k_norm = a->norms.data() + s.dim;
    memcpy(a->l.rope, s.rope, sizeof(s.rope));
    const int64_t kv0 = s.first / a->l.ratio(), kv1 = (s.first + s.heads - 1) / a->l.ratio() + 1;
    if (s.ret0 < s.ret1 && (s.ret0 < kv0 || s.ret1 > kv1)) return false;
    for (int64_t kv = kv0; kv < kv1; kv++) if (!a->l.make_room(kv)) return false;
    if (m.id == layers.size()) layers.emplace_back();
    layers[m.id] = std::move(a);
    return true;
}

// connections to the other helpers
struct links {
    std::vector<int> fds;
    int fd[sse2mesh::MOST];
    int parts = 0; // 0 = not connected
    ~links() { hang_up(); }
    void hang_up() { for (int f : fds) close(f); fds.clear(); parts = 0; }
    bool connect_all(const std::vector<split_address> & where, int me, uint64_t secret);
};

// calls the helpers before this one, waits for those after it
bool links::connect_all(const std::vector<split_address> & where, int me, uint64_t secret) {
    const int parts1 = (int) where.size() + 1;
    const int one = 1;
    const timeval most = { 5, 0 };
    const auto tune = [&](int f) {
        setsockopt(f, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        setsockopt(f, SOL_SOCKET, SO_SNDTIMEO, &most, sizeof(most));
        setsockopt(f, SOL_SOCKET, SO_RCVTIMEO, &most, sizeof(most));
        split_busy(f);
    };
    for (int j = 0; j < me; j++) {
        const int f = socket(AF_INET, SOCK_STREAM, 0);
        if (f < 0) return false;
        fds.push_back(f);
        tune(f);
        split_buffers(f);
        sockaddr_in a = {};
        a.sin_family = AF_INET; a.sin_addr.s_addr = where[(size_t) j].ip; a.sin_port = (in_port_t) where[(size_t) j].port;
        split_msg hello = {};
        hello.magic = SPLIT_MAGIC; hello.kind = SPLIT_MESH_HELLO; hello.id = (uint32_t) me; hello.rows = secret;
        if (connect(f, (sockaddr *) &a, sizeof(a)) != 0 || !split_send(f, &hello, sizeof(hello))) { perror("helper: reaching another helper"); return false; }
        fd[j] = f;
    }
    std::vector<bool> here((size_t) parts1, false);
    for (int left = parts1 - 2 - me; left > 0;) {
        pollfd q = { door, POLLIN, 0 };
        if (poll(&q, 1, 10000) <= 0) { fprintf(stderr, "helper: %d other helpers didn't call\n", left); return false; }
        const int f = answer_door();
        if (f < 0) continue;
        tune(f);
        split_msg hello = {};
        if (!split_recv(f, &hello, sizeof(hello)) || hello.magic != SPLIT_MAGIC || hello.kind != SPLIT_MESH_HELLO || hello.rows != secret || (int) hello.id <= me || (int) hello.id >= parts1 - 1 || here[hello.id]) { close(f); continue; }
        here[hello.id] = true;
        fds.push_back(f);
        fd[hello.id] = f;
        left--;
    }
    parts = parts1;
    return true;
}

// a set of layers through which the machines pass tokens with direct exchange (sse2-mesh.h): this helper's share
struct meshed : sse2mesh::machine {
    links & to;
    split_mesh_ends ends = {};
    std::vector<float> last;                   // weights of the norm before the output matrix
    std::vector<held> & mats;
    std::vector<struct dnet> & nets;
    std::vector<std::unique_ptr<struct attn>> & looks;
    std::vector<split_mesh_layer> l;
    std::vector<std::vector<float>> weights;   // per layer: both norms, for delta-net also the scales, biases and factors of the gates
    std::vector<sse2dnet::gates> gates;
    std::vector<sse2mesh::layer> plain;
    sse2mesh::pass p;
    sse2ffn::job block;
    sse2dnet::job net;
    sse2attn::job look;
    sse2attn::plan plan;
    sse2attn::turns turns;
    std::vector<ggml_fp16_t> box;
    bool ready = false, keep = false;
    int64_t n_rep = 0;

    meshed(links & to, std::vector<held> & mats, std::vector<struct dnet> & nets, std::vector<std::unique_ptr<struct attn>> & looks) : to(to), mats(mats), nets(nets), looks(looks) {}
    ~meshed() override { p.time.print("helper"); }

    const ggml_tensor * rows(int which, int, int64_t & first, int64_t & count) override {
        const bool in = which == INPUT;
        count = in ? ends.in_each : ends.out_each;
        first = p.me * (count - (in ? ends.in_low : ends.out_low));
        return mats[(in ? ends.input : ends.output) - 1].t;
    }

    sse2ffn::job & ffn(int64_t il, int, int64_t n) override {
        const split_mesh_layer & x = l[(size_t) il];
        block.up = mats[x.up].t; block.gate = mats[x.gate].t; block.down = mats[x.down].t; block.first = 0; block.cols = block.down->ne[0]; block.n = n; block.chips = true;
        return block;
    }
    sse2dnet::job & dnet(int64_t il, int part, int64_t n, const float * gb) override {
        struct dnet & d = nets[l[(size_t) il].id];
        d.l.in = mats[d.in].t; d.l.z = mats[d.z].t;
        net.l = &d.l; net.out = mats[d.out].t; net.first = 0; net.heads = d.l.all; net.n = n; net.n_rep = n_rep; net.keep = keep; net.last = true; net.chips = true;
        net.step = p.heads; net.gate = gb + part * d.l.all; net.beta = net.gate + n * p.heads;
        return net;
    }
    sse2attn::job & attn(int64_t il, int, int64_t n) override {
        struct attn & a = *looks[l[(size_t) il].id];
        const int64_t d = a.l.dim, ret0 = a.s.ret0, ret1 = a.s.ret1;
        a.l.q = mats[a.s.q].t; a.l.k = mats[a.s.k].t; a.l.v = mats[a.s.v].t;
        look.l = &a.l; look.out = mats[a.s.out].t; look.p = &plan; look.table = turns.get(a.l, plan.pos, n);
        look.first = a.s.first; look.heads = a.s.heads; look.t0 = 0; look.n = n; look.chips = true;
        look.keys_of_heads();
        box.resize((size_t) (n * (ret1 - ret0) * 2 * d));
        look.save = [this, d, ret0, ret1](int64_t kv, int64_t t, const ggml_fp16_t * h) {
            if (kv >= ret0 && kv < ret1) memcpy(box.data() + (t * (ret1 - ret0) + kv - ret0) * 2 * d, h, (size_t) (2 * d) * sizeof(*h));
        };
        return look;
    }
    void heads(int64_t il, int part, int64_t & first, int64_t & count) override { count = nets[l[(size_t) il].id].l.all; first = part * count; }
    size_t keys(int64_t, int) override { return box.size() * sizeof(ggml_fp16_t); }
    char * keys_at(int64_t, int) override { return (char *) box.data(); }

    // reads what the main machine says about the layers; false if it makes no sense
    bool set(int fd, const split_msg & m) {
        const int64_t wide = (int64_t) m.ncols, H = m.top;
        if (m.n < 2 || m.n > (uint32_t) sse2mesh::MOST || m.id + 1 >= m.n || m.count < 1 || m.count > 4096 || wide < 1 || wide > 1 << 20 || wide % QK_K || wide / QK_K < m.n || H < 0 || H > 4096) return false;
        std::vector<split_address> where(m.n - 1);
        if (!split_recv(fd, where.data(), where.size() * sizeof(split_address)) || !split_recv(fd, &ends, sizeof(ends))) return false;
        if (ends.input > mats.size() || ends.output > mats.size() || !ends.output != !ends.top) return false;
        if (ends.output) {
            last.resize((size_t) wide);
            if (!split_recv(fd, last.data(), last.size() * sizeof(float))) return false;
        }
        l.assign(m.count, {}); weights.assign(m.count, {}); gates.assign(m.count, {}); plain.assign(m.count, {});
        for (size_t il = 0; il < m.count; il++) {
            split_mesh_layer & x = l[il];
            if (!split_recv(fd, &x, sizeof(x)) || std::max({ x.up, x.gate, x.down }) >= mats.size()) return false;
            const ggml_tensor * up = mats[x.up].t, * gate = mats[x.gate].t, * down = mats[x.down].t;
            if (up->ne[0] != wide || !ggml_are_same_shape(up, gate) || up->ne[1] != down->ne[0] || down->ne[1] != wide) return false;
            if (x.linear) {
                if (x.id >= nets.size() || nets[x.id].l.all * (int64_t) (m.n - 1) >= H || mats[nets[x.id].out].t->ne[1] != wide || mats[nets[x.id].in].t->ne[0] != wide) return false;
            } else if (x.id >= looks.size() || !looks[x.id] || mats[looks[x.id]->s.out].t->ne[1] != wide || mats[looks[x.id]->s.q].t->ne[0] != wide) return false;
            const size_t norms = (size_t) (2 * wide), scales = x.linear ? (size_t) (2 * H * (wide / QK8_0)) : 0;
            weights[il].resize(norms + scales + (x.linear ? (size_t) (2 * H) : 0));
            float * w = weights[il].data();
            if (!split_recv(fd, w, norms * sizeof(float))) return false;
            plain[il].linear = x.linear != 0; plain[il].eps = x.eps; plain[il].norm[0] = w; plain[il].norm[1] = w + wide;
            if (!x.linear) continue;
            sse2dnet::gates & g = gates[il];
            g.heads = H; g.cols = wide;
            g.q.resize((size_t) (2 * H * wide));
            if (!split_recv(fd, g.q.data(), g.q.size()) || !split_recv(fd, w + norms, (scales + (size_t) (2 * H)) * sizeof(float))) return false;
            g.scale.assign(w + norms, w + norms + scales);
            g.bias = w + norms + scales; g.a = g.bias + H;
            plain[il].gates = &g;
        }
        p.parts = (int) m.n; p.me = (int) m.id; p.wide = wide; p.heads = H; p.layers = plain.data(); p.count = m.count; p.m = this;
        p.wide_in = ends.input ? mats[ends.input - 1].t->ne[0] : 0; p.top = ends.top; p.last.eps = ends.eps; p.last.norm[0] = last.data();
        int64_t first, count;
        if (ends.input  && (rows(INPUT, p.me, first, count)->ne[1] < first + count || first < 0 || first % 8 || count != p.to(p.me) - p.from(p.me))) return false;
        if (ends.output && (rows(OUTPUT, p.me, first, count)->ne[1] < first + count || first < 0 || first % 8 || count < p.top || mats[ends.output - 1].t->ne[0] != wide)) return false;
        p.time_n = getenv("SPLIT_LOG_N") ? log_n : 0;
        if (getenv("SPLIT_AWAKE")) p.awake = atof(getenv("SPLIT_AWAKE"));
        if (m.rows) { to.hang_up(); to.connect_all(where, p.me, m.rows); }
        ready = to.parts == p.parts;
        std::copy(to.fd, to.fd + p.parts, p.fd);
        p.fd[p.parts - 1] = fd;
        p.warm();
        return true;
    }
    // one pass; false if a machine is lost or the request makes no sense
    bool pass(int fd, const split_msg & m) {
        const int64_t n = m.n;
        if (!ready || n < 1 || n > sse2mesh::TOKENS || m.count > 1 << 26 || m.count2 > m.n) return false;
        p.start(n);
        p.some = m.first2 != 0;
        p.want.resize(m.count2);
        plan.raw.resize(m.count);
        keep = m.top & 1; n_rep = m.first;
        iovec v[2 + sse2mesh::TOKENS];
        v[0] = { plan.raw.data(), plan.raw.size() * sizeof(int32_t) };
        v[1] = { p.want.data(), p.want.size() * sizeof(int32_t) };
        v[2] = { p.act0.data(), p.act0_bytes() };
        for (int64_t t = 0; !ends.input && t < n; t++) v[2 + t] = { p.x.data() + t * p.wide + p.from(p.me), (size_t) (p.to(p.me) - p.from(p.me)) * sizeof(float) };
        if (!split_recv_all(fd, v, (int) (2 + (ends.input ? 1 : n)), spin_ms)) return false;
        for (size_t w = 0; w < p.want.size(); w++) if (p.want[w] < (w ? p.want[w - 1] + 1 : 0) || p.want[w] >= n) return false;
        for (const split_mesh_layer & x : l) {
            if (!x.linear) { if (!plan.read(n, looks[x.id]->l.cells) || plan.m != n) return false; continue; }
            struct dnet & d = nets[x.id];
            if (n_rep > d.l.pend || (keep && n > d.l.pend)) return false;
            if (m.top & 2) std::fill(d.state.begin(), d.state.end(), 0.0f);
        }
        bool ok = true;
        #pragma omp parallel num_threads(2)
        {
            const bool good = p.run(omp_get_thread_num(), all_here);
            if (omp_get_thread_num() == 0) ok = good;
        }
        if (!ok) fprintf(stderr, "helper: lost machine %d in a pass, errno %d\n", p.who, errno);
        return ok;
    }
};

// the k highest of count scores, kept in a min-heap whose front is the smallest of them
static void pick_top(const float * out, size_t count, size_t k, std::vector<split_hit> & h) {
    const auto above = [](const split_hit & a, const split_hit & b) { return a.score > b.score; };
    h.clear();
    for (uint32_t i = 0; i < count; i++) {
        if (h.size() < k) {
            h.push_back({ i, out[i] });
            std::push_heap(h.begin(), h.end(), above);
        } else if (out[i] > h.front().score) {
            std::pop_heap(h.begin(), h.end(), above);
            h.back() = { i, out[i] };
            std::push_heap(h.begin(), h.end(), above);
        }
    }
}

// SPLIT_URGENT=1: both threads sleep while waiting and go before ordinary programs while they calculate.
// SPLIT_URGENT=2: they stay awake between the blocks of an answer, but at the lowest priority, so anything else on the machine goes first.
// Only for up to 32 vectors at a time (tens of ms at most), with a pause between requests, so the machine's other work gets its turn; long batches run as usual.
static int threads[2], urgent_now = 0, urgent_on = 0;
static bool early_on = false; // SPLIT_EARLY=1: parts of a reply leave while the rest is being computed

enum { USUAL = 0, FIRST = 1, LAST = 2 };
static void urgent(int how) {
    if (!urgent_on || how == urgent_now) return;
    sched_param p = {};
    p.sched_priority = how == FIRST ? 1 : 0;
    for (int t : threads) if (sched_setscheduler(t, how == FIRST ? SCHED_FIFO : how == LAST ? SCHED_IDLE : SCHED_OTHER, &p) != 0) { perror("helper: urgent"); urgent_on = 0; return; }
    urgent_now = how;
}

// ask the scheduler for full clock speed whenever these threads run, so short bursts after a wait aren't slow
struct split_sched_attr { uint32_t size, policy; uint64_t flags; int32_t nice; uint32_t priority; uint64_t runtime, deadline, period; uint32_t util_min, util_max; };

static void boost_all() {
    int bad = 0;
    #pragma omp parallel num_threads(2) reduction(+ : bad)
    {
        threads[omp_get_thread_num()] = (int) syscall(SYS_gettid);
        split_sched_attr a = {};
        a.size     = sizeof(a);
        a.flags    = 0x08 | 0x10 | 0x20; // keep policy, keep parameters, set minimum utilisation
        a.util_min = 1024;
        if (syscall(SYS_sched_setattr, 0, &a, 0) != 0) bad++;
    }
    fprintf(stderr, "helper: full-speed hint %s\n", bad ? "refused" : "set");
}

static void serve(int fd) {
    std::vector<held> mats;
    std::vector<uint8_t> act;
    std::vector<float> out;
    std::vector<split_hit> hits, all;
    sse2ffn::job job;
    std::vector<dnet> nets;
    sse2dnet::job heads;
    std::vector<float> gb, layers; // gates then betas; ms per delta-net layer
    std::vector<std::unique_ptr<attn>> looks;
    sse2attn::job look;
    sse2attn::plan plan;
    sse2attn::turns turns;
    std::vector<float> attentions; // ms per attention layer
    links others;
    std::vector<std::unique_ptr<meshed>> meshes;
    std::vector<float> passes; // ms per pass through all layers
    std::vector<float> times; // ms per shared layer matrix (not the output one)
    std::vector<float> blocks; // ms per feed-forward block
    long long n = 0;
    double ms = 0, bytes = 0;
    split_msg m;
    size_t have = 0; // bytes of the request read so far
    bool lost = false;
    std::mutex sending;
    std::vector<split_short> box; // the sums of a group in 16 bits
    struct { int64_t k, rows, slices, sent; unsigned ready; bool first, small; split_head head; int64_t t0; double part; } reply = {}; // sums of k tokens, slices of them sent and ready
    // slices [from, to) as they travel
    const auto pieces = [&](iovec * v, int64_t from, int64_t to) {
        if (!reply.small) return split_pieces(v, out.data(), reply.k, reply.rows, reply.slices, from, to);
        const int64_t each = reply.rows / reply.slices / sse2ffn::PIECE * reply.k;
        v[0] = { box.data() + from * each, (size_t) ((to - from) * each) * sizeof(split_short) };
        return 1;
    };
    // starts a group of k tokens of a request for total, all numbers in the whole reply; its slices leave in order, sent by whichever thread finishes one
    const auto start_reply = [&](sse2ffn::slicer & parts, int64_t total, int64_t k, int64_t rows, int64_t from, int64_t all) {
        reply = { k, rows, split_slices(total, rows), 0, 0, from == 0, m.type == 1, { (uint32_t) all, 0 }, ggml_time_us(), (double) total / (double) std::max<int64_t>(1, k) };
        if (reply.small && box.size() < (size_t) (k * rows / sse2ffn::PIECE)) box.resize((size_t) (k * rows / sse2ffn::PIECE));
        parts.box = reply.small ? box.data() : nullptr;
        parts.k   = k;
        parts.start(rows, reply.slices, !early_on || k == 0 || reply.slices == 1 ? std::function<void(int64_t)>() : [&](int64_t s) {
            std::lock_guard<std::mutex> hold(sending);
            reply.ready |= 1u << s;
            int64_t to = reply.sent;
            while (reply.ready >> to & 1) to++;
            if (to == reply.sent || lost) return;
            iovec v[1 + SPLIT_SLICES * SPLIT_SLICED];
            reply.head.ms = (float) ((double) (ggml_time_us() - reply.t0) / 1e3 * reply.part);
            v[0] = { &reply.head, reply.first && reply.sent == 0 ? sizeof(reply.head) : 0 };
            if (!split_send_all(fd, v, 1 + pieces(v + 1, reply.sent, to))) lost = true;
            reply.sent = to;
        });
    };
    // after the last round: what is not on its way yet, then the numbers behind the sums
    const auto end_reply = [&] {
        iovec v[2 + SPLIT_SLICES * SPLIT_SLICED];
        const size_t sums = (size_t) (reply.k * reply.rows);
        reply.head.ms = (float) ((double) (ggml_time_us() - reply.t0) / 1e3 * reply.part);
        v[0] = { &reply.head, reply.first && reply.sent == 0 ? sizeof(reply.head) : 0 };
        int c = 1;
        if (reply.k) c += pieces(v + 1, reply.sent, reply.slices);
        v[c++] = { out.data() + sums, (out.size() - sums) * sizeof(float) };
        return !lost && split_send_all(fd, v, c, (char *) act.data(), &have, act.size());
    };
    const auto next = [&] {
        if (urgent_on == 2 && urgent_now == FIRST) urgent(LAST);
        return split_recv(fd, &m, sizeof(m), mats.empty() ? 0 : spin_ms) && m.magic == SPLIT_MAGIC;
    };
    while (next()) {
        if (m.kind == SPLIT_LOAD) {
            if (!load(fd, m, mats)) { fprintf(stderr, "helper: loading matrix %u failed\n", m.id); break; }
            bytes += (double) ggml_nbytes(mats.back().t);
            continue;
        }
        if (m.kind == SPLIT_SYNC) {
            const split_head h = { (uint32_t) mats.size(), 0 };
            sse2gpu_warm(); // set the chip up now, not during the first multiplication
            for (const auto & h : mats) if (!sse2gpu_layer_warm(h.t)) break;
            for (const auto & h : mats) if (h.t->type == GGML_TYPE_Q6_K && h.t->ne[1] >= 40000) sse2skim_of(h.t, 0, h.t->ne[1]); // the output matrix
            fprintf(stderr, "helper: holding %zu matrices, %.0f MB of weights\n", mats.size(), bytes / 1e6);
            if (!split_send(fd, &h, sizeof(h))) break;
            continue;
        }
        if (m.kind == SPLIT_MESH || m.kind == SPLIT_FFN || m.kind == SPLIT_RUN || m.kind == SPLIT_DNET || m.kind == SPLIT_ATTN) urgent(m.n <= SPLIT_SLICED ? FIRST : USUAL);
        if (m.kind == SPLIT_DNET_SET) {
            if (!dnet_set(fd, m, mats, nets)) { fprintf(stderr, "helper: delta-net layer %u refused\n", m.id); break; }
            continue;
        }
        if (m.kind == SPLIT_MESH_SET) {
            if (m.first != meshes.size() || m.first > 8) break;
            meshes.emplace_back(new meshed(others, mats, nets, looks));
            if (!meshes.back()->set(fd, m)) { fprintf(stderr, "helper: the layers for direct exchange make no sense\n"); break; }
            const split_head h = { meshes.back()->ready ? m.n : 0, 0 };
            if (!split_send(fd, &h, sizeof(h))) break;
            continue;
        }
        if (m.kind == SPLIT_MESH) {
            const int64_t t0 = ggml_time_us();
            if (m.id >= meshes.size() || !meshes[m.id]->pass(fd, m)) break;
            const double ms1 = (ggml_time_us() - t0) / 1e3;
            if (m.n == log_n) passes.push_back((float) ms1);
            ms += ms1;
            n++;
            continue;
        }
        if (m.kind == SPLIT_DNET_PUT) {
            if (m.id >= nets.size() || !split_recv(fd, nets[m.id].state.data(), nets[m.id].state.size() * sizeof(float))) break;
            continue;
        }
        if (m.kind == SPLIT_DNET_GET) {
            if (m.id >= nets.size()) break;
            const split_head h = { (uint32_t) nets[m.id].state.size(), 0 };
            if (!split_send2(fd, &h, sizeof(h), nets[m.id].state.data(), nets[m.id].state.size() * sizeof(float))) break;
            continue;
        }
        if (m.kind == SPLIT_DNET) {
            if (m.id >= nets.size() || m.n < 1 || m.n > 65536 || m.first > nets[m.id].l.pend) break;
            dnet & d = nets[m.id];
            const int64_t total = m.n, H = d.l.all;
            const bool keep = m.top & 1;
            if (keep && total > d.l.pend) break;
            if (m.top & 2) std::fill(d.state.begin(), d.state.end(), 0.0f);
            gb.resize((size_t) (2 * total * H));
            if (!split_recv(fd, gb.data(), gb.size() * sizeof(float), spin_ms)) break;
            heads.l = &d.l; heads.out = mats[d.out].t; heads.first = 0; heads.heads = H; heads.last = true; heads.keep = keep; heads.step = H;
            d.l.in = mats[d.in].t; d.l.z = mats[d.z].t;
            const size_t vec = (size_t) (d.l.in->ne[0] / QK_K) * sizeof(block_q8_K);
            const int64_t group = split_dnet_group(total, keep), rows = heads.out->ne[1];
            act.resize((size_t) split_vectors(total) * vec);
            have = 0;
            bool ok = true;
            for (int64_t from = 0; ok && from < total; from += group) { // each group is answered before the next one is computed
                const int64_t k = std::min(group, total - from);
                const size_t want = (size_t) split_vectors(from + k) * vec;
                if (have < want) {
                    if (!split_recv(fd, act.data() + have, want - have, spin_ms)) { ok = false; break; }
                    have = want;
                }
                const int64_t t0 = ggml_time_us();
                out.resize((size_t) (k * rows));
                heads.n = k; heads.n_rep = from ? 0 : m.first;
                heads.act  = (const char *) act.data() + (size_t) from * vec;
                heads.gate = gb.data() + from * H;
                heads.beta = heads.gate + total * H;
                heads.sum  = out.data();
                start_reply(heads.parts, total, k, rows, from, total * rows);
                rounds(heads);
                const double ms1 = (ggml_time_us() - t0) / 1e3;
                ok = end_reply();
                ms += ms1;
                if (total == log_n) layers.push_back((float) ms1);
            }
            if (!ok) break;
            n++;
            continue;
        }
        if (m.kind == SPLIT_ATTN_SET) {
            if (!attn_set(fd, m, mats, looks)) { fprintf(stderr, "helper: attention layer %u refused\n", m.id); break; }
            continue;
        }
        if (m.kind == SPLIT_ATTN_PUT) {
            if (m.id >= looks.size() || !looks[m.id]) break;
            sse2attn::layer & l = looks[m.id]->l;
            const int64_t kv0 = m.first, kvs = m.count, d = l.dim;
            if (m.n < 1 || (int64_t) m.n > l.cells || kv0 + kvs > l.kv_all) break;
            bool ok = true;
            for (int64_t kv = kv0; kv < kv0 + kvs; kv++) ok = ok && l.past[(size_t) kv];
            std::vector<int32_t> cells(m.n);
            std::vector<ggml_fp16_t> h((size_t) (m.n * kvs * 2 * d));
            if (!ok || !split_recv(fd, cells.data(), cells.size() * sizeof(int32_t)) || !split_recv(fd, h.data(), h.size() * sizeof(ggml_fp16_t))) break;
            for (int32_t c : cells) ok = ok && c >= 0 && c < l.cells;
            if (!ok) break;
            #pragma omp parallel for num_threads(2)
            for (int64_t i = 0; i < (int64_t) m.n; i++) for (int64_t kv = 0; kv < kvs; kv++) {
                float x[2 * sse2attn::MAX_DIM];
                ggml_cpu_fp16_to_fp32(h.data() + (i * kvs + kv) * 2 * d, x, 2 * d);
                l.put(kv0 + kv, cells[(size_t) i], x);
            }
            continue;
        }
        if (m.kind == SPLIT_ATTN) {
            if (m.id >= looks.size() || !looks[m.id] || m.n < 1 || m.n > 65536 || m.count > 1 << 26) break;
            attn & a = *looks[m.id];
            const int64_t total = m.n, d = a.l.dim, ret = a.s.ret1 - a.s.ret0, group = split_group(total);
            plan.raw.resize(m.count);
            if (!split_recv(fd, plan.raw.data(), plan.raw.size() * sizeof(int32_t), spin_ms) || !plan.read(total, a.l.cells)) break;
            a.l.q = mats[a.s.q].t; a.l.k = mats[a.s.k].t; a.l.v = mats[a.s.v].t;
            look.l = &a.l; look.out = mats[a.s.out].t; look.p = &plan; look.table = turns.get(a.l, plan.pos, total);
            look.first = a.s.first; look.heads = a.s.heads;
            look.keys_of_heads();
            const size_t vec = (size_t) (a.l.q->ne[0] / QK_K) * sizeof(block_q8_K);
            const int64_t rows = look.out->ne[1], count = plan.m * rows + total * ret * d;
            act.resize((size_t) split_vectors(total) * vec);
            have = 0;
            bool ok = true;
            for (int64_t from = 0; ok && from < total; from += group) { // each group is answered before the next one is computed
                const int64_t k = std::min(group, total - from), wanted = plan.first_wanted(from + k) - plan.first_wanted(from);
                const size_t want = (size_t) split_vectors(from + k) * vec;
                if (have < want) {
                    if (!split_recv(fd, act.data() + have, want - have, spin_ms)) { ok = false; break; }
                    have = want;
                }
                const int64_t t0 = ggml_time_us();
                out.resize((size_t) (wanted * rows + k * ret * d));
                ggml_fp16_t * back = (ggml_fp16_t *) (out.data() + wanted * rows);
                look.t0 = from; look.n = k;
                look.act = (const char *) act.data() + (size_t) from * vec;
                look.sum = out.data();
                look.save = [&a, back, from, ret, d](int64_t kv, int64_t t, const ggml_fp16_t * h) {
                    if (kv >= a.s.ret0 && kv < a.s.ret1) memcpy(back + ((t - from) * ret + kv - a.s.ret0) * 2 * d, h, (size_t) (2 * d) * sizeof(*h));
                };
                start_reply(look.parts, total, wanted, rows, from, count);
                rounds(look);
                const double ms1 = (ggml_time_us() - t0) / 1e3;
                ok = end_reply();
                ms += ms1;
                if (total == log_n) attentions.push_back((float) ms1);
            }
            if (!ok) break;
            n++;
            continue;
        }
        if (m.kind == SPLIT_FFN) {
            if (m.id >= mats.size() || m.first >= mats.size() || m.count >= mats.size() || m.n < 1 || m.n > 65536) break;
            const held & down = mats[m.id], & up = mats[m.first], & gate = mats[m.count];
            if (up.t->ne[1] != down.t->ne[0] || !ggml_are_same_shape(up.t, gate.t)) break;
            const size_t vec = (size_t) (up.t->ne[0] / QK_K) * sizeof(block_q8_K);
            const int64_t total = m.n, group = split_group(total), rows = down.t->ne[1];
            act.resize((size_t) split_vectors(total) * vec);
            have = 0;
            bool ok = true;
            for (int64_t from = 0; ok && from < total; from += group) { // each group is answered before the next one is computed
                const int64_t k = std::min(group, total - from);
                const size_t want = (size_t) split_vectors(from + k) * vec;
                if (have < want) {
                    if (!split_recv(fd, act.data() + have, want - have, spin_ms)) { ok = false; break; }
                    have = want;
                }
                const int64_t t0 = ggml_time_us();
                out.resize((size_t) (k * rows));
                start_reply(job.parts, total, k, rows, from, total * rows);
                ffn_slice(job, up, gate, down, (const char *) act.data() + (size_t) from * vec, k, out.data());
                const double ms1 = (ggml_time_us() - t0) / 1e3;
                ok = end_reply();
                ms += ms1;
                if (total == log_n) blocks.push_back((float) ms1);
            }
            if (!ok) break;
            n++;
            continue;
        }
        if (m.kind != SPLIT_RUN || m.id >= mats.size()) break;
        const held & w = mats[m.id];
        if (m.n < 1 || m.n > 65536) break;
        const size_t vec = (size_t) (w.t->ne[0] / QK_K) * sizeof(block_q8_K);
        act.resize((size_t) split_vectors(m.n) * vec);
        have = 0;
        if (m.also > mats.size() || (m.also && mats[m.also - 1].t->ne[0] != w.t->ne[0])) break;
        // one reply per matrix, in order; the first goes out before the second is computed
        const auto answer = [&](const held & x, uint32_t top, int64_t first, int64_t count) {
            if (count < 1 || first + count > x.t->ne[1] || first % 8 || count % 8) return false;
            const int64_t total = m.n, group = split_group(total);
            double took = 0;
            for (int64_t from = 0; from < total; from += group) { // each group is answered before the next one is computed
                const int64_t k = std::min(group, total - from);
                const size_t want = (size_t) split_vectors(from + k) * vec;
                if (have < want) {
                    if (!split_recv(fd, act.data() + have, want - have, spin_ms)) return false;
                    have = want;
                }
                const int64_t t0 = ggml_time_us();
                void * skim = top && top <= count ? sse2skim_of(x.t, first, count) : nullptr;
                if (skim) skim_best(skim, act.data() + (size_t) from * vec, k, top, all);
                else {
                    out.resize((size_t) (k * count));
                    score(x, act.data() + (size_t) from * vec, k, out.data(), first, count);
                    all.clear();
                }
                for (int64_t j = 0; !skim && top && j < k; j++) {
                    pick_top(out.data() + j * count, (size_t) count, top, hits);
                    all.insert(all.end(), hits.begin(), hits.end());
                }
                const double ms1 = (ggml_time_us() - t0) / 1e3;
                took += ms1;
                const size_t each = top ? (size_t) std::min<int64_t>(top, count) : (size_t) count;
                const split_head h = { (uint32_t) ((size_t) total * each), (float) (ms1 * (double) total / (double) k) }; // time estimated from the first group
                const void * data  = top ? (const void *) all.data() : (const void *) out.data();
                const size_t bytes = top ? all.size() * sizeof(split_hit) : out.size() * sizeof(float);
                if (!split_send2(fd, &h, from ? 0 : sizeof(h), data, bytes, (char *) act.data(), &have, act.size())) return false;
            }
            if (!top && total == 1 && out.size() < 50000) times.push_back((float) took);
            ms += took;
            n++;
            return true;
        };
        if (!answer(w, m.top, m.first, m.count)) break;
        if (m.also && !answer(mats[m.also - 1], 0, m.first2, m.count2)) break;
    }
    urgent(USUAL);
    if (n) fprintf(stderr, "helper: last request: magic %08x kind %u id %u n %u first %u count %u also %u, errno %d\n", m.magic, m.kind, m.id, m.n, m.first, m.count, m.also, errno);
    if (n) fprintf(stderr, "helper: done, %lld multiplications, %.2f ms each, %.0f ms in all\n", n, ms / n, ms);
    const auto spread = [](const char * what, std::vector<float> & t) {
        if (t.empty()) return;
        std::sort(t.begin(), t.end());
        const size_t c = t.size();
        fprintf(stderr, "helper: %s: median %.2f, 90%% %.2f, 99%% %.2f, worst %.2f ms\n", what, t[c / 2], t[c * 9 / 10], t[c * 99 / 100], t.back());
    };
    spread("layer matrices", times);
    spread("feed-forward blocks", blocks);
    spread("delta-net layers", layers);
    spread("attention layers", attentions);
    spread("passes with direct exchange", passes);
    sse2gpu_layer_clear();
    sse2skim_clear();
    for (auto & h : mats) {
        ggml_backend_buffer_free(h.buf);
        ggml_free(h.ctx);
    }
}

static std::string allow; // addresses that may connect, or empty
static int answer_door() {
    sockaddr_in from = {};
    socklen_t size = sizeof(from);
    const int fd = accept(door, (sockaddr *) &from, &size);
    if (fd < 0) return -1;
    char name[INET_ADDRSTRLEN] = "";
    inet_ntop(AF_INET, &from.sin_addr, name, sizeof(name));
    if (allow.empty() || allow.find(std::string(",") + name + ",") != std::string::npos) return fd;
    fprintf(stderr, "helper: refused %s\n", name);
    close(fd);
    return -1;
}

int main(int argc, char ** argv) {
    if (argc != 2) { fprintf(stderr, "usage: %s port\n", argv[0]); return 2; }
    ggml_backend_cpu_init(); // fills the half-float table the kernels read
    ggml_time_init();
    if (getenv("SPLIT_URGENT") && atoi(getenv("SPLIT_URGENT"))) { urgent_on = atoi(getenv("SPLIT_URGENT")); if (urgent_on == 1) spin_ms = 0; }
    early_on = getenv("SPLIT_EARLY") && atoi(getenv("SPLIT_EARLY"));
    if (getenv("SPLIT_SPIN_MS")) spin_ms = atoi(getenv("SPLIT_SPIN_MS"));
    if (getenv("SPLIT_LOG_N")) log_n = atoi(getenv("SPLIT_LOG_N"));
    if (getenv("SPLIT_NICE") && setpriority(PRIO_PROCESS, 0, atoi(getenv("SPLIT_NICE"))) != 0) perror("helper: priority"); // before the threads start
    boost_all();
    const int one = 1, ls = socket(AF_INET, SOCK_STREAM, 0);
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    if (!split_buffers(ls)) fprintf(stderr, "helper: no permission for large network buffers, long prompts may read slower\n");
    split_busy(ls);
    sockaddr_in a = {};
    a.sin_family      = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_ANY);
    a.sin_port        = htons((uint16_t) atoi(argv[1]));
    // SPLIT_BIND: listen on this address only. SPLIT_ALLOW: addresses that may connect, separated by commas; without it anyone who reaches the port can
    if (getenv("SPLIT_BIND") && inet_pton(AF_INET, getenv("SPLIT_BIND"), &a.sin_addr) != 1) { fprintf(stderr, "helper: SPLIT_BIND is not an address\n"); return 2; }
    if (getenv("SPLIT_ALLOW")) allow = std::string(",") + getenv("SPLIT_ALLOW") + ",";
    door = ls;
    if (bind(ls, (sockaddr *) &a, sizeof(a)) != 0 || listen(ls, 16) != 0) { perror("helper: listen"); return 1; }
    fprintf(stderr, "helper: ready on port %s\n", argv[1]);
    for (;;) {
        const int fd = answer_door();
        if (fd < 0) continue;
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        const timeval idle = { 900, 0 }; // drop a caller that vanished without closing
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &idle, sizeof(idle));
        serve(fd);
        close(fd);
    }
}
