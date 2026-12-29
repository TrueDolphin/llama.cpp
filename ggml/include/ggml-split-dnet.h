// Delta-net layers computed together with other machines. Get it with
// ggml_backend_reg_get_proc_address(cpu_reg, "ggml_split_dnet"); null where it isn't supported.
#pragma once
#include "ggml.h"

struct ggml_split_dnet_layer {
    const struct ggml_tensor * qkv, * z, * conv, * norm, * out;    // weights; z is null where qkv holds it too
    const struct ggml_tensor * alpha, * beta, * dt, * a;           // small weights behind gate and beta, or null
    struct ggml_tensor * r, * s, * pk, * pv, * pgb;                // running state of the one sequence; the last three only with undo
    int64_t n_head;
    float   eps;
};

struct ggml_split_dnet {
    // one op for the whole layer, or null if it has to be computed the usual way
    // gate, beta: [1, heads, tokens], left out of the graph if the op can compute them from the small weights; n_rep: how many pending tokens to keep, or null without undo; clear: start from an empty state
    struct ggml_tensor * (*build)(struct ggml_context * ctx, const struct ggml_split_dnet_layer * layer, struct ggml_tensor * x,
        struct ggml_tensor * gate, struct ggml_tensor * beta, struct ggml_tensor * n_rep, bool clear);
    void (*fetch)  (const struct ggml_tensor * s); // before the state is read from outside: bring all of it here
    void (*changed)(const struct ggml_tensor * s); // after the state was written from outside
    void (*release)(const struct ggml_tensor * s); // before the state is freed
};
