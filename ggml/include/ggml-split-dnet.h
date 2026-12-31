// Delta-net and attention layers computed together with other machines. Get it with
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

struct ggml_split_attn_layer {
    const struct ggml_tensor * q, * k, * v, * q_norm, * k_norm, * out; // weights; q: rows of each head, then of its output gate
    const struct ggml_tensor * rope;                               // a rotation step of this layer, only for its settings
    struct ggml_tensor * keys, * values;                           // the cache, [cells][key heads][numbers]
    int64_t n_head, n_head_kv;
    float   eps, scale;
};

struct ggml_split_layer { // one layer of a model: normalise, dnet or attn, add; normalise, feed-forward block, add
    const struct ggml_split_dnet_layer * dnet; // one of these two is null
    const struct ggml_split_attn_layer * attn;
    const struct ggml_tensor * norm, * ffn_norm, * up, * gate, * down;
};

struct ggml_split_ends { // around those layers: input * x comes first; the result is normalised and its best scores under output are picked
    const struct ggml_tensor * input, * norm, * output;
    const struct ggml_tensor * ids; // I32: what each row of output stands for
    int top;
};

struct ggml_split_dnet {
    // one op for the whole layer, or null if it has to be computed the usual way
    // gate, beta: [1, heads, tokens], left out of the graph if the op can compute them from the small weights; n_rep: how many pending tokens to keep, or null without undo; clear: start from an empty state
    struct ggml_tensor * (*build)(struct ggml_context * ctx, const struct ggml_split_dnet_layer * layer, struct ggml_tensor * x,
        struct ggml_tensor * gate, struct ggml_tensor * beta, struct ggml_tensor * n_rep, bool clear);
    void (*fetch)  (const struct ggml_tensor * s); // before the state is read from outside: bring all of it here
    void (*changed)(const struct ggml_tensor * s); // after the state was written from outside
    void (*release)(const struct ggml_tensor * s); // before the state is freed

    // the same for an attention layer; pos: of each token, cells: where they go in the cache, mask: 0 or minus infinity, and a token may only read itself and earlier ones,
    // want: tokens whose output is needed, or null for all. The cache itself is always complete here. The output has a column for every token
    struct ggml_tensor * (*attn_build)(struct ggml_context * ctx, const struct ggml_split_attn_layer * layer, struct ggml_tensor * x,
        struct ggml_tensor * pos, struct ggml_tensor * cells, struct ggml_tensor * mask, struct ggml_tensor * want);
    void (*attn_changed)(const struct ggml_tensor * keys); // when the cache is written any other way
    void (*attn_release)(const struct ggml_tensor * keys); // before the cache is freed

    // all layers for a few tokens in one op, in which the machines exchange directly, or null; arguments as above.
    // want: only these tokens go through the last feed-forward block. The output has a column for every token.
    // with ends (which needs want), it has the normalised result of the wanted tokens instead, then for all of them the best scores, then the ids of those (I32), [wanted][top] each
    struct ggml_tensor * (*all_build)(struct ggml_context * ctx, const struct ggml_split_layer * layers, int n_layers, struct ggml_tensor * x,
        struct ggml_tensor * pos, struct ggml_tensor * cells, struct ggml_tensor * mask, struct ggml_tensor * want, struct ggml_tensor * n_rep, bool clear, const struct ggml_split_ends * ends);
};
