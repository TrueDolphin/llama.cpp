#include "models.h"
#include "llama-kv-cache.h"
#include "llama-memory-recurrent.h"
#include <cstdlib>
#include <cstring>

void llama_model_qwen35::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);
    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);

    // Load linear attention (gated delta net) parameters
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

    // Mark recurrent layers (linear attention layers). MTP layers are dense
    // attention-only and must be flagged non-recurrent.
    if (!ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, hparams.n_layer_all, false)) {
        uint32_t full_attn_interval = 4;
        ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
        for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
            hparams.is_recr_impl[i] = (i < hparams.n_layer()) && ((i + 1) % full_attn_interval != 0);
        }
    }

    switch (hparams.n_layer()) {
        case 24: type = hparams.n_embd == 1024 ? LLM_TYPE_0_8B : LLM_TYPE_2B; break;
        case 32: type = hparams.n_embd == 2560 ? LLM_TYPE_4B : LLM_TYPE_9B; break;
        case 64: type = LLM_TYPE_27B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_qwen35::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const auto nf = nextn_flags(ml);
    const int trunk_flags = nf.trunk;
    const int mtp_flags   = nf.mtp;

    int64_t n_vocab_out = n_vocab;
    const ggml_tensor * d2t_meta = ml.get_tensor_meta("d2t");
    if (ml.load_mtp && nf.trunk != 0 && d2t_meta) {
        n_vocab_out = d2t_meta->ne[0];
        d2t = create_tensor(tn(LLM_TENSOR_D2T), { n_vocab_out }, 0);
        LLAMA_LOG_INFO("%s: QWEN MTP using d2t draft-vocab trim (draft_vocab_size = %lld)\n",
                __func__, (long long) n_vocab_out);
    }

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, 0);

    // output
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), { n_embd }, 0);
    if (has_lm_head()) {
        output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab_out }, TENSOR_NOT_REQUIRED);

        // if output is NULL, init from the input tok embed
        if (output == NULL) {
            output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
        }
    }

    // optional projection of the embeddings output
    cls_out   = create_tensor(tn(LLM_TENSOR_CLS_OUT, "weight"), { n_embd, hparams.n_embd_out() }, TENSOR_NOT_REQUIRED);
    cls_out_b = create_tensor(tn(LLM_TENSOR_CLS_OUT, "bias"),   { hparams.n_embd_out() },         TENSOR_NOT_REQUIRED);

    auto load_block_trunk = [&](int il, int flags) {
        auto & layer = layers[il];

        // Calculate dimensions from hyperparameters
        const int64_t head_k_dim = hparams.ssm_d_state;
        const int64_t head_v_dim = hparams.ssm_d_state;
        const int64_t n_k_heads  = hparams.ssm_n_group;
        const int64_t n_v_heads  = hparams.ssm_dt_rank;
        const int64_t key_dim    = head_k_dim * n_k_heads;
        const int64_t value_dim  = head_v_dim * n_v_heads;
        const int64_t conv_dim   = key_dim * 2 + value_dim;

        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", il), { n_embd }, flags);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", il), { n_embd }, flags);

        if (!hparams.is_recr(il)) {
            // Attention layers
            create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, flags);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_embd_head_k * n_head, n_embd }, flags);

            // Q/K normalization for attention layers
            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, flags);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, flags);
        } else {
            // Linear attention (gated delta net) specific tensors
            // Create tensors with calculated dimensions
            const int separate_flags = flags & TENSOR_SKIP ? flags | TENSOR_NOT_REQUIRED : flags;
            layer.wqkv_z = create_tensor(tn(LLM_TENSOR_ATTN_QKV_GATE, "weight", il), { n_embd, key_dim * 2 + value_dim * 2 }, flags | TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
            if (!layer.wqkv_z) {
                layer.wqkv      = create_tensor(tn(LLM_TENSOR_ATTN_QKV,  "weight", il), { n_embd, key_dim * 2 + value_dim }, separate_flags);
                layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", il), { n_embd, value_dim }, separate_flags);
            }
            layer.ssm_conv1d     = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,     "weight", il), { hparams.ssm_d_conv, conv_dim }, flags);
            layer.ssm_dt         = create_tensor(tn(LLM_TENSOR_SSM_DT,         "bias",   il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_a          = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,             il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_beta_alpha_cat = create_tensor(tn(LLM_TENSOR_SSM_BETA_ALPHA_CAT, "weight", il), { n_embd, n_v_heads * 2 }, flags | TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
            if (!layer.ssm_beta_alpha_cat) {
                layer.ssm_beta  = create_tensor(tn(LLM_TENSOR_SSM_BETA,  "weight", il), { n_embd, n_v_heads }, separate_flags);
                layer.ssm_alpha = create_tensor(tn(LLM_TENSOR_SSM_ALPHA, "weight", il), { n_embd, n_v_heads }, separate_flags);
            }
            layer.ssm_norm       = create_tensor(tn(LLM_TENSOR_SSM_NORM,       "weight", il), { head_v_dim }, flags);
            layer.ssm_out        = create_tensor(tn(LLM_TENSOR_SSM_OUT,        "weight", il), { value_dim, n_embd }, flags);
        }

        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), {n_embd,   n_ff}, flags);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), {  n_ff, n_embd}, flags);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), {n_embd,   n_ff}, flags);
    };

    auto load_block_mtp = [&](int il) {
        auto & layer = layers[il];

        // MTP block looks like a full-attention Qwen3.5 decoder block.
        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", il), { n_embd }, mtp_flags);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", il), { n_embd }, mtp_flags);

        create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, mtp_flags);
        layer.wo          = create_tensor(tn(LLM_TENSOR_ATTN_OUT,    "weight", il), { n_embd_head_k * n_head, n_embd }, mtp_flags);
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, mtp_flags);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, mtp_flags);

        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), {n_embd,   n_ff}, mtp_flags);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), {  n_ff, n_embd}, mtp_flags);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), {n_embd,   n_ff}, mtp_flags);

        // NextN-specific tensors that define the MTP block.
        layer.nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,          "weight", il), { 2 * n_embd, n_embd }, mtp_flags);
        layer.nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,            "weight", il), { n_embd },              mtp_flags);
        layer.nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,            "weight", il), { n_embd },              mtp_flags);
        layer.nextn.embed_tokens     = create_tensor(tn(LLM_TENSOR_NEXTN_EMBED_TOKENS,     "weight", il), { n_embd, n_vocab },     mtp_flags|TENSOR_NOT_REQUIRED);
        layer.nextn.shared_head_head = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD, "weight", il), { n_embd, n_vocab_out }, mtp_flags|TENSOR_NOT_REQUIRED);
        layer.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", il), { n_embd },              mtp_flags|TENSOR_NOT_REQUIRED);
    };

    for (int i = 0; i < n_layer; ++i) {
        load_block_trunk(i, trunk_flags);
    }
    for (int i = n_layer; i < n_layer_all; ++i) {
        load_block_mtp(i);
    }
}

static ggml_tensor * build_split_all(const llm_graph_context & g, const llama_model & model, llm_graph_input_mem_hybrid * inp, ggml_tensor * cur, ggml_tensor * inp_pos, ggml_tensor * wanted);

std::unique_ptr<llm_graph_context> llama_model_qwen35::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(params);
    }
    return std::make_unique<graph>(params);
}

llama_model_qwen35::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);

    cb(inpL, "model.input_embed", -1);

    auto * inp = build_inp_mem_hybrid();

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    ggml_tensor * all = build_split_all(*this, model, inp, inpL, inp_pos, crop_before_nextn(inp_out_ids) ? inp_out_ids : nullptr);
    if (all) {
        inpL = crop_before_nextn(inp_out_ids) ? ggml_get_rows(ctx0, all, inp_out_ids) : all;
        cb(inpL, "l_out", n_layer - 1);
    }

    // MTP/NextN layers are loaded as extra decoder blocks but not executed in the main pass.
    for (int il = all ? n_layer : 0; il < n_layer; ++il) {
        res->t_layer_inp[il] = inpL;

        ggml_tensor * inpSA = inpL;

        cur = build_norm(inpL, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        ggml_build_forward_expand(gf, cur);

        const bool crop_last = il == n_layer - 1 && crop_before_nextn(inp_out_ids);

        // Determine layer type and build appropriate attention mechanism
        if (hparams.is_recr(il)) {
            // Linear attention layer (gated delta net)
            cur = build_layer_attn_linear(inp->get_recr(), cur, il);
            if (crop_last) {
                cur = ggml_get_rows(ctx0, cur, inp_out_ids);
            }
        } else {
            // Full attention layer
            cur = build_layer_attn(inp->get_attn(), cur, inp_pos, crop_last ? inp_out_ids : nullptr, il);
        }

        if (crop_last) {
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }

        // Residual connection
        cur = ggml_add(ctx0, cur, inpSA);
        cb(cur, "attn_residual", il);

        // Save the tensor before post-attention norm for residual connection
        ggml_tensor * ffn_residual = cur;

        // Post-attention norm
        ggml_tensor * attn_post_norm = build_norm(cur, model.layers[il].attn_post_norm, nullptr, LLM_NORM_RMS, il);
        cb(attn_post_norm, "attn_post_norm", il);

        // Dense FFN layer - without residual connection
        cur = build_layer_ffn(attn_post_norm, il);
        cb(cur, "ffn_out", il);

        // Residual connection for FFN - add to the tensor from before post_attention_layernorm
        cur = ggml_add(ctx0, cur, ffn_residual);
        cb(cur, "post_ffn", il);

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        // Input for next layer
        inpL = cur;
    }
    cur = inpL;

    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);

    cb(cur, "h_nextn", -1);
    res->t_h_nextn = cur;

    if (crop_after_nextn(inp_out_ids)) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    if (model.cls_out) {
        ggml_tensor * embd = build_lora_mm(model.cls_out, cur);
        if (model.cls_out_b) {
            embd = ggml_add(ctx0, embd, model.cls_out_b);
        }
        cb(embd, "result_embd_proj", -1);
        res->t_embd = embd;
        ggml_build_forward_expand(gf, embd);
    }

    // LM head
    cur = build_lora_mm(model.output, cur);

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen35::graph::build_qkvz(
                ggml_tensor * input,
                        int   il) {
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    if (model.layers[il].wqkv_z) {
        ggml_tensor * qkvz = build_lora_mm(model.layers[il].wqkv_z, input);
        cb(qkvz, "linear_attn_qkvz", il);

        const int64_t n_z   = hparams.ssm_d_state * hparams.ssm_dt_rank;
        const int64_t n_qkv = qkvz->ne[0] - n_z;

        ggml_tensor * qkv_mixed = ggml_view_3d(ctx0, qkvz, n_qkv, n_seq_tokens, n_seqs, qkvz->nb[1], qkvz->nb[1] * n_seq_tokens, 0);
        cb(qkv_mixed, "linear_attn_qkv_mixed", il);

        ggml_tensor * z = ggml_view_2d(ctx0, qkvz, n_z, n_seq_tokens * n_seqs, qkvz->nb[1], ggml_row_size(qkvz->type, n_qkv));
        cb(z, "z", il);

        return { qkv_mixed, z };
    }

    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);

    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input);
    cb(z, "z", il);

    return { qkv_mixed, z };
}

ggml_tensor * llama_model_qwen35::graph::build_norm_gated(
        ggml_tensor * input,
        ggml_tensor * weights,
        ggml_tensor * gate,
        int           layer) {
    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
    ggml_tensor * gated_silu = ggml_silu(ctx0, gate);

    return ggml_mul(ctx0, normalized, gated_silu);
}

// whether a whole layer in one op may use these matrices: it knows neither rotated inputs nor extra scales
static bool plain_weights(const llm_graph_context & g, std::initializer_list<const ggml_tensor *> weights) {
    for (const ggml_tensor * w : weights) {
        if (w && ((g.hdmd && g.hdmd->rot.count(w)) || g.get_weight_scale(w) || g.get_input_scale(w))) {
            static bool said = false;
            if (!said) {
                LLAMA_LOG_WARN("%s: layers are not shared as a whole: %s has a rotated input or an extra scale\n", __func__, w->name);
            }
            said = true;
            return false;
        }
    }
    return true;
}

// an attention layer as other machines need to know it; false if it can't be shared as a whole
static bool split_attn_parts(
        const llm_graph_context & g,
        const llama_layer       & layer,
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             rope,
        float                     kq_scale,
        int                       il,
        ggml_split_attn_layer   & parts) {
    const ggml_split_dnet * split = llama_split_dnet();
    const auto * mctx_cur = inp->mctx;
    ggml_tensor * keys   = mctx_cur->get_k(g.ctx0, il)->view_src;
    ggml_tensor * values = mctx_cur->get_v(g.ctx0, il)->view_src;
    ggml_tensor * mask   = inp->self_attn_mask.raw;
    const bool plain = g.cparams.causal_attn && g.cparams.flash_attn && !g.cparams.training && g.loras->empty() && mask && !inp->self_attn_mask.rows &&
        !inp->self_k_rot[il] && !inp->self_v_rot[il] && !mctx_cur->get_k_scale(il) && !mctx_cur->get_v_scale(il) &&
        layer.wq && layer.wk && layer.wv && !layer.wqkv && !layer.wq_b && !layer.wk_b && !layer.wv_b &&
        plain_weights(g, { layer.wq, layer.wk, layer.wv, layer.wo });
    if (!plain) {
        split->attn_changed(keys);
        return false;
    }
    parts = {
        layer.wq, layer.wk, layer.wv, layer.attn_q_norm, layer.attn_k_norm, layer.wo, rope, keys, values, g.n_head, g.n_head_kv, g.hparams.f_norm_rms_eps, kq_scale,
    };
    return true;
}

// the whole attention layer in one op when other machines help with it, or null; wanted: the tokens whose output is needed, null = all
static ggml_tensor * build_split_attn(
        const llm_graph_context & g,
        const llama_layer       & layer,
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             cur,
        ggml_tensor *             rope,
        ggml_tensor *             inp_pos,
        ggml_tensor *             wanted,
        float                     kq_scale,
        int                       il) {
    const ggml_split_dnet * split = llama_split_dnet();
    ggml_split_attn_layer parts;
    if (!split || !split_attn_parts(g, layer, inp, rope, kq_scale, il, parts)) {
        return nullptr;
    }
    ggml_tensor * out = split->attn_build(g.ctx0, &parts, cur, inp_pos, inp->get_k_idxs(), inp->self_attn_mask.raw, wanted);
    if (out) {
        // the input this op doesn't need still gets memory, it is filled in for every graph
        ggml_build_forward_expand(g.gf, inp->get_v_idxs());
    }
    return out;
}

// a delta-net layer as other machines need to know it; false if it can't be shared as a whole
static bool split_dnet_parts(
        const llm_graph_context & g,
        const llama_layer       & layer,
        llm_graph_input_rs *      inp,
        int                       il,
        ggml_split_dnet_layer   & parts) {
    const auto * mctx_cur = inp->mctx;
    const int64_t n_heads = g.hparams.ssm_dt_rank;
    if (g.ubatch.n_seqs != 1 || mctx_cur->get_n_rs() != 1 || g.hparams.ssm_d_state != g.hparams.ssm_d_inner / n_heads || g.hparams.ssm_n_group != n_heads || !g.loras->empty() ||
        !plain_weights(g, { layer.wqkv_z, layer.wqkv, layer.wqkv_gate, layer.ssm_out, layer.ssm_alpha, layer.ssm_beta, layer.ssm_beta_alpha_cat })) {
        return false;
    }
    const bool replay = g.cparams.rs_replay;
    parts = {
        layer.wqkv_z ? layer.wqkv_z : layer.wqkv, layer.wqkv_z ? nullptr : layer.wqkv_gate, layer.ssm_conv1d, layer.ssm_norm, layer.ssm_out,
        layer.ssm_alpha, layer.ssm_beta, layer.ssm_dt, layer.ssm_a,
        mctx_cur->get_r_l(il), mctx_cur->get_s_l(il),
        replay ? mctx_cur->get_spk_l(il) : nullptr, replay ? mctx_cur->get_spv_l(il) : nullptr, replay ? mctx_cur->get_spgb_l(il) : nullptr,
        n_heads, g.hparams.f_norm_rms_eps,
    };
    return true;
}

// inputs that the shared delta-net op doesn't need still get memory, they are filled in for every graph
static void keep_inputs(const llm_graph_context & g, llm_graph_input_rs * inp) {
    ggml_build_forward_expand(g.gf, inp->s_copy);
    if (g.cparams.rs_replay) {
        ggml_build_forward_expand(g.gf, inp->rep_n);
        ggml_build_forward_expand(g.gf, inp->rep_cols);
    }
}

// all layers in one op when other machines help and there are only a few tokens, or null; wanted: as for build_split_attn, for the last layer
static ggml_tensor * build_split_all(
        const llm_graph_context    & g,
        const llama_model          & model,
        llm_graph_input_mem_hybrid * inp,
        ggml_tensor *                cur,
        ggml_tensor *                inp_pos,
        ggml_tensor *                wanted) {
    const ggml_split_dnet * split = llama_split_dnet();
    if (!split || !g.loras->empty()) {
        return nullptr;
    }
    for (const bool asked : g.cparams.embeddings_layer_inp) {
        if (asked) {
            return nullptr;
        }
    }
    std::vector<ggml_split_layer>      layers(g.n_layer);
    std::vector<ggml_split_dnet_layer> dnets(g.n_layer);
    std::vector<ggml_split_attn_layer> attns(g.n_layer);
    const int64_t n_embd_head = g.hparams.n_embd_head_v();
    const float   kq_scale    = g.hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : g.hparams.f_attention_scale;
    ggml_tensor * rope = nullptr;
    for (int il = 0; il < g.n_layer; ++il) {
        const auto & layer = model.layers[il];
        const bool recr = g.hparams.is_recr(il);
        if (g.cvec && g.cvec->tensor_for(il)) {
            return nullptr;
        }
        if (!recr && !rope) { // only for its settings, which are the same in all layers
            rope = g.build_rope(ggml_new_tensor_3d(g.ctx0, GGML_TYPE_F32, n_embd_head, g.n_head_kv, g.n_tokens), inp_pos, il);
        }
        if (recr ? !split_dnet_parts(g, layer, inp->get_recr(), il, dnets[il]) : !split_attn_parts(g, layer, inp->get_attn(), rope, kq_scale, il, attns[il])) {
            return nullptr;
        }
        if (!plain_weights(g, { layer.ffn_up, layer.ffn_gate, layer.ffn_down })) {
            return nullptr;
        }
        layers[il] = { recr ? &dnets[il] : nullptr, recr ? nullptr : &attns[il], layer.attn_norm, layer.attn_post_norm, layer.ffn_up, layer.ffn_gate, layer.ffn_down };
    }
    if (!rope) {
        return nullptr;
    }
    llm_graph_input_rs * rs = inp->get_recr();
    ggml_tensor * out = split->all_build(g.ctx0, layers.data(), g.n_layer, cur, inp_pos, inp->get_attn()->get_k_idxs(), inp->get_attn()->self_attn_mask.raw, wanted,
        g.cparams.rs_replay ? rs->rep_n : nullptr, rs->mctx->get_rs_z() >= 0, nullptr);
    if (out) {
        ggml_build_forward_expand(g.gf, out);
        ggml_build_forward_expand(g.gf, inp->get_attn()->get_v_idxs());
        keep_inputs(g, rs);
    }
    return out;
}

ggml_tensor * llama_model_qwen35::graph::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        ggml_tensor *             inp_out_ids,
        int                       il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // Order: joint QG projection, QG split, Q norm, KV projection, K norm, RoPE, attention

    // Qwen3Next uses a single Q projection that outputs query + gate
    auto [Qcur_full, Kcur, Vcur] = build_qkv(model.layers[il], cur,
            n_embd_head * 2, n_head,
            n_embd_head,     n_head_kv,
            n_embd_head,     n_head_kv,
            il, false);
    cb(Qcur_full, "Qcur_full", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    cb(Qcur, "Qcur_reshaped", il);

    // Apply Q normalization
    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    // Apply K normalization
    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "gate_reshaped", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    // Apply MRoPE
    Qcur = build_rope(Qcur, inp_pos, il);
    Kcur = build_rope(Kcur, inp_pos, il);

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    // Attention computation
    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    if (ggml_tensor * out = build_split_attn(*this, model.layers[il], inp, cur, Kcur, inp_pos, inp_out_ids, kq_scale, il)) {
        if (inp_out_ids) {
            out = ggml_get_rows(ctx0, out, inp_out_ids);
        }
        cb(out, "attn_output", il);
        return out;
    }

    cur = build_attn(inp,
                nullptr, nullptr,
                Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    cb(cur, "attn_pregate", il);

    if (inp_out_ids) {
        cur  = ggml_get_rows(ctx0, cur,  inp_out_ids);
        gate = ggml_get_rows(ctx0, gate, inp_out_ids);
    }

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    cur = ggml_mul(ctx0, cur, gate_sigmoid);
    cb(cur, "attn_gated", il);

    cur = build_lora_mm(model.layers[il].wo, cur);
    cb(cur, "attn_output", il);

    return cur;
}

ggml_tensor * llama_model_qwen35::graph::build_layer_attn_linear(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.ssm_n_group;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = d_inner / num_v_heads;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);

    // Input projections
    auto qkvz = build_qkvz(cur, il);
    ggml_tensor * qkv_mixed = qkvz.first;
    ggml_tensor * z         = qkvz.second;

    ggml_tensor * beta  = nullptr;
    ggml_tensor * alpha = nullptr;
    if (model.layers[il].ssm_beta_alpha_cat) {
        ggml_tensor * ba = build_lora_mm(model.layers[il].ssm_beta_alpha_cat, cur);
        cb(ba, "beta_alpha", il);

        beta  = ggml_view_4d(ctx0, ba, 1, num_v_heads, n_seq_tokens, n_seqs,
                ggml_element_size(ba), ba->nb[1], ba->nb[1] * n_seq_tokens, 0);
        alpha = ggml_view_3d(ctx0, ba, num_v_heads, n_seq_tokens, n_seqs,
                ba->nb[1], ba->nb[1] * n_seq_tokens, ggml_row_size(ba->type, num_v_heads));
    } else {
        beta = build_lora_mm(model.layers[il].ssm_beta, cur);
        beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);

        alpha = build_lora_mm(model.layers[il].ssm_alpha, cur);
        alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
    }
    cb(beta, "beta", il);
    cb(alpha, "alpha", il);

    beta = ggml_sigmoid(ctx0, beta);
    cb(beta, "beta_sigmoid", il);

    ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);
    ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
    cb(alpha_softplus, "a_softplus", il);

    ggml_tensor * gate = ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a);  // -A_log.exp() * softplus
    cb(gate, "gate", il);

    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);

    // the rest of the layer in one op when other machines help with it
    const ggml_split_dnet * split = llama_split_dnet();
    ggml_split_dnet_layer layer;
    if (split && split_dnet_parts(*this, model.layers[il], inp, il, layer)) {
        if (ggml_tensor * out = split->build(ctx0, &layer, cur, gate, beta, cparams.rs_replay ? inp->rep_n : nullptr, mctx_cur->get_rs_z() >= 0)) {
            keep_inputs(*this, inp);
            cb(out, "linear_attn_out", il);
            return out;
        }
    }

    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il);

    ggml_tensor * conv_kernel      = model.layers[il].ssm_conv1d;
    const int64_t conv_kernel_size = conv_kernel->ne[0];
    const int64_t conv_channels    = d_inner + 2 * hparams.ssm_n_group * hparams.ssm_d_state;

    ggml_tensor * conv_input = build_conv_state(inp, conv_states_all, qkv_mixed, conv_kernel_size, conv_channels, il);

    ggml_tensor * state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);
    state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
    cb(state, "state_predelta", il);

    ggml_tensor * conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
    cb(conv_output_proper, "conv_output_raw", il);

    ggml_tensor * conv_output_silu = ggml_silu(ctx0, conv_output_proper);
    cb(conv_output_silu, "conv_output_silu", il);

    ggml_tensor * conv_qkv_mix = conv_output_silu;

    // Calculate the total conv dimension
    int64_t qkv_dim = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;
    int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, qkv_dim);

    // Extract the convolved Q, K, V from conv_output
    ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            0);

    ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            head_k_dim * num_k_heads * ggml_element_size(conv_qkv_mix));

    ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_v_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            ggml_row_size(conv_qkv_mix->type, 2 * head_k_dim * num_k_heads));

    cb(q_conv, "q_conv", il);
    cb(k_conv, "k_conv", il);
    cb(v_conv, "v_conv", il);


    const float eps_norm = hparams.f_norm_rms_eps;

    q_conv = build_gdn_l2_norm(ctx0, q_conv, eps_norm);
    k_conv = build_gdn_l2_norm(ctx0, k_conv, eps_norm);

    //q_conv = ggml_cont_4d(ctx0, q_conv, head_k_dim, num_k_heads, n_seq_tokens, n_seqs);
    //k_conv = ggml_cont_4d(ctx0, k_conv, head_k_dim, num_k_heads, n_seq_tokens, n_seqs);
    //v_conv = ggml_cont_4d(ctx0, v_conv, head_v_dim, num_v_heads, n_seq_tokens, n_seqs);

    cb(q_conv, "q_conv_predelta", il);
    cb(k_conv, "k_conv_predelta", il);
    cb(v_conv, "v_conv_predelta", il);

    ggml_tensor * output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);

    // z: [head_dim, n_heads, n_tokens, n_seqs] -> [n_heads * n_tokens * n_seqs, head_dim]
    ggml_tensor * z_2d = ggml_view_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(z->type, head_v_dim), z->nb[1], z->nb[1] * n_seq_tokens, 0);

    // Apply gated normalization: self.norm(core_attn_out, z)
    ggml_tensor * attn_out_norm = build_norm_gated(output, model.layers[il].ssm_norm, z_2d, il);

    // Final reshape: [head_dim, n_heads, n_tokens, n_seqs] -> [n_heads * head_dim , n_tokens * n_seqs ]
    ggml_tensor * final_output = ggml_reshape_2d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens * n_seqs);
    cb(final_output, "final_output", il);

    // Output projection
    cur = build_lora_mm(model.layers[il].ssm_out, final_output);
    cb(cur, "linear_attn_out", il);

    return cur;
}

ggml_tensor * llama_model_qwen35::graph::build_layer_ffn(ggml_tensor * cur, const int il) {
    // Qwen3.5 does not use MoE FFN
    GGML_ASSERT(model.layers[il].ffn_gate_inp == nullptr);

    cur = build_ffn(cur,
        model.layers[il].ffn_up, NULL,
        model.layers[il].ffn_gate, NULL,
        model.layers[il].ffn_down, NULL,
        NULL,
        LLM_FFN_SILU, LLM_FFN_PAR, il);
    cb(cur, "ffn_out", il);

    return cur;
}

// LLM_GRAPH_TYPE_DECODER_MTP draft head for Qwen3.5/3.6 dense series
// true if every output goes to a backend sampler that starts by picking the highest scores
static bool only_top_k(const llm_graph_context & g) {
    for (uint32_t i = 0; i < g.ubatch.n_tokens; ++i) {
        for (int32_t j = 0; g.ubatch.output[i] && j < g.ubatch.n_seq_id[i]; ++j) {
            if (g.samplers.find(g.ubatch.seq_id[i][j]) == g.samplers.end()) {
                return false;
            }
        }
    }
    for (const auto & [id, chain] : g.samplers) {
        const llama_sampler * first = llama_sampler_chain_get(chain, 0);
        if (!first || !strstr(llama_sampler_name(first), "top-k")) {
            return false;
        }
    }
    return !g.samplers.empty();
}

// how many of the highest scores those samplers can ask for, or 0 if more than most
static int top_k_most(const llm_graph_context & g, int most) {
    size_t k = 1;
    for (const auto & [id, chain] : g.samplers) {
        std::vector<llama_token_data> all((size_t) most + 1);
        llama_token_data_array tokens = { all.data(), all.size(), -1, false };
        llama_sampler_apply(llama_sampler_chain_get(chain, 0), &tokens);
        k = std::max(k, tokens.size);
    }
    return k > (size_t) most ? 0 : (int) k;
}

// everything after the concatenation in one op when other machines help and there are only a few tokens
static bool build_split_mtp(const llm_graph_context & g, const llama_model & model, llm_graph_input_attn_kv * inp_attn, ggml_tensor * concat, ggml_tensor * inp_pos, ggml_tensor * inp_out_ids) {
    const ggml_split_dnet * split = llama_split_dnet();
    const int il = g.hparams.n_layer();
    const auto & layer = model.layers[il];
    ggml_tensor * norm = layer.nextn.shared_head_norm ? layer.nextn.shared_head_norm : model.output_norm;
    ggml_tensor * head = layer.nextn.shared_head_head ? layer.nextn.shared_head_head : model.output;
    if (!split || !norm || !head || !model.d2t || g.cparams.training) {
        return false;
    }
    const int  top   = 64; // more than any sampler of guesses looks at
    const bool ready = only_top_k(g) && top_k_most(g, top) > 0 && (!g.cparams.embeddings_nextn || g.cparams.embeddings_nextn_masked);
    const int64_t n_embd_head = g.hparams.n_embd_head_v();
    const float   kq_scale    = g.hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : g.hparams.f_attention_scale;
    ggml_tensor * rope = g.build_rope(ggml_new_tensor_3d(g.ctx0, GGML_TYPE_F32, n_embd_head, g.n_head_kv, g.n_tokens), inp_pos, il); // only for its settings
    ggml_split_attn_layer attn;
    if (!split_attn_parts(g, layer, inp_attn, rope, kq_scale, il, attn) || !plain_weights(g, { layer.nextn.eh_proj, layer.ffn_up, layer.ffn_gate, layer.ffn_down, head })) {
        return false;
    }
    const ggml_split_layer one  = { nullptr, &attn, layer.attn_norm, layer.attn_post_norm, layer.ffn_up, layer.ffn_gate, layer.ffn_down };
    const ggml_split_ends  ends = { layer.nextn.eh_proj, norm, head, model.d2t, top };
    ggml_tensor * out = split->all_build(g.ctx0, &one, 1, concat, inp_pos, inp_attn->get_k_idxs(), inp_attn->self_attn_mask.raw, inp_out_ids, nullptr, false, &ends);
    if (!out || !ready) { // without its sampler only the preparations are made, so that the first guess doesn't have to wait for them
        return false;
    }
    g.cb(out, "mtp_all", il);
    ggml_build_forward_expand(g.gf, out);
    ggml_build_forward_expand(g.gf, inp_attn->get_v_idxs());
    if (g.n_outputs == 0) {
        return true;
    }
    const size_t scores = (size_t) (g.n_outputs * g.n_embd) * sizeof(float), ids = scores + (size_t) (g.n_outputs * top) * sizeof(float);
    g.res->t_h_nextn    = ggml_view_2d(g.ctx0, out, g.n_embd, g.n_outputs, out->nb[1], 0);
    g.res->t_logits     = ggml_view_2d(g.ctx0, out, top, g.n_outputs, top * sizeof(float), scores);
    g.res->t_logits_ids = ggml_view_2d(g.ctx0, out, top, g.n_outputs, top * sizeof(float), ids);
    g.res->t_logits_ids->type = GGML_TYPE_I32; // the op puts whole numbers there
    g.cb(g.res->t_h_nextn, "h_nextn", -1);
    g.cb(g.res->t_logits,  "result_output", -1);
    ggml_build_forward_expand(g.gf, g.res->t_h_nextn);
    return true;
}

llama_model_qwen35::graph_mtp::graph_mtp(const llm_graph_params & params)
    : llm_graph_context(params) {
    GGML_ASSERT(hparams.n_layer_nextn > 0 && "QWEN35 MTP requires n_layer_nextn > 0");
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "QWEN35 MTP currently only supports a single MTP block");

    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // hparams.n_layer includes both main model layers and MTP layers. The MTP
    // layer is stored immediately after the main layers in model.layers[].
    const int il = hparams.n_layer();
    const auto & layer = model.layers[il];

    GGML_ASSERT(layer.nextn.eh_proj && "MTP block missing nextn.eh_proj");
    GGML_ASSERT(layer.nextn.enorm   && "MTP block missing nextn.enorm");
    GGML_ASSERT(layer.nextn.hnorm   && "MTP block missing nextn.hnorm");

    // TODO: extract in a common llm_graph_context::build_inp_embd_h()
    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_inp(), hparams.n_embd);

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(inp->embd);

    // TODO: make static using `ggml_build_forward_select()`
    //       see llm_graph_context::build_inp_embd() for reference
    ggml_tensor * tok_embd;
    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.token) {
        ggml_tensor * tok_embd_w = layer.nextn.embed_tokens ? layer.nextn.embed_tokens : model.tok_embd;

        tok_embd = ggml_get_rows(ctx0, tok_embd_w, inp->tokens);

        // a Hadamard-latent table stores rotated rows; restore the primal basis
        if (hdmd) {
            if (const auto it = hdmd->inv.find(tok_embd_w); it != hdmd->inv.end()) {
                tok_embd = llama_mul_mat_hadamard(ctx0, tok_embd, it->second.rot);
                if (it->second.signs) {
                    tok_embd = ggml_mul(ctx0, tok_embd, it->second.signs);
                }
            }
        }
    } else {
        tok_embd = inp->embd;
    }
    cb(tok_embd, "mtp_tok_embd", il);

    inp->h = build_inp_embd_state(inp.get(), hparams.n_embd);

    ggml_tensor * h_embd = inp->h;

    res->add_input(std::move(inp));

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    auto * inp_attn = build_attn_inp_kv();

    ggml_tensor * h_norm = build_norm(h_embd, layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    cb(h_norm, "mtp_hnorm", il);

    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    cb(e_norm, "mtp_enorm", il);

    ggml_tensor * concat = ggml_concat(ctx0, e_norm, h_norm, /*dim=*/ 0);
    cb(concat, "mtp_concat", il);

    if (build_split_mtp(*this, model, inp_attn, concat, inp_pos, inp_out_ids)) {
        return;
    }

    ggml_tensor * cur = build_lora_mm(layer.nextn.eh_proj, concat);
    cb(cur, "mtp_eh_proj", il);

    ggml_tensor * inpSA = cur;

    cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
    cb(cur, "mtp_attn_norm", il);

    auto [Qcur_full, Kcur, Vcur] = build_qkv(layer, cur,
            n_embd_head * 2, n_head,
            n_embd_head,     n_head_kv,
            n_embd_head,     n_head_kv,
            il, false);
    cb(Qcur_full, "mtp_Qcur_full", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full,
            n_embd_head, n_head, n_tokens,
            ggml_element_size(Qcur_full) * n_embd_head * 2,
            ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
            0);
    Qcur = build_norm(Qcur, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "mtp_Qcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full,
            n_embd_head, n_head, n_tokens,
            ggml_element_size(Qcur_full) * n_embd_head * 2,
            ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
            ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "mtp_gate", il);

    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "mtp_Kcur_normed", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);
    cb(Vcur, "mtp_Vcur", il);

    Qcur = build_rope(Qcur, inp_pos, il);
    Kcur = build_rope(Kcur, inp_pos, il);

    const float kq_scale = hparams.f_attention_scale == 0.0f
            ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    static const bool kv_only = [] { const char * e = getenv("LLAMA_MTP_KV_ONLY"); return !e || e[0] != '0'; }();
    if (kv_only && n_outputs == 0 && !cparams.training && !inp_attn->self_k_rot[il] && !inp_attn->self_v_rot[il] &&
            !inp_attn->mctx->get_k_scale(il) && !inp_attn->mctx->get_v_scale(il)) {
        // nothing is scored, so later tokens only need the keys and values of these ones
        if (ggml_tensor * out = build_split_attn(*this, layer, inp_attn, cur, Kcur, inp_pos, inp_out_ids, kq_scale, il)) {
            ggml_build_forward_expand(gf, out);
            return;
        }
        const auto * mctx_cur = inp_attn->mctx;
        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, Kcur, inp_attn->get_k_idxs(), il));
        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, Vcur, inp_attn->get_v_idxs(), il));
        // the unused inputs still get memory, they are filled in for every graph
        ggml_build_forward_expand(gf, inp_out_ids);
        if (inp_attn->self_attn_mask.raw)  { ggml_build_forward_expand(gf, inp_attn->self_attn_mask.raw); }
        if (inp_attn->self_attn_mask.rows) { ggml_build_forward_expand(gf, inp_attn->self_attn_mask.rows); }
        return;
    }

    if (ggml_tensor * out = build_split_attn(*this, layer, inp_attn, cur, Kcur, inp_pos, nullptr, kq_scale, il)) {
        cur = out;
    } else {
        cur = build_attn(inp_attn,
                nullptr, nullptr,
                Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
        cb(cur, "mtp_attn_pregate", il);

        cur = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, gate));
        cur = build_lora_mm(layer.wo, cur);
    }
    cb(cur, "mtp_attn_out", il);

    cur = ggml_add(ctx0, cur, inpSA);
    cb(cur, "mtp_attn_residual", il);

    ggml_tensor * ffn_residual = cur;
    cur = build_norm(cur, layer.attn_post_norm, nullptr, LLM_NORM_RMS, il);
    cb(cur, "mtp_attn_post_norm", il);

    cur = build_ffn(cur,
            layer.ffn_up,   nullptr,
            layer.ffn_gate, nullptr,
            layer.ffn_down, nullptr,
            nullptr,
            LLM_FFN_SILU, LLM_FFN_PAR, il);
    cb(cur, "mtp_ffn_out", il);

    cur = ggml_add(ctx0, cur, ffn_residual);
    cb(cur, "mtp_post_ffn", il);

    ggml_tensor * head_norm_w = layer.nextn.shared_head_norm
            ? layer.nextn.shared_head_norm
            : model.output_norm;
    GGML_ASSERT(head_norm_w && "QWEN35 MTP: missing both nextn.shared_head_norm and output_norm");
    cur = build_norm(cur, head_norm_w, nullptr, LLM_NORM_RMS, -1);

    cb(cur, "h_nextn", -1);
    res->t_h_nextn = cur;

    cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    cb(cur, "mtp_shared_head_norm", -1);

    ggml_tensor * head_w = layer.nextn.shared_head_head ? layer.nextn.shared_head_head : model.output;
    GGML_ASSERT(head_w && "QWEN35 MTP: missing LM head (nextn.shared_head_head or model.output)");
    if (model.d2t) {
        GGML_ASSERT(head_w->ne[1] == model.d2t->ne[0] && "QWEN MTP: selected LM head output dimension must match d2t draft vocabulary size");
    }
    cur = build_lora_mm(head_w, cur);
    cb(cur, "result_output", -1);

    if (model.d2t && model.d2t->type == GGML_TYPE_I32 && only_top_k(*this)) {
        res->t_logits_ids = model.d2t; // picking from the few scored tokens is enough
    } else if (model.d2t) {
        const int64_t n_draft_vocab = cur->ne[0];
        const int64_t n_outputs     = cur->ne[1];
        const int64_t n_vocab_full  = (int64_t) model.vocab.n_tokens();

        ggml_tensor * logits = ggml_reshape_3d(ctx0, ggml_fill(ctx0,
                ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_vocab_full * n_outputs), -INFINITY), 1, n_vocab_full, n_outputs);
        cur = ggml_set_rows(ctx0, logits,
                ggml_reshape_3d(ctx0, cur,       1,             n_draft_vocab, n_outputs),
                ggml_reshape_3d(ctx0, model.d2t, n_draft_vocab, 1,             1));
        cur = ggml_reshape_2d(ctx0, cur, n_vocab_full, n_outputs);
        cb(cur, "result_output_d2t", -1);
    }

    res->t_logits = cur;
}
