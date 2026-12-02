// Adapted from transcribe.cpp, commit e84a6071ff36230bcf8f9de380cb0cf60b4c950e.
// Copyright (c) 2026 The transcribe.cpp authors. MIT; see LICENSE.transcribe.
#include "internal.h"
#include "conv.h"
#include <cmath>
#include <cstdio>
namespace vibe::gigaam {
constexpr float kZapRmsNormEps = 1e-6f;

ggml_tensor * zap_rms_norm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w) {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, kZapRmsNormEps), w);
}

ggml_tensor * zap_causal_time_pad(ggml_context * ctx, ggml_tensor * x, int64_t pad_top) {
    ggml_tensor * z =
        ggml_fill(ctx, ggml_new_tensor_4d(ctx, GGML_TYPE_F32, x->ne[0], pad_top, x->ne[2], x->ne[3]), 0.0f);
    return ggml_concat(ctx, z, x, /*dim=*/1);
}

// Frontend 2D conv. The direct CONV_2D op skips im2col's KW*KH-fold copy of the
// activation and the transpose back from the matmul layout; on Metal (M1) the
// frontend drops from ~20 ms to ~7 ms for 11 s of audio (CPU: neutral).
// Quantized kernels (direct CONV_2D takes F32/F16 only) and backends that
// prefer im2col (ops::detect_direct_pw) keep im2col.
ggml_tensor *
zap_conv_2d(ggml_context * ctx, ggml_tensor * w, ggml_tensor * x, int s0, int s1, int p0, int p1, bool direct) {
    if (direct && (w->type == GGML_TYPE_F32 || w->type == GGML_TYPE_F16)) {
        return ggml_conv_2d_direct(ctx, w, x, s0, s1, p0, p1, 1, 1);
    }
    return ops::conv_2d_f32(ctx, w, x, s0, s1, p0, p1, 1, 1);
}

// ZapformerFrontend: mel_in [T_mel, F=64, 1] -> [d_model, T_enc, 1].
ggml_tensor * build_zapformer_frontend(ggml_context *                   ctx,
                                       const ZapformerFrontendWeights & fe,
                                       ggml_tensor *                    mel_in,
                                       bool                             causal,
                                       bool                             direct_conv) {
    const int64_t T_mel = mel_in->ne[0];
    const int64_t F     = mel_in->ne[1];
    const int64_t B     = mel_in->ne[2];

    // Transpose [T_mel, F, B] -> [W=F, H=T_mel, C=1, B].
    ggml_tensor * x = ggml_cont(ctx, ggml_permute(ctx, mel_in, 1, 0, 2, 3));
    x               = ggml_reshape_4d(ctx, x, F, T_mel, 1, B);

    // Conv1: stride=1, causal pad (W:1,1; H:2,0) or symmetric (1,1). Stays on
    // im2col: Metal's direct CONV_2D stages operands in half, and on the raw
    // log-mel input that triples the frontend drift (enc.subsample.out mean
    // abs 9e-5 -> 3e-4 vs the F32 reference) for ~3 ms.
    if (causal) {
        x = zap_causal_time_pad(ctx, x, 2);
        x = ops::conv_2d_f32(ctx, fe.conv0_w, x, /*s0=*/1, /*s1=*/1, /*p0=*/1, /*p1=*/0, 1, 1);
    } else {
        x = ops::conv_2d_f32(ctx, fe.conv0_w, x, 1, 1, 1, 1, 1, 1);
    }
    x = ggml_silu(ctx, ops::add_conv_bias(ctx, x, fe.conv0_b));

    // Conv2: stride=2, pad=(pH=1, pW=0) -> p0=0 (W/freq), p1=1 (H/time).
    x = zap_conv_2d(ctx, fe.conv1_w, x, /*s0=*/2, /*s1=*/2, /*p0=*/0, /*p1=*/1, direct_conv);
    x = ggml_silu(ctx, ops::add_conv_bias(ctx, x, fe.conv1_b));

    // Conv3: stride=2, pad=(pH=1, pW=0).
    x = zap_conv_2d(ctx, fe.conv2_w, x, /*s0=*/2, /*s1=*/2, /*p0=*/0, /*p1=*/1, direct_conv);
    x = ggml_silu(ctx, ops::add_conv_bias(ctx, x, fe.conv2_b));

    // ZapformerConvNeXt: residual + pw2(silu(pw1(dw(x)))).
    {
        ggml_tensor * res = x;
        ggml_tensor * y   = x;
        if (causal) {
            y = zap_causal_time_pad(ctx, y, 2);
            y = ops::conv_2d_dw_direct_f32(ctx, fe.cn_dw_w, y, 1, 1, /*p0=*/1, /*p1=*/0, 1, 1);
        } else {
            y = ops::conv_2d_dw_direct_f32(ctx, fe.cn_dw_w, y, 1, 1, 3, 3, 1, 1);
        }
        y = ops::add_conv_bias(ctx, y, fe.cn_dw_b);
        y = zap_conv_2d(ctx, fe.cn_pw1_w, y, 1, 1, 0, 0, direct_conv);
        y = ggml_silu(ctx, ops::add_conv_bias(ctx, y, fe.cn_pw1_b));
        y = zap_conv_2d(ctx, fe.cn_pw2_w, y, 1, 1, 0, 0, direct_conv);
        y = ops::add_conv_bias(ctx, y, fe.cn_pw2_b);
        x = ggml_add(ctx, res, y);
    }

    // Flatten [W=15, H=T_enc, C=64, B] -> [W=15, C=64, T_enc, B] -> [C*W=960, T_enc, B].
    x = ggml_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3));
    x = ggml_reshape_3d(ctx, x, x->ne[0] * x->ne[1], x->ne[2], x->ne[3]);

    // Output linear -> [d_model, T_enc, B].
    x = ggml_add(ctx, ggml_mul_mat(ctx, fe.out_w, x), fe.out_b);
    return x;
}

// RoPE on adjacent pairs with the reference's tables. qk is the [2*H*qdim,
// T_s] q|k projection; off_elems selects q (0) or k (H*qdim). cos/sin are
// [qdim/2, 1, 1, T_s]. GigaAM-v4 keeps the rotation tables in the checkpoint
// as F16, so the reference rotates by F16-rounded cos/sin; ggml_rope_ext
// computes them in F32, which moved enc.out by ~6e-4.
//
// Returns [qdim, H, T_s, 1] in planar order per head ([y0 lanes, y1 lanes]
// instead of interleaved pairs). q and k both go through here and attention
// only takes their dot product over the head dim, so the lane order does not
// matter.
ggml_tensor * zap_rope(ggml_context * ctx,
                       ggml_tensor *  qk,
                       int64_t        off_elems,
                       int64_t        qdim,
                       int64_t        H,
                       ggml_tensor *  cos_t,
                       ggml_tensor *  sin_t) {
    const int64_t half = qdim / 2;
    const int64_t T_s  = qk->ne[1];
    const size_t  es   = ggml_element_size(qk);

    // Interleaved pairs [2, half, H, T_s] viewed in place, then one copy into
    // planar [half, 2, H, T_s].
    ggml_tensor * xi = ggml_view_4d(ctx, qk, 2, half, H, T_s, 2 * es, qdim * es, qk->nb[1], off_elems * es);
    ggml_tensor * xp = ggml_cont(ctx, ggml_permute(ctx, xi, 1, 0, 2, 3));
    ggml_tensor * x0 = ggml_view_4d(ctx, xp, half, 1, H, T_s, xp->nb[1], xp->nb[2], xp->nb[3], 0);
    ggml_tensor * x1 = ggml_view_4d(ctx, xp, half, 1, H, T_s, xp->nb[1], xp->nb[2], xp->nb[3], xp->nb[1]);

    ggml_tensor * y0 = ggml_sub(ctx, ggml_mul(ctx, x0, cos_t), ggml_mul(ctx, x1, sin_t));
    ggml_tensor * y1 = ggml_add(ctx, ggml_mul(ctx, x0, sin_t), ggml_mul(ctx, x1, cos_t));
    return ggml_reshape_4d(ctx, ggml_concat(ctx, y0, y1, /*dim=*/1), qdim, H, T_s, 1);
}

ggml_tensor * build_zapformer_attn(ggml_context *                ctx,
                                   ggml_tensor *                 x_qk,
                                   ggml_tensor *                 x_vg,
                                   ggml_tensor *                 rope_cos,
                                   ggml_tensor *                 rope_sin,
                                   const ZapformerLayerWeights & lw,
                                   const ZapformerStageHParams & shp,
                                   bool                          use_flash,
                                   ggml_tensor *                 attn_mask,
                                   ggml_tensor *                 attn_mask_f16) {
    const int     H     = shp.n_heads;
    const int     qdim  = shp.qdim;
    const int     vdim  = shp.vdim;
    const int     dq    = H * qdim;
    const int     dv    = H * vdim;
    const int64_t T_s   = x_qk->ne[1];
    const int64_t B     = x_qk->ne[2];
    const float   scale = 1.0f / std::sqrt(static_cast<float>(qdim));

    ggml_tensor * qk_norm = zap_rms_norm(ctx, x_qk, lw.attn_in_norm_w);
    ggml_tensor * qk      = ggml_add(ctx, ggml_mul_mat(ctx, lw.attn_qk_in_w, qk_norm), lw.attn_qk_in_b);

    // q and k are read in place from qk (B = 1); zap_rope writes contiguous
    // [qdim, H, T_s, 1] outputs.
    if (B != 1) throw Failure(VIBE_GIGAAM_INTERNAL, "unsupported encoder batch");
    ggml_tensor * q = zap_rope(ctx, qk, 0, qdim, H, rope_cos, rope_sin);
    ggml_tensor * k = zap_rope(ctx, qk, dq, qdim, H, rope_cos, rope_sin);

    // v, gate_in and gate_out are row-strided views into vg; the gating ops
    // read them in place.
    ggml_tensor * vg    = ggml_add(ctx, ggml_mul_mat(ctx, lw.attn_vg_in_w, x_vg), lw.attn_vg_in_b);
    ggml_tensor * v_raw = ggml_view_3d(ctx, vg, dv, T_s, B, vg->nb[1], vg->nb[2], 0);
    ggml_tensor * g_in  = ggml_view_3d(ctx, vg, dv, T_s, B, vg->nb[1], vg->nb[2], dv * vg->nb[0]);
    ggml_tensor * g_out = ggml_view_3d(ctx, vg, dv, T_s, B, vg->nb[1], vg->nb[2], 2 * dv * vg->nb[0]);

    ggml_tensor * v = ggml_mul(ctx, v_raw, ggml_sigmoid(ctx, g_in));
    v               = ggml_reshape_4d(ctx, v, vdim, H, T_s, B);

    // Flash attention reads permuted q/k/v views directly and takes the
    // odd-length key mask as an F16 [T_s, T_s] input.
    const bool    flash = use_flash && (attn_mask == nullptr || attn_mask_f16 != nullptr) && (qdim == vdim);
    ggml_tensor * o     = nullptr;
    if (flash) {
        q = ggml_permute(ctx, q, 0, 2, 1, 3);
        k = ggml_permute(ctx, k, 0, 2, 1, 3);
        v = ggml_permute(ctx, v, 0, 2, 1, 3);
        o = ggml_flash_attn_ext(ctx, q, k, v, attn_mask != nullptr ? attn_mask_f16 : nullptr, scale, 0.0f, 0.0f);
    } else {
        // Permute to [head_dim, T_s, H, B] for SDPA.
        q                = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));
        k                = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));
        v                = ggml_cont(ctx, ggml_permute(ctx, v, 0, 2, 1, 3));
        ggml_tensor * kq = ggml_mul_mat(ctx, k, q);  // [T_s, T_s, H, B]
        if (attn_mask != nullptr) {
            kq = ggml_add(ctx, kq, attn_mask);
        }
        ggml_tensor * probs = ggml_soft_max_ext(ctx, kq, nullptr, scale, 0.0f);
        ggml_tensor * v_t   = ggml_cont(ctx, ggml_permute(ctx, v, 1, 0, 2, 3));
        o                   = ggml_mul_mat(ctx, v_t, probs);
        o                   = ggml_cont(ctx, ggml_permute(ctx, o, 0, 2, 1, 3));
    }

    o = ggml_reshape_3d(ctx, o, dv, T_s, B);
    o = ggml_mul(ctx, o, ggml_sigmoid(ctx, g_out));
    o = ggml_add(ctx, ggml_mul_mat(ctx, lw.attn_out_w, o), lw.attn_out_b);
    return o;
}

ggml_tensor * build_zapformer_conv(ggml_context *                ctx,
                                   ggml_tensor *                 x,
                                   const ZapformerLayerWeights & lw,
                                   int                           kernel,
                                   ggml_tensor *                 valid_mask,
                                   int64_t                       T_valid) {
    const int64_t D   = x->ne[0];
    const int64_t T_s = x->ne[1];
    const int64_t B   = x->ne[2];

    ggml_tensor * cg   = ggml_add(ctx, ggml_mul_mat(ctx, lw.conv_in_w, x), lw.conv_in_b);
    ggml_tensor * cx   = ggml_view_3d(ctx, cg, D, T_s, B, cg->nb[1], cg->nb[2], 0);
    ggml_tensor * gate = ggml_view_3d(ctx, cg, D, T_s, B, cg->nb[1], cg->nb[2], D * cg->nb[0]);

    // The mask multiply already writes a contiguous [D, T_s, B] copy.
    cx = (valid_mask != nullptr) ? ggml_mul(ctx, cx, valid_mask) : ggml_cont(ctx, cx);

    // Everything below stays in the channel-innermost [D, T_s, B] layout: no
    // transposes and no im2col.
    // Global mean over valid frames: average over all T_s frames (padded
    // frames are zero) rescaled by T_s / T_valid.
    const float   t_valid = static_cast<float>(T_valid > 0 ? T_valid : 1);
    ggml_tensor * mean    = ggml_pool_2d(ctx, ggml_reshape_4d(ctx, cx, D, T_s, B, 1), GGML_OP_POOL_AVG, 1,
                                         static_cast<int>(T_s), 1, static_cast<int>(T_s), 0, 0);
    mean                  = ggml_scale(ctx, mean, static_cast<float>(T_s) / t_valid);
    mean                  = ggml_reshape_3d(ctx, mean, D, 1, B);
    mean                  = ggml_mul(ctx, mean, lw.conv_weighted_mean_w);

    // Depthwise 1D conv with symmetric padding (kernel-1)/2, as a direct
    // depthwise 2D conv on the channel-contiguous (CWHN) layout: the input is
    // [D, T_s] viewed as W=T_s, H=1, C=D and the output keeps that layout. The
    // CPU CWHN kernel also wants the [K, D] weight channel-innermost; the
    // transpose is a [K, D] copy (tiny).
    ggml_tensor * knl = lw.conv_dw_w;
    if (knl->type != GGML_TYPE_F32) {
        knl = ggml_cast(ctx, knl, GGML_TYPE_F32);
    }
    knl              = ggml_cont(ctx, ggml_transpose(ctx, ggml_reshape_2d(ctx, knl, kernel, D)));  // ne [D, K]
    knl              = ggml_permute(ctx, ggml_reshape_4d(ctx, knl, D, 1, 1, kernel), 3, 1, 2, 0);  // ne [K, 1, 1, D]
    ggml_tensor * xw = ggml_permute(ctx, ggml_reshape_4d(ctx, cx, D, T_s, 1, B), 2, 0, 1, 3);      // ne [T_s, 1, D, B]
    ggml_tensor * yw = ggml_conv_2d_dw_direct(ctx, knl, xw, /*s0=*/1, /*s1=*/1, /*p0=*/(kernel - 1) / 2, /*p1=*/0,
                                              /*d0=*/1, /*d1=*/1);
    ggml_tensor * y  = ggml_reshape_3d(ctx, ggml_permute(ctx, yw, 1, 2, 0, 3), D, T_s, B);
    y                = ggml_add(ctx, y, lw.conv_dw_b);

    // ActivationAndLinear: linear(silu((y + mean) * sigmoid(gate))).
    y = ggml_add(ctx, y, mean);
    y = ggml_mul(ctx, y, ggml_sigmoid(ctx, gate));
    y = ggml_silu(ctx, y);
    y = ggml_add(ctx, ggml_mul_mat(ctx, lw.conv_out_w, y), lw.conv_out_b);
    return y;
}

ggml_tensor * build_zapformer_layer(ggml_context *                ctx,
                                    ggml_tensor *                 x,
                                    ggml_tensor *                 rope_cos,
                                    ggml_tensor *                 rope_sin,
                                    const ZapformerLayerWeights & lw,
                                    const ZapformerStageHParams & shp,
                                    bool                          use_flash,
                                    ggml_tensor *                 valid_mask,
                                    ggml_tensor *                 attn_mask,
                                    ggml_tensor *                 attn_mask_f16,
                                    int64_t                       T_valid) {
    ggml_tensor * residual = x;
    ggml_tensor * qk       = x;

    x = ggml_add(ctx, x, ops::feed_forward(ctx, x, lw.ff1_in_w, lw.ff1_in_b, lw.ff1_out_w, lw.ff1_out_b));
    x = ggml_add(ctx, x,
                 build_zapformer_attn(ctx, qk, x, rope_cos, rope_sin, lw, shp, use_flash, attn_mask, attn_mask_f16));
    if (shp.conv_kernel > 0) {
        x = ggml_add(ctx, x, build_zapformer_conv(ctx, x, lw, shp.conv_kernel, valid_mask, T_valid));
        x = ggml_add(ctx, x, ops::feed_forward(ctx, x, lw.ff2_in_w, lw.ff2_in_b, lw.ff2_out_w, lw.ff2_out_b));
    }

    ggml_tensor * blended = ggml_add(ctx, residual, ggml_scale(ctx, ggml_sub(ctx, x, residual), 0.25f));
    return zap_rms_norm(ctx, blended, lw.out_norm_w);
}

EncoderBuild build_zapformer_encoder_graph(ggml_context *        ctx,
                                           const GigaamWeights & w,
                                           const GigaamHParams & hp,
                                           int                   n_mel_frames,
                                           const char *          backend_name) {
    EncoderBuild eb{};
    eb.mel_in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_mel_frames, hp.fe_num_mels, 1);
    if (eb.mel_in == nullptr) {
        return eb;
    }
    ggml_set_name(eb.mel_in, "mel.in");
    ggml_set_input(eb.mel_in);

    ggml_tensor * x = build_zapformer_frontend(ctx, w.zapformer.frontend, eb.mel_in, hp.zap_causal_frontend,
                                               ops::detect_direct_pw(backend_name));
    ggml_set_name(x, "enc.subsample.out");

    const int64_t d_model = x->ne[0];
    const int64_t T_orig  = x->ne[1];
    eb.zap_T_orig         = static_cast<int>(T_orig);

    const int     max_ds = hp.zap_max_downsampling;
    const int64_t pad_t  = (T_orig % max_ds == 0) ? 0 : (max_ds - (T_orig % max_ds));
    const int64_t T_pad  = T_orig + pad_t;

    if (pad_t > 0) {
        ggml_tensor * pad = ggml_fill(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_model, pad_t, 1), 0.0f);
        x                 = ggml_concat(ctx, x, pad, /*dim=*/1);

        eb.zap_valid_mask_in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, T_pad, 1);
        eb.zap_attn_mask_in  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, T_pad, 1, 1, 1);
        ggml_set_name(eb.zap_valid_mask_in, "zap.valid_mask");
        ggml_set_name(eb.zap_attn_mask_in, "zap.attn_mask");
        ggml_set_input(eb.zap_valid_mask_in);
        ggml_set_input(eb.zap_attn_mask_in);
    }

    // RoPE tables [qdim/2, 1, 1, T_pad], filled by fill_zapformer_rope_tables.
    // Every stage rotates positions 0..T_s-1, a prefix of these rows; the
    // loader requires one qdim for all stages.
    const int64_t rope_half = hp.zap_stages.front().qdim / 2;
    eb.zap_rope_cos_in      = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, rope_half, 1, 1, T_pad);
    eb.zap_rope_sin_in      = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, rope_half, 1, 1, T_pad);
    ggml_set_name(eb.zap_rope_cos_in, "zap.rope_cos");
    ggml_set_name(eb.zap_rope_sin_in, "zap.rope_sin");
    ggml_set_input(eb.zap_rope_cos_in);
    ggml_set_input(eb.zap_rope_sin_in);

    const bool use_flash = (backend_name != nullptr && std::string(backend_name).find("CPU") == std::string::npos);

    // Flash attention takes the odd-length key mask as F16 [T_pad, T_pad];
    // build it once and share it across the full-rate stages.
    ggml_tensor * attn_mask_f16 = nullptr;
    if (use_flash && eb.zap_attn_mask_in != nullptr) {
        attn_mask_f16 = ggml_cast(ctx, ggml_repeat_4d(ctx, eb.zap_attn_mask_in, T_pad, T_pad, 1, 1), GGML_TYPE_F16);
    }

    for (size_t s = 0; s < hp.zap_stages.size(); ++s) {
        const auto &  shp = hp.zap_stages[s];
        const auto &  sw  = w.zapformer.stages[s];
        const int64_t ds  = shp.downsampling;
        const int64_t T_s = T_pad / ds;

        if (ds > 1 && eb.zap_valid_mask_in != nullptr) {
            x = ggml_mul(ctx, x, eb.zap_valid_mask_in);
        }
        if (ds > 1) {
            x = ggml_reshape_3d(ctx, x, d_model * ds, T_s, 1);
        }

        ggml_tensor * cos_s   = ggml_view_4d(ctx, eb.zap_rope_cos_in, rope_half, 1, 1, T_s, eb.zap_rope_cos_in->nb[1],
                                             eb.zap_rope_cos_in->nb[2], eb.zap_rope_cos_in->nb[3], 0);
        ggml_tensor * sin_s   = ggml_view_4d(ctx, eb.zap_rope_sin_in, rope_half, 1, 1, T_s, eb.zap_rope_sin_in->nb[1],
                                             eb.zap_rope_sin_in->nb[2], eb.zap_rope_sin_in->nb[3], 0);
        ggml_tensor * valid_s = (ds == 1) ? eb.zap_valid_mask_in : nullptr;
        ggml_tensor * attn_mask_s = (ds == 1) ? eb.zap_attn_mask_in : nullptr;
        ggml_tensor * attn_f16_s  = (ds == 1) ? attn_mask_f16 : nullptr;
        const int64_t T_valid_s   = (ds == 1) ? T_orig : T_s;

        ggml_tensor * stack_res = x;
        x                       = ggml_mul_mat(ctx, sw.proj_w, x);
        ggml_tensor * bypass    = ggml_scale(ctx, x, shp.residual_scales[0]);
        x                       = ggml_scale(ctx, x, shp.input_scale);

        for (int l = 0; l < shp.n_layers; ++l) {
            x      = build_zapformer_layer(ctx, x, cos_s, sin_s, sw.layers[l], shp, use_flash, valid_s, attn_mask_s,
                                           attn_f16_s, T_valid_s);
            bypass = ggml_add(ctx, bypass, ggml_scale(ctx, x, shp.residual_scales[l + 1]));
        }

        x = ggml_add(ctx, stack_res, ggml_mul_mat(ctx, sw.proj_out_w, bypass));
        {
            char nm[64];
            std::snprintf(nm, sizeof(nm), "enc.stage.%zu.out", s);
            ggml_set_name(x, nm);
        }
        if (ds > 1) {
            x = ggml_reshape_3d(ctx, x, d_model, T_pad, 1);
        }
    }

    if (pad_t > 0) {
        x = ggml_cont(ctx, ggml_view_3d(ctx, x, d_model, T_orig, 1, x->nb[1], x->nb[2], 0));
    }

    // Final RmsNorm: x * (scale / sqrt(mean(x^2) + eps^2)).
    x = ggml_rms_norm(ctx, x, hp.zap_out_norm_eps * hp.zap_out_norm_eps);
    x = ggml_scale(ctx, x, hp.zap_out_norm_scale);

    ggml_set_name(x, "rnnt.encoded");
    ggml_set_output(x);
    eb.out                = x;



    eb.graph = ggml_new_graph_custom(ctx, /*size=*/8192, /*grads=*/false);
    ggml_build_forward_expand(eb.graph, eb.out);
    return eb;
}
void fill_zapformer_rope_tables(const EncoderBuild & eb, const GigaamHParams & hp) {
    if (eb.zap_rope_cos_in == nullptr || eb.zap_rope_sin_in == nullptr) {
        return;
    }
    const int64_t      half = eb.zap_rope_cos_in->ne[0];
    const int64_t      T    = eb.zap_rope_cos_in->ne[3];
    std::vector<float> cos_buf(static_cast<size_t>(half * T));
    std::vector<float> sin_buf(static_cast<size_t>(half * T));
    // RoPETable in modeling_gigaam.py, in F32, then rounded through F16 as the
    // checkpoint stores it. Up to position 824 this equals the checkpoint's
    // tables bit for bit (two later entries differ by one F16 ulp); a window
    // encodes at most k_window_frames positions.
    for (int64_t i = 0; i < half; ++i) {
        const float inv_freq =
            1.0f / std::pow(hp.zap_rope_base, static_cast<float>(2 * i) / static_cast<float>(2 * half));
        for (int64_t t = 0; t < T; ++t) {
            const float  angle = static_cast<float>(t) * inv_freq;
            const size_t at    = static_cast<size_t>(t * half + i);
            cos_buf[at]        = ggml_fp16_to_fp32(ggml_fp32_to_fp16(std::cos(angle)));
            sin_buf[at]        = ggml_fp16_to_fp32(ggml_fp32_to_fp16(std::sin(angle)));
        }
    }
    ggml_backend_tensor_set(eb.zap_rope_cos_in, cos_buf.data(), 0, cos_buf.size() * sizeof(float));
    ggml_backend_tensor_set(eb.zap_rope_sin_in, sin_buf.data(), 0, sin_buf.size() * sizeof(float));
}

}
