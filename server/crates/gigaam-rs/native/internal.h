// Adapted from transcribe.cpp, commit e84a6071ff36230bcf8f9de380cb0cf60b4c950e.
// Copyright (c) 2026 The transcribe.cpp authors. MIT; see LICENSE.transcribe.
#pragma once
#include "gigaam.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "gguf.h"
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
namespace vibe::gigaam {
struct Failure : std::runtime_error {
    int status;
    Failure(int code, const std::string &message) : std::runtime_error(message), status(code) {}
};
struct Abort {
    int (*callback)(void *) = nullptr;
    void *data = nullptr;
    void check() const {
        if (callback && callback(data)) throw Failure(VIBE_GIGAAM_ABORTED, "transcription aborted");
    }
};
struct ZapformerStageHParams {
    int32_t            n_layers     = 0;
    int32_t            dim          = 0;
    int32_t            n_heads      = 0;
    int32_t            qdim         = 0;
    int32_t            vdim         = 0;
    int32_t            ff_mult      = 0;
    int32_t            conv_kernel  = 0;
    int32_t            downsampling = 1;
    float              input_scale  = 1.0f;
    std::vector<float> residual_scales;  // length n_layers + 1
};
struct GigaamPredictor {
    ggml_tensor * embed_w = nullptr;  // [pred_vocab, pred_hidden]

    struct LstmLayer {
        ggml_tensor * Wx = nullptr;  // [4*pred_hidden, pred_hidden]
        ggml_tensor * Wh = nullptr;  // [4*pred_hidden, pred_hidden]
        ggml_tensor * b  = nullptr;  // [4*pred_hidden] (collapsed bias_ih+bias_hh)
    };

    std::vector<LstmLayer> lstm;
};
struct GigaamJoint {
    ggml_tensor * enc_w  = nullptr;  // [joint_hidden, enc_d_model]
    ggml_tensor * enc_b  = nullptr;
    ggml_tensor * pred_w = nullptr;  // [joint_hidden, pred_hidden]
    ggml_tensor * pred_b = nullptr;
    ggml_tensor * out_w  = nullptr;  // [n_classes, joint_hidden]
    ggml_tensor * out_b  = nullptr;
};
struct ZapformerFrontendWeights {
    ggml_tensor * conv0_w = nullptr;   // [3, 3, 1, c0]
    ggml_tensor * conv0_b = nullptr;   // [c0]
    ggml_tensor * conv1_w = nullptr;   // [3, 3, c0, c1]
    ggml_tensor * conv1_b = nullptr;   // [c1]
    ggml_tensor * conv2_w = nullptr;   // [3, 3, c1, c2]
    ggml_tensor * conv2_b = nullptr;   // [c2]

    ggml_tensor * cn_dw_w  = nullptr;  // [k, k, 1, c2]
    ggml_tensor * cn_dw_b  = nullptr;  // [c2]
    ggml_tensor * cn_pw1_w = nullptr;  // [1, 1, c2, 3*c2]
    ggml_tensor * cn_pw1_b = nullptr;  // [3*c2]
    ggml_tensor * cn_pw2_w = nullptr;  // [1, 1, 3*c2, c2]
    ggml_tensor * cn_pw2_b = nullptr;  // [c2]

    ggml_tensor * out_w = nullptr;     // [c2 * freq_out, d_model]
    ggml_tensor * out_b = nullptr;     // [d_model]
};
struct ZapformerLayerWeights {
    ggml_tensor * ff1_in_w  = nullptr;
    ggml_tensor * ff1_in_b  = nullptr;
    ggml_tensor * ff1_out_w = nullptr;
    ggml_tensor * ff1_out_b = nullptr;

    ggml_tensor * attn_in_norm_w = nullptr;
    ggml_tensor * attn_qk_in_w   = nullptr;
    ggml_tensor * attn_qk_in_b   = nullptr;
    ggml_tensor * attn_vg_in_w   = nullptr;
    ggml_tensor * attn_vg_in_b   = nullptr;
    ggml_tensor * attn_out_w     = nullptr;
    ggml_tensor * attn_out_b     = nullptr;

    // Populated only when stage conv_kernel > 0.
    ggml_tensor * conv_in_w            = nullptr;
    ggml_tensor * conv_in_b            = nullptr;
    ggml_tensor * conv_dw_w            = nullptr;
    ggml_tensor * conv_dw_b            = nullptr;
    ggml_tensor * conv_weighted_mean_w = nullptr;
    ggml_tensor * conv_out_w           = nullptr;
    ggml_tensor * conv_out_b           = nullptr;

    ggml_tensor * ff2_in_w  = nullptr;
    ggml_tensor * ff2_in_b  = nullptr;
    ggml_tensor * ff2_out_w = nullptr;
    ggml_tensor * ff2_out_b = nullptr;

    ggml_tensor * out_norm_w = nullptr;
};
struct ZapformerStageWeights {
    ggml_tensor *                      proj_w = nullptr;  // [ds * d_model, dim], times OrthogonalLinear weight_scale
    ggml_tensor *                      proj_out_w = nullptr;  // [dim, ds * d_model] (transposed)
    std::vector<ZapformerLayerWeights> layers;
};
struct ZapformerWeights {
    ZapformerFrontendWeights           frontend;
    std::vector<ZapformerStageWeights> stages;
};

struct GigaamHParams {
    int enc_d_model = 768, enc_feat_in = 64;
    bool zap_causal_frontend = true;
    int zap_fe_channels[3] = {16,32,64};
    std::vector<ZapformerStageHParams> zap_stages;
    float zap_out_norm_scale = 0, zap_out_norm_eps = 0, zap_rope_base = 10000;
    int zap_max_downsampling = 2;
    int pred_hidden = 320, pred_n_layers = 1, pred_vocab = 1025;
    int joint_hidden = 320, joint_n_classes = 1025;
    int fe_num_mels = 64, fe_sample_rate = 16000, fe_n_fft = 320;
    int fe_win_length = 320, fe_hop_length = 160;
};
struct GigaamWeights {
    ggml_tensor *frontend_mel_filterbank = nullptr;
    ggml_tensor *frontend_window = nullptr;
    ZapformerWeights zapformer;
    GigaamPredictor predictor;
    GigaamJoint joint;
};
struct HostDecoderWeights {
    std::vector<float> pred_embed;
    std::vector<std::vector<float>> lstm_Wx, lstm_Wh, lstm_b;
    std::vector<float> joint_enc_w, joint_enc_b, joint_pred_w, joint_pred_b, joint_out_w, joint_out_b;
};
struct GigaamMelFrontend {
    int n_freq = 0, n_mels = 0, n_fft = 0, win_length = 0, hop_length = 0;
    std::vector<float> hann, mel_fb;
    void init(const GigaamHParams &, const GigaamWeights &);
    int n_frames_for(size_t) const;
    int compute(const float *, size_t, std::vector<float> &, int &, int) const;
};
struct EncoderBuild {
    ggml_tensor *mel_in = nullptr, *out = nullptr;
    ggml_tensor *zap_valid_mask_in = nullptr, *zap_attn_mask_in = nullptr;
    ggml_tensor *zap_rope_cos_in = nullptr, *zap_rope_sin_in = nullptr;
    int zap_T_orig = 0;
    ggml_cgraph *graph = nullptr;
};
void read_hparams(const gguf_context *, GigaamHParams &);
void bind_weights(ggml_context *, const GigaamHParams &, GigaamWeights &);
void build_host_decoder_weights(const GigaamWeights &, const GigaamHParams &, HostDecoderWeights &);
void decode_rnnt_greedy(const HostDecoderWeights &, const GigaamHParams &, const float *, int, int,
                       std::vector<int> &, std::vector<int> &, const Abort &);
EncoderBuild build_zapformer_encoder_graph(ggml_context *, const GigaamWeights &, const GigaamHParams &, int, const char *);
void fill_zapformer_rope_tables(const EncoderBuild &, const GigaamHParams &);
} // namespace vibe::gigaam
