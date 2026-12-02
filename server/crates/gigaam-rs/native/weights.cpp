// Adapted from transcribe.cpp, commit e84a6071ff36230bcf8f9de380cb0cf60b4c950e.
// Copyright (c) 2026 The transcribe.cpp authors. MIT; see LICENSE.transcribe.
#include "internal.h"
#include <algorithm>
#include <cstdio>
#include <initializer_list>
#include <set>
namespace vibe::gigaam {
namespace {
bool linear_type(ggml_type t) {
    switch (t) {
    case GGML_TYPE_F32: case GGML_TYPE_F16: case GGML_TYPE_BF16:
    case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1: case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1:
    case GGML_TYPE_Q8_0: case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K: return true;
    default: return false;
    }
}
}
void bind_weights(ggml_context *ctx_meta,const GigaamHParams &hp,GigaamWeights &weights) {
    std::set<ggml_tensor *> bound;
    auto tensor=[&](const char *name,int kind,std::initializer_list<int64_t> shape) {
        auto *t=ggml_get_tensor(ctx_meta,name);
        if (!t) throw Failure(VIBE_GIGAAM_LOAD,std::string("missing tensor: ")+name);
        const bool type_ok=kind==0 ? t->type==GGML_TYPE_F32 : kind==1 ? linear_type(t->type) :
                                      (t->type==GGML_TYPE_F32 || t->type==GGML_TYPE_F16);
        if (!type_ok) throw Failure(VIBE_GIGAAM_LOAD,std::string("unsupported tensor dtype: ")+name);
        int dim=0;
        for (auto size:shape) if (t->ne[dim++]!=size)
            throw Failure(VIBE_GIGAAM_LOAD,std::string("incorrect tensor shape: ")+name);
        while (dim<GGML_MAX_DIMS) if (t->ne[dim++]!=1)
            throw Failure(VIBE_GIGAAM_LOAD,std::string("incorrect tensor rank: ")+name);
        bound.insert(t);
        return t;
    };
#define GET_LIN_W(slot,name,a,b) slot=tensor(name,1,{a,b})
#define GET_LIN_B(slot,name,a) slot=tensor(name,0,{a})
#define GET_CONV_W(slot,name,a,b,c) slot=tensor(name,2,{a,b,c})
#define GET_CONV2D_W(slot,name,a,b,c,d) slot=tensor(name,2,{a,b,c,d})
#define GET_F32_1D(slot,name,a) slot=tensor(name,0,{a})
    const int d=hp.enc_d_model,feat_in=hp.enc_feat_in;
    weights.frontend_mel_filterbank=tensor("frontend.mel_filterbank",0,{161,64});
    weights.frontend_window=tensor("frontend.window",0,{320});
        // Zapformer frontend.
        auto &    fe    = weights.zapformer.frontend;
        const int c0    = hp.zap_fe_channels[0];
        const int c1    = hp.zap_fe_channels[1];
        const int c2    = hp.zap_fe_channels[2];
        const int cn_k  = hp.zap_causal_frontend ? 3 : 7;
        const int f_out = (((feat_in - 1) / 2) - 1) / 2;
        GET_CONV2D_W(fe.conv0_w, "enc.frontend.conv.0.weight", 3, 3, 1, c0);
        GET_LIN_B(fe.conv0_b, "enc.frontend.conv.0.bias", c0);
        GET_CONV2D_W(fe.conv1_w, "enc.frontend.conv.1.weight", 3, 3, c0, c1);
        GET_LIN_B(fe.conv1_b, "enc.frontend.conv.1.bias", c1);
        GET_CONV2D_W(fe.conv2_w, "enc.frontend.conv.2.weight", 3, 3, c1, c2);
        GET_LIN_B(fe.conv2_b, "enc.frontend.conv.2.bias", c2);

        GET_CONV2D_W(fe.cn_dw_w, "enc.frontend.convnext.conv.dw.weight", cn_k, cn_k, 1, c2);
        GET_LIN_B(fe.cn_dw_b, "enc.frontend.convnext.conv.dw.bias", c2);
        GET_CONV2D_W(fe.cn_pw1_w, "enc.frontend.convnext.conv.pw1.weight", 1, 1, c2, c2 * 3);
        GET_LIN_B(fe.cn_pw1_b, "enc.frontend.convnext.conv.pw1.bias", c2 * 3);
        GET_CONV2D_W(fe.cn_pw2_w, "enc.frontend.convnext.conv.pw2.weight", 1, 1, c2 * 3, c2);
        GET_LIN_B(fe.cn_pw2_b, "enc.frontend.convnext.conv.pw2.bias", c2);

        GET_LIN_W(fe.out_w, "enc.frontend.out.weight", c2 * f_out, d);
        GET_LIN_B(fe.out_b, "enc.frontend.out.bias", d);

        // Zapformer stages.
        weights.zapformer.stages.resize(hp.zap_stages.size());
        for (size_t s = 0; s < hp.zap_stages.size(); ++s) {
            const auto & shp    = hp.zap_stages[s];
            auto &       sw     = weights.zapformer.stages[s];
            const int    in_dim = shp.downsampling * d;
            const int    sd     = shp.dim;
            const int    dff    = sd * shp.ff_mult;
            const int    dq     = shp.n_heads * shp.qdim;
            const int    dv     = shp.n_heads * shp.vdim;

            char nm[128];
            auto mk = [&](const char * fmt, int l = -1) -> const char * {
                if (l < 0) {
                    std::snprintf(nm, sizeof(nm), fmt, static_cast<int>(s));
                } else {
                    std::snprintf(nm, sizeof(nm), fmt, static_cast<int>(s), l);
                }
                return nm;
            };

            GET_LIN_W(sw.proj_w, mk("enc.stages.%d.proj.weight"), in_dim, sd);
            GET_LIN_W(sw.proj_out_w, mk("enc.stages.%d.proj_out.weight"), sd, in_dim);

            sw.layers.resize(shp.n_layers);
            for (int l = 0; l < shp.n_layers; ++l) {
                auto & lw = sw.layers[l];
                GET_LIN_W(lw.ff1_in_w, mk("enc.stages.%d.layers.%d.ff1.in.weight", l), sd, dff);
                GET_LIN_B(lw.ff1_in_b, mk("enc.stages.%d.layers.%d.ff1.in.bias", l), dff);
                GET_LIN_W(lw.ff1_out_w, mk("enc.stages.%d.layers.%d.ff1.out.weight", l), dff, sd);
                GET_LIN_B(lw.ff1_out_b, mk("enc.stages.%d.layers.%d.ff1.out.bias", l), sd);

                GET_F32_1D(lw.attn_in_norm_w, mk("enc.stages.%d.layers.%d.attn.in_norm.weight", l), sd);
                GET_LIN_W(lw.attn_qk_in_w, mk("enc.stages.%d.layers.%d.attn.qk_in.weight", l), sd, 2 * dq);
                GET_LIN_B(lw.attn_qk_in_b, mk("enc.stages.%d.layers.%d.attn.qk_in.bias", l), 2 * dq);
                GET_LIN_W(lw.attn_vg_in_w, mk("enc.stages.%d.layers.%d.attn.vg_in.weight", l), sd, 3 * dv);
                GET_LIN_B(lw.attn_vg_in_b, mk("enc.stages.%d.layers.%d.attn.vg_in.bias", l), 3 * dv);
                GET_LIN_W(lw.attn_out_w, mk("enc.stages.%d.layers.%d.attn.out.weight", l), dv, sd);
                GET_LIN_B(lw.attn_out_b, mk("enc.stages.%d.layers.%d.attn.out.bias", l), sd);

                if (shp.conv_kernel > 0) {
                    GET_LIN_W(lw.conv_in_w, mk("enc.stages.%d.layers.%d.conv_in.weight", l), sd, 2 * sd);
                    GET_LIN_B(lw.conv_in_b, mk("enc.stages.%d.layers.%d.conv_in.bias", l), 2 * sd);
                    GET_CONV_W(lw.conv_dw_w, mk("enc.stages.%d.layers.%d.conv.dw.weight", l), shp.conv_kernel, 1, sd);
                    GET_LIN_B(lw.conv_dw_b, mk("enc.stages.%d.layers.%d.conv.dw.bias", l), sd);
                    GET_F32_1D(lw.conv_weighted_mean_w, mk("enc.stages.%d.layers.%d.conv.weighted_mean.weight", l), sd);
                    GET_LIN_W(lw.conv_out_w, mk("enc.stages.%d.layers.%d.conv_out.weight", l), sd, sd);
                    GET_LIN_B(lw.conv_out_b, mk("enc.stages.%d.layers.%d.conv_out.bias", l), sd);

                    GET_LIN_W(lw.ff2_in_w, mk("enc.stages.%d.layers.%d.ff2.in.weight", l), sd, dff);
                    GET_LIN_B(lw.ff2_in_b, mk("enc.stages.%d.layers.%d.ff2.in.bias", l), dff);
                    GET_LIN_W(lw.ff2_out_w, mk("enc.stages.%d.layers.%d.ff2.out.weight", l), dff, sd);
                    GET_LIN_B(lw.ff2_out_b, mk("enc.stages.%d.layers.%d.ff2.out.bias", l), sd);
                }

                GET_F32_1D(lw.out_norm_w, mk("enc.stages.%d.layers.%d.out_norm.weight", l), sd);
            }
        }
        // pred.embed.weight is a token-id lookup table consumed by the
        // host RNN-T decoder. The quantizer treats it as a linear-weight
        // tile (TRANSCRIBE_QUANT_LINEAR_TYPES: F32/F16/Q*), so the loader
        // must too. decoder.cpp's readback_f32 dequantizes once at load
        // time via ggml type traits.
        GET_LIN_W(weights.predictor.embed_w, "pred.embed.weight", hp.pred_hidden, hp.pred_vocab);

        weights.predictor.lstm.resize(hp.pred_n_layers);
        for (int i = 0; i < hp.pred_n_layers; ++i) {
            auto & L = weights.predictor.lstm[i];
            // PyTorch nn.LSTM packs 4 gates along the row dim.
            GET_LIN_W(L.Wx, ("pred.lstm."+std::to_string(i)+".Wx").c_str(), hp.pred_hidden, 4 * hp.pred_hidden);
            GET_LIN_W(L.Wh, ("pred.lstm."+std::to_string(i)+".Wh").c_str(), hp.pred_hidden, 4 * hp.pred_hidden);
            GET_LIN_B(L.b, ("pred.lstm."+std::to_string(i)+".bias").c_str(), 4 * hp.pred_hidden);
        }
        GET_LIN_W(weights.joint.enc_w, "joint.enc.weight", d, hp.joint_hidden);
        GET_LIN_B(weights.joint.enc_b, "joint.enc.bias", hp.joint_hidden);
        GET_LIN_W(weights.joint.pred_w, "joint.pred.weight", hp.pred_hidden, hp.joint_hidden);
        GET_LIN_B(weights.joint.pred_b, "joint.pred.bias", hp.joint_hidden);
        GET_LIN_W(weights.joint.out_w, "joint.out.weight", hp.joint_hidden, hp.joint_n_classes);
        GET_LIN_B(weights.joint.out_b, "joint.out.bias", hp.joint_n_classes);
    for (auto *t=ggml_get_first_tensor(ctx_meta);t;t=ggml_get_next_tensor(ctx_meta,t)) {
        if (!bound.count(t)) throw Failure(VIBE_GIGAAM_LOAD,std::string("unsupported extra tensor: ")+t->name);
    }
#undef GET_LIN_W
#undef GET_LIN_B
#undef GET_CONV_W
#undef GET_CONV2D_W
#undef GET_F32_1D
}
} // namespace vibe::gigaam
