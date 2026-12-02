// Adapted from transcribe.cpp, commit e84a6071ff36230bcf8f9de380cb0cf60b4c950e.
// Copyright (c) 2026 The transcribe.cpp authors. MIT; see LICENSE.transcribe.
#include "internal.h"
#include <algorithm>
#include <cmath>
#include <cstring>
namespace vibe::gigaam {
namespace {
struct Metadata {
    const gguf_context *g;
    int64_t key(const std::string &name, gguf_type type) const {
        const auto id = gguf_find_key(g, name.c_str());
        if (id < 0 || gguf_get_kv_type(g, id) != type)
            throw Failure(VIBE_GIGAAM_LOAD, "missing or invalid GGUF metadata: " + name);
        return id;
    }
    void string(const std::string &name, const char *expected) const {
        if (std::strcmp(gguf_get_val_str(g,key(name,GGUF_TYPE_STRING)),expected))
            throw Failure(VIBE_GIGAAM_LOAD, "unsupported GGUF metadata: " + name);
    }
    void number(const std::string &name, uint32_t expected) const {
        const auto id = gguf_find_key(g,name.c_str());
        if (id < 0) throw Failure(VIBE_GIGAAM_LOAD, "missing GGUF metadata: " + name);
        const auto type = gguf_get_kv_type(g,id);
        const int64_t value = type == GGUF_TYPE_UINT32 ? gguf_get_val_u32(g,id) :
                              type == GGUF_TYPE_INT32 ? gguf_get_val_i32(g,id) : -1;
        if (value != expected) throw Failure(VIBE_GIGAAM_LOAD,"unsupported GGUF geometry: " + name);
    }
    void boolean(const std::string &name, bool expected) const {
        if (gguf_get_val_bool(g,key(name,GGUF_TYPE_BOOL)) != expected)
            throw Failure(VIBE_GIGAAM_LOAD,"unsupported GGUF metadata: " + name);
    }
    float real(const std::string &name) const {
        float value=gguf_get_val_f32(g,key(name,GGUF_TYPE_FLOAT32));
        if (!std::isfinite(value)) throw Failure(VIBE_GIGAAM_LOAD,"non-finite GGUF value: " + name);
        return value;
    }
    void real_eq(const std::string &name,float expected) const {
        if (real(name)!=expected) throw Failure(VIBE_GIGAAM_LOAD,"unsupported GGUF value: " + name);
    }
    std::vector<float> reals(const std::string &name,size_t n) const {
        const auto id=key(name,GGUF_TYPE_ARRAY);
        if (gguf_get_arr_type(g,id)!=GGUF_TYPE_FLOAT32 || gguf_get_arr_n(g,id)!=n)
            throw Failure(VIBE_GIGAAM_LOAD,"invalid GGUF array: " + name);
        const auto *p=static_cast<const float *>(gguf_get_arr_data(g,id));
        std::vector<float> result(p,p+n);
        for (auto v:result) if (!std::isfinite(v)) throw Failure(VIBE_GIGAAM_LOAD,"non-finite GGUF array: " + name);
        return result;
    }
    void integers(const std::string &name,std::initializer_list<int> values) const {
        const auto id=key(name,GGUF_TYPE_ARRAY);
        const auto type=gguf_get_arr_type(g,id);
        if (gguf_get_arr_n(g,id)!=values.size() || (type!=GGUF_TYPE_INT32 && type!=GGUF_TYPE_UINT32))
            throw Failure(VIBE_GIGAAM_LOAD,"invalid GGUF geometry array: " + name);
        const auto *p=static_cast<const int32_t *>(gguf_get_arr_data(g,id));
        if (!std::equal(values.begin(),values.end(),p))
            throw Failure(VIBE_GIGAAM_LOAD,"unsupported GGUF geometry array: " + name);
    }
};
}
void read_hparams(const gguf_context *g,GigaamHParams &hp) {
    const Metadata m{g};
    m.string("general.architecture","gigaam");
    m.string("stt.variant","gigaam-v4-e2e-rnnt");
    m.string("stt.gigaam.head_kind","rnnt");
    const std::string p="stt.gigaam.encoder.";
    m.string(p+"type","zapformer");
    m.number(p+"n_layers",19); m.number(p+"d_model",768); m.number(p+"feat_in",64);
    m.number(p+"subsampling_factor",4); m.boolean(p+"causal_frontend",true);
    m.integers(p+"frontend_channels",{16,32,64});
    m.integers(p+"stage_layers",{4,11,4}); m.integers(p+"stage_dims",{768,1024,768});
    m.integers(p+"stage_heads",{12,16,12}); m.integers(p+"stage_qdim",{32,32,32});
    m.integers(p+"stage_vdim",{32,32,32}); m.integers(p+"stage_ff_mult",{4,4,4});
    m.integers(p+"stage_conv_kernel",{5,0,5}); m.integers(p+"stage_downsampling",{1,2,1});
    const auto scales=m.reals(p+"stage_input_scales",3);
    hp.zap_stages.resize(3);
    for (int i=0;i<3;++i) {
        auto &st=hp.zap_stages[i];
        st.n_layers=i==1?11:4; st.dim=i==1?1024:768; st.n_heads=i==1?16:12;
        st.qdim=st.vdim=32; st.ff_mult=4; st.conv_kernel=i==1?0:5; st.downsampling=i==1?2:1;
        st.input_scale=scales[i]; st.residual_scales=m.reals(p+"stage_"+std::to_string(i)+".residual_scales",st.n_layers+1);
    }
    hp.zap_out_norm_scale=m.real(p+"out_norm.scale"); hp.zap_out_norm_eps=m.real(p+"out_norm.eps");
    if (hp.zap_out_norm_eps<=0) throw Failure(VIBE_GIGAAM_LOAD,"invalid output RMS epsilon");
    m.real_eq(p+"rope_base",10000);
    m.number("stt.gigaam.predictor.hidden",320); m.number("stt.gigaam.predictor.n_layers",1);
    m.number("stt.gigaam.predictor.vocab",1025); m.number("stt.gigaam.joint.hidden",320);
    m.number("stt.gigaam.joint.num_classes",1025); m.string("stt.gigaam.joint.activation","relu");
    m.number("tokenizer.ggml.blank_token_id",1024);
    const auto tokens=m.key("tokenizer.ggml.tokens",GGUF_TYPE_ARRAY);
    if (gguf_get_arr_type(g,tokens)!=GGUF_TYPE_STRING || gguf_get_arr_n(g,tokens)!=1025)
        throw Failure(VIBE_GIGAAM_LOAD,"unsupported GigaAM tokenizer vocabulary");
    const std::string f="stt.frontend.";
    m.string(f+"type","mel"); m.number(f+"num_mels",64); m.number(f+"sample_rate",16000);
    m.number(f+"n_fft",320); m.number(f+"win_length",320); m.number(f+"hop_length",160);
    m.string(f+"window","hann_periodic"); m.string(f+"normalize","none");
    m.boolean(f+"center",false); m.string(f+"mel_norm","htk");
    m.real_eq(f+"dither",0); m.real_eq(f+"pre_emphasis",0); m.real_eq(f+"f_min",0);
    m.real_eq(f+"f_max",8000); m.real_eq(f+"log_clamp_min",1e-9f); m.real_eq(f+"log_clamp_max",1e9f);
}
} // namespace vibe::gigaam
