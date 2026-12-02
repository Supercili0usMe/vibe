// Adapted from transcribe.cpp, commit e84a6071ff36230bcf8f9de380cb0cf60b4c950e.
// Copyright (c) 2026 The transcribe.cpp authors. MIT; see LICENSE.transcribe.
#pragma once
#include "ggml.h"
namespace vibe::gigaam::ops {
ggml_tensor *conv_2d_f32(ggml_context *,ggml_tensor *,ggml_tensor *,int,int,int,int,int,int);
ggml_tensor *conv_2d_dw_direct_f32(ggml_context *,ggml_tensor *,ggml_tensor *,int,int,int,int,int,int);
ggml_tensor *add_conv_bias(ggml_context *,ggml_tensor *,ggml_tensor *);
ggml_tensor *feed_forward(ggml_context *,ggml_tensor *,ggml_tensor *,ggml_tensor *,ggml_tensor *,ggml_tensor *);
bool detect_direct_pw(const char *);
}
