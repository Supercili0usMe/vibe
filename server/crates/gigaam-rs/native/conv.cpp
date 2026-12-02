// Adapted from transcribe.cpp, commit e84a6071ff36230bcf8f9de380cb0cf60b4c950e.
// Copyright (c) 2026 The transcribe.cpp authors. MIT; see LICENSE.transcribe.
#include "conv.h"
#include <cstring>
namespace vibe::gigaam::ops {
ggml_tensor * feed_forward(ggml_context * ctx,
                           ggml_tensor *  x,
                           ggml_tensor *  lin1_w,
                           ggml_tensor *  lin1_b,
                           ggml_tensor *  lin2_w,
                           ggml_tensor *  lin2_b) {
    ggml_tensor * y = ggml_mul_mat(ctx, lin1_w, x);
    if (lin1_b != nullptr) {
        y = ggml_add(ctx, y, lin1_b);
    }
    y = ggml_silu(ctx, y);
    y = ggml_mul_mat(ctx, lin2_w, y);
    if (lin2_b != nullptr) {
        y = ggml_add(ctx, y, lin2_b);
    }
    return y;
}
ggml_tensor *
conv_2d_f32(ggml_context * ctx, ggml_tensor * a, ggml_tensor * b, int s0, int s1, int p0, int p1, int d0, int d1) {
    ggml_tensor * im2col = ggml_im2col(ctx, a, b, s0, s1, p0, p1, d0, d1, /*is_2D=*/true,
                                       GGML_TYPE_F32);  // [N, OH, OW, IC * KH * KW]
    ggml_tensor * result =
        ggml_mul_mat(ctx, ggml_reshape_2d(ctx, im2col, im2col->ne[0], im2col->ne[3] * im2col->ne[2] * im2col->ne[1]),
                     ggml_reshape_2d(ctx, a, a->ne[0] * a->ne[1] * a->ne[2], a->ne[3]));
    result = ggml_reshape_4d(ctx, result, im2col->ne[1], im2col->ne[2], im2col->ne[3], a->ne[3]);  // [OC, N, OH, OW]
    return ggml_cont(ctx, ggml_permute(ctx, result, 0, 1, 3, 2));                                  // [N, OC, OH, OW]
}
static ggml_tensor * dw_kernel_for_direct(ggml_context * ctx, ggml_tensor * kernel) {
    if (kernel == nullptr || kernel->type == GGML_TYPE_F32) {
        return kernel;
    }
    return ggml_cast(ctx, kernel, GGML_TYPE_F32);
}
ggml_tensor * conv_2d_dw_direct_f32(ggml_context * ctx,
                                    ggml_tensor *  kernel,  // [KW, KH, 1, C]
                                    ggml_tensor *  data,    // [W, H, C, N]
                                    int            s0,
                                    int            s1,
                                    int            p0,
                                    int            p1,
                                    int            d0,
                                    int            d1) {
    return ggml_conv_2d_dw_direct(ctx, dw_kernel_for_direct(ctx, kernel), data, s0, s1, p0, p1, d0, d1);
}
ggml_tensor * add_conv_bias(ggml_context * ctx, ggml_tensor * conv_out, ggml_tensor * bias_1d) {
    if (bias_1d == nullptr) {
        return conv_out;
    }
    const int64_t channels = bias_1d->ne[0];
    ggml_tensor * bias_4d  = ggml_reshape_4d(ctx, bias_1d, 1, 1, channels, 1);
    return ggml_add(ctx, conv_out, bias_4d);
}
bool detect_direct_pw(const char *name) { return !name || !std::strstr(name, "Vulkan"); }
}
