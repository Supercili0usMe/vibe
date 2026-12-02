// Adapted from transcribe.cpp, commit e84a6071ff36230bcf8f9de380cb0cf60b4c950e.
// Copyright (c) 2026 The transcribe.cpp authors. MIT; see LICENSE.transcribe.
#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
#define VIBE_GIGAAM_NOEXCEPT noexcept
extern "C" {
#else
#define VIBE_GIGAAM_NOEXCEPT
#endif
struct vibe_gigaam_model;
struct vibe_gigaam_token { int32_t id; int32_t frame; };
enum vibe_gigaam_status {
    VIBE_GIGAAM_OK = 0, VIBE_GIGAAM_INVALID = 1, VIBE_GIGAAM_LOAD = 2,
    VIBE_GIGAAM_BACKEND = 3, VIBE_GIGAAM_ABORTED = 4, VIBE_GIGAAM_INTERNAL = 5
};
int vibe_gigaam_load(const char *path, int use_gpu, struct vibe_gigaam_model **out,
                    char *error, size_t error_capacity);
void vibe_gigaam_free(struct vibe_gigaam_model *model) VIBE_GIGAAM_NOEXCEPT;
int vibe_gigaam_on_gpu(const struct vibe_gigaam_model *model);
int vibe_gigaam_run(struct vibe_gigaam_model *model, const float *samples, size_t sample_count,
                   int threads, int (*should_abort)(void *), void *abort_data,
                   char *error, size_t error_capacity);
size_t vibe_gigaam_tokens(const struct vibe_gigaam_model *model,
                         const struct vibe_gigaam_token **out);
#ifdef __cplusplus
}
#endif
#undef VIBE_GIGAAM_NOEXCEPT
