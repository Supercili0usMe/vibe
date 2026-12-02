// Adapted from transcribe.cpp, commit e84a6071ff36230bcf8f9de380cb0cf60b4c950e.
// Copyright (c) 2026 The transcribe.cpp authors. MIT; see LICENSE.transcribe.
#include "internal.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>

using namespace vibe::gigaam;

namespace {
// Some GGML backends use C++ internally. Each independent resource gets its
// own guard so one teardown failure cannot prevent the remaining cleanup.
template <typename Function> void cleanup(Function &&function) noexcept {
    try { function(); } catch (...) {}
}
template <typename Function>
auto backend_operation(const char *operation, Function &&function) -> decltype(function()) {
    try {
        return function();
    } catch (const Failure &) {
        throw;
    } catch (const std::exception &error) {
        throw Failure(VIBE_GIGAAM_BACKEND, std::string(operation) + ": " + error.what());
    } catch (...) {
        throw Failure(VIBE_GIGAAM_BACKEND, std::string(operation) + ": unknown backend exception");
    }
}
}

struct vibe_gigaam_model {
    gguf_context *metadata = nullptr;
    ggml_context *weight_context = nullptr;
    ggml_backend_t cpu = nullptr, gpu = nullptr;
    ggml_backend_buffer_t weight_buffer = nullptr;
    ggml_backend_sched_t scheduler = nullptr;
    GigaamHParams hp;
    GigaamWeights weights;
    HostDecoderWeights decoder;
    GigaamMelFrontend frontend;
    std::vector<vibe_gigaam_token> tokens;
    ~vibe_gigaam_model() noexcept {
        if (scheduler) cleanup([&] { ggml_backend_sched_free(scheduler); });
        if (weight_buffer) cleanup([&] { ggml_backend_buffer_free(weight_buffer); });
        if (weight_context) cleanup([&] { ggml_free(weight_context); });
        if (metadata) cleanup([&] { gguf_free(metadata); });
        if (gpu) cleanup([&] { ggml_backend_free(gpu); });
        if (cpu) cleanup([&] { ggml_backend_free(cpu); });
    }
};

namespace {
void report(char *out, size_t capacity, const char *message) noexcept {
    if (!out || !capacity) return;
    const size_t n = std::min(capacity - 1, std::strlen(message));
    std::memcpy(out, message, n);
    out[n] = '\0';
}
void threads(ggml_backend_t backend, int count) {
    const auto device = ggml_backend_get_device(backend);
    if (!device) return;
    const auto registry = ggml_backend_dev_backend_reg(device);
    if (!registry) return;
    const auto fn = reinterpret_cast<ggml_backend_set_n_threads_t>(
        ggml_backend_reg_get_proc_address(registry, "ggml_backend_set_n_threads"));
    if (fn) fn(backend, count);
}
void init_backends(vibe_gigaam_model &model, bool use_gpu) {
    static std::once_flag once;
    std::call_once(once, [] {
        backend_operation("GGML backend discovery", [] { ggml_backend_load_all(); });
    });
    model.cpu = backend_operation("GGML CPU initialization", [] {
        return ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    });
    if (!model.cpu) throw Failure(VIBE_GIGAAM_BACKEND, "GGML CPU backend is unavailable");
    if (use_gpu) {
        model.gpu = backend_operation("GGML GPU initialization", [] {
            return ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
        });
        if (!model.gpu) model.gpu = backend_operation("GGML integrated GPU initialization", [] {
            return ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU, nullptr);
        });
    }
    if (model.gpu) {
        model.weight_buffer = backend_operation("GGML GPU weight allocation", [&] {
            return ggml_backend_alloc_ctx_tensors(model.weight_context, model.gpu);
        });
        if (!model.weight_buffer) {
            cleanup([&] { ggml_backend_free(model.gpu); });
            model.gpu = nullptr;
        }
    }
    if (!model.weight_buffer) model.weight_buffer = backend_operation("GGML CPU weight allocation", [&] {
        return ggml_backend_alloc_ctx_tensors(model.weight_context, model.cpu);
    });
    if (!model.weight_buffer) throw Failure(VIBE_GIGAAM_BACKEND, "cannot allocate GGML model weights");
    backend_operation("GGML weight buffer setup", [&] {
        ggml_backend_buffer_set_usage(model.weight_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    });
    ggml_backend_t backends[2] = {model.gpu ? model.gpu : model.cpu, model.cpu};
    model.scheduler = backend_operation("GGML scheduler initialization", [&] {
        return ggml_backend_sched_new(backends, nullptr, model.gpu ? 2 : 1, 8192, false, true);
    });
    if (!model.scheduler) throw Failure(VIBE_GIGAAM_BACKEND, "cannot create GGML backend scheduler");
}
void load_tensors(vibe_gigaam_model &model, const char *path) {
    std::ifstream input(std::filesystem::u8path(path), std::ios::binary | std::ios::ate);
    if (!input) throw Failure(VIBE_GIGAAM_LOAD, "cannot open GGUF tensor data");
    const auto end = input.tellg();
    if (end < 0) throw Failure(VIBE_GIGAAM_LOAD, "cannot determine GGUF file size");
    const uint64_t size = static_cast<uint64_t>(end);
    const uint64_t base = gguf_get_data_offset(model.metadata);
    if (base > size) throw Failure(VIBE_GIGAAM_LOAD, "invalid GGUF data offset");
    for (int64_t i = 0; i < gguf_get_n_tensors(model.metadata); ++i) {
        auto *tensor = ggml_get_tensor(model.weight_context, gguf_get_tensor_name(model.metadata, i));
        const uint64_t offset = gguf_get_tensor_offset(model.metadata, i);
        const size_t bytes = ggml_nbytes(tensor);
        if (offset > size - base || bytes > size - base - offset)
            throw Failure(VIBE_GIGAAM_LOAD, std::string("truncated GGUF tensor: ") + tensor->name);
        std::vector<char> buffer(bytes);
        input.seekg(static_cast<std::streamoff>(base + offset));
        input.read(buffer.data(), static_cast<std::streamsize>(bytes));
        if (!input) throw Failure(VIBE_GIGAAM_LOAD, std::string("cannot read GGUF tensor: ") + tensor->name);
        backend_operation("GGML weight upload", [&] { ggml_backend_tensor_set(tensor, buffer.data(), 0, bytes); });
    }
}
struct ComputeContext {
    ggml_context *ctx = nullptr;
    ggml_backend_sched_t scheduler;
    explicit ComputeContext(ggml_backend_sched_t value) : scheduler(value) {
        ctx = backend_operation("GGML graph context allocation", [] {
            return ggml_init({8 * 1024 * 1024, nullptr, true});
        });
        if (!ctx) throw Failure(VIBE_GIGAAM_BACKEND, "cannot allocate GGML graph context");
    }
    ~ComputeContext() noexcept {
        cleanup([&] { ggml_backend_sched_reset(scheduler); });
        cleanup([&] { ggml_free(ctx); });
    }
};
void dump(const char *name, const std::vector<float> &values, size_t rows, size_t cols) {
    const char *directory = std::getenv("GIGAAM_DUMP_DIR");
    if (!directory || !*directory) return;
    const auto path = std::filesystem::u8path(directory);
    std::filesystem::create_directories(path);
    std::ofstream data(path / (std::string(name) + ".bin"), std::ios::binary);
    data.write(reinterpret_cast<const char *>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(float)));
    std::ofstream shape(path / (std::string(name) + ".shape.json"));
    shape << "{\"dtype\":\"float32\",\"shape\":[" << rows << ',' << cols << "]}\n";
    if (!data || !shape) throw Failure(VIBE_GIGAAM_INTERNAL, "cannot write GigaAM diagnostic dump");
}
void run(vibe_gigaam_model &model, const float *samples, size_t sample_count, int n_threads, const Abort &abort) {
    model.tokens.clear();
    if (!samples || sample_count < 320 || sample_count > 400000)
        throw Failure(VIBE_GIGAAM_INVALID, "GigaAM requires 320..400000 mono PCM samples at 16 kHz");
    for (size_t i = 0; i < sample_count; ++i)
        if (!std::isfinite(samples[i])) throw Failure(VIBE_GIGAAM_INVALID, "audio contains non-finite samples");
    abort.check();
    n_threads = std::clamp(n_threads, 1, 256);
    backend_operation("GGML thread configuration", [&] {
        threads(model.cpu, n_threads);
        if (model.gpu) threads(model.gpu, n_threads);
    });
    std::vector<float> mel;
    int n_mel = 0;
    if (model.frontend.compute(samples, sample_count, mel, n_mel, n_threads) != VIBE_GIGAAM_OK)
        throw Failure(VIBE_GIGAAM_INVALID, "cannot compute audio features");
    abort.check();
    dump("mel", mel, model.hp.fe_num_mels, n_mel);
    ComputeContext compute(model.scheduler);
    auto *backend = model.gpu ? model.gpu : model.cpu;
    const auto graph = build_zapformer_encoder_graph(compute.ctx, model.weights, model.hp, n_mel, ggml_backend_name(backend));
    if (!graph.graph || !graph.out) throw Failure(VIBE_GIGAAM_INTERNAL, "cannot construct Zapformer graph");
    const bool allocated = backend_operation("GGML encoder graph allocation", [&] {
        ggml_backend_sched_reset(model.scheduler);
        ggml_backend_sched_set_tensor_backend(model.scheduler, graph.mel_in, backend);
        return ggml_backend_sched_alloc_graph(model.scheduler, graph.graph);
    });
    if (!allocated)
        throw Failure(VIBE_GIGAAM_BACKEND, "cannot allocate Zapformer encoder graph");
    backend_operation("GGML feature upload", [&] {
        ggml_backend_tensor_set(graph.mel_in, mel.data(), 0, mel.size() * sizeof(float));
    });
    if (graph.zap_valid_mask_in) {
        std::vector<float> mask(graph.zap_valid_mask_in->ne[1], 0);
        std::fill_n(mask.begin(), graph.zap_T_orig, 1.0f);
        backend_operation("GGML frame mask upload", [&] {
            ggml_backend_tensor_set(graph.zap_valid_mask_in, mask.data(), 0, mask.size() * sizeof(float));
        });
    }
    if (graph.zap_attn_mask_in) {
        std::vector<float> mask(graph.zap_attn_mask_in->ne[0], -std::numeric_limits<float>::infinity());
        std::fill_n(mask.begin(), graph.zap_T_orig, 0.0f);
        backend_operation("GGML attention mask upload", [&] {
            ggml_backend_tensor_set(graph.zap_attn_mask_in, mask.data(), 0, mask.size() * sizeof(float));
        });
    }
    backend_operation("GGML RoPE table upload", [&] { fill_zapformer_rope_tables(graph, model.hp); });
    abort.check();
    const auto status = backend_operation("GGML encoder computation", [&] {
        return ggml_backend_sched_graph_compute(model.scheduler, graph.graph);
    });
    if (status != GGML_STATUS_SUCCESS) throw Failure(VIBE_GIGAAM_BACKEND, "GGML Zapformer encoder computation failed");
    abort.check();
    std::vector<float> encoded(static_cast<size_t>(ggml_nelements(graph.out)));
    backend_operation("GGML encoder output download", [&] {
        ggml_backend_tensor_get(graph.out, encoded.data(), 0, encoded.size() * sizeof(float));
    });
    dump("encoder", encoded, graph.zap_T_orig, model.hp.enc_d_model);
    std::vector<int> ids, frames;
    decode_rnnt_greedy(model.decoder, model.hp, encoded.data(), graph.zap_T_orig, 10, ids, frames, abort);
    abort.check();
    model.tokens.reserve(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) model.tokens.push_back({ids[i], frames[i]});
}
} // namespace

extern "C" int vibe_gigaam_load(const char *path, int use_gpu, vibe_gigaam_model **out, char *error, size_t capacity) {
    if (out) *out = nullptr;
    report(error, capacity, "");
    try {
        if (!path || !*path || !out) throw Failure(VIBE_GIGAAM_INVALID, "invalid model path or output pointer");
        auto model = std::make_unique<vibe_gigaam_model>();
        model->metadata = gguf_init_from_file(path, {true, &model->weight_context});
        if (!model->metadata || !model->weight_context) throw Failure(VIBE_GIGAAM_LOAD, "cannot read GGUF model");
        read_hparams(model->metadata, model->hp);
        bind_weights(model->weight_context, model->hp, model->weights);
        init_backends(*model, use_gpu != 0);
        load_tensors(*model, path);
        backend_operation("GGML frontend buffer download", [&] { model->frontend.init(model->hp, model->weights); });
        backend_operation("GGML decoder weight download", [&] {
            build_host_decoder_weights(model->weights, model->hp, model->decoder);
        });
        *out = model.release();
        return VIBE_GIGAAM_OK;
    } catch (const Failure &e) { report(error, capacity, e.what()); return e.status;
    } catch (const std::exception &e) { report(error, capacity, e.what()); return VIBE_GIGAAM_INTERNAL;
    } catch (...) { report(error, capacity, "unknown native load error"); return VIBE_GIGAAM_INTERNAL; }
}
extern "C" void vibe_gigaam_free(vibe_gigaam_model *model) noexcept {
    cleanup([&] { delete model; });
}
extern "C" int vibe_gigaam_on_gpu(const vibe_gigaam_model *model) { return model && model->gpu ? 1 : 0; }
extern "C" int vibe_gigaam_run(vibe_gigaam_model *model, const float *samples, size_t count, int n_threads,
                               int (*should_abort)(void *), void *data, char *error, size_t capacity) {
    report(error, capacity, "");
    try {
        if (!model) throw Failure(VIBE_GIGAAM_INVALID, "null GigaAM model");
        run(*model, samples, count, n_threads, {should_abort, data});
        return VIBE_GIGAAM_OK;
    } catch (const Failure &e) { report(error, capacity, e.what()); return e.status;
    } catch (const std::exception &e) { report(error, capacity, e.what()); return VIBE_GIGAAM_INTERNAL;
    } catch (...) { report(error, capacity, "unknown native transcription error"); return VIBE_GIGAAM_INTERNAL; }
}
extern "C" size_t vibe_gigaam_tokens(const vibe_gigaam_model *model, const vibe_gigaam_token **out) {
    if (out) *out = model && !model->tokens.empty() ? model->tokens.data() : nullptr;
    return model ? model->tokens.size() : 0;
}
