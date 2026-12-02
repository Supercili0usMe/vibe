# Native GigaAM-v4 provenance

Adapted from [transcribe.cpp PR 285](https://github.com/handy-computer/transcribe.cpp/pull/285), immutable commit `e84a6071ff36230bcf8f9de380cb0cf60b4c950e` in `nikita-ashihmin/transcribe.cpp`.

The copied and adapted implementation is MIT licensed; the complete notice is in `LICENSE.transcribe`. Sources: `src/arch/gigaam/{encoder,decoder,mel,weights}.{cpp,h}` and the convolution helpers in `src/conformer/conformer.cpp`.

Scope: native offline GigaAM-v4 E2E RNN-T, one 16 kHz mono clip of at most 25 seconds. The GGUF schema and tensor names match `scripts/convert-gigaam-v4.py` at the pinned commit. The source Hugging Face model used by the port is `ai-sage/GigaAM-v4@180301a192bb45bc2b2ca122e0d4aab24ffe7a96`.

This subset removes the unrelated ASR registry, v3 Conformer/CTC paths, model downloads, generic transcription API, and tokenizer. It uses Vibe's existing GGML only. It preserves the Zapformer frontend, stage projections, masks, FP16-rounded RoPE tables, and host RNN-T decoding. The Rust crate owns tokenizer and long-form segmentation.

Cancellation callbacks are invoked only on the originating call thread; cancellation is checked around encoder computation and during host decoding, not from GGML worker threads.
