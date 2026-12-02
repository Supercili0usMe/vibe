# Native CPU smoke checks

`gigaam_native_001.py` is the dependency-free helper used by
`.github/workflows/gigaam-native.yml`. The workflow builds the in-tree native
engine against Vibe's pinned GGML libraries on Ubuntu x86_64, Windows MSVC
x86_64 and macOS Apple Silicon, then runs CPU inference. It does not validate
Vulkan, Metal or CUDA performance or correctness.

## Reproduce locally

From `server/`, after installing the normal Rust/C++ build prerequisites:

```bash
chore fetch-libs
uv run --no-project --python 3.12 ../plans/gigaam-v4/gigaam_native_001.py prepare --assets target/gigaam-native-assets
cargo test --locked --release -p gigaam-rs -p vibe-server -- --test-threads=1
cargo build --locked --release -p gigaam-rs --example transcribe
cargo build --locked --release -p vibe-server --bin vibe-server
uv run --no-project --python 3.12 ../plans/gigaam-v4/gigaam_native_001.py smoke --assets target/gigaam-native-assets
```

The helper respects `CARGO_BUILD_TARGET` and `CARGO_TARGET_DIR` when locating
binaries. Every real inference explicitly requests CPU. Models and WAV files
are checked for exact size and SHA-256 both after downloading and before
testing; missing or changed assets fail the run. The ordinary `cargo test`
step leaves the large-model test ignored, then the helper explicitly executes
that exact test once for each language and rejects a zero-test result.

For each pinned RU/EN WAV, the checks cover:

- Native crate CLI: complete transcript equality and cancellation.
- Actual `vibe-server transcribe` CLI with Silero VAD: complete transcript
  equality, including capitalization, punctuation and numbers.
- Server integration test with real weights and VAD: CPU loading, progressive
  segment callbacks matching final results, bounded timestamps, progress
  completion and cancellation.

## Fixture provenance

The Q8_0 model comes from
[`70sh1/gigaam-v4-e2e-rnnt-gguf`](https://huggingface.co/70sh1/gigaam-v4-e2e-rnnt-gguf).
Its 255076352 bytes were independently hashed as
`debd6179b9948beba5c60c0944285e577f732610dd50dee1233884e4b46e3e29`.
The helper uses this full digest rather than the shortened digest in the
upstream model card. Silero VAD has the same size and digest as Vibe's bundled
helper-model catalog.

The WAVs are pinned to
[`nikita-ashihmin/transcribe.cpp@e84a6071ff36230bcf8f9de380cb0cf60b4c950e`](https://github.com/nikita-ashihmin/transcribe.cpp/tree/e84a6071ff36230bcf8f9de380cb0cf60b4c950e/samples):

| File | Bytes | SHA-256 |
|---|---:|---|
| `ru.wav` | 144044 | `d325bb1879c0edc110b8bb04c8debef74f3575651632183ca249d1002281078e` |
| `fleurs-en.wav` | 337964 | `7835bd6ffb54ce38a2a9bcde3905ba424faed94d50a474f21a9cbe9209b869df` |

Expected strings come from the author's GigaAM-v4 inference code and weights
at Hugging Face revision
[`180301a192bb45bc2b2ca122e0d4aab24ffe7a96`](https://huggingface.co/ai-sage/GigaAM-v4/tree/180301a192bb45bc2b2ca122e0d4aab24ffe7a96),
evaluated in float32 on CPU. The Q8_0 native runtime was separately checked to
reproduce those strings with and without VAD. These two clips are regression
fixtures; they do not establish an overall WER or platform-wide accuracy claim.
