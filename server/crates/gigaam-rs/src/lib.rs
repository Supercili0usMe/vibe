//! GigaAM-v4 E2E RNN-T on Vibe's existing GGML runtime.
//!
//! The native engine accepts bounded offline audio, not a stateful microphone
//! stream. Long recordings are split into padded VAD regions. Russian, English
//! and automatic selection are accepted; the model has no language-forcing or
//! language-detection head.

mod ffi;
mod metadata;
mod model;
mod segment;
mod tokenizer;

pub use ggml_rs_sys as sys;
pub use metadata::ModelInfo;
pub use model::{LongFormTranscription, Model, Token, Transcription};
pub use tokenizer::Tokenizer;

pub const SAMPLE_RATE: usize = 16_000;
/// One encoder frame is 40 ms of 16 kHz audio.
pub const FRAME_SAMPLES: usize = 640;
pub const MAX_CHUNK_SAMPLES: usize = 25 * SAMPLE_RATE;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("model path is not valid UTF-8 or contains an interior NUL")]
    InvalidPath,
    #[error("failed to load GigaAM GGUF: {0}")]
    Load(String),
    #[error("missing GGUF metadata key: {0}")]
    MissingMetadata(&'static str),
    #[error("invalid GGUF metadata {key}: {message}")]
    InvalidMetadata { key: &'static str, message: String },
    #[error("unsupported transcription language {0:?}; expected ru, en, or auto")]
    UnsupportedLanguage(String),
    #[error("invalid audio: {0}")]
    InvalidAudio(String),
    #[error("GGML backend failed: {0}")]
    Backend(String),
    #[error("GigaAM native engine failed: {0}")]
    Internal(String),
    #[error("VAD failed: {0}")]
    Vad(#[from] vad_rs::Error),
    #[error("transcription aborted")]
    Aborted,
}

pub type Result<T> = std::result::Result<T, Error>;
