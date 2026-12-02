use std::path::Path;

use crate::ffi::NativeModel;
use crate::metadata::{path_string, Gguf};
use crate::{Error, ModelInfo, Result, Tokenizer, FRAME_SAMPLES, MAX_CHUNK_SAMPLES};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Token {
    pub id: u32,
    /// Absolute encoder-frame index for long-form output; 40 ms per frame.
    pub frame: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Transcription {
    pub text: String,
    pub tokens: Vec<Token>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct LongFormTranscription {
    pub segments: Vec<Transcription>,
}

impl LongFormTranscription {
    pub fn text(&self) -> String {
        self.segments
            .iter()
            .map(|segment| segment.text.trim())
            .filter(|text| !text.is_empty())
            .collect::<Vec<_>>()
            .join(" ")
    }
}

pub struct Model {
    native: NativeModel,
    info: ModelInfo,
    tokenizer: Tokenizer,
    threads: i32,
}

impl Model {
    /// Inspect a supported model without loading any weights or GPU buffers.
    pub fn metadata(path: impl AsRef<Path>) -> Result<ModelInfo> {
        Gguf::open(&path_string(path.as_ref())?)?.info()
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        Self::load_with(path, true)
    }

    pub fn load_with(path: impl AsRef<Path>, use_gpu: bool) -> Result<Self> {
        let path = path_string(path.as_ref())?;
        let metadata = Gguf::open(&path)?;
        let info = metadata.info()?;
        let tokenizer = Tokenizer::load(&metadata)?;
        drop(metadata);
        let native = NativeModel::load(&path, use_gpu)?;
        Ok(Self {
            native,
            info,
            tokenizer,
            threads: thread_count(0)?,
        })
    }

    pub fn info(&self) -> &ModelInfo {
        &self.info
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    pub fn on_gpu(&self) -> bool {
        self.native.on_gpu()
    }

    /// Zero restores the automatic thread count; one requests a deterministic
    /// CPU reference comparison.
    pub fn set_threads(&mut self, threads: usize) -> Result<()> {
        self.threads = thread_count(threads)?;
        Ok(())
    }

    /// Transcribe a mono, 16 kHz, finite float32 clip of at most 25 seconds.
    /// The language validates the request; it does not force the model's output.
    pub fn transcribe_chunk(&mut self, samples: &[f32], language: &str) -> Result<Transcription> {
        self.transcribe_chunk_with(samples, language, || false)
    }

    /// Cancellation is polled before/after encoder computation and during
    /// decoding. A running GGML encoder graph completes before cancellation.
    pub fn transcribe_chunk_with(
        &mut self,
        samples: &[f32],
        language: &str,
        mut should_abort: impl FnMut() -> bool,
    ) -> Result<Transcription> {
        validate_language(language)?;
        if should_abort() {
            return Err(Error::Aborted);
        }
        validate_audio(samples)?;
        if samples.len() > MAX_CHUNK_SAMPLES {
            return Err(Error::InvalidAudio(
                "a native chunk must not exceed 25 seconds; use VAD transcription for longer audio".into(),
            ));
        }
        // The mel frontend needs one 20 ms window. Shorter clips are a
        // successful empty transcript, rather than a native graph error.
        if samples.len() < 320 {
            return Ok(Transcription::default());
        }
        let tokens = self.native.run(samples, self.threads, &mut should_abort)?;
        if should_abort() {
            return Err(Error::Aborted);
        }
        if tokens.iter().any(|token| token.id as usize >= self.tokenizer.len()) {
            return Err(Error::Internal(
                "native engine returned a token outside the model vocabulary".into(),
            ));
        }
        // Keep the exact decoder emission frames. A final partial frame can
        // extend beyond the clip; presentation layers clamp its end, not the
        // start/frame ID, to the recording duration.
        let ids = tokens.iter().map(|token| token.id).collect::<Vec<_>>();
        Ok(Transcription {
            text: self.tokenizer.decode_clean(&ids),
            tokens,
        })
    }

    pub fn transcribe(&mut self, vad: &mut vad_rs::Vad, samples: &[f32], language: &str) -> Result<LongFormTranscription> {
        self.transcribe_with(vad, samples, language, || false, |_| {}, |_| {})
    }

    pub fn transcribe_with(
        &mut self,
        vad: &mut vad_rs::Vad,
        samples: &[f32],
        language: &str,
        mut should_abort: impl FnMut() -> bool,
        mut on_segment: impl FnMut(&Transcription),
        mut on_progress: impl FnMut(i32),
    ) -> Result<LongFormTranscription> {
        validate_language(language)?;
        if should_abort() {
            return Err(Error::Aborted);
        }
        validate_audio(samples)?;
        on_progress(0);
        // Vad itself has no cancellation API. Poll on both sides, before any
        // native ASR work or segment callback can be issued for a cancelled job.
        let ranges = vad.segments(samples)?;
        if should_abort() {
            return Err(Error::Aborted);
        }
        let ranges = crate::segment::bounded_ranges(&ranges, samples.len());
        let total = ranges
            .iter()
            .map(|range| range.end_sample - range.start_sample)
            .sum::<usize>()
            .max(1);
        let mut processed = 0usize;
        let mut previous_frame = None;
        let mut result = LongFormTranscription::default();
        for range in ranges {
            let mut chunk =
                self.transcribe_chunk_with(&samples[range.start_sample..range.end_sample], language, &mut should_abort)?;
            crate::segment::offset_and_deduplicate(&mut chunk.tokens, range.start_sample / FRAME_SAMPLES, previous_frame);
            previous_frame = chunk.tokens.last().map(|token| token.frame).or(previous_frame);
            for segment in crate::segment::split_sentences(chunk.tokens, &self.tokenizer) {
                if should_abort() {
                    return Err(Error::Aborted);
                }
                on_segment(&segment);
                result.segments.push(segment);
            }
            processed = processed.saturating_add(range.end_sample - range.start_sample);
            on_progress(((processed.saturating_mul(100) / total).min(100)) as i32);
        }
        if should_abort() {
            return Err(Error::Aborted);
        }
        on_progress(100);
        Ok(result)
    }
}

fn thread_count(requested: usize) -> Result<i32> {
    let count = if requested == 0 {
        std::thread::available_parallelism().map_or(1, |count| count.get().min(8))
    } else {
        requested
    };
    i32::try_from(count).map_err(|_| Error::InvalidMetadata {
        key: "threads",
        message: "expected zero (automatic) or a positive i32 thread count".into(),
    })
}

fn validate_language(language: &str) -> Result<()> {
    if matches!(language, "ru" | "en" | "auto") {
        Ok(())
    } else {
        Err(Error::UnsupportedLanguage(language.to_owned()))
    }
}

fn validate_audio(samples: &[f32]) -> Result<()> {
    if samples.iter().all(|sample| sample.is_finite()) {
        Ok(())
    } else {
        Err(Error::InvalidAudio("samples contain NaN or infinity".into()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_threads_restores_auto_and_explicit_counts_are_checked() {
        assert!((1..=8).contains(&thread_count(0).unwrap()));
        assert_eq!(thread_count(1).unwrap(), 1);
        assert_eq!(thread_count(4).unwrap(), 4);
        assert!(thread_count(i32::MAX as usize + 1).is_err());
    }

    #[test]
    fn rejects_languages_the_engine_cannot_select() {
        for language in ["ru", "en", "auto"] {
            assert!(validate_language(language).is_ok());
        }
        for language in ["", "de", "ru-RU"] {
            assert!(matches!(validate_language(language), Err(Error::UnsupportedLanguage(_))));
        }
    }

    #[test]
    fn rejects_nonfinite_pcm_before_native_or_vad_execution() {
        assert!(validate_audio(&[0.0, -0.5, 1.0]).is_ok());
        assert!(validate_audio(&[f32::NAN]).is_err());
        assert!(validate_audio(&[f32::INFINITY]).is_err());
    }

    #[test]
    fn joins_sentence_and_chunk_boundaries_without_erasing_punctuation() {
        let result = LongFormTranscription {
            segments: [" Привет! ", " ", "Вторая часть", "закончена."]
                .map(|text| Transcription {
                    text: text.to_owned(),
                    tokens: Vec::new(),
                })
                .to_vec(),
        };
        assert_eq!(result.text(), "Привет! Вторая часть закончена.");
    }
}
