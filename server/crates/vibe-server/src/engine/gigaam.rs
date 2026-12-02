//! GigaAM's native, offline RNN-T engine and the server's common segment format.

use anyhow::{bail, Context as _};
use whisper_rs::{Segment, StreamCallbacks, TranscribeOptions, TranscribeResult};

use super::{frame_spans, gguf_capabilities, piece_words, EngineCapabilities};

const FRAME_SECONDS: f32 = gigaam_rs::FRAME_SAMPLES as f32 / gigaam_rs::SAMPLE_RATE as f32;

pub(super) fn metadata(path: &str) -> anyhow::Result<EngineCapabilities> {
    let info = gigaam_rs::Model::metadata(path).context("unsupported GigaAM model")?;
    if info.head_kind != "rnnt" {
        bail!("unsupported GigaAM head {:?}; expected rnnt", info.head_kind);
    }
    Ok(gguf_capabilities("gigaam", info.languages, info.language_detection))
}

fn vad_options() -> vad_rs::Options {
    vad_rs::Options {
        // The native graph accepts at most 25 seconds at once. Keep the
        // usual padded, overlapping speech regions within that limit.
        max_chunk_ms: (gigaam_rs::MAX_CHUNK_SAMPLES * 1000 / gigaam_rs::SAMPLE_RATE) as u32,
        ..vad_rs::Options::regions()
    }
}

pub(super) fn transcribe(
    model: &mut gigaam_rs::Model,
    cached_vad: &mut Option<(String, vad_rs::Vad)>,
    samples: &[f32],
    options: TranscribeOptions,
    callbacks: StreamCallbacks<'_>,
) -> anyhow::Result<TranscribeResult> {
    validate_options(&options)?;
    model.set_threads(options.threads as usize)?;
    let language = if options.detect_language {
        "auto"
    } else {
        options.language.as_deref().unwrap_or("auto")
    };
    let vad_path = options
        .vad_model_path
        .as_deref()
        .context("vad_model_path is required for GigaAM")?;
    if cached_vad.as_ref().is_none_or(|(path, _)| path != vad_path) {
        *cached_vad = Some((vad_path.to_owned(), vad_rs::Vad::new(vad_path, vad_options())?));
    }
    let vad = &mut cached_vad.as_mut().expect("VAD initialized").1;
    let StreamCallbacks {
        mut on_progress,
        mut on_segment,
        mut should_abort,
    } = callbacks;
    // The native model is mutably borrowed during inference. A tokenizer
    // snapshot lets the callback produce the same words as the final result.
    let tokenizer = model.tokenizer().clone();
    let audio_end = (samples.len() / (gigaam_rs::SAMPLE_RATE / 100)) as i64;
    let result = model
        .transcribe_with(
            vad,
            samples,
            language,
            || should_abort.as_mut().is_some_and(|callback| callback()),
            |transcription| {
                if let (Some(callback), Some(segment)) = (on_segment.as_mut(), segment(transcription, &tokenizer, audio_end)) {
                    callback(segment);
                }
            },
            |progress| {
                if let Some(callback) = on_progress.as_mut() {
                    callback(progress);
                }
            },
        )
        .context("GigaAM inference failed")?;
    Ok(TranscribeResult {
        segments: result
            .segments
            .iter()
            .filter_map(|item| segment(item, &tokenizer, audio_end))
            .collect(),
    })
}

fn validate_options(options: &TranscribeOptions) -> anyhow::Result<()> {
    if options.translate {
        bail!("GigaAM does not support translation");
    }
    if options.prompt.is_some() {
        bail!("GigaAM does not support text prompts");
    }
    if options.threads < 0 {
        bail!("GigaAM thread count must be zero (automatic) or positive");
    }
    Ok(())
}

fn token_spans(tokens: &[gigaam_rs::Token], audio_end: i64) -> Vec<(u32, i64, i64)> {
    // RNN-T supplies emission frames, not forced-alignment durations. A token
    // covers its 40 ms frame, matching the native decoder's timestamp units.
    frame_spans(tokens.iter().map(|token| (token.id, token.frame, 1)), FRAME_SECONDS)
        .into_iter()
        .map(|(id, start, end)| (id, start, end.min(audio_end)))
        .collect()
}

fn segment(transcription: &gigaam_rs::Transcription, tokenizer: &gigaam_rs::Tokenizer, audio_end: i64) -> Option<Segment> {
    let tokens = token_spans(&transcription.tokens, audio_end);
    (!transcription.text.is_empty()).then(|| Segment {
        start: tokens.first().map_or(0, |token| token.1),
        end: tokens.last().map_or(0, |token| token.2),
        text: transcription.text.clone(),
        no_speech_prob: 0.0,
        words: piece_words(&tokens, |id| tokenizer.piece(id), |ids| tokenizer.decode(ids)),
    })
}

#[cfg(test)]
mod tests;
