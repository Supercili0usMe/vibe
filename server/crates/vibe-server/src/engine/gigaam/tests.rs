use super::*;
use crate::engine::{probe_gguf, Engine, GgufModel};
use whisper_rs::ContextOptions;

enum Value<'a> {
    Text(&'a str),
    Count(u32),
    Flag(bool),
    Texts(&'a [&'a str]),
}

fn metadata_fixture(replace: Option<(&str, Value<'_>)>) -> tempfile::NamedTempFile {
    use Value::*;
    let mut metadata = vec![
        ("general.architecture", Text("gigaam")),
        ("stt.variant", Text("gigaam-v4-e2e-rnnt")),
        ("stt.gigaam.head_kind", Text("rnnt")),
        ("stt.gigaam.encoder.type", Text("zapformer")),
        ("general.languages", Texts(&["ru", "en"])),
        ("stt.capability.lang_detect", Flag(false)),
        ("stt.frontend.sample_rate", Count(16_000)),
        ("stt.frontend.hop_length", Count(160)),
        ("stt.gigaam.encoder.subsampling_factor", Count(4)),
    ];
    if let Some((key, value)) = replace {
        let entry = metadata.iter_mut().find(|(name, _)| *name == key).unwrap();
        entry.1 = value;
    }
    fn string(bytes: &mut Vec<u8>, value: &str) {
        bytes.extend((value.len() as u64).to_le_bytes());
        bytes.extend(value.as_bytes());
    }
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend(0u64.to_le_bytes());
    bytes.extend((metadata.len() as u64).to_le_bytes());
    for (key, value) in metadata {
        string(&mut bytes, key);
        match value {
            Text(value) => {
                bytes.extend(8u32.to_le_bytes());
                string(&mut bytes, value);
            }
            Count(value) => {
                bytes.extend(4u32.to_le_bytes());
                bytes.extend(value.to_le_bytes());
            }
            Flag(value) => {
                bytes.extend(7u32.to_le_bytes());
                bytes.push(u8::from(value));
            }
            Texts(values) => {
                bytes.extend(9u32.to_le_bytes());
                bytes.extend(8u32.to_le_bytes());
                bytes.extend((values.len() as u64).to_le_bytes());
                values.iter().for_each(|value| string(&mut bytes, value));
            }
        }
    }
    let file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(file.path(), bytes).unwrap();
    file
}

#[test]
fn routes_gigaam_from_metadata_without_a_filename_hint_or_weights() {
    let file = metadata_fixture(None);
    let (engine, capabilities) = probe_gguf(file.path().to_str().unwrap()).unwrap();
    assert_eq!(engine, GgufModel::Gigaam);
    assert_eq!(capabilities.engine, "gigaam");
    assert_eq!(capabilities.languages, ["ru", "en"]);
    assert!(capabilities.requires_vad && capabilities.timestamps);
    assert!(!capabilities.language_detection && !capabilities.streaming);
    assert!(!capabilities.translation && !capabilities.text_prompts);
}

#[test]
fn unsupported_gigaam_metadata_does_not_fall_back_to_another_engine_or_the_cpu() {
    for (key, value) in [
        ("stt.variant", Value::Text("gigaam-v3-e2e-rnnt")),
        ("stt.gigaam.head_kind", Value::Text("ctc")),
        ("stt.gigaam.encoder.type", Value::Text("conformer")),
        ("stt.frontend.sample_rate", Value::Count(48_000)),
        ("stt.frontend.sample_rate", Value::Text("16000")),
        ("stt.capability.lang_detect", Value::Count(0)),
        ("stt.gigaam.encoder.subsampling_factor", Value::Count(8)),
        ("general.languages", Value::Texts(&["de"])),
    ] {
        let file = metadata_fixture(Some((key, value)));
        let error = probe_gguf(file.path().to_str().unwrap()).unwrap_err();
        assert!(format!("{error:#}").contains("GigaAM"), "{key}: {error:#}");
        assert_eq!(
            crate::failure::failure_code(&error, true),
            "internal_error",
            "{key}: {error:#}"
        );
    }
}

#[test]
fn a_truncated_gguf_is_an_invalid_model_even_when_gpu_loading_was_requested() {
    let file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(file.path(), b"GGUF\x03\x00\x00\x00").unwrap();
    let error = probe_gguf(file.path().to_str().unwrap()).unwrap_err();
    assert_eq!(crate::failure::failure_code(&error, true), "internal_error");
}

#[test]
fn timestamps_use_gigaam_frames_including_after_a_long_form_offset() {
    let tokens = [
        gigaam_rs::Token { id: 1, frame: 25 },
        gigaam_rs::Token { id: 2, frame: 26 },
        gigaam_rs::Token { id: 3, frame: 90_000 },
    ];
    assert_eq!(
        token_spans(&tokens, 400_000),
        [(1, 100, 104), (2, 104, 108), (3, 360_000, 360_004)]
    );
}

#[test]
fn the_final_partial_frame_ends_at_the_audio_boundary() {
    // 961 samples = 60.0625 ms: frame 1 begins at 40 ms, but its usual
    // 80 ms end must not escape the recording's six centiseconds.
    let audio_end = (961 / (gigaam_rs::SAMPLE_RATE / 100)) as i64;
    assert_eq!(token_spans(&[gigaam_rs::Token { id: 1, frame: 1 }], audio_end), [(1, 4, 6)]);
    assert_eq!(token_spans(&[gigaam_rs::Token { id: 1, frame: 0 }], 2), [(1, 0, 2)]);
}

#[test]
fn vad_regions_fit_the_native_graph_and_keep_speech_padding() {
    let options = vad_options();
    assert_eq!(options.max_chunk_ms, 25_000);
    assert_eq!(options.speech_pad_ms, vad_rs::Options::regions().speech_pad_ms);
    assert!(options.overlap_ms > 0);
}

#[test]
fn thread_options_accept_auto_and_explicit_counts_but_not_negative_values() {
    for threads in [0, 1, 4] {
        assert!(validate_options(&TranscribeOptions {
            threads,
            ..Default::default()
        })
        .is_ok());
    }
    assert!(validate_options(&TranscribeOptions {
        threads: -1,
        ..Default::default()
    })
    .is_err());
}

/// Exercises the actual model loader, GGML runtime, VAD and server callbacks.
/// Set VIBE_TEST_GIGAAM_MODEL, VIBE_TEST_GIGAAM_AUDIO and VIBE_TEST_VAD_MODEL;
/// VIBE_TEST_GIGAAM_LANGUAGE defaults to ru; VIBE_TEST_GIGAAM_EXPECTED
/// optionally checks a known transcript substring.
#[test]
#[ignore = "needs a GigaAM v4 E2E RNN-T GGUF, a speech WAV and the Silero VAD model"]
fn native_gigaam_reaches_the_server_and_emits_the_final_segments() {
    let model_path = std::env::var("VIBE_TEST_GIGAAM_MODEL").expect("set VIBE_TEST_GIGAAM_MODEL");
    let audio_path = std::env::var("VIBE_TEST_GIGAAM_AUDIO").expect("set VIBE_TEST_GIGAAM_AUDIO");
    let vad_path = std::env::var("VIBE_TEST_VAD_MODEL").expect("set VIBE_TEST_VAD_MODEL");
    let samples = crate::audio::read_file_with_options(audio_path, Default::default()).unwrap();
    let mut engine = Engine::load(
        &model_path,
        ContextOptions {
            no_gpu: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(engine.capabilities().engine, "gigaam");
    assert!(!engine.on_gpu());
    let options = TranscribeOptions {
        language: Some(std::env::var("VIBE_TEST_GIGAAM_LANGUAGE").unwrap_or_else(|_| "ru".into())),
        threads: 1,
        vad_model_path: Some(vad_path),
        ..Default::default()
    };
    let mut streamed = Vec::new();
    let mut progress = Vec::new();
    let result = engine
        .transcribe_stream(
            &samples,
            options.clone(),
            StreamCallbacks {
                on_segment: Some(Box::new(|segment| streamed.push(segment))),
                on_progress: Some(Box::new(|percent| progress.push(percent))),
                ..Default::default()
            },
        )
        .unwrap();
    assert!(!result.segments.is_empty(), "the test clip must contain speech");
    assert_eq!(streamed.len(), result.segments.len());
    for (callback, final_segment) in streamed.iter().zip(&result.segments) {
        assert_eq!(callback.text.trim(), final_segment.text.trim());
        assert_eq!((callback.start, callback.end), (final_segment.start, final_segment.end));
        assert!(final_segment.start >= 0 && final_segment.end > final_segment.start);
        let audio_end = (samples.len() / (gigaam_rs::SAMPLE_RATE / 100)) as i64;
        assert!(final_segment.end <= audio_end);
        assert!(final_segment.words.iter().all(|word| word.end <= audio_end));
    }
    assert_eq!(progress.last(), Some(&100));
    assert!(progress.windows(2).all(|pair| pair[0] <= pair[1]));
    if let Ok(expected) = std::env::var("VIBE_TEST_GIGAAM_EXPECTED") {
        assert!(result.text().contains(&expected), "{}", result.text());
    }

    let error = engine
        .transcribe_stream(
            &samples,
            options,
            StreamCallbacks {
                should_abort: Some(Box::new(|| true)),
                ..Default::default()
            },
        )
        .unwrap_err();
    assert!(error
        .chain()
        .any(|cause| matches!(cause.downcast_ref::<gigaam_rs::Error>(), Some(gigaam_rs::Error::Aborted))));
    assert_eq!(crate::failure::failure_code(&error, true), "internal_error");
}
