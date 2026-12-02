//! Explicit real-model smoke test. Missing assets are errors, never skipped.
use std::path::PathBuf;
use std::time::Instant;

use gigaam_rs::Model;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let usage = "usage: transcribe <model.gguf> <audio.wav> [--cpu] [--threads N] [--language ru|en|auto] [--expect TEXT] [--vad <vad-model>] [--tokens]";
    let model_path = args.next().ok_or(usage)?;
    let audio_path = args.next().ok_or(usage)?;
    let mut use_gpu = true;
    let mut threads = None;
    let mut language = "auto".to_owned();
    let mut expected = None;
    let mut vad_path = None;
    let mut print_tokens = false;
    while let Some(argument) = args.next() {
        match argument.as_str() {
            "--cpu" => use_gpu = false,
            "--threads" => threads = Some(args.next().ok_or("missing thread count")?.parse::<usize>()?),
            "--language" => language = args.next().ok_or("missing language")?,
            "--expect" => expected = Some(args.next().ok_or("missing expected transcript")?),
            "--vad" => vad_path = Some(PathBuf::from(args.next().ok_or("missing VAD model")?)),
            "--tokens" => print_tokens = true,
            _ => return Err(format!("unknown argument {argument:?}; {usage}").into()),
        }
    }
    let mut reader = hound::WavReader::open(audio_path)?;
    let format = reader.spec();
    if format.sample_rate != 16_000 || format.channels != 1 {
        return Err("audio must be 16 kHz mono".into());
    }
    let samples = match (format.sample_format, format.bits_per_sample) {
        (hound::SampleFormat::Int, 16) => reader
            .samples::<i16>()
            .map(|sample| sample.map(|value| value as f32 / 32768.0))
            .collect::<Result<Vec<_>, _>>()?,
        (hound::SampleFormat::Float, 32) => reader.samples::<f32>().collect::<Result<Vec<_>, _>>()?,
        _ => return Err("audio must contain PCM16 or float32 samples".into()),
    };
    let mut model = Model::load_with(model_path, use_gpu)?;
    if let Some(threads) = threads {
        model.set_threads(threads)?;
    }
    let started = Instant::now();
    let text = if let Some(path) = vad_path {
        let mut vad = vad_rs::Vad::new(
            path,
            vad_rs::Options {
                max_chunk_ms: 25_000,
                ..vad_rs::Options::regions()
            },
        )?;
        let result = model.transcribe(&mut vad, &samples, &language)?;
        assert_bounded_frames(result.segments.iter().flat_map(|segment| &segment.tokens), samples.len());
        if print_tokens {
            write_tokens(result.segments.iter().flat_map(|segment| &segment.tokens));
        }
        result.text()
    } else {
        let result = model.transcribe_chunk(&samples, &language)?;
        assert_bounded_frames(result.tokens.iter(), samples.len());
        if print_tokens {
            write_tokens(result.tokens.iter());
        }
        result.text
    };
    eprintln!(
        "variant={} backend={} elapsed={:.3}s",
        model.info().variant,
        if model.on_gpu() { "gpu" } else { "cpu" },
        started.elapsed().as_secs_f64()
    );
    println!("{text}");
    if let Some(expected) = expected {
        if text != expected {
            return Err(format!("transcript mismatch: expected {expected:?}, got {text:?}").into());
        }
    }
    if !matches!(
        model.transcribe_chunk_with(&samples[..samples.len().min(16_000)], &language, || true),
        Err(gigaam_rs::Error::Aborted)
    ) {
        return Err("cancellation smoke test failed".into());
    }
    Ok(())
}

fn write_tokens<'a>(tokens: impl Iterator<Item = &'a gigaam_rs::Token>) {
    let (ids, frames): (Vec<_>, Vec<_>) = tokens.map(|token| (token.id, token.frame)).unzip();
    eprintln!("{{\"token_ids\": {ids:?}, \"token_frames\": {frames:?}}}");
}

fn assert_bounded_frames<'a>(tokens: impl Iterator<Item = &'a gigaam_rs::Token>, samples: usize) {
    let mut previous = 0;
    for token in tokens {
        assert!(token.frame >= previous, "token timestamps must be monotonic");
        assert!(
            token.frame * gigaam_rs::FRAME_SAMPLES < samples,
            "token starts beyond the recording"
        );
        previous = token.frame;
    }
}
