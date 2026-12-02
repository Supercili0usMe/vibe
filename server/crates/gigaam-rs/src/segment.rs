use vad_rs::SpeechSegment;

use crate::{Token, Tokenizer, Transcription, MAX_CHUNK_SAMPLES, SAMPLE_RATE};

const OVERLAP_SAMPLES: usize = SAMPLE_RATE / 2;

/// Even callers using VAD's 30-second default cannot pass an oversized graph
/// to the native engine. Preserve the tail and half a second of boundary audio.
pub(crate) fn bounded_ranges(ranges: &[SpeechSegment], sample_count: usize) -> Vec<SpeechSegment> {
    let mut result = Vec::new();
    for range in ranges {
        let end = range.end_sample.min(sample_count);
        let mut start = range.start_sample.min(end);
        while start < end {
            let chunk_end = start.saturating_add(MAX_CHUNK_SAMPLES).min(end);
            result.push(SpeechSegment {
                start_sample: start,
                end_sample: chunk_end,
            });
            if chunk_end == end {
                break;
            }
            start = chunk_end - OVERLAP_SAMPLES;
        }
    }
    result
}

pub(crate) fn offset_and_deduplicate(tokens: &mut Vec<Token>, frame_offset: usize, previous_frame: Option<usize>) {
    for token in tokens.iter_mut() {
        token.frame = token.frame.saturating_add(frame_offset);
    }
    // RNN-T may emit several pieces at one frame. Filter against the previous
    // chunk's last frame, not against each preceding token in this same chunk.
    if let Some(previous) = previous_frame {
        tokens.retain(|token| token.frame > previous);
    }
}

pub(crate) fn split_sentences(tokens: Vec<Token>, tokenizer: &Tokenizer) -> Vec<Transcription> {
    split_with(tokens, |slice| {
        tokenizer.decode_clean(&slice.iter().map(|token| token.id).collect::<Vec<_>>())
    })
}

fn split_with(tokens: Vec<Token>, decode: impl Fn(&[Token]) -> String) -> Vec<Transcription> {
    let mut result = Vec::new();
    let mut start = 0;
    for end in 1..=tokens.len() {
        let text = decode(&tokens[start..end]);
        if matches!(text.trim_end().chars().last(), Some('.' | '?' | '!')) {
            result.push(Transcription {
                text,
                tokens: tokens[start..end].to_vec(),
            });
            start = end;
        }
    }
    if start < tokens.len() {
        let text = decode(&tokens[start..]);
        if !text.is_empty() {
            result.push(Transcription {
                text,
                tokens: tokens[start..].to_vec(),
            });
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_oversized_vad_regions_without_losing_the_tail() {
        let start = 1234;
        let end = start + 61 * SAMPLE_RATE;
        let result = bounded_ranges(
            &[SpeechSegment {
                start_sample: start,
                end_sample: end,
            }],
            end,
        );
        assert_eq!(result[0].start_sample, start);
        assert_eq!(result.last().unwrap().end_sample, end);
        assert!(result
            .iter()
            .all(|range| range.end_sample - range.start_sample <= MAX_CHUNK_SAMPLES));
        for pair in result.windows(2) {
            assert_eq!(pair[0].end_sample - pair[1].start_sample, OVERLAP_SAMPLES);
        }
    }

    #[test]
    fn keeps_same_frame_pieces_but_discards_the_prior_chunks_overlap() {
        let mut tokens = vec![
            Token { id: 1, frame: 0 },
            Token { id: 2, frame: 2 },
            Token { id: 3, frame: 2 },
        ];
        offset_and_deduplicate(&mut tokens, 10, Some(11));
        assert_eq!(tokens, [Token { id: 2, frame: 12 }, Token { id: 3, frame: 12 }]);
    }

    #[test]
    fn sentence_splitting_preserves_absolute_frames() {
        let pieces = ["Привет", "!", "Продолжение"];
        let tokens = (0..3)
            .map(|id| Token {
                id,
                frame: id as usize + 20,
            })
            .collect();
        let segments = split_with(tokens, |tokens| {
            tokens.iter().map(|token| pieces[token.id as usize]).collect()
        });
        assert_eq!(segments.len(), 2);
        assert_eq!(segments[0].text, "Привет!");
        assert_eq!(segments[1].tokens[0].frame, 22);
    }
}
