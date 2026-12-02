use crate::metadata::{invalid, Gguf};
use crate::Result;

#[derive(Debug, Clone)]
pub struct Tokenizer {
    tokens: Vec<String>,
    types: Vec<i32>,
    blank_id: u32,
    unknown_id: u32,
}

impl Tokenizer {
    pub(crate) fn load(metadata: &Gguf) -> Result<Self> {
        let kind = metadata.string("tokenizer.ggml.model")?;
        if kind != "bpe" {
            return Err(invalid(
                "tokenizer.ggml.model",
                "expected the validated SentencePiece BPE tokenizer",
            ));
        }
        let tokens = metadata.strings("tokenizer.ggml.tokens")?;
        let types = metadata.ints("tokenizer.ggml.token_type")?;
        let blank_id = metadata.uint("tokenizer.ggml.blank_token_id")?;
        let unknown_id = metadata.uint("tokenizer.ggml.unknown_token_id")?;
        let vocabulary = metadata.uint("stt.gigaam.predictor.vocab")?;
        if tokens.len() != 1025 || vocabulary != 1025 || blank_id != 1024 || unknown_id >= 1024 {
            return Err(invalid(
                "tokenizer.ggml.tokens",
                "expected 1024 SentencePiece pieces plus the RNN-T blank",
            ));
        }
        if types.len() != tokens.len() || types.iter().any(|kind| !(1..=6).contains(kind)) || types[blank_id as usize] != 3 {
            return Err(invalid(
                "tokenizer.ggml.token_type",
                "invalid token types or blank token classification",
            ));
        }
        Ok(Self {
            tokens,
            types,
            blank_id,
            unknown_id,
        })
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    pub fn blank_id(&self) -> u32 {
        self.blank_id
    }

    pub fn unknown_id(&self) -> u32 {
        self.unknown_id
    }

    pub fn piece(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(String::as_str)
    }

    /// Decode SentencePiece pieces, including UTF-8 byte fallback. Preserve
    /// leading word-boundary spaces for callers assembling timestamped words.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::with_capacity(ids.len().saturating_mul(4));
        for &id in ids {
            if id == self.blank_id || matches!(self.types.get(id as usize), Some(3 | 5)) {
                continue;
            }
            let Some(piece) = self.piece(id) else { continue };
            if let Some(byte) = byte_fallback(piece) {
                bytes.push(byte);
            } else {
                bytes.extend_from_slice(piece.replace('▁', " ").as_bytes());
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn decode_clean(&self, ids: &[u32]) -> String {
        self.decode(ids).trim().to_owned()
    }
}

fn byte_fallback(piece: &str) -> Option<u8> {
    let hex = piece.strip_prefix("<0x")?.strip_suffix('>')?;
    (hex.len() == 2).then(|| u8::from_str_radix(hex, 16).ok()).flatten()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_russian_punctuation_and_reassembles_utf8_fallback() {
        let tokenizer = Tokenizer {
            tokens: ["▁Привет", ",", "▁мир", "!", "<0xE2>", "<0x82>", "<0xAC>", "<blank>"]
                .map(str::to_owned)
                .to_vec(),
            types: vec![1, 1, 1, 1, 6, 6, 6, 3],
            blank_id: 7,
            unknown_id: 0,
        };
        assert_eq!(tokenizer.decode(&[0, 1, 2, 3, 7]), " Привет, мир!");
        assert_eq!(tokenizer.decode_clean(&[0, 1, 2, 3]), "Привет, мир!");
        assert_eq!(tokenizer.decode(&[4, 5, 6]), "€");
    }

    #[test]
    fn skips_control_pieces_but_keeps_literal_user_symbols() {
        let tokenizer = Tokenizer {
            tokens: ["<s>", "</s>", "<literal>", "<blank>"].map(str::to_owned).to_vec(),
            types: vec![3, 3, 4, 3],
            blank_id: 3,
            unknown_id: 0,
        };
        assert_eq!(tokenizer.decode(&[0, 2, 1, 3, 999]), "<literal>");
    }
}
