//! Streaming detokenisation with stop strings (From Tin to Tokens, ch. 20).
//!
//! Two problems make "decode each token and print it" wrong:
//! 1. A token can be half of a multi-byte UTF-8 character. Decoding it alone
//!    gives the replacement character U+FFFD.
//! 2. Stop strings are text, but generation is tokens. A stop string like
//!    "\ndef" can arrive split across tokens ("\n" then "def"), so text that
//!    *might* be the start of a stop string must be held back until we know.
//!
//! `StreamDecoder` keeps all generated token ids, decodes them to text, and
//! only releases text that is valid UTF-8 and cannot be part of a stop string.
//! Re-decoding the whole completion each step is O(n²) in tokens, which is
//! cheap at our lengths (≤ 2,048).

use anyhow::{Result, anyhow};
use tokenizers::Tokenizer;

pub struct StreamDecoder<'t> {
    tokenizer: &'t Tokenizer,
    stop: Vec<String>,
    ids: Vec<u32>,
    /// Bytes of decoded text already handed to the caller.
    emitted: usize,
}

pub enum Step {
    /// New text that is safe to show (may be empty).
    Text(String),
    /// A stop string appeared. Contains the final text before it; generation
    /// must end and the stop string itself is not returned (OpenAI semantics).
    Stopped(String),
}

impl<'t> StreamDecoder<'t> {
    pub fn new(tokenizer: &'t Tokenizer, stop: Vec<String>) -> Self {
        let stop = stop.into_iter().filter(|s| !s.is_empty()).collect();
        Self { tokenizer, stop, ids: Vec::new(), emitted: 0 }
    }

    pub fn push(&mut self, id: u32) -> Result<Step> {
        self.ids.push(id);
        let text = self.decode()?;
        // Byte-level BPE decoding is prefix-stable except inside an incomplete
        // character, which we never emit. Guard anyway rather than panic.
        if !text.is_char_boundary(self.emitted) {
            return Ok(Step::Text(String::new()));
        }

        // A stop string anywhere in the not-yet-emitted region ends generation.
        // Any possible start of a stop string was held back (see below), so a
        // match always begins at or after `emitted`.
        if let Some(cut) = self.first_stop(&text) {
            let out = text[self.emitted..cut].to_string();
            self.emitted = cut;
            return Ok(Step::Stopped(out));
        }

        // Hold back an incomplete UTF-8 character at the end.
        let safe_end = text.trim_end_matches('\u{FFFD}').len();
        // Hold back the longest tail that is a prefix of some stop string.
        let safe_end = safe_end.min(text.len() - self.longest_stop_prefix_suffix(&text));
        if safe_end <= self.emitted {
            return Ok(Step::Text(String::new()));
        }
        let out = text[self.emitted..safe_end].to_string();
        self.emitted = safe_end;
        Ok(Step::Text(out))
    }

    /// Everything not yet emitted. Call at the end of generation (max tokens
    /// or EOS), where held-back text is now known not to be a stop string.
    pub fn flush(&mut self) -> Result<String> {
        let text = self.decode()?;
        let out = text.get(self.emitted..).unwrap_or("").to_string();
        self.emitted = text.len();
        Ok(out)
    }

    fn decode(&self) -> Result<String> {
        self.tokenizer.decode(&self.ids, false).map_err(|e| anyhow!("decoding: {e}"))
    }

    fn first_stop(&self, text: &str) -> Option<usize> {
        self.stop
            .iter()
            .filter_map(|s| text[self.emitted..].find(s.as_str()).map(|i| self.emitted + i))
            .min()
    }

    /// Length in bytes of the longest suffix of `text` (past `emitted`) that is
    /// a proper prefix of a stop string.
    fn longest_stop_prefix_suffix(&self, text: &str) -> usize {
        let tail = &text[self.emitted..];
        let mut best = 0;
        for s in &self.stop {
            for (len, _) in s.char_indices().skip(1) {
                // `len` runs over char boundaries of s: prefixes of length
                // 1 char .. len-1 chars.
                if len > best && tail.ends_with(&s[..len]) {
                    best = len;
                }
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tokenizer() -> Option<Tokenizer> {
        Tokenizer::from_file("models/Maincoder-1B/tokenizer.json").ok()
    }

    fn run(tok: &Tokenizer, text: &str, stop: &[&str]) -> (String, bool) {
        let ids = tok.encode(text, false).unwrap().get_ids().to_vec();
        let mut d = StreamDecoder::new(tok, stop.iter().map(|s| s.to_string()).collect());
        let mut out = String::new();
        for id in ids {
            match d.push(id).unwrap() {
                Step::Text(t) => out += &t,
                Step::Stopped(t) => return (out + &t, true),
            }
        }
        (out + &d.flush().unwrap(), false)
    }

    #[test]
    fn stops_on_stop_string_split_across_tokens() {
        let Some(tok) = tokenizer() else { return };
        let (out, stopped) = run(&tok, "    return a + b\n\ndef main():\n    pass", &["\ndef", "\nclass"]);
        assert!(stopped);
        assert_eq!(out, "    return a + b\n");
    }

    #[test]
    fn round_trips_text_without_stops_including_multibyte() {
        let Some(tok) = tokenizer() else { return };
        let text = "print('héllo wörld 你好 🚀')\n";
        let (out, stopped) = run(&tok, text, &["\ndef"]);
        assert!(!stopped);
        assert_eq!(out, text);
    }

    #[test]
    fn held_back_prefix_is_released_at_flush() {
        let Some(tok) = tokenizer() else { return };
        // Ends with "\nde", a prefix of "\ndef", which must come out at flush.
        let (out, stopped) = run(&tok, "x = 1\nde", &["\ndef"]);
        assert!(!stopped);
        assert_eq!(out, "x = 1\nde");
    }
}
