//! The autoregressive loop (From Tin to Tokens, ch. 23), shared by the CLI,
//! the benchmark and the HTTP server.
//!
//!   prefill:  run the whole prompt once, filling the KV cache
//!   repeat:   sample a token → check stop conditions → run just that token
//!
//! Stop conditions: a stop token id (EOS), a stop string (text-level, via
//! `StreamDecoder`), `max_tokens`, the model's context length, or the caller
//! asking to cancel (e.g. the HTTP client disconnected).

use crate::detok::{Step, StreamDecoder};
use crate::model::{KvCache, Model};
use crate::sampler::{Sampler, SamplerConfig};
use anyhow::{Result, anyhow};
use std::time::Instant;
use tokenizers::Tokenizer;

pub struct GenParams {
    pub max_tokens: usize,
    pub sampler: SamplerConfig,
    /// Text-level stop sequences; the matched text is not returned.
    pub stop: Vec<String>,
    /// Token ids that end generation (normally EOS).
    pub stop_ids: Vec<u32>,
    /// false = recompute the whole sequence every step (stage 1 behaviour),
    /// kept so the benchmark can measure what the cache buys.
    pub use_cache: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Finish {
    /// EOS token or stop string.
    Stop,
    /// Hit max_tokens or the context limit.
    Length,
    /// The caller's callback returned false.
    Cancelled,
}

impl Finish {
    pub fn as_openai(&self) -> &'static str {
        match self {
            Finish::Stop | Finish::Cancelled => "stop",
            Finish::Length => "length",
        }
    }
}

pub struct GenOutput {
    pub token_ids: Vec<u32>,
    pub prompt_tokens: usize,
    pub finish: Finish,
    /// Time for the prompt forward pass (time to first token, minus sampling).
    pub prefill_secs: f64,
    /// Wall time of each decode forward pass, one per generated token after
    /// the first.
    pub step_secs: Vec<f64>,
}

pub fn encode(tokenizer: &Tokenizer, text: &str) -> Result<Vec<u32>> {
    // add_special_tokens = false: Maincoder has no BOS token (bos_token_id is
    // null and add_bos_token is false), so the prompt is encoded as-is.
    let enc = tokenizer.encode(text, false).map_err(|e| anyhow!("tokenising: {e}"))?;
    Ok(enc.get_ids().to_vec())
}

/// Generate from `prompt_ids`. `on_text` receives each newly released piece of
/// text and returns false to cancel.
pub fn generate(
    model: &Model,
    tokenizer: &Tokenizer,
    prompt_ids: &[u32],
    params: GenParams,
    mut on_text: impl FnMut(&str) -> bool,
) -> Result<GenOutput> {
    let max_ctx = model.cfg.max_position_embeddings;
    anyhow::ensure!(!prompt_ids.is_empty(), "empty prompt");
    anyhow::ensure!(prompt_ids.len() < max_ctx, "prompt of {} tokens exceeds the {max_ctx}-token context", prompt_ids.len());

    let mut sampler = Sampler::new(params.sampler);
    let mut decoder = StreamDecoder::new(tokenizer, params.stop);
    let mut cache = KvCache::new(&model.cfg);
    let mut tokens = prompt_ids.to_vec();
    let mut step_secs = Vec::new();

    let t0 = Instant::now();
    let mut logits = model.forward(prompt_ids, &mut cache, false)?;
    let prefill_secs = t0.elapsed().as_secs_f64();

    let mut finish = Finish::Length;
    let mut stopped_by_string = false;
    for i in 0..params.max_tokens {
        let next = sampler.sample(&logits);
        if params.stop_ids.contains(&next) {
            finish = Finish::Stop;
            break;
        }
        tokens.push(next);

        match decoder.push(next)? {
            Step::Text(piece) => {
                if !piece.is_empty() && !on_text(&piece) {
                    finish = Finish::Cancelled;
                    break;
                }
            }
            Step::Stopped(piece) => {
                if !piece.is_empty() {
                    on_text(&piece);
                }
                finish = Finish::Stop;
                stopped_by_string = true;
                break;
            }
        }

        // Don't run a forward pass whose logits we would never use.
        if i + 1 == params.max_tokens || tokens.len() >= max_ctx {
            break;
        }

        let t = Instant::now();
        logits = if params.use_cache {
            // Only the new token goes through the model; the past is cached.
            model.forward(&[next], &mut cache, false)?
        } else {
            // No cache: throw it away and recompute everything.
            cache.clear();
            model.forward(&tokens, &mut cache, false)?
        };
        step_secs.push(t.elapsed().as_secs_f64());
    }

    if !stopped_by_string && finish != Finish::Cancelled {
        let rest = decoder.flush()?;
        if !rest.is_empty() {
            on_text(&rest);
        }
    }

    Ok(GenOutput {
        token_ids: tokens[prompt_ids.len()..].to_vec(),
        prompt_tokens: prompt_ids.len(),
        finish,
        prefill_secs,
        step_secs,
    })
}
