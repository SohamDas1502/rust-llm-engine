//! Benchmarks, following From Tin to Tokens ch. 37:
//! - warm up before measuring (first runs fault the mmapped weights in from
//!   disk and spin up the thread pool)
//! - fix the output length (EOS is ignored) so runs are comparable
//! - report medians and spread, not the best run
//! - measure the machine's memory bandwidth so decode speed can be placed
//!   against its ceiling: every decode step must read all ~2 GB of weights.

use crate::engine::{self, GenParams};
use crate::model::Model;
use crate::sampler::SamplerConfig;
use anyhow::Result;
use rayon::prelude::*;
use serde_json::json;
use std::time::Instant;
use tokenizers::Tokenizer;

pub struct BenchArgs {
    pub prompt: String,
    pub gen_tokens: usize,
    pub repeats: usize,
    pub use_cache: bool,
}

pub fn run(model: &Model, tokenizer: &Tokenizer, a: &BenchArgs) -> Result<serde_json::Value> {
    let ids = engine::encode(tokenizer, &a.prompt)?;
    let params = |max_tokens| GenParams {
        max_tokens,
        sampler: SamplerConfig { temperature: 0.0, top_p: 1.0, seed: 0 },
        stop: vec![],
        stop_ids: vec![], // never stop early: fixed output length
        use_cache: a.use_cache,
    };

    eprintln!("warm-up...");
    engine::generate(model, tokenizer, &ids, params(4), |_| true)?;

    let mut prefill = Vec::new();
    let mut steps = Vec::new();
    let mut totals = Vec::new();
    for r in 0..a.repeats {
        let t = Instant::now();
        let out = engine::generate(model, tokenizer, &ids, params(a.gen_tokens), |_| true)?;
        let total = t.elapsed().as_secs_f64();
        eprintln!(
            "run {}: prefill {:.3}s, {} decode steps, median step {:.1} ms, total {:.2}s",
            r + 1,
            out.prefill_secs,
            out.step_secs.len(),
            1e3 * median(&out.step_secs),
            total
        );
        prefill.push(out.prefill_secs);
        steps.extend(out.step_secs);
        totals.push(total);
    }

    let n_prompt = ids.len() as f64;
    let step_med = median(&steps);
    Ok(json!({
        "prompt_tokens": ids.len(),
        "gen_tokens": a.gen_tokens,
        "repeats": a.repeats,
        "kv_cache": a.use_cache,
        "threads": rayon::current_num_threads(),
        "prefill_secs_median": median(&prefill),
        "prefill_tok_per_s_median": n_prompt / median(&prefill),
        "decode_step_ms": {
            "p10": 1e3 * percentile(&steps, 10.0),
            "p50": 1e3 * step_med,
            "p90": 1e3 * percentile(&steps, 90.0),
            "max": 1e3 * percentile(&steps, 100.0),
        },
        "decode_tok_per_s_median": 1.0 / step_med,
        // End-to-end: everything after the prompt is submitted, divided into
        // generated tokens.
        "end_to_end_tok_per_s_median": a.gen_tokens as f64 / median(&totals),
    }))
}

/// Sustained read bandwidth: sum a 1 GiB buffer with all threads, the same
/// access pattern a decode step uses on the weights.
pub fn memory_bandwidth(repeats: usize) -> serde_json::Value {
    const BYTES: usize = 1 << 30;
    let buf = vec![1.0f32; BYTES / 4];
    let mut multi = Vec::new();
    let mut single = Vec::new();
    for _ in 0..repeats {
        let t = Instant::now();
        let s: f32 = buf.par_chunks(1 << 16).map(sum8).sum();
        multi.push(BYTES as f64 / t.elapsed().as_secs_f64() / 1e9);
        std::hint::black_box(s);

        let t = Instant::now();
        let s: f32 = buf.chunks(1 << 16).map(sum8).sum();
        single.push(BYTES as f64 / t.elapsed().as_secs_f64() / 1e9);
        std::hint::black_box(s);
    }
    json!({
        "buffer_bytes": BYTES,
        "repeats": repeats,
        "threads": rayon::current_num_threads(),
        "read_gb_per_s_all_threads_median": median(&multi),
        "read_gb_per_s_one_thread_median": median(&single),
    })
}

/// Sum with 8 independent accumulators so the loop vectorises and is limited
/// by memory, not by the latency of one long chain of float adds (the same
/// reason `ops::dot` keeps 8 partial sums).
fn sum8(c: &[f32]) -> f32 {
    let mut acc = [0.0f32; 8];
    for chunk in c.chunks_exact(8) {
        for i in 0..8 {
            acc[i] += chunk[i];
        }
    }
    acc.iter().sum()
}

pub fn median(xs: &[f64]) -> f64 {
    percentile(xs, 50.0)
}

/// Nearest-rank percentile.
pub fn percentile(xs: &[f64], p: f64) -> f64 {
    if xs.is_empty() {
        return f64::NAN;
    }
    let mut v = xs.to_vec();
    v.sort_by(f64::total_cmp);
    let rank = ((p / 100.0) * v.len() as f64).ceil().max(1.0) as usize;
    v[rank.min(v.len()) - 1]
}
