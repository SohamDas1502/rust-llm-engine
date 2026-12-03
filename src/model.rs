//! The Maincoder-1B forward pass.
//!
//! Structure (checked against Maincode's `modelling_maincoder.py` on the Hub):
//!
//!   h = embed(tokens)
//!   for each of 32 layers:
//!       a = RMSNorm(h)
//!       q, k, v = a·Wqᵀ, a·Wkᵀ, a·Wvᵀ          (16 query heads, 4 KV heads, dim 96)
//!       q, k = RoPE(q), RoPE(k)                 (adjacent-pair convention)
//!       q, k = RMSNorm_q(q), RMSNorm_k(k)       (QK-norm, per head, *after* RoPE)
//!       h = h + Attention(q, k, v)·Woᵀ          (causal, GQA)
//!       b = RMSNorm(h)
//!       h = h + (SiLU(b·Wgateᵀ) ⊙ b·Wupᵀ)·Wdownᵀ (SwiGLU MLP)
//!   logits = RMSNorm(h) · Embedᵀ                (tied embeddings)
//!
//! Stage 2 adds a KV cache: each layer's keys and values for past tokens are
//! kept, so a new token only needs its own K and V computed. Calling `forward`
//! with an empty cache every time reproduces the no-cache behaviour of stage 1.

use crate::config::Config;
use crate::ops::{self, Kernel, Linear, RopeTable, bf16_to_f32, matmul, rms_norm};
use crate::quant::Int8Tensor;
use crate::weights::{Bf16Tensor, Weights};
use anyhow::{Result, ensure};
use rayon::prelude::*;

struct Layer<'a> {
    input_norm: Vec<f32>,
    wq: Linear<'a>,
    wk: Linear<'a>,
    wv: Linear<'a>,
    wo: Linear<'a>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    post_attn_norm: Vec<f32>,
    w_gate: Linear<'a>,
    w_up: Linear<'a>,
    w_down: Linear<'a>,
}

pub struct Model<'a> {
    pub cfg: Config,
    /// [vocab, hidden] embedding table, used as the input lookup (always the
    /// exact bf16 rows from the checkpoint).
    embed: Bf16Tensor<'a>,
    /// The output projection. Embeddings are tied, so this is the same table
    /// as `embed`: either the bf16 original or its int8 copy.
    lm_head: Linear<'a>,
    kernel: Kernel,
    layers: Vec<Layer<'a>>,
    final_norm: Vec<f32>,
    rope: RopeTable,
}

/// Keys and values for every past position, per layer.
///
/// Layout per layer: `k[pos * kv_dim + head * head_dim + i]`. Only the 4 KV
/// heads are stored (not 16), which is GQA's memory saving. Keys are stored
/// *after* RoPE and QK-norm, i.e. exactly what attention consumes, so nothing
/// is recomputed when they are read back (ch. 22).
///
/// Size per token: 32 layers x 2 (K and V) x 384 floats x 4 bytes = 96 KiB,
/// so the full 2,048-token context is 192 MiB.
pub struct KvCache {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    kv_dim: usize,
}

impl KvCache {
    pub fn new(cfg: &Config) -> Self {
        Self {
            k: vec![Vec::new(); cfg.num_hidden_layers],
            v: vec![Vec::new(); cfg.num_hidden_layers],
            kv_dim: cfg.kv_dim(),
        }
    }

    /// Number of positions already cached.
    pub fn len(&self) -> usize {
        self.k[0].len() / self.kv_dim
    }

    pub fn clear(&mut self) {
        for (k, v) in self.k.iter_mut().zip(self.v.iter_mut()) {
            k.clear();
            v.clear();
        }
    }
}

/// How to hold and multiply the weights.
#[derive(Clone, Copy, Debug)]
pub struct LoadOptions {
    /// Quantise the large matrices to int8 at load time (stage 5).
    pub int8: bool,
    /// mlock the int8 copies (the bf16 mmap is locked separately).
    pub lock: bool,
    pub kernel: Kernel,
}

impl<'a> Model<'a> {
    pub fn load(cfg: Config, w: &Weights<'a>, opts: LoadOptions) -> Result<Self> {
        let linear = |name: &str, shape: [usize; 2]| -> Result<Linear<'a>> {
            let t = w.bf16(name, &shape)?;
            Ok(if opts.int8 { Linear::Int8(Int8Tensor::quantize(&t, opts.lock)?) } else { Linear::Bf16(t) })
        };
        let (d, hd, ff) = (cfg.hidden_size, cfg.head_dim, cfg.intermediate_size_mlp);
        let (qd, kvd) = (cfg.q_dim(), cfg.kv_dim());

        let embed = w.bf16("model.embed_tokens.weight", &[cfg.vocab_size, d])?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{i}");
            let qk_norm = |name: &str| -> Result<Option<Vec<f32>>> {
                if cfg.use_qk_norm { Ok(Some(w.f32_vec(&format!("{p}.self_attn.{name}.weight"), hd)?)) } else { Ok(None) }
            };
            layers.push(Layer {
                input_norm: w.f32_vec(&format!("{p}.input_layernorm.weight"), d)?,
                wq: linear(&format!("{p}.self_attn.q_proj.weight"), [qd, d])?,
                wk: linear(&format!("{p}.self_attn.k_proj.weight"), [kvd, d])?,
                wv: linear(&format!("{p}.self_attn.v_proj.weight"), [kvd, d])?,
                wo: linear(&format!("{p}.self_attn.o_proj.weight"), [d, qd])?,
                q_norm: qk_norm("q_norm")?,
                k_norm: qk_norm("k_norm")?,
                post_attn_norm: w.f32_vec(&format!("{p}.post_attention_layernorm.weight"), d)?,
                w_gate: linear(&format!("{p}.feed_forward.gate_proj.weight"), [ff, d])?,
                w_up: linear(&format!("{p}.feed_forward.up_proj.weight"), [ff, d])?,
                w_down: linear(&format!("{p}.feed_forward.down_proj.weight"), [d, ff])?,
            });
        }
        let final_norm = w.f32_vec("model.norm.weight", d)?;

        // Fail loudly if the file has tensors we did not account for: that
        // would mean our picture of the architecture is incomplete.
        let expected = 1 + 1 + cfg.num_hidden_layers * (9 + if cfg.use_qk_norm { 2 } else { 0 });
        let names = w.names();
        ensure!(
            names.len() == expected,
            "checkpoint has {} tensors, expected {expected}; unrecognised: {:?}",
            names.len(),
            names.iter().filter(|n| !is_known(n)).collect::<Vec<_>>()
        );

        let lm_head = if opts.int8 { Linear::Int8(Int8Tensor::quantize(&embed, opts.lock)?) } else { Linear::Bf16(embed) };
        let rope = RopeTable::new(hd, cfg.max_position_embeddings, cfg.rope_theta);
        Ok(Self { cfg, embed, lm_head, kernel: opts.kernel, layers, final_norm, rope })
    }

    /// Bytes of weights read per decode step (everything except the
    /// embedding lookup, which touches one row).
    pub fn weight_bytes_per_token(&self) -> usize {
        let per_layer = |l: &Layer| -> usize {
            [&l.wq, &l.wk, &l.wv, &l.wo, &l.w_gate, &l.w_up, &l.w_down].iter().map(|m| m.bytes()).sum()
        };
        self.layers.iter().map(per_layer).sum::<usize>() + self.lm_head.bytes()
    }

    /// Run the model over `tokens`, which sit at positions
    /// `cache.len() .. cache.len() + tokens.len()`, append their K/V to the
    /// cache, and return logits.
    ///
    /// - Prefill: empty cache, `tokens` = the whole prompt.
    /// - Decode: `tokens` = the one newest token.
    ///
    /// With `all_positions = false` only the last position's logits are
    /// computed ([vocab]); that is all generation needs, and it skips most of
    /// the LM head, which is 151,936 x 1,536 and expensive (ch. 23).
    /// With `all_positions = true` it returns [n, vocab], used for validation.
    pub fn forward(&self, tokens: &[u32], cache: &mut KvCache, all_positions: bool) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let n = tokens.len();
        let start = cache.len();
        let d = cfg.hidden_size;
        ensure!(n > 0, "empty input");
        ensure!(
            start + n <= self.rope.max_positions(),
            "sequence of {} exceeds context {}",
            start + n,
            self.rope.max_positions()
        );

        // 1. Embedding lookup: copy (and widen) one row per token.
        let mut h = vec![0.0f32; n * d];
        for (t, &id) in tokens.iter().enumerate() {
            ensure!((id as usize) < cfg.vocab_size, "token id {id} out of range");
            for (dst, &src) in h[t * d..(t + 1) * d].iter_mut().zip(self.embed.row(id as usize)) {
                *dst = bf16_to_f32(src);
            }
        }

        // 2. Decoder layers.
        for (i, layer) in self.layers.iter().enumerate() {
            self.layer_forward(layer, &mut h, n, start, &mut cache.k[i], &mut cache.v[i]);
        }

        // 3. Final norm and LM head.
        let rows = if all_positions { n } else { 1 };
        let mut last = h[(n - rows) * d..].to_vec();
        rms_norm(&mut last, &self.final_norm, cfg.rms_norm_eps);
        let mut logits = vec![0.0f32; rows * cfg.vocab_size];
        matmul(&mut logits, &last, &self.lm_head, rows, self.kernel);
        Ok(logits)
    }

    fn layer_forward(
        &self,
        l: &Layer,
        h: &mut [f32],
        n: usize,
        start: usize,
        k_cache: &mut Vec<f32>,
        v_cache: &mut Vec<f32>,
    ) {
        let cfg = &self.cfg;
        let (d, hd, eps) = (cfg.hidden_size, cfg.head_dim, cfg.rms_norm_eps);
        let n_heads = cfg.num_attention_heads;
        let (qd, kvd) = (cfg.q_dim(), cfg.kv_dim());

        // ---- Attention block ----
        let mut x = h.to_vec();
        rms_norm(&mut x, &l.input_norm, eps);

        let mut q = vec![0.0f32; n * qd];
        let mut k = vec![0.0f32; n * kvd];
        let mut v = vec![0.0f32; n * kvd];
        matmul(&mut q, &x, &l.wq, n, self.kernel);
        matmul(&mut k, &x, &l.wk, n, self.kernel);
        matmul(&mut v, &x, &l.wv, n, self.kernel);

        // RoPE, then QK-norm, on every head of every position. The order
        // matters: Maincoder normalises *after* rotating (Qwen3 does the
        // reverse), and because the norm has a learned per-dimension weight the
        // two orders are different functions.
        for t in 0..n {
            let pos = start + t;
            for head in q[t * qd..(t + 1) * qd].chunks_exact_mut(hd) {
                self.rope.apply(head, pos);
                if let Some(w) = &l.q_norm {
                    rms_norm(head, w, eps);
                }
            }
            for head in k[t * kvd..(t + 1) * kvd].chunks_exact_mut(hd) {
                self.rope.apply(head, pos);
                if let Some(w) = &l.k_norm {
                    rms_norm(head, w, eps);
                }
            }
        }

        // Append the new keys/values. From here on attention reads only the
        // cache, which now holds positions 0 .. start + n.
        k_cache.extend_from_slice(&k);
        v_cache.extend_from_slice(&v);

        // Causal attention with GQA: query head `qh` reads KV head
        // `qh / group`, so 4 query heads share each K/V head. Heads are
        // independent, so they run in parallel; each writes its own
        // [n, head_dim] buffer, scattered into `attn` afterwards.
        let group = cfg.gqa_group();
        let scale = 1.0 / (hd as f32).sqrt();
        let (k_all, v_all) = (&k_cache[..], &v_cache[..]);
        let per_head: Vec<Vec<f32>> = (0..n_heads)
            .into_par_iter()
            .map(|qh| {
                let kvh = qh / group;
                let mut out = vec![0.0f32; n * hd];
                let mut scores = vec![0.0f32; start + n];
                for t in 0..n {
                    let q_vec = &q[t * qd + qh * hd..t * qd + (qh + 1) * hd];
                    // Causal mask: the token at position start + t sees
                    // positions 0 ..= start + t and nothing later.
                    let s = &mut scores[..=start + t];
                    for (j, sj) in s.iter_mut().enumerate() {
                        let k_vec = &k_all[j * kvd + kvh * hd..j * kvd + (kvh + 1) * hd];
                        *sj = ops::dot(q_vec, k_vec) * scale;
                    }
                    ops::softmax(s);
                    let o = &mut out[t * hd..(t + 1) * hd];
                    for (j, &p) in s.iter().enumerate() {
                        let v_vec = &v_all[j * kvd + kvh * hd..j * kvd + (kvh + 1) * hd];
                        for (oi, &vv) in o.iter_mut().zip(v_vec) {
                            *oi += p * vv;
                        }
                    }
                }
                out
            })
            .collect();
        let mut attn = vec![0.0f32; n * qd];
        for (qh, out) in per_head.iter().enumerate() {
            for t in 0..n {
                attn[t * qd + qh * hd..t * qd + (qh + 1) * hd].copy_from_slice(&out[t * hd..(t + 1) * hd]);
            }
        }

        let mut o = vec![0.0f32; n * d];
        matmul(&mut o, &attn, &l.wo, n, self.kernel);
        for (hi, oi) in h.iter_mut().zip(&o) {
            *hi += oi; // residual
        }

        // ---- MLP block (SwiGLU) ----
        let ff = cfg.intermediate_size_mlp;
        let mut x = h.to_vec();
        rms_norm(&mut x, &l.post_attn_norm, eps);
        let mut gate = vec![0.0f32; n * ff];
        let mut up = vec![0.0f32; n * ff];
        matmul(&mut gate, &x, &l.w_gate, n, self.kernel);
        matmul(&mut up, &x, &l.w_up, n, self.kernel);
        for (g, u) in gate.iter_mut().zip(&up) {
            *g = ops::silu(*g) * u;
        }
        let mut down = vec![0.0f32; n * d];
        matmul(&mut down, &gate, &l.w_down, n, self.kernel);
        for (hi, di) in h.iter_mut().zip(&down) {
            *hi += di; // residual
        }
    }
}

fn is_known(name: &str) -> bool {
    const SUFFIXES: [&str; 11] = [
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
        "self_attn.o_proj.weight",
        "self_attn.q_norm.weight",
        "self_attn.k_norm.weight",
        "feed_forward.gate_proj.weight",
        "feed_forward.up_proj.weight",
        "feed_forward.down_proj.weight",
    ];
    name == "model.embed_tokens.weight"
        || name == "model.norm.weight"
        || (name.starts_with("model.layers.") && SUFFIXES.iter().any(|s| name.ends_with(s)))
}
