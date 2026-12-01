//! Model hyper-parameters, read from the checkpoint's `config.json`.
//!
//! Every number the forward pass needs (sizes, epsilon, RoPE base) comes from
//! here and is never hard-coded (From Tin to Tokens, ch. 22: "Read it from the
//! config and never hard-code it").

use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    /// Maincoder's MLP reads `intermediate_size_mlp` (see modelling_maincoder.py),
    /// not `intermediate_size`. Both are 4096 in the released checkpoint.
    pub intermediate_size_mlp: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub hidden_act: String,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    pub rope_scaling: Option<serde_json::Value>,
    pub max_position_embeddings: usize,
    pub tie_word_embeddings: bool,
    pub use_qk_norm: bool,
    pub eos_token_id: u32,
}

impl Config {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading {}", path.display()))?;
        let cfg: Config = serde_json::from_str(&text)
            .with_context(|| format!("parsing {}", path.display()))?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Refuse anything this engine does not implement, rather than silently
    /// running a model it would compute wrongly.
    fn validate(&self) -> Result<()> {
        ensure!(self.model_type == "maincoder", "unsupported model_type {:?}", self.model_type);
        ensure!(self.hidden_act == "silu", "unsupported activation {:?}", self.hidden_act);
        if self.rope_scaling.is_some() {
            bail!("rope_scaling is set; only plain RoPE is implemented");
        }
        ensure!(self.tie_word_embeddings, "only tied embeddings are implemented");
        ensure!(self.head_dim % 2 == 0, "RoPE needs an even head_dim");
        ensure!(
            self.num_attention_heads % self.num_key_value_heads == 0,
            "query heads must be a multiple of KV heads (GQA)"
        );
        Ok(())
    }

    /// How many query heads share one key/value head (GQA group size).
    pub fn gqa_group(&self) -> usize {
        self.num_attention_heads / self.num_key_value_heads
    }

    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }
}
