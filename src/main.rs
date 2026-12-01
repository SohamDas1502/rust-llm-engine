mod config;
mod model;
mod ops;
mod sampler;
mod weights;

use anyhow::{Context, Result, anyhow};
use clap::{Parser, Subcommand};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;
use tokenizers::Tokenizer;

use config::Config;
use model::Model;
use sampler::{Sampler, SamplerConfig};
use weights::Weights;

#[derive(Parser)]
#[command(about = "A minimal Rust inference engine for Maincoder-1B")]
struct Cli {
    /// Directory holding config.json, tokenizer.json and model.safetensors.
    #[arg(long, global = true, default_value = "models/Maincoder-1B")]
    model_dir: PathBuf,
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Generate a continuation of a prompt.
    Generate {
        #[command(flatten)]
        prompt: PromptArgs,
        #[arg(long, default_value_t = 64)]
        max_tokens: usize,
        /// 0 = greedy decoding.
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        #[arg(long, default_value_t = 1.0)]
        top_p: f32,
        #[arg(long, default_value_t = 0)]
        seed: u64,
    },
    /// Write logits for every prompt position to <out>.bin (f32 little-endian,
    /// shape [n, vocab]) and <out>.json, for comparison with tools/.
    Logits {
        #[command(flatten)]
        prompt: PromptArgs,
        #[arg(long)]
        out: PathBuf,
    },
}

/// The prompt comes either inline or from a file (files keep trailing
/// newlines exactly, which matters for code prompts).
#[derive(clap::Args)]
#[group(required = true, multiple = false)]
struct PromptArgs {
    #[arg(long)]
    prompt: Option<String>,
    #[arg(long)]
    prompt_file: Option<PathBuf>,
}

impl PromptArgs {
    fn text(&self) -> Result<String> {
        match (&self.prompt, &self.prompt_file) {
            (Some(p), _) => Ok(p.clone()),
            (None, Some(f)) => std::fs::read_to_string(f).with_context(|| format!("reading {}", f.display())),
            (None, None) => unreachable!("clap enforces one of the two"),
        }
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    let cfg = Config::load(&cli.model_dir.join("config.json"))?;
    let tokenizer = Tokenizer::from_file(cli.model_dir.join("tokenizer.json")).map_err(|e| anyhow!("loading tokenizer: {e}"))?;

    let t0 = Instant::now();
    let mmap = weights::mmap_file(&cli.model_dir.join("model.safetensors"))?;
    let w = Weights::parse(&mmap)?;
    let model = Model::load(cfg, &w)?;
    eprintln!(
        "loaded {} layers in {:.2?} (mmap, {} rayon threads)",
        model.cfg.num_hidden_layers,
        t0.elapsed(),
        rayon::current_num_threads()
    );

    match cli.cmd {
        Command::Generate { prompt, max_tokens, temperature, top_p, seed } => {
            let sampler = Sampler::new(SamplerConfig { temperature, top_p, seed });
            generate(&model, &tokenizer, &prompt.text()?, max_tokens, sampler)
        }
        Command::Logits { prompt, out } => dump_logits(&model, &tokenizer, &prompt.text()?, &out),
    }
}

fn encode(tokenizer: &Tokenizer, text: &str) -> Result<Vec<u32>> {
    // add_special_tokens = false: Maincoder has no BOS token (bos_token_id is
    // null and add_bos_token is false), so the prompt is encoded as-is.
    let enc = tokenizer.encode(text, false).map_err(|e| anyhow!("tokenising: {e}"))?;
    Ok(enc.get_ids().to_vec())
}

fn generate(model: &Model, tokenizer: &Tokenizer, prompt: &str, max_tokens: usize, mut sampler: Sampler) -> Result<()> {
    let mut tokens = encode(tokenizer, prompt)?;
    let prompt_len = tokens.len();
    eprintln!("prompt: {prompt_len} tokens {:?}", tokens);
    let eos = model.cfg.eos_token_id;

    print!("{prompt}");
    std::io::stdout().flush()?;

    let start = Instant::now();
    let mut printed = String::new();
    for _ in 0..max_tokens {
        // No KV cache yet: the whole sequence is recomputed every step.
        let logits = model.forward(&tokens, false)?;
        let next = sampler.sample(&logits);
        if next == eos {
            break;
        }
        tokens.push(next);

        // Streaming detokenisation. A single token can be half of a multi-byte
        // UTF-8 character, which decodes to U+FFFD; hold output back until the
        // character is complete (ch. 20). Re-decoding everything each step is
        // O(n²) but fine for a CLI.
        let text = tokenizer.decode(&tokens[prompt_len..], false).map_err(|e| anyhow!("decoding: {e}"))?;
        if !text.ends_with('\u{FFFD}') && text.starts_with(printed.as_str()) {
            print!("{}", &text[printed.len()..]);
            std::io::stdout().flush()?;
            printed = text;
        }
    }
    let elapsed = start.elapsed().as_secs_f64();
    let generated = tokens.len() - prompt_len;
    println!();
    eprintln!(
        "generated {generated} tokens in {elapsed:.2}s ({:.2} tok/s, no KV cache)",
        generated as f64 / elapsed
    );
    Ok(())
}

fn dump_logits(model: &Model, tokenizer: &Tokenizer, prompt: &str, out: &Path) -> Result<()> {
    let tokens = encode(tokenizer, prompt)?;
    let start = Instant::now();
    let logits = model.forward(&tokens, true)?;
    eprintln!("forward over {} tokens in {:.2?}", tokens.len(), start.elapsed());

    if let Some(dir) = out.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(out.with_extension("bin"), bytes).context("writing logits")?;
    let meta = serde_json::json!({
        "prompt": prompt,
        "tokens": tokens,
        "shape": [tokens.len(), model.cfg.vocab_size],
        "dtype": "float32",
        "source": "rust-llm-engine",
    });
    std::fs::write(out.with_extension("json"), serde_json::to_string_pretty(&meta)?)?;
    eprintln!("wrote {}.{{bin,json}}", out.display());
    Ok(())
}
