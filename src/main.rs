mod bench;
mod chat;
mod config;
mod detok;
mod engine;
mod model;
mod ops;
mod quant;
mod sampler;
mod server;
mod weights;

use anyhow::{Context, Result, anyhow};
use clap::{Parser, Subcommand};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;
use tokenizers::Tokenizer;

use config::Config;
use engine::GenParams;
use model::{KvCache, LoadOptions, Model};
use sampler::SamplerConfig;
use weights::Weights;

#[derive(Parser)]
#[command(about = "A minimal Rust inference engine for Maincoder-1B")]
struct Cli {
    /// Directory holding config.json, tokenizer.json and model.safetensors.
    #[arg(long, global = true, default_value = "models/Maincoder-1B")]
    model_dir: PathBuf,
    /// Don't pin the weights in RAM with mlock (see weights::mmap_file).
    #[arg(long, global = true)]
    no_mlock: bool,
    /// Quantise weights to int8 (per-row scales) at load time.
    #[arg(long, global = true)]
    int8: bool,
    /// Matmul implementation (stage 5 keeps the stage 2 one for comparison).
    #[arg(long, global = true, value_enum, default_value_t = ops::Kernel::Tuned)]
    kernel: ops::Kernel,
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Generate a continuation of a prompt.
    Generate {
        #[command(flatten)]
        prompt: PromptArgs,
        #[arg(long, default_value_t = 128)]
        max_tokens: usize,
        /// 0 = greedy decoding.
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        #[arg(long, default_value_t = 1.0)]
        top_p: f32,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Stop sequence (repeatable).
        #[arg(long)]
        stop: Vec<String>,
        /// Recompute the whole sequence every step instead of using the KV cache.
        #[arg(long)]
        no_cache: bool,
    },
    /// Write logits for every prompt position to <out>.bin (f32 little-endian,
    /// shape [n, vocab]) and <out>.json, for comparison with tools/.
    Logits {
        #[command(flatten)]
        prompt: PromptArgs,
        #[arg(long)]
        out: PathBuf,
        /// Feed the prompt one token at a time through the KV cache (the
        /// decode path) instead of in one batch (the prefill path).
        #[arg(long)]
        incremental: bool,
    },
    /// Measure prefill and decode throughput.
    Bench {
        #[command(flatten)]
        prompt: PromptArgs,
        #[arg(long, default_value_t = 64)]
        gen_tokens: usize,
        #[arg(long, default_value_t = 3)]
        repeats: usize,
        #[arg(long)]
        no_cache: bool,
        /// Append the JSON result as one line to this file.
        #[arg(long)]
        out: Option<PathBuf>,
        /// Free-form label stored with the result.
        #[arg(long, default_value = "")]
        label: String,
    },
    /// Serve an OpenAI-compatible API (/v1/completions, /v1/chat/completions).
    Serve {
        #[arg(long, default_value = "127.0.0.1:8000")]
        addr: String,
        /// Requests allowed in flight (1 running + the rest queued); more get 429.
        #[arg(long, default_value_t = 8)]
        max_in_flight: usize,
    },
    /// Measure sustained memory read bandwidth (the decode speed ceiling).
    BenchMemory {
        #[arg(long, default_value_t = 10)]
        repeats: usize,
        #[arg(long)]
        out: Option<PathBuf>,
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

impl Cli {
    fn load_options(&self) -> LoadOptions {
        LoadOptions { int8: self.int8, lock: !self.no_mlock, kernel: self.kernel }
    }

    /// Lock the bf16 file only when it is what decode reads. With int8 the
    /// file is only touched for one embedding row per token, so pinning all
    /// 2 GB of it would waste RAM.
    fn lock_mmap(&self) -> bool {
        !self.no_mlock && !self.int8
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    if let Command::BenchMemory { repeats, out } = &cli.cmd {
        let result = bench::memory_bandwidth(*repeats);
        return emit(&result, out.as_deref(), "");
    }

    if let Command::Serve { addr, max_in_flight } = &cli.cmd {
        let rt = tokio::runtime::Runtime::new()?;
        return rt.block_on(server::serve(cli.model_dir.clone(), addr.clone(), cli.load_options(), *max_in_flight));
    }

    let cfg = Config::load(&cli.model_dir.join("config.json"))?;
    let tokenizer = Tokenizer::from_file(cli.model_dir.join("tokenizer.json")).map_err(|e| anyhow!("loading tokenizer: {e}"))?;

    let t0 = Instant::now();
    let opts = cli.load_options();
    let mmap = weights::mmap_file(&cli.model_dir.join("model.safetensors"), cli.lock_mmap())?;
    let w = Weights::parse(&mmap)?;
    let model = Model::load(cfg, &w, opts)?;
    eprintln!(
        "loaded {} layers in {:.2?} ({}, {:.2} GB of weights per token, kernel {:?}, mlock {}, {} rayon threads)",
        model.cfg.num_hidden_layers,
        t0.elapsed(),
        if opts.int8 { "int8" } else { "bf16" },
        model.weight_bytes_per_token() as f64 / 1e9,
        opts.kernel,
        if cli.no_mlock { "off" } else { "on" },
        rayon::current_num_threads()
    );

    match cli.cmd {
        Command::Generate { prompt, max_tokens, temperature, top_p, seed, stop, no_cache } => {
            let params = GenParams {
                max_tokens,
                sampler: SamplerConfig { temperature, top_p, seed },
                stop,
                stop_ids: vec![model.cfg.eos_token_id],
                use_cache: !no_cache,
            };
            generate(&model, &tokenizer, &prompt.text()?, params)
        }
        Command::Logits { prompt, out, incremental } => dump_logits(&model, &tokenizer, &prompt.text()?, &out, incremental),
        Command::Bench { prompt, gen_tokens, repeats, no_cache, out, label } => {
            let args = bench::BenchArgs { prompt: prompt.text()?, gen_tokens, repeats, use_cache: !no_cache };
            let mut result = bench::run(&model, &tokenizer, &args)?;
            result["weights"] = (if cli.int8 { "int8" } else { "bf16" }).into();
            result["kernel"] = format!("{:?}", cli.kernel).to_lowercase().into();
            result["mlock"] = (!cli.no_mlock).into();
            result["weight_bytes_per_token"] = model.weight_bytes_per_token().into();
            emit(&result, out.as_deref(), &label)
        }
        Command::BenchMemory { .. } | Command::Serve { .. } => unreachable!("handled above"),
    }
}

/// Print a benchmark result and optionally append it to a JSON-lines file.
fn emit(result: &serde_json::Value, out: Option<&Path>, label: &str) -> Result<()> {
    let mut result = result.clone();
    result["label"] = label.into();
    println!("{}", serde_json::to_string_pretty(&result)?);
    if let Some(path) = out {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path)?;
        writeln!(f, "{}", serde_json::to_string(&result)?)?;
    }
    Ok(())
}

fn generate(model: &Model, tokenizer: &Tokenizer, prompt: &str, params: GenParams) -> Result<()> {
    let ids = engine::encode(tokenizer, prompt)?;
    let use_cache = params.use_cache;
    eprintln!("prompt: {} tokens", ids.len());

    print!("{prompt}");
    std::io::stdout().flush()?;
    let start = Instant::now();
    let out = engine::generate(model, tokenizer, &ids, params, |piece| {
        print!("{piece}");
        std::io::stdout().flush().is_ok()
    })?;
    let elapsed = start.elapsed().as_secs_f64();
    println!();

    let n = out.token_ids.len();
    let decode_secs: f64 = out.step_secs.iter().sum();
    eprintln!(
        "{n} tokens in {elapsed:.2}s | prefill {:.2}s ({:.1} tok/s) | decode {:.2} tok/s | finish: {:?} | kv cache: {}",
        out.prefill_secs,
        ids.len() as f64 / out.prefill_secs,
        out.step_secs.len() as f64 / decode_secs,
        out.finish,
        if use_cache { "on" } else { "off" }
    );
    Ok(())
}

fn dump_logits(model: &Model, tokenizer: &Tokenizer, prompt: &str, out: &Path, incremental: bool) -> Result<()> {
    let tokens = engine::encode(tokenizer, prompt)?;
    let start = Instant::now();
    let mut cache = KvCache::new(&model.cfg);
    let logits = if incremental {
        // One token at a time: exercises the KV-cache decode path.
        let mut all = Vec::with_capacity(tokens.len() * model.cfg.vocab_size);
        for &t in &tokens {
            all.extend(model.forward(&[t], &mut cache, false)?);
        }
        all
    } else {
        model.forward(&tokens, &mut cache, true)?
    };
    eprintln!("forward over {} tokens in {:.2?} (incremental: {incremental})", tokens.len(), start.elapsed());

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
        "incremental": incremental,
    });
    std::fs::write(out.with_extension("json"), serde_json::to_string_pretty(&meta)?)?;
    eprintln!("wrote {}.{{bin,json}}", out.display());
    Ok(())
}
