# A Rust inference engine for Maincoder-1B

A from-scratch LLM inference engine in Rust that runs [Maincode/Maincoder-1B](https://huggingface.co/Maincode/Maincoder-1B) on a laptop CPU. It serves the model through an OpenAI-compatible streaming API, and it reproduces the published HumanEval score: **76.22% pass@1, against Maincode's published 0.7622.**

The tensor maths is written by hand: matmul, RMSNorm, RoPE, attention with GQA and QK-norm, SwiGLU, sampling, the KV cache, and int8 quantisation. No ML framework is used for the model; helper crates handle the file formats, tokeniser, threads and HTTP. The design follows Maincode's textbook *[From Tin to Tokens](https://github.com/MaincodeHQ/from-tin-to-tokens)* (v1.0), and each stage's notes cite the chapters it used.

All numbers below come from runs in this repo on one machine: an **Apple M1 with 8 GB of RAM**, macOS 14.6.1, Rust 1.95. Raw outputs, the exact commands and machine state are in [`bench/results/`](bench/results/).

## Results

### Correctness

| Check | Result |
|---|---|
| Logits vs Hugging Face `transformers` (float32), 173 positions over 3 prompts | relative L2 ≤ **7.4e-6**; argmax and top-5 identical at every position |
| Same check via the KV-cache decode path (one token at a time) | identical: ≤ 7.4e-6, no argmax differences |
| Injected bugs (wrong RoPE pairing, QK-norm order, RMSNorm ε) | all caught; rel-L2 1.5e-3 to 7.4e-1 |
| HumanEval greedy completions vs HF float32 (teacher-forced argmax) | **164 / 164 agree** |

### HumanEval (164 problems, pass@1, greedy)

| | pass@1 |
|---|---:|
| Maincode's published result (lm-evaluation-harness, float32) | 76.22% |
| **This engine, bf16 weights / f32 compute** | **76.22%** (125/164; 95% CI ±6.5 points) |
| This engine, int8 weights (stage 5) | **76.22%** (125/164; the same 39 problems fail; 143/164 completions byte-identical to bf16) |

The setup copies lm-eval v0.4.13's `humaneval` task:
- the raw prompt
- greedy decoding, up to 1,024 new tokens
- stop on `\nclass`, `\ndef`, `\n#`, `\nif`, `\nprint`

The 164 prompts go through this engine's own HTTP server. The completions are scored with OpenAI's `human-eval` harness inside a macOS `sandbox-exec` profile (no network, no writes outside a scratch directory). Details: [notes/stage-4.md](notes/stage-4.md).

### Throughput

All rows: Apple M1 (8 GB), batch 1, greedy, 8 threads, KV cache on unless stated, medians of 3 runs after a warm-up.

| Configuration | Decode tok/s | Decode p50 / p90 | Prefill tok/s |
|---|---:|---:|---:|
| No KV cache (stage 2) | 0.38 | 2,608 / 3,605 ms | 24.0 |
| KV cache, baseline kernel | 8.85 | 113 / 147 ms | 24.6 |
| KV cache, tuned kernel (bf16) | **12.11** | 83 / 104 ms | 24.9 |
| KV cache, tuned kernel, int8 weights | **12.98** | 77 / 99 ms | 25.7 |

- Prompt: 18 tokens. Output: 64 tokens.
- The no-cache row comes from the stage 2 run (2 timed runs).
- On a 151-token prompt with 128 new tokens, the tuned kernel decodes at 10.54 tok/s and int8 at 12.69 tok/s (`bench/results/stage5-summary.txt`).
- Measured memory read bandwidth is 55.2 GB/s. Since every decode step reads all 2.05 GB of bf16 weights, **the bf16 decode ceiling is 26.9 tok/s**. The tuned kernel reaches 45% of it.

## What was built

| Stage | What | Notes |
|---|---|---|
| 1 | mmap'd bf16 safetensors loader, forward pass, greedy, temperature and top-p sampling, CLI | [stage-1](notes/stage-1.md) |
| 2 | KV cache, a streaming detokeniser with stop strings, benchmarks, mlock | [stage-2](notes/stage-2.md) |
| 3 | OpenAI-compatible `/v1/completions` and `/v1/chat/completions` with SSE streaming, cancellation, 429 admission control | [stage-3](notes/stage-3.md) |
| 4 | HumanEval through the server, scored in a sandbox, with a cross-engine check | [stage-4](notes/stage-4.md) |
| 5 | A tuned decode matmul, int8 per-row weight quantisation, and one failed prefill optimisation | [stage-5](notes/stage-5.md) |

```
src/
  config.rs    model hyper-parameters from config.json (refuses anything unsupported)
  weights.rs   mmap + mlock the safetensors file, zero-copy bf16 views, shape checks
  ops.rs       matmul (bf16 / int8, baseline / tuned), RMSNorm, RoPE, SiLU, softmax
  quant.rs     int8 per-row quantisation
  model.rs     the Maincoder forward pass and KV cache
  sampler.rs   greedy, temperature, top-p, seeded PRNG
  detok.rs     streaming detokeniser (UTF-8 and stop-string hold-back)
  engine.rs    the prefill → decode loop and stop conditions
  chat.rs      chat template (minijinja) with special-token injection protection
  server.rs    axum HTTP server, one engine thread
  bench.rs     throughput and memory-bandwidth benchmarks
tools/         HF reference logits, logit comparison, server tests, HumanEval scripts
bench/         benchmark scripts and all raw results
notes/         per-stage write-ups and textbook findings
```

About 2,500 lines of Rust, with 19 unit tests.

## Running it

```sh
# weights (2 GB, not in git)
mkdir -p models/Maincoder-1B && cd models/Maincoder-1B
for f in config.json tokenizer.json chat_template.jinja model.safetensors; do
  curl -LO https://huggingface.co/Maincode/Maincoder-1B/resolve/088ec98640bdeb105f46a9ef6a1370ed5d0d2ea5/$f; done
cd ../..

cargo run --release -- generate --prompt "def fibonacci(n):"
cargo run --release -- --int8 generate --prompt-file tools/prompts/dijkstra.txt --temperature 0.2 --top-p 0.95
cargo run --release -- serve --addr 127.0.0.1:8000          # then use any OpenAI client
cargo run --release -- bench --prompt-file tools/prompts/fib_docstring.txt --gen-tokens 64
```

Python tools (reference logits, server tests, HumanEval) are described in each stage's notes.

## What I learned

1. **Maincoder is not Llama or Qwen, and the differences are nearly invisible.** It pairs adjacent RoPE dimensions, and it applies QK-norm *after* RoPE (Qwen3 does it before). Both bugs produce fluent code.
   - Applying QK-norm in Qwen3's order changed **no** greedy tokens over 18 positions and shifted logits by only 0.15%.
   - Only a logit-level comparison against a reference implementation caught it, as ch. 36 of the textbook argues.
2. **On an 8 GB laptop, memory placement beat every arithmetic optimisation.** Under memory pressure, macOS evicts the memory-mapped weights first, because clean file-backed pages are the cheapest to drop. Every decode step then re-read 2 GB from SSD: **4 s per token.**
   - Pinning the weights with `mlock` brought it to ~0.11 s: a 35× change from one system call.
3. **Halving the bytes doesn't halve the time if the kernel isn't memory-bound.** int8 weights halved the memory (2.05 → 1.03 GB per token) but decode improved by only 7%.
   - Converting int8 to f32 costs more instructions per weight than bf16's single shift, so the kernel became limited by instructions, not bandwidth: the CPU version of the problem Marlin solves for 4-bit GPU kernels (ch. 31).
   - Getting the real gain needs W8A8 with the M1's integer `sdot` instruction.
4. **Measure before keeping an optimisation.** Register-blocking prefill (4 tokens per weight-row pass) made it **1.9× slower**. Partly that was task granularity against the M1's mixed P/E cores; partly the blocked loop compiled worse than four simple ones. It was removed.
5. **The published score reproduces exactly.** 76.22% is 125/164 problems, and HF's greedy choice agrees with every one of our completions.
   - Getting there meant copying the evaluation harness's exact stop sequences and prompt handling, not just the model.
   - With 164 problems the 95% interval is ±6.5 points, so "exactly 76.22%" means the same problems pass, not that the engine is better than anything else.
6. **Things that didn't match the docs.** Two possible textbook errata are in [notes/textbook-findings.md](notes/textbook-findings.md):
   - QK-norm order is presented as universal, but Maincoder does the reverse.
   - A BF16→FP32 sentence is ambiguous about direction.

   Separately, the model's `generation_config.json` lists Llama-3 EOS ids (128001, 128008, 128009) that are ordinary tokens in this vocabulary.

## Limitations

- **One request at a time.** No continuous batching or paged KV cache (textbook ch. 12, 15). Concurrent requests queue, and past `--max-in-flight` they get 429.
- **CPU only, with a modest prefill rate.** About 25 tok/s on a 151-token prompt; it is not a tiled GEMM. The tuned kernel only optimises decode.
- **Plain round-to-nearest int8.** No calibration (GPTQ/AWQ, ch. 31), and only weights are quantised.
- **Noisy measurements.** The test machine had other applications running and 5–6 GB of swap in use. Results include p90 tails and environment details, and one benchmark run disturbed by my own concurrent work is kept separately rather than discarded.

## Credits

- Model: Maincoder-1B by Maincode, Apache-2.0.
- Textbook: *From Tin to Tokens* by Dave Lemphers at Maincode, CC BY 4.0. Chapter references in the notes are to the v1.0 edition.
- Evaluation: OpenAI [human-eval](https://github.com/openai/human-eval). Settings from EleutherAI [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) v0.4.13.
- Rust crates: `safetensors`, `memmap2`, `tokenizers`, `rayon`, `axum`, `tokio`, `tokio-stream`, `minijinja`, `serde`, `serde_json`, `clap`, `anyhow`.
