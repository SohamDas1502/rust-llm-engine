# Stage 5: optimise

**Status:** two optimisations, each benchmarked against the stage 2 kernel on the same binary and each paired with a correctness check:
- a **tuned decode matmul**: +37% decode on short prompts, +16% on the 151-token prompt
- **int8 weight quantisation**: half the weight memory, and a little more decode speed

One more attempt, prefill register blocking, made things slower and was removed. It is written up below because the reason is instructive.
**Textbook chapters read:** From Tin to Tokens v1.0:
- ch. 1 (roofline)
- ch. 31 (weight quantisation)
- ch. 36 (lossy changes need task benchmarks)
- ch. 37 (performance measurement)

## What was built

| File | What changed |
|---|---|
| `src/ops.rs` | A `Linear` enum (bf16 or int8 weights) and a `Kernel` choice (`baseline` = stage 2, `tuned` = stage 5). Both are kept, so `--kernel` A/B tests them on one binary. |
| `src/quant.rs` | **New.** Per-row symmetric int8 quantisation and an int8 dot product. |
| `src/model.rs` | `LoadOptions { int8, lock, kernel }`, and `weight_bytes_per_token()` for roofline maths. |
| CLI / server | Global `--int8` and `--kernel {baseline,tuned}` flags. They work for `generate`, `bench`, `logits` and `serve`. |
| `bench/run_stage5.sh`, `bench/validate_stage5.sh` | The benchmark and correctness suites for this stage. |

```
cargo run --release -- generate --prompt "def fibonacci(n):"                 # tuned bf16 (default)
cargo run --release -- --int8 generate --prompt "def fibonacci(n):"          # int8
cargo run --release -- --kernel baseline bench --prompt-file tools/prompts/fib_docstring.txt
sh bench/run_stage5.sh && sh bench/validate_stage5.sh
```

## Results

Machine: Apple M1, 8 GB RAM, macOS 14.6.1, on **battery**, ~5.4 GB swap in use by other apps. 8 rayon threads, KV cache on, mlock on, batch 1, greedy, EOS ignored. One warm-up run, then 3 timed runs; medians.
Raw data: `bench/results/stage5.jsonl`, `stage5-log.txt`, `stage5-summary.txt`.

| Config | Prefill tok/s | Decode p50 (p90) | **Decode tok/s** | Weights read per token | Effective GB/s | % of measured bandwidth |
|---|---:|---:|---:|---:|---:|---:|
| baseline bf16, 18-tok prompt | 24.6 | 113.0 ms (147) | **8.85** | 2.05 GB | 18.2 | 33% |
| tuned bf16, 18-tok prompt | 24.9 | 82.6 ms (104) | **12.11** | 2.05 GB | 24.8 | 45% |
| tuned int8, 18-tok prompt | 25.7 | 77.1 ms (99) | **12.98** | 1.03 GB | 13.3 | 24% |
| baseline bf16, 151-tok prompt | 24.9 | 110.1 ms (145) | **9.09** | 2.05 GB | 18.6 | 34% |
| tuned bf16, 151-tok prompt | 26.4 | 94.9 ms (133) | **10.54** | 2.05 GB | 21.6 | 39% |
| tuned int8, 151-tok prompt | 26.6 | 78.8 ms (87) | **12.69** | 1.03 GB | 13.1 | 24% |

Measured read bandwidth: **55.2 GB/s**. That puts the decode ceiling at **26.9 tok/s for bf16** and **53.7 tok/s for int8**.

**Correctness of the same configurations** (`stage5-validation-summary.txt`; logits vs HF float32 on 3 prompts, both the one-shot and the one-token-at-a-time paths):

| Config | Worst rel-L2 | Argmax differences | Top-5 overlap |
|---|---:|---:|---:|
| tuned bf16 | 7.4e-6 | 0 / 173 positions | 5/5 everywhere |
| tuned int8 | 9.4e-2 | 2 / 173 positions | ≥ 4/5 |

**int8 on HumanEval** (same settings as stage 4, through the server with `--int8`):
- **125/164 = 76.22%**, identical to bf16, and **the same 39 problems fail**.
- 143 of 164 completions are byte-identical to the bf16 ones. The other 21 differ in wording but none changes pass/fail.
- Sources: `stage5-humaneval-int8-summary.txt` and `stage5-humaneval-int8-vs-bf16.txt`.
- So per-row int8 cost nothing measurable on this benchmark. With ±6.5 points of sampling noise, the claim is "no detectable loss", not "lossless".

## What each change is, and why it helped (or didn't)

### 1. Tuned decode matmul (+37% / +16%)

During decode every matmul is a matrix-vector product. The stage 2 version made two choices that cost time:
- **One rayon task per output row.** One row is about 3 KB and a few hundred nanoseconds of work, so a large share of the time went to scheduling. A forward pass does 32 layers × 7 matrices plus the LM head, about 225 parallel loops, each split into thousands of tiny tasks.
- **A scratch copy.** Each bf16 row was widened into an f32 buffer, then dotted with `x`: two passes over every row.

The tuned version:
- gives each task **32 rows**
- has `dot_bf16` widen each weight as it reads it (one pass, no buffer)

The effective bandwidth rose from 18 to 25 GB/s (33% → 45% of the ceiling). The 151-token run gained less (+16%) and had wider tails. Attention, which is not parallelised across tokens, grows with context.

### 2. int8 weights (half the memory, only a little faster)

Ch. 31: decode at batch 1 reads every weight once per token, so halving the bytes should roughly halve the time.
- Each weight row `W[r]` is stored as `q = round(W[r] / s_r)`, with one scale `s_r = max|W[r]| / 127` per row ("per-channel", round-to-nearest, no calibration).
- The dot product dequantises once per row: `y_r = s_r · Σ x_i q_i`.
- All seven matrices per layer and the LM head are quantised. Norms, attention, the KV cache and activations stay f32.

**What happened:** weight memory halved (2.05 → 1.03 GB), but decode only went from 82.6 to 77.1 ms (−7%). The effective bandwidth *fell* to 13 GB/s, only 24% of the ceiling.

**Why:** after halving the bytes, the bottleneck moved from memory to **instructions**.
- Turning a bf16 into an f32 is one shift.
- Turning an int8 into an f32 is two sign-extensions plus an int-to-float conversion.
- So the int8 kernel does more work per weight, and on a CPU that work now dominates.

This is exactly the trap ch. 31 describes for naive 4-bit GPU kernels: *"Marlin's contribution is keeping quantised inference memory-bound … at input sizes where a naive kernel would already have become dequantisation-bound."* My int8 kernel is dequantisation-bound at batch 1.

**The next step** (not done here) would be W8A8:
- Also quantise the activation vector `x` to int8, once per matmul.
- Then use the M1's integer dot-product instruction (`sdot`, 16 multiply-adds per instruction).
- That removes the per-weight conversion entirely. The cost is activation-quantisation error, which ch. 31 warns is hard because of outlier channels, so it would need another HumanEval run to justify.

int8 also changes the numbers. Logits differ from HF by rel-L2 up to 9e-2, against 7e-6 for bf16. Two of 173 greedy tokens flip. Per ch. 36, a lossy change has to be judged on a task benchmark, not on logits, which is why int8 got its own HumanEval run.

### 3. Prefill register blocking: tried, measured slower, removed

Prefill is compute-bound (each weight row is reused for every prompt token). Our prefill runs at ~25 tok/s, about 50 GFLOP/s, which is well below what 8 cores can do. I tried a classic fix:

| Attempt | Prefill tok/s, 151-token prompt |
|---|---:|
| baseline | 24.8 |
| `dot4`: one weight row against 4 tokens per pass, 32 rows per task | **13.4** (run 1, `stage5-run1-dot4-log.txt`) |
| same, with fewer rows per task when n is large | 17.2 |
| fewer rows per task, plain per-token `dot` (no `dot4`) | 22.1 (same as baseline, within noise) |

**Two lessons:**
- Grouping 32 rows per task is good for decode but bad for prefill. Each prefill row is n times more work, so 32-row tasks leave too few tasks to balance across fast P-cores and slow E-cores.
- My `dot4`, written as plain Rust loops, compiled to slower code than four separate `dot` calls. It most likely ran out of SIMD registers (4 × 8 accumulators plus loads) or kept bounds checks.

**So the tuned kernel uses the baseline path for prefill.** The honest summary is that prefill is not optimised. A real fix would be a properly tiled GEMM written with explicit NEON intrinsics, or Apple's AMX/Accelerate, which the "write the kernels by hand" constraint rules out for this project.

### 4. Thread count

Tuned bf16 decode with 4, 6 and 8 threads gave 10.6, 11.1 and 10.7 tok/s (`stage5-threads.txt`: 2 runs of 32 tokens each, a quicker test than the main suite): no real difference. Adding the 4 efficiency cores doesn't help decode. That suggests the limit is memory latency and synchronisation (~225 fork-join points per token), not per-core arithmetic.

## Where the time goes now, and what would help next

- bf16 decode reaches 45% of measured bandwidth. The remaining gap is most likely:
  - fork-join overhead: ~225 parallel regions per token, each a barrier across 8 threads
  - attention and the elementwise work, which run serially or with little parallelism
  - the slower E-cores finishing late at each barrier

  Ch. 25's answer on a GPU is fusing kernels and graph replay. The CPU equivalent is fewer, larger parallel regions, e.g. one per layer instead of one per matmul.
- int8 needs a dot product with no per-weight conversion (W8A8 + `sdot`) before its halved bytes turn into speed.
- Batching several requests would reuse each weight read for several tokens. That is the biggest lever for a server's total throughput, but it needs continuous batching (ch. 15).

## Questions you might be asked

- Why does halving the bytes not halve the time here? What is the bottleneck after int8?
- What is per-row (per-channel) quantisation, and why is the scale per row rather than per tensor?
- Why keep the baseline kernel in the code?
- Why did register blocking make prefill slower? What would you try next?
- What does "45% of memory bandwidth" mean, and how did you measure the bandwidth?
- Is int8 worth it on this machine?
  - Yes, mostly for memory: 1 GB instead of 2 GB pinned on an 8 GB laptop.
  - It gives slightly faster decode.
  - HumanEval showed no measurable loss: same score, same failures.
