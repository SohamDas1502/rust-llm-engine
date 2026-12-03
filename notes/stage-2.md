# Stage 2: KV cache and benchmarks

**Status:** the KV cache works and is validated against Hugging Face. Benchmarks are in `bench/results/stage2*.{jsonl,txt}`.
**Textbook chapters read:** From Tin to Tokens v1.0:
- ch. 1 (the decode memory wall, arithmetic intensity, the roofline)
- ch. 22 (what the cache stores)
- ch. 23 (per-layer KV growth, the per-token cost model)
- ch. 37 (performance measurement)

## What was built

| File | What changed |
|---|---|
| `src/model.rs` | Added `KvCache`, and `forward()` now continues from `cache.len()`. Attention runs its 16 heads in parallel. |
| `src/engine.rs` | **New.** The generation loop, shared by the CLI, the benchmark and (stage 3) the server: prefill once, then one token per step, with stop conditions. |
| `src/detok.rs` | **New.** A streaming detokeniser that holds back half-finished UTF-8 characters and text that might be the start of a stop string (ch. 20). |
| `src/bench.rs` | **New.** `bench` (prefill and decode speed) and `bench-memory` (the machine's memory bandwidth). |
| `src/weights.rs` | The weights are now `mlock`ed (pinned in RAM). This turned out to be the biggest single speed-up; see below. |
| CLI | `generate --no-cache`, `logits --incremental`, `bench`, `bench-memory`, and a global `--no-mlock`. |

Run it:
```
cargo run --release -- generate --prompt "def fibonacci(n):"
cargo run --release -- bench --prompt-file tools/prompts/fib_docstring.txt --gen-tokens 64
sh bench/run_stage2.sh            # the full suite, writes bench/results/stage2*.
```

## The key ideas

**What the KV cache is.** Attention for a new token needs the *keys* and *values* of every earlier token, in every layer.
- Those never change once computed: token 5's key at layer 3 is the same whether we're generating token 6 or token 600.
- So we store them. A decode step then pushes only the **one new token** through the model, and attention reads the old K/V from the cache.
- Without the cache, step t recomputes all t tokens, so generating N tokens costs about N²/2 token-passes instead of N.

**What exactly is stored.** Keys are stored **after RoPE and after QK-norm**, which is exactly what attention consumes, so nothing is recomputed on read (ch. 22).
- Only the 4 KV heads are stored, not 16. That is GQA's saving.
- Size: 32 layers × 2 (K and V) × 384 floats × 4 bytes = **96 KiB per token**, or 192 MiB for the full 2,048-token context.

**Positions.** With a cache, a new token's position is `cache.len()`, not 0. RoPE must use the absolute position, and the causal mask becomes "see positions 0..=start+t".
- Feeding the prompt one token at a time through the cache gives the **same logits** as the one-shot pass (rel-L2 7.41e-6 vs HF over 151 positions, every argmax equal; `stage2-logits-incremental-*.txt`).
- This is the test that proves the cache path is right.

**Prefill vs decode (ch. 1).**
- *Prefill* pushes the whole prompt through at once. Each weight row is loaded once and used for every prompt token, so it is limited by arithmetic.
- *Decode* is one token. Every one of the ~1 billion weights (2.05 GB in bf16) is read from memory to do just one multiply-add each, so it is limited by **memory bandwidth**, not arithmetic.

That gives a hard ceiling for decode:

    decode ceiling ≈ memory bandwidth / bytes of weights read per token
                   = 55.2 GB/s / 2.05 GB ≈ 37 ms per token ≈ 27 tok/s

## Results

Machine: Apple M1, 8 GB RAM, macOS 14.6.1, on AC power. 8 rayon threads, bf16 weights, f32 compute, batch 1, greedy, EOS ignored so every run has the same length. One warm-up run, then 3 timed runs; medians reported.

| Configuration | Prefill | Decode median (p10 / p90) | Decode tok/s |
|---|---:|---:|---:|
| KV cache **on**, 18-token prompt, 64 new | 18.1 tok/s | 135 ms (119 / 280) | **7.39** |
| KV cache **on**, 151-token prompt, 128 new | 19.4 tok/s | 134 ms (114 / 233) | **7.44** |
| KV cache **off**, 18-token prompt, 64 new (2 runs) | 24.0 tok/s | 2,608 ms (– / 3,605) | **0.38** |
| KV cache on, **mlock off**, 18-token prompt, 16 new (1 run) | 27.5 tok/s | 127 ms (– / 152) | 7.86 |
| Memory bandwidth (1 GiB streaming read) | | | 55.2 GB/s (8 threads), 19.1 GB/s (1 thread) |

- Raw data: `bench/results/stage2.jsonl` and `stage2-log.txt`.
- An earlier run, done while I was installing packages in parallel, is kept as `stage2-run1-contended*`. Its decode was 30–40% slower, a reminder of ch. 37's "uncontrolled environment" warning.

**What the cache buys:** a decode step goes from 2.6 s to 135 ms, **19× faster** at this length. End to end for 64 tokens it is 6.0 vs 0.45 tok/s, about 13×. The no-cache step keeps getting slower as the sequence grows, because it is quadratic, so the gap widens with longer outputs.

Two notes on these rows:
- The cache-off row has 2 timed runs instead of 3, because the first attempt was interrupted when the session ended. The interrupted attempt's two completed runs (2,795 and 2,985 ms median steps) are in the log and agree.
- The mlock-off row ran with 49% memory free; see "The surprise" below for what happens when memory is tight.

**Reading the numbers.**
- Decode is at about **37 / 135 ≈ 27% of the bandwidth ceiling**. The gap is for stage 5. Candidates:
  - converting each bf16 row into a scratch buffer before the dot product
  - rayon scheduling overhead across 32 × 8 parallel regions per token
  - the E-cores being slower than the P-cores
- Decode speed does not drop at 151 tokens of context. At this length the cache is ~15 MB against 2 GB of weights, so attention is tiny; ch. 23's cost model says weights dominate at short context.
- Prefill is only ~2.5× faster per token than decode, at about 30 GFLOP/s. The prefill matmul is not making good use of the arithmetic units. That is also stage 5 material.
- Tails are wide: p90 is about 2× the median, with occasional 1.5–2 s steps. This machine has other apps running and ~6 GB of swap in use, so these are real but environmental.

## The surprise: mlock mattered more than anything else

The first cached decode runs took **~4 s per token**, with 8.5 million page faults and more system CPU time than user CPU time. Here's why:
- The Mac was ~5.5 GB into swap.
- macOS reclaims clean, file-backed pages first, and our mmapped weights are exactly that.
- So between tokens the OS dropped the weights, and every forward pass read 2 GB back from the SSD.

`mlock` pins the mapped pages in RAM. With it:
- the same run dropped to **114 ms per token**, about 35× faster
- page faults fell from 8.5M to 125k

When memory was less tight later (54% free), an unlocked run was also fast (124 ms). So the penalty depends on memory pressure, which is exactly why it is easy to miss on a big machine.

This is the CPU-side version of the textbook's ch. 21 point that weight placement is a systems problem rather than a maths problem.

**Second surprise: my first bandwidth benchmark was wrong.** It summed a 1 GiB array with a single `sum()` and reported 2.5 GB/s on one thread.
- That loop is limited by the latency of one long chain of float additions, not by memory: each add waits for the previous one.
- Using 8 independent partial sums (the same trick as `ops::dot`) gave 19 GB/s on one thread and 55 GB/s on all threads.
- This is ch. 36's "when a test fails, suspect the test" in benchmarking form.

## Questions you might be asked

- Why does the KV cache make generation linear instead of quadratic?
- What is cached: K before or after RoPE? Before or after QK-norm? Why?
- How big is the cache per token for this model, and how does GQA change that?
- Why is decode memory-bound? Compute the ceiling from bandwidth and model size.
- Why doesn't context length matter much here, and when would it start to?
- What is mlock, and why did it change the speed by 35×?
