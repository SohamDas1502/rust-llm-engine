# Stage 1 raw results

Machine: Apple M1 (4 performance + 4 efficiency cores), 8 GB RAM, macOS 14.6.1, rustc 1.95.0.
Reference: Python 3.10.2, torch 2.8.0, transformers 4.57.6.
Checkpoint: `Maincode/Maincoder-1B` @ `088ec98640bdeb105f46a9ef6a1370ed5d0d2ea5`,
`model.safetensors` sha256 `fde6820b5be360f5ebc2d3136b3ced4d0c11976c58a4770fe61b8f11912cfac9`.

## Logits vs Hugging Face (float32, eager attention)

```
cargo build --release
for p in fib_short fib_docstring dijkstra; do
  ./target/release/rust-llm-engine logits --prompt-file tools/prompts/$p.txt --out out/rust_$p
  python3 tools/reference_logits.py --prompt-file tools/prompts/$p.txt --out out/ref_$p
  python3 tools/compare_logits.py out/ref_$p out/rust_$p
done
```

| prompt | tokens | worst rel-L2 | worst max abs diff | argmax agree | top-5 agree |
|---|---:|---:|---:|---:|---:|
| fib_short | 4 | 2.63e-06 | 5.15e-05 | 4/4 | 4/4 |
| fib_docstring | 18 | 3.71e-06 | 5.15e-05 | 18/18 | 18/18 |
| dijkstra | 151 | 7.41e-06 | 7.08e-05 | 151/151 | 151/151 |

Full per-position output: `stage1-logits-*.txt`.

## Greedy generation vs Hugging Face

`./target/release/rust-llm-engine generate --prompt "def fibonacci(n):" --max-tokens 40`
produced text identical to HF `model.generate(do_sample=False, max_new_tokens=40,
eos_token_id=151643)` (stored in `stage1-hf-greedy-fib_short.json`):

```
def fibonacci(n): 
    """Return the n-th Fibonacci number.

    The Fibonacci sequence is defined by:
    F(0) = 0, F(1) = 1, and for n >= 
```

## Injected bugs (testing the test, From Tin to Tokens ch. 36)

Prompt: fib_docstring (18 tokens). Full output in `stage1-injected-bugs.txt`.

| injected bug | worst rel-L2 | argmax changed | caught? |
|---|---:|---:|---|
| none (correct engine) | 3.71e-06 | 0/18 | passes |
| QK-norm before RoPE (Qwen3 order) | 1.51e-03 | 0/18 | yes, by rel-L2 only |
| RoPE rotate-half pairing (i, i+d/2) | 7.40e-01 | 2/18 | yes |
| RMSNorm eps outside the sqrt | 1.10e-02 | 1/18 | yes |

## Speed (not a benchmark)

No KV cache, 8 rayon threads, single runs, nothing else controlled:

- `generate --max-tokens 40`: 40 tokens in 179.02 s (0.22 tok/s). 184 s user, 130 s sys, first run after download.
- `generate --max-tokens 10`: 10 tokens in 7.77 s (1.29 tok/s). 22.0 s user, 4.7 s sys.
- One forward over 18 tokens: 8.25 s at 1 thread, 4.04 s at 4 threads, 2.07 s at 8 threads.

These are too noisy to quote. Stage 2 benchmarks properly.
