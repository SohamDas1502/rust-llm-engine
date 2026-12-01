# Stage 1: load the weights and generate

**Status:** working, and validated against Hugging Face to a relative L2 of at most 7.4e-6.
**Textbook chapters read:** From Tin to Tokens v1.0:
- ch. 1 (the two phases)
- ch. 20 (tokenisation and sampling)
- ch. 21 (weight loading)
- ch. 22 (the decode layer)
- ch. 23 (the autoregressive loop)
- ch. 36 (correctness validation)

## What was built

| File | What it does |
|---|---|
| `src/config.rs` | Reads `config.json`. It refuses anything we don't implement, such as RoPE scaling or untied embeddings. |
| `src/weights.rs` | Memory-maps `model.safetensors` and hands out zero-copy bf16 views. It checks every tensor's dtype and shape. |
| `src/ops.rs` | Hand-written kernels: bf16→f32, dot product, matmul, RMSNorm, RoPE, SiLU and softmax, plus unit tests. |
| `src/model.rs` | The Maincoder forward pass. |
| `src/sampler.rs` | Greedy, temperature and top-p sampling, with a tiny seeded random number generator. |
| `src/main.rs` | The CLI: `generate` and `logits`. |
| `tools/reference_logits.py` | Runs the same prompt through Hugging Face `transformers` in float32. |
| `tools/compare_logits.py` | Compares the two sets of logits position by position. |

Run it:
```
cargo run --release -- generate --prompt "def fibonacci(n):"
cargo run --release -- generate --prompt-file tools/prompts/dijkstra.txt --temperature 0.2 --top-p 0.95 --seed 1
```

## Verified facts about the model (not guessed)

Sources:
- `config.json` and `modelling_maincoder.py` from `Maincode/Maincoder-1B`, revision `088ec98`
- the safetensors header itself

| | |
|---|---|
| Architecture | `MaincoderForCausalLM`, a custom class (not Llama or Qwen) |
| Layers | 32 |
| Hidden size | 1536 |
| MLP size | 4096 (read from `intermediate_size_mlp`) |
| Heads | 16 query heads, 4 KV heads (GQA, 4:1), head_dim 96 |
| RoPE | theta 1,000,000, adjacent-pair convention, no scaling |
| Norms | RMSNorm with eps 1e-5, plus QK-norm applied *after* RoPE |
| Vocab | 151,936; the tokenizer uses 151,665 of these, and the rest are padding rows |
| Embeddings | tied: the embedding table is also the LM head, and there is no `lm_head` tensor in the file |
| Weights | 354 tensors, all bf16, 1,026,203,136 parameters, 2.05 GB |
| Special tokens | no BOS token; EOS = `<\|endoftext\|>` (151643) |

## Key ideas, in plain English

**mmap and bf16.** The file is 2 GB of bf16 numbers, and the laptop has 8 GB.
- Converting everything to f32 up front would need 4 GB more. Instead we *map* the file into memory, and the OS pages bytes in when we touch them.
- The weights stay bf16, and each row is widened to f32 just before it is used.
- Widening is exact: a bf16 is literally the top 16 bits of an f32, so we shift it left by 16.
- Measured peak memory footprint was **117 MB** of private memory. The 2 GB of weights are counted as file-backed pages, not as our allocation.

**The forward pass.** Each token becomes a 1536-number vector (its "hidden state"), which goes through 32 identical layers. Each layer does two things:
1. **Attention.** Each token looks back at earlier tokens and pulls in information from them.
2. **MLP.** Each token is transformed on its own.

Both blocks are *pre-norm* (normalise, compute, add back to the input) and *residual* (the `h = h + ...` lines). The residual is the main highway information travels along. At the end there is one more RMSNorm, then a projection onto all 151,936 vocabulary entries, which gives the **logits**: one score per possible next token.

**RMSNorm.** Divide a vector by its root-mean-square so its scale stays stable, then multiply by a learned per-dimension weight.
- eps must go *inside* the square root.
- With eps outside the square root, our test shows a 1e-2 error.

**RoPE (rotary position embedding).** Attention on its own has no idea of word order, so RoPE rotates each query and key vector by an angle that grows with position.
- Pairs of numbers are treated as 2-D points and rotated. Different pairs rotate at different speeds (fast pairs encode local position, slow pairs encode long range).
- **Why rotation:** the dot product of two rotated vectors depends only on the *difference* in their angles, so attention scores depend on *relative* position. The unit test `rope_dot_product_depends_only_on_relative_position` checks exactly this.
- **Pairing convention:** Maincoder pairs (0,1), (2,3), and so on. HF's Llama code pairs (0,48), (1,49), and so on ("rotate_half"). Using the wrong one gives a 0.74 relative error, yet still produced the right greedy token for 16 of 18 positions.

**QK-norm.** An extra RMSNorm on each head's query and key, which keeps attention scores from blowing up during training.
- Maincoder applies it after RoPE. Qwen3, and the textbook's layer recipe, apply it before.
- Getting the order wrong changes the logits by only 1.5e-3 and changed **no** greedy tokens in our test.
- So a check that only compares generated text would never catch this bug.

**GQA (grouped-query attention).** There are 16 query heads but only 4 key/value heads, and query head `h` uses KV head `h / 4`.
- This cuts the K/V memory by 4×.
- It will matter in Stage 2, because the KV cache stores only the 4 KV heads.

**SwiGLU MLP.** `down( silu(gate(x)) * up(x) )`. The `gate` branch decides how much of the `up` branch gets through.

**Tied embeddings.** The same 151,936 × 1536 table:
- turns token ids into vectors at the start (a lookup)
- turns vectors back into logits at the end (a matmul)

That LM-head matmul is 233M multiply-adds, about as much as 10 transformer layers. So during generation we compute it for the **last position only**.

**Sampling.**
- Greedy takes the argmax.
- Temperature divides the logits (below 1 sharpens the distribution, above 1 flattens it).
- Top-p keeps the smallest set of most-likely tokens whose probabilities add up to p, then draws from that set.
- The order (temperature, then softmax, then top-p) matches HF, which matters when comparing engines (ch. 20).

**Why it's slow without a KV cache.** To generate token 41 we recompute all 40 previous tokens through all 32 layers, even though their keys and values haven't changed. Total work grows with the *square* of the length. Stage 2 stores each token's K and V once, so each new token costs one token's worth of work.

## How correctness was checked

Following ch. 36, I compared **logits, not sampled text**, against a **different implementation**: HF `transformers` running Maincode's own `modelling_maincoder.py` in float32. The metric is relative L2 = ‖rust − ref‖ / ‖ref‖.

| prompt | tokens | worst rel-L2 | argmax agree |
|---|---:|---:|---:|
| `def fibonacci(n):` | 4 | 2.6e-6 | 4/4 |
| fibonacci with docstring | 18 | 3.7e-6 | 18/18 |
| Dijkstra with docstring | 151 | 7.4e-6 | 151/151 |

- The top-5 tokens agree at every position, and 40 tokens of greedy generation match HF exactly.
- An error around 1e-6 is what float32 rounding over 32 layers should produce. Much smaller (below 1e-8) would suggest the two sides weren't independent; ch. 36 makes the same point.

**Testing the test.** I injected three realistic bugs, and all three were caught (see `bench/results/stage1-injected-bugs.txt`):

| bug | worst rel-L2 | greedy tokens changed |
|---|---:|---:|
| QK-norm before RoPE | 1.5e-3 | 0 / 18 |
| rotate-half RoPE | 7.4e-1 | 2 / 18 |
| eps outside sqrt | 1.1e-2 | 1 / 18 |

Note that position 0 is identical under both RoPE bugs, because rotating by angle 0 does nothing. A one-token test cannot catch a RoPE bug.

## Surprises

1. **It's a custom architecture.** It is close to Qwen3 but not the same (QK-norm order and RoPE pairing), so plain Llama or Qwen code would run and quietly be wrong.
2. **The QK-norm order bug is nearly invisible.** It shifts logits by about 0.1% and changed no tokens in our test. Only the logit comparison found it.
3. **`generation_config.json` lists four EOS ids: 151643, 128001, 128008 and 128009.** The last three look like Llama-3's EOS ids copied over, but in this Qwen2 vocabulary they are the ordinary tokens `" отно"`, `"페이지"` and `"ナル"`.
   - HF `generate()` would stop generation if the model ever emitted one.
   - That's rare in Python code, but possible inside strings. Worth remembering when we compare HumanEval scores in Stage 4.
   - We stop only on 151643, and so does the reference script.
4. **Speed numbers are very noisy here.**
   - 40 tokens took 179 s (0.22 tok/s), with 130 s of that in *system* time; 10 tokens ran at 1.29 tok/s.
   - At 1 thread, one 18-token forward took 8.3 s of wall time but only 3.7 s of CPU. The difference looks like the OS paging weights back in from SSD on an 8 GB machine.
   - I have **not** recorded these as benchmarks. Stage 2 will measure properly (warm-up, repeats, prefill and decode separately).
5. The model card says the 76.22% HumanEval was run in **float32** with lm-evaluation-harness, which matches our f32 compute path.

## Questions you might be asked

- Why mmap instead of reading the file? Why keep weights as bf16?
- Why does `dot()` keep 8 separate sums? (Floating-point addition isn't associative, so the compiler won't use SIMD on a single running sum.)
- Why compute the RoPE angles in f64?
- What does the causal mask do, and where is it in the code? (`scores[..=t]`)
- How would you know if RoPE were wrong, given the output still looks fluent?
- What will the KV cache store, and why must keys be cached *after* RoPE and QK-norm?
