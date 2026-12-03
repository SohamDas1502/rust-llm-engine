# Stage 4: HumanEval

**Result:** **pass@1 = 125/164 = 76.22%**, greedy, through our own engine and HTTP server. Maincode publishes **0.7622** for Maincoder-1B. That is the **same number**, so there is no gap to explain.
**Textbook chapters read:** From Tin to Tokens v1.0:
- ch. 20 (stop strings, the detokeniser hold-back)
- ch. 36 (cross-engine comparison, "task benchmarks with confidence intervals", testing the test)

## What was run

1. `cargo run --release -- serve`: the stage 3 server. bf16 weights, f32 compute, mlock, at commit `26d1c5a`.
2. `tools/humaneval/generate.py` sends all 164 HumanEval prompts to `POST /v1/completions` and saves the completions. Raw output: `bench/results/stage4-humaneval-samples.jsonl`.
3. `tools/humaneval/evaluate.sh` scores them with **OpenAI's official `human-eval` harness** (unmodified, commit `b9453e8`) inside a macOS sandbox. Per-problem results: `stage4-humaneval-samples_results.jsonl`.
4. `tools/humaneval/analyze.py` produces the summary: `stage4-humaneval-summary.txt`.

```
cargo run --release -- serve &
PYTHONPATH=.venv/src/human-eval .venv/bin/python tools/humaneval/generate.py --out bench/results/stage4-humaneval-samples.jsonl
sh tools/humaneval/evaluate.sh bench/results/stage4-humaneval-samples.jsonl
python3 tools/humaneval/analyze.py bench/results/stage4-humaneval-samples.jsonl
```

Machine: Apple M1, 8 GB RAM, macOS 14.6.1, on battery. Generation took **51 minutes** (median 16.8 s per problem).

## Matching the published setup exactly

The model card says the 76.22% came from EleutherAI's **lm-evaluation-harness**, `--tasks humaneval`, `dtype=float32`, seed 42. I read lm-eval v0.4.13's `humaneval.yaml` and `utils.py` and copied them:

| Setting | lm-eval `humaneval` | Ours |
|---|---|---|
| Prompt | the problem's `prompt`, as is | same (raw `/v1/completions`, no chat template, no BOS) |
| Decoding | greedy (`do_sample: false`) | `temperature: 0` |
| Max new tokens | 1024 | 1024 |
| Stop sequences | `\nclass`, `\ndef`, `\n#`, `\nif`, `\nprint` | same, matched on text by the detokeniser |
| Program tested | `prompt + completion`, then `test` + `check(entry_point)` | same (human-eval builds it identically) |
| Precision | float32 | bf16 weights widened exactly to f32, f32 compute |
| Scorer | HF `evaluate`'s `code_eval` (3 s timeout) | OpenAI `human-eval` (3 s timeout), same tests |

Two things were **not** identical:
- lm-eval ran batch 32 with left padding; we run batch 1.
- lm-eval stops on the stray EOS ids from `generation_config.json` (see below); we don't.

Neither ended up mattering for the score.

## Is the run trustworthy? Four checks

1. **The scorer works.** HumanEval's own reference solutions score **1.000** through `evaluate.sh`, and a deliberately broken set (`return None` everywhere) scores **0.000**. ch. 36: test the test before trusting it.
2. **The engine computes the same model as Hugging Face.** Stages 1–2 showed logits match HF float32 to a relative L2 of at most 7.4e-6, with the same argmax at every position.
3. **Cross-engine, problem by problem.** Would Hugging Face greedy decoding have written the same 164 completions?
   - Running HF generation token by token was not possible on this laptop (see Surprises).
   - Greedy decoding is deterministic, though, so one forward pass per problem answers it. `tools/humaneval/hf_teacher_forced.py` feeds HF float32 `prompt + our completion` and checks that HF's argmax at every completion position is the token that follows.
   - **Result: 164/164 agree** (`stage4-hf-teacher-forced-summary.txt`). 162 agree at every token. In the other 2 (HumanEval/50 and /143), only the *final* token differs, because of re-tokenisation: our engine generated `'])\n\n\n'` (which is also HF's choice), the stop sequence then cut the text at `'])\n\n'`, and re-tokenising that truncated text gives a different last token.
   - The one HF generation that did finish (HumanEval/0) produced byte-identical text.
4. **Stray EOS tokens.** `generation_config.json` lists 128001, 128008 and 128009 as EOS. In this vocabulary those are the ordinary tokens `" отно"`, `"페이지"` and `"ナル"` (found in stage 1).
   - lm-eval's HF backend does not override `eos_token_id`, so its runs *would* stop if the model emitted one.
   - None of our 164 completions contains those strings, so this could not have changed the score here.

## The result

```
pass@1 = 125/164 = 76.22%   (95% CI ±6.5 points: 69.7–82.7%)
finish reasons: all 164 ended on a stop sequence (none hit 1024 tokens)
completion tokens: median 55, mean 63, max 353
```

- The confidence interval shows how much the score could move from problem sampling alone. With 164 problems, ±6.5 points is noise (ch. 36).
- So "exactly 76.22%" should be read as "the same 125 problems pass". It is not evidence that this engine is better or worse than any other within a few points.

**The 39 failures** (`stage4-humaneval-summary.txt`):
- Mostly wrong answers caught by an `assert` (21 bare `AssertionError`, plus asserts with messages like "Test 3").
- Some runtime errors (`pop from empty list`, `list index out of range`, a `NoneType` comparison).
- One NameError (calls `is_prime` without defining it).
- One timeout (HumanEval/39, `prime_fib`).
  - Timeouts can depend on the machine, so I re-scored with a 10 s limit. It still times out, and the score stays 76.22% (two 3 s runs and one 10 s run all agree).
  - Reading the code shows why: its inner loop always picks `fib_num = 1`, which isn't prime, so `count` never increases. It is an infinite loop, a real model error.

Reading a few, they are genuine model mistakes:
- HumanEval/32 returns `None` when no root is found.
- HumanEval/163 re-declares the function at column 0 (so the `\ndef` stop sequence never triggers) and ignores the case `a > b`.
- HumanEval/129 brute-forces permutations and returns the wrong path.

## Surprises

- **The sandbox fought back twice before it worked.** macOS's `sandbox-exec` matches *real* paths, and `/tmp` and `/var` are symlinks into `/private`. Then Python's multiprocessing put its Unix sockets inside the long temp path and hit macOS's 104-byte socket-path limit. Both fixes are commented in `evaluate.sh`.
- **human-eval is hard to install now.** Its `setup.py` imports `pkg_resources` (removed from recent setuptools) and declares an invalid script entry point. I use the official source tree directly via `PYTHONPATH`, unmodified. The latest commit also already has the famous `exec` line uncommented. Older versions shipped it commented out.
- **Hugging Face could not do the cross-check by generation on this laptop.** float32 HF needs ~4 GB. With other apps running, the process was swapped down to 260 MB resident and managed one problem in 20 minutes. The teacher-forced check below gets the same answer with one forward pass per problem.

## Questions you might be asked

- How did you make sure your numbers are comparable to Maincode's?
- What is pass@1, and why greedy?
- Why is the stop-sequence handling part of the *engine's* correctness?
- What does a ±6.5-point confidence interval mean for comparing two models on HumanEval?
- How do you run model-generated code safely?
