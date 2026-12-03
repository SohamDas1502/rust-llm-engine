#!/bin/sh
# Stage 5 benchmarks: each optimisation against the stage 2 baseline, same
# binary, same prompts, same settings (KV cache on, mlock on, 8 threads,
# greedy, EOS ignored, 1 warm-up + 3 timed runs).
# Usage: sh bench/run_stage5.sh   (from the repo root, after cargo build --release)
set -e
BIN=./target/release/rust-llm-engine
OUT=bench/results/stage5.jsonl
LOG=bench/results/stage5-log.txt
: > "$OUT"
{
  sh bench/env.sh
  echo
  echo "== memory bandwidth"
  $BIN bench-memory --repeats 10 --out $OUT
  for cfg in "--kernel baseline|baseline bf16" "--kernel tuned|tuned bf16" "--kernel tuned --int8|tuned int8"; do
    flags=${cfg%%|*}; name=${cfg##*|}
    echo "== $name: 18-token prompt, 64 new tokens"
    $BIN $flags bench --prompt-file tools/prompts/fib_docstring.txt --gen-tokens 64 --repeats 3 --label "$name short" --out $OUT
    echo "== $name: 151-token prompt, 128 new tokens"
    $BIN $flags bench --prompt-file tools/prompts/dijkstra.txt --gen-tokens 128 --repeats 3 --label "$name long" --out $OUT
  done
  echo
  sh bench/env.sh | grep -E "swap|memory"
} 2>&1 | tee "$LOG"
