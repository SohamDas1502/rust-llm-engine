#!/bin/sh
# Stage 2 benchmarks: what the KV cache (and mlock) buy.
# Usage: sh bench/run_stage2.sh   (from the repo root, after cargo build --release)
set -e
BIN=./target/release/rust-llm-engine
OUT=bench/results/stage2.jsonl
LOG=bench/results/stage2-log.txt
: > "$OUT"
{
  sh bench/env.sh
  echo
  echo "== memory bandwidth"
  $BIN bench-memory --repeats 10 --out $OUT
  echo "== KV cache ON, 18-token prompt, 64 new tokens"
  $BIN bench --prompt-file tools/prompts/fib_docstring.txt --gen-tokens 64 --repeats 3 --label "cache-on short" --out $OUT
  echo "== KV cache ON, 151-token prompt, 128 new tokens"
  $BIN bench --prompt-file tools/prompts/dijkstra.txt --gen-tokens 128 --repeats 3 --label "cache-on long" --out $OUT
  echo "== KV cache OFF, 18-token prompt, 64 new tokens"
  $BIN bench --prompt-file tools/prompts/fib_docstring.txt --gen-tokens 64 --repeats 3 --no-cache --label "cache-off short" --out $OUT
  echo "== KV cache ON, mlock OFF, 18-token prompt, 16 new tokens"
  $BIN bench --prompt-file tools/prompts/fib_docstring.txt --gen-tokens 16 --repeats 1 --no-mlock --label "cache-on no-mlock short" --out $OUT
  echo
  sh bench/env.sh | grep -E "swap|memory"
} 2>&1 | tee "$LOG"
