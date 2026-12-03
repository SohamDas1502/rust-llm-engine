#!/bin/sh
# Score HumanEval samples with OpenAI's official harness, inside a macOS
# sandbox: no network, and no file writes outside a scratch directory.
#
# Usage: sh tools/humaneval/evaluate.sh bench/results/stage4-humaneval-samples.jsonl
# Writes <samples>_results.jsonl next to the input (per-problem pass/fail).
# TIMEOUT=<seconds> overrides the per-problem time limit (default 3.0, as in
# human-eval and lm-eval); a non-default run writes _results_t<seconds>.jsonl.
#
# human-eval is used unmodified from github.com/openai/human-eval @ b9453e8
# (cloned into .venv/src/human-eval; see notes/stage-4.md for setup).
set -e
SAMPLES=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
# A short path under /tmp: multiprocessing puts Unix sockets in TMPDIR and
# macOS limits socket paths to 104 bytes, which /var/folders/... exceeds.
SB=$(mktemp -d /tmp/he.XXXXXX)
# The sandbox matches real paths, and on macOS /tmp is a symlink to
# /private/tmp, so resolve the scratch dir before handing it over.
SB=$(cd "$SB" && pwd -P)
cp "$SAMPLES" "$SB/samples.jsonl"

TMPDIR="$SB" PYTHONPATH="$ROOT/.venv/src/human-eval" PYTHONDONTWRITEBYTECODE=1 \
  sandbox-exec -f "$ROOT/tools/humaneval/sandbox.sb" -D SANDBOX_DIR="$SB" \
  "$ROOT/.venv/bin/python" -c '
import sys
from human_eval.evaluation import evaluate_functional_correctness
print(evaluate_functional_correctness(sys.argv[1], k=[1], n_workers=4, timeout=float(sys.argv[2])))
' "$SB/samples.jsonl" "${TIMEOUT:-3.0}"

SUFFIX=""; [ -n "$TIMEOUT" ] && SUFFIX="_t$TIMEOUT"
cp "$SB/samples.jsonl_results.jsonl" "${SAMPLES%.jsonl}_results$SUFFIX.jsonl"
rm -rf "$SB"
echo "per-problem results: ${SAMPLES%.jsonl}_results$SUFFIX.jsonl"
