"""Generate HumanEval completions from the Rust engine's OpenAI-compatible API.

Settings copy lm-evaluation-harness v0.4.13's `humaneval` task, which is what
the Maincoder-1B model card says produced the published 76.22%:
  - prompt = the problem's `prompt` exactly (no chat template, no BOS)
  - greedy decoding (temperature 0), max 1024 new tokens
  - stop sequences: "\\nclass", "\\ndef", "\\n#", "\\nif", "\\nprint"
  - the program that is tested is prompt + completion

Resumable: completions already in the output file are skipped.

Usage (server running on :8000):
    PYTHONPATH=.venv/src/human-eval .venv/bin/python tools/humaneval/generate.py \
        --out bench/results/stage4-humaneval-samples.jsonl
"""

import argparse
import json
import pathlib
import time

from human_eval.data import read_problems
from openai import OpenAI

STOP = ["\nclass", "\ndef", "\n#", "\nif", "\nprint"]  # lm-eval humaneval.yaml
MAX_TOKENS = 1024


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None, help="only the first N problems")
    args = ap.parse_args()

    client = OpenAI(base_url=args.base_url, api_key="unused", timeout=3600)
    problems = read_problems()
    task_ids = list(problems)[: args.limit]

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(line)["task_id"] for line in out.read_text().splitlines() if line.strip()}

    started = time.time()
    for i, task_id in enumerate(task_ids):
        if task_id in done:
            continue
        prompt = problems[task_id]["prompt"]
        t0 = time.time()
        resp = client.completions.create(
            model="Maincoder-1B",
            prompt=prompt,
            max_tokens=MAX_TOKENS,
            temperature=0.0,
            stop=STOP,
        )
        secs = time.time() - t0
        choice = resp.choices[0]
        record = {
            "task_id": task_id,
            "completion": choice.text,
            "finish_reason": choice.finish_reason,
            "prompt_tokens": resp.usage.prompt_tokens,
            "completion_tokens": resp.usage.completion_tokens,
            "seconds": round(secs, 3),
        }
        with out.open("a") as f:
            f.write(json.dumps(record) + "\n")
        print(
            f"[{i + 1}/{len(task_ids)}] {task_id}: {resp.usage.completion_tokens} tokens in {secs:.1f}s "
            f"({choice.finish_reason}), elapsed {(time.time() - started) / 60:.1f} min",
            flush=True,
        )


if __name__ == "__main__":
    main()
