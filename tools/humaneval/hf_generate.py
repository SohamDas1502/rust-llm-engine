"""Cross-engine check: generate HumanEval completions with Hugging Face
transformers (float32, greedy), the way lm-evaluation-harness's HF backend
does, so they can be compared with the Rust engine's completions problem by
problem (From Tin to Tokens ch. 36, "cross-engine comparison").

What it copies from lm-eval v0.4.13 (`HFLM.generate_until`):
  - prompt tokenised without special tokens (Maincoder has no BOS)
  - greedy, max 1024 new tokens
  - stop strings: humaneval.yaml's list plus the EOS string "<|endoftext|>",
    checked on the decoded text; the output is cut at the first one
  - `model.generate` is NOT given eos_token_id, so the model's
    generation_config applies: [151643, 128001, 128008, 128009]
What it does not copy: batch size 32 with left padding (this runs batch 1).

Usage (needs ~4.5 GB free RAM; stop the Rust server first):
    PYTHONPATH=.venv/src/human-eval python3 tools/humaneval/hf_generate.py \
        --out bench/results/stage4-hf-samples.jsonl [--tasks 0,5,10]
"""

import argparse
import json
import pathlib
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

sys.path.insert(0, ".venv/src/human-eval")
from human_eval.data import read_problems  # noqa: E402

STOP = ["\nclass", "\ndef", "\n#", "\nif", "\nprint"]


class StopOnStrings(StoppingCriteria):
    def __init__(self, tok, prompt_len, stops):
        self.tok, self.prompt_len, self.stops = tok, prompt_len, stops

    def __call__(self, input_ids, scores, **kwargs):
        text = self.tok.decode(input_ids[0, self.prompt_len:])
        return any(s in text for s in self.stops)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="models/Maincoder-1B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", default=None, help="comma-separated problem numbers; default all")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, trust_remote_code=True, dtype=torch.float32, attn_implementation="eager"
    ).eval()
    stops = STOP + [tok.decode([tok.eos_token_id])]
    print("generation_config eos:", model.generation_config.eos_token_id, "stop strings:", stops, flush=True)

    problems = read_problems()
    ids = list(problems)
    if args.tasks:
        ids = [f"HumanEval/{i}" for i in args.tasks.split(",")]

    out = pathlib.Path(args.out)
    done = set()
    if out.exists():
        done = {json.loads(line)["task_id"] for line in out.read_text().splitlines() if line.strip()}

    for task_id in ids:
        if task_id in done:
            continue
        prompt = problems[task_id]["prompt"]
        enc = tok(prompt, return_tensors="pt", add_special_tokens=False)
        n = enc.input_ids.shape[1]
        t0 = time.time()
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=1024,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                stopping_criteria=StoppingCriteriaList([StopOnStrings(tok, n, stops)]),
            )
        new = gen[0, n:].tolist()
        text = tok.decode(new)
        for s in stops:  # lm-eval cuts the text at each stop string
            text = text.split(s)[0]
        ended_on = new[-1] if new else None
        record = {
            "task_id": task_id,
            "completion": text,
            "completion_tokens": len(new),
            "last_token": ended_on,
            "stopped_on_stray_eos": ended_on in (128001, 128008, 128009),
            "seconds": round(time.time() - t0, 2),
        }
        with out.open("a") as f:
            f.write(json.dumps(record) + "\n")
        print(f"{task_id}: {len(new)} tokens, {record['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
