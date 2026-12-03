"""Cross-engine check, cheaply: would Hugging Face greedy decoding have
produced the same completion as the Rust engine?

Step-by-step HF generation needs hundreds of forward passes per problem, which
this 8 GB machine cannot do in reasonable time with a 4 GB float32 model. But
greedy decoding is deterministic, so one forward pass is enough: feed HF
`prompt + rust_completion` and check that at every completion position HF's
argmax is the token that actually comes next. If it is, HF greedy would have
generated exactly the same text (up to the stop sequence).

Caveat: the completion is re-tokenised from text, which can differ from the
token ids the engine generated. A mismatch is therefore "investigate", not
automatically "engine wrong"; the margin (top-1 minus top-2 logit) at the
mismatch is reported to tell a near-tie from a real disagreement.

Usage:
    PYTHONPATH=.venv/src/human-eval python3 tools/humaneval/hf_teacher_forced.py \
        bench/results/stage4-humaneval-samples.jsonl bench/results/stage4-hf-teacher-forced.jsonl [--tasks 0,1,2]
"""

import argparse
import json
import pathlib
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, ".venv/src/human-eval")
from human_eval.data import read_problems  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("samples")
    ap.add_argument("out")
    ap.add_argument("--model-dir", default="models/Maincoder-1B")
    ap.add_argument("--tasks", default=None)
    args = ap.parse_args()

    problems = read_problems()
    samples = {json.loads(l)["task_id"]: json.loads(l) for l in open(args.samples) if l.strip()}
    ids = list(samples)
    if args.tasks:
        ids = [f"HumanEval/{i}" for i in args.tasks.split(",")]

    out = pathlib.Path(args.out)
    done = set()
    if out.exists():
        done = {json.loads(l)["task_id"] for l in out.read_text().splitlines() if l.strip()}

    tok = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, trust_remote_code=True, dtype=torch.float32, attn_implementation="eager"
    ).eval()

    for task_id in ids:
        if task_id in done:
            continue
        prompt = problems[task_id]["prompt"]
        completion = samples[task_id]["completion"]
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        full = tok(prompt + completion, add_special_tokens=False)["input_ids"]
        record = {"task_id": task_id, "prompt_tokens": len(p_ids), "completion_tokens": len(full) - len(p_ids)}
        if full[: len(p_ids)] != p_ids:
            record["status"] = "prompt tokenises differently when joined"
        else:
            t0 = time.time()
            with torch.no_grad():
                logits = model(torch.tensor([full])).logits[0]
            record["seconds"] = round(time.time() - t0, 2)
            mismatches = []
            for i in range(len(p_ids) - 1, len(full) - 1):
                row = logits[i]
                top2 = torch.topk(row, 2)
                if int(top2.indices[0]) != full[i + 1]:
                    mismatches.append({
                        "position": i + 1 - len(p_ids),
                        "hf_argmax": int(top2.indices[0]),
                        "actual": full[i + 1],
                        "margin": round(float(top2.values[0] - row[full[i + 1]]), 5),
                    })
            record["mismatches"] = mismatches
            record["status"] = "agrees" if not mismatches else "differs"
        with out.open("a") as f:
            f.write(json.dumps(record) + "\n")
        print(f"{task_id}: {record['status']} ({record.get('seconds')}s)", flush=True)


if __name__ == "__main__":
    main()
