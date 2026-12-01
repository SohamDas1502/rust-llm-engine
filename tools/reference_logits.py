"""Produce reference logits for a prompt with Hugging Face transformers.

This is the independent implementation the Rust engine is checked against
(From Tin to Tokens ch. 36: compare against a *different* implementation of the
same checkpoint, and compare logits rather than sampled tokens).

The model runs in float32: the bf16 weights are widened to f32 exactly, which is
the same datapath the Rust engine uses, so the only expected differences are
summation order and transcendental-function rounding.

Usage:
    python3 tools/reference_logits.py --prompt-file tools/prompts/fib.txt --out out/ref_fib
    python3 tools/reference_logits.py --prompt "def fibonacci(n):" --out out/ref --generate 40

Writes <out>.bin (float32 little-endian, shape [n_tokens, vocab]) and <out>.json.
Note: trust_remote_code runs Maincode's modelling_maincoder.py from the model
directory. Read it before running (it is plain model code).
"""

import argparse
import json
import pathlib
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="models/Maincoder-1B")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--prompt")
    g.add_argument("--prompt-file")
    ap.add_argument("--out", required=True, help="output path prefix")
    ap.add_argument("--generate", type=int, default=0, help="also greedy-generate this many tokens")
    args = ap.parse_args()

    prompt = args.prompt if args.prompt is not None else pathlib.Path(args.prompt_file).read_text()

    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        trust_remote_code=True,
        torch_dtype=torch.float32,
        attn_implementation="eager",
        low_cpu_mem_usage=True,
    ).eval()

    ids = tok(prompt, add_special_tokens=False)["input_ids"]
    with torch.no_grad():
        t0 = time.time()
        logits = model(torch.tensor([ids])).logits[0].float().contiguous()
        dt = time.time() - t0

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".bin").write_bytes(logits.numpy().astype("<f4").tobytes())
    meta = {
        "prompt": prompt,
        "tokens": ids,
        "shape": list(logits.shape),
        "dtype": "float32",
        "source": "transformers",
        "transformers_version": __import__("transformers").__version__,
        "torch_version": torch.__version__,
        "forward_seconds": dt,
    }

    if args.generate:
        with torch.no_grad():
            gen = model.generate(
                torch.tensor([ids]),
                max_new_tokens=args.generate,
                do_sample=False,
                # Stop only on <|endoftext|>, like the Rust engine. The repo's
                # generation_config.json also lists 128001/128008/128009, which
                # are ordinary tokens in this vocabulary (see notes/stage-1.md).
                eos_token_id=tok.eos_token_id,
                pad_token_id=tok.eos_token_id,
            )
        new = gen[0, len(ids):].tolist()
        meta["greedy_tokens"] = new
        meta["greedy_text"] = tok.decode(new)

    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {out}.bin/.json: {len(ids)} tokens, forward {dt:.2f}s")


if __name__ == "__main__":
    main()
