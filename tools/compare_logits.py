"""Compare Rust logits against the Hugging Face reference.

Usage:
    python3 tools/compare_logits.py out/ref_fib out/rust_fib

For every prompt position it reports:
  - rel-L2  = ||rust - ref||_2 / ||ref||_2   (From Tin to Tokens ch. 36's metric)
  - max |rust - ref|
  - whether the argmax (greedy next token) agrees
  - overlap of the top-5 token sets
Exits non-zero if token ids differ, any argmax differs, or rel-L2 > 1e-3.
"""

import json
import pathlib
import sys

import numpy as np

TOP_K = 5
REL_L2_LIMIT = 1e-3  # ch. 36: correct FP32/FP16 stacks land well below; 1e-2 is a bug


def load(prefix):
    p = pathlib.Path(prefix)
    meta = json.loads(p.with_suffix(".json").read_text())
    data = np.frombuffer(p.with_suffix(".bin").read_bytes(), dtype="<f4").reshape(meta["shape"])
    return meta, data.astype(np.float64)


def main():
    ref_meta, ref = load(sys.argv[1])
    rs_meta, rs = load(sys.argv[2])

    ok = True
    if ref_meta["tokens"] != rs_meta["tokens"]:
        print("TOKEN IDS DIFFER")
        print(" ref :", ref_meta["tokens"])
        print(" rust:", rs_meta["tokens"])
        sys.exit(1)

    n = ref.shape[0]
    print(f"prompt tokens: {n}, vocab: {ref.shape[1]}")
    print(f"{'pos':>4} {'rel-L2':>10} {'max|diff|':>10} {'argmax':>14} {'top5 overlap':>12}")
    worst_rel, worst_abs = 0.0, 0.0
    for t in range(n):
        r, x = ref[t], rs[t]
        rel = np.linalg.norm(x - r) / np.linalg.norm(r)
        mad = np.max(np.abs(x - r))
        a_ref, a_rs = int(r.argmax()), int(x.argmax())
        top_ref = set(np.argsort(-r)[:TOP_K].tolist())
        top_rs = set(np.argsort(-x)[:TOP_K].tolist())
        overlap = len(top_ref & top_rs)
        agree = "same" if a_ref == a_rs else f"{a_ref}!={a_rs}"
        print(f"{t:>4} {rel:>10.2e} {mad:>10.2e} {agree:>14} {overlap:>10}/{TOP_K}")
        worst_rel, worst_abs = max(worst_rel, rel), max(worst_abs, mad)
        if a_ref != a_rs or rel > REL_L2_LIMIT:
            ok = False

    last = n - 1
    order = np.argsort(-ref[last])[:TOP_K]
    print(f"\ntop-{TOP_K} at last position (token id: ref logit / rust logit):")
    for i in order:
        print(f"  {int(i):>6}: {ref[last, i]:+.5f} / {rs[last, i]:+.5f}")

    print(f"\nworst rel-L2 {worst_rel:.2e}, worst max|diff| {worst_abs:.2e}")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
