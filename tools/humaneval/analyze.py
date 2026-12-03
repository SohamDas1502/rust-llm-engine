"""Summarise a HumanEval run: pass@1, how generations ended, failure types.

Usage:
    python3 tools/humaneval/analyze.py bench/results/stage4-humaneval-samples.jsonl
(expects <samples>_results.jsonl from evaluate.sh next to it)
"""

import collections
import json
import math
import pathlib
import statistics
import sys


def load(path):
    return [json.loads(line) for line in pathlib.Path(path).read_text().splitlines() if line.strip()]


def main():
    samples_path = pathlib.Path(sys.argv[1])
    samples = {s["task_id"]: s for s in load(samples_path)}
    results = load(samples_path.with_name(samples_path.stem + "_results.jsonl"))

    n = len(results)
    passed = sum(r["passed"] for r in results)
    p = passed / n
    # Normal-approximation 95% interval for a proportion over n problems: how
    # much the score could move from problem sampling alone (ch. 36: "a 1-point
    # difference on a 200-question benchmark is noise").
    half = 1.96 * math.sqrt(p * (1 - p) / n)
    print(f"pass@1 = {passed}/{n} = {100 * p:.2f}%   (95% CI ±{100 * half:.1f} points: {100 * (p - half):.1f}–{100 * (p + half):.1f}%)")

    finish = collections.Counter(s.get("finish_reason") for s in samples.values())
    print(f"finish reasons: {dict(finish)}")
    toks = [s["completion_tokens"] for s in samples.values()]
    secs = [s["seconds"] for s in samples.values()]
    print(
        f"completion tokens: median {statistics.median(toks)}, mean {statistics.mean(toks):.1f}, max {max(toks)}; "
        f"seconds per problem: median {statistics.median(secs):.1f}, total {sum(secs) / 60:.1f} min"
    )

    kinds = collections.Counter()
    for r in results:
        if r["passed"]:
            continue
        res = r["result"]
        if res.startswith("failed: "):
            res = res[len("failed: "):]
            kind = "AssertionError (wrong answer)" if res == "" else res.split(":")[0][:60]
        else:
            kind = res
        kinds[kind] += 1
    print("failures by type:")
    for k, c in kinds.most_common():
        print(f"  {c:3d}  {k}")

    failed = [r["task_id"] for r in results if not r["passed"]]
    print(f"failed tasks ({len(failed)}): {' '.join(t.split('/')[1] for t in failed)}")
    hit_length = [t for t, s in samples.items() if s.get("finish_reason") == "length"]
    if hit_length:
        print(f"hit max_tokens: {' '.join(t.split('/')[1] for t in hit_length)}")


if __name__ == "__main__":
    main()
