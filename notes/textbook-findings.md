# From Tin to Tokens: findings

Edition read: **v1.0** (release `v1.0`, 2026-08-13), from github.com/MaincodeHQ/from-tin-to-tokens.
`ERRATA.md` listed no confirmed errata when this was written (2026-12-01). Each entry below is a possible erratum, and none has been filed yet.

## 1. QK-norm order is presented as universal; Maincoder-1B uses the opposite order

- **Where:** ch. 22 "The Decode Layer".
  - p. 108: "Several recent models, Qwen3 included, apply RMSNorm to each attention head's query and key vectors before RoPE".
  - p. 109, "Assembling the layer": step 3 is per-head QK-norm and step 4 is RoPE.
- **What's unclear:** the claim is correct for Qwen3. But the step list reads as the canonical layer, and Maincode's own Maincoder-1B does the reverse. `modelling_maincoder.py` (`MaincoderAttention.forward`) calls `apply_rotary_emb` first and then `q_norm`/`k_norm`.
  - This also changes what the KV cache must store: keys after RoPE **and** QK-norm.
  - The figure caption on p. 107 only says "after RoPE".
- **Why it matters (measured):** in this repo, using the Qwen3 order on Maincoder gives a logit rel-L2 of 1.5e-3 and changes 0 of 18 greedy tokens (`bench/results/stage1-injected-bugs.txt`).
  - It is exactly the kind of near-invisible bug ch. 36 warns about.
  - A one-line note would help: the order is model-specific, so check the reference code. It could even cite Maincoder as the counter-example.
- **Kind:** unclear explanation.

## 2. Direction of "truncating ... rounding to nearest even" in the BF16 → FP32 paragraph

- **Where:** ch. 21, p. 104: "BF16 to FP32 is trivial in one direction, since BF16 is the top 16 bits of an FP32. Truncating is cheap and rounding to nearest even is correct."
- **What's unclear:** widening BF16 → FP32 is exact (a 16-bit shift) and involves no rounding at all. Truncation versus round-to-nearest-even only applies to the *other* direction, FP32 → BF16.
  - As written, the second sentence reads as if it applies to the widening named in the first.
  - Suggested wording: "...the top 16 bits of an FP32, so widening is an exact shift. Narrowing FP32 → BF16 can truncate cheaply, but round-to-nearest-even is correct (see ch. 22)."
- **Kind:** unclear explanation.

## Data points that agree with the book

- ch. 36's error scale: our f32 engine against an f32 Hugging Face reference gives logit rel-L2 between 8e-7 and 7.4e-6 over 151 positions.
  - That is above the book's "below 1e-8 means the reference isn't independent" alarm, and far below its 1e-2 "bug" level.
  - The book's table has no FP32-datapath row; these numbers could serve as one.
- ch. 22's warning that the wrong RoPE pairing is "fluent locally and wrong globally" is borne out. With rotate-half pairing, rel-L2 was 0.74, yet the greedy token still matched at 16 of 18 positions.
