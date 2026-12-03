#!/bin/sh
# Correctness of each stage 5 configuration against the Hugging Face fp32
# reference logits (tools/reference_logits.py must have written out/ref_*).
# ch. 37: "every performance claim is paired with a correctness result for
# the same configuration".
BIN=./target/release/rust-llm-engine
for cfg in "--kernel tuned|tuned-bf16" "--kernel tuned --int8|tuned-int8"; do
  flags=${cfg%%|*}; name=${cfg##*|}
  for p in fib_short fib_docstring dijkstra; do
    for mode in prefill incremental; do
      extra=""; [ $mode = incremental ] && extra=--incremental
      $BIN $flags logits --prompt-file tools/prompts/$p.txt --out out/s5_${name}_${mode}_$p $extra 2>/dev/null
      python3 tools/compare_logits.py out/ref_$p out/s5_${name}_${mode}_$p > bench/results/stage5-logits-$name-$mode-$p.txt
      printf "%-11s %-11s %-13s %s | argmax mismatches %s, top-5 overlap min %s\n" "$name" "$mode" "$p" \
        "$(grep worst bench/results/stage5-logits-$name-$mode-$p.txt)" \
        "$(grep -c '!=' bench/results/stage5-logits-$name-$mode-$p.txt)" \
        "$(awk '$NF ~ /\/5$/ {split($NF,a,"/"); if (min=="" || a[1]<min) min=a[1]} END {print min "/5"}' bench/results/stage5-logits-$name-$mode-$p.txt)"
    done
  done
done
