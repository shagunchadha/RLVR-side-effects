#!/usr/bin/env bash
# M3b-I (amendment 19, Tier 2): prompt-end probes predicting each valid B1-I trace's sampled answer. The per-sentence
# settle pass (M3a-I) is Tier 3 and waits for the gate.
source "$(dirname "$0")/common.sh"
for ck in rlvr dpo sft; do
  only_weights "$ck"
  ismoke M3P "$ck" --job M3 --ckpt "$ck" --probes-only --limit 40
  HF_HUB_CACHE="$W/$ck" istep M3P --job M3 --ckpt "$ck" --probes-only
  drop_weights "$ck"
done
echo "=== $(date +%T) M3b-I done"
