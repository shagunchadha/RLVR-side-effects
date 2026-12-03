#!/usr/bin/env bash
# M3a-I (amendment 19, Tier 3; gate passed on Dec 3): B1-I's response readout after every pre-answer sentence of every
# valid B1-I trace, and P(wrap-up) at the sentence starts. Needs B1-I (read from HF).
source "$(dirname "$0")/common.sh"
for ck in rlvr dpo sft; do
  only_weights "$ck"
  ismoke M3A "$ck" --job M3 --ckpt "$ck" --limit 3
  HF_HUB_CACHE="$W/$ck" istep M3A --job M3 --ckpt "$ck"
  drop_weights "$ck"
done
echo "=== $(date +%T) M3a-I done"
