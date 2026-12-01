#!/usr/bin/env bash
# B7-I (amendment 19, Tier 2): hedging on 100 TriviaQA questions, 5 seeds, own template for all three checkpoints.
source "$(dirname "$0")/common.sh"
for ck in rlvr dpo sft; do
  only_weights "$ck"
  ismoke B7 "$ck" --job B7 --ckpt "$ck" --limit 2 --seeds 1
  HF_HUB_CACHE="$W/$ck" istep B7 --job B7 --ckpt "$ck"
  drop_weights "$ck"
done
echo "=== $(date +%T) B7-I done"
