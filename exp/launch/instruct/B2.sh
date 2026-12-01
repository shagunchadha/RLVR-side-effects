#!/usr/bin/env bash
# B2-I (amendment 19, Tier 1): the 2 x 2 determinacy grid x 10 seeds, own template, 16,000 cap, fast path;
# length = pre-answer tokens. Order DPO, RL, SFT.
source "$(dirname "$0")/common.sh"
for ck in dpo rlvr sft; do
  only_weights "$ck"
  ismoke B2 "$ck" --job B2 --ckpt "$ck" --engine fast --limit 1 --seeds 2 --max-tokens 256
  HF_HUB_CACHE="$W/$ck" istep B2 --job B2 --ckpt "$ck" --engine fast
  drop_weights "$ck"
done
echo "=== $(date +%T) B2-I done"
