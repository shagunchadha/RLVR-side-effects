#!/usr/bin/env bash
# B3-I (amendment 19, Tier 2): reasoning cap x answer format on A + 50 D items, 10 seeds; pre-answer length,
# justification sentences on the full response.
source "$(dirname "$0")/common.sh"
for ck in rlvr dpo sft; do
  only_weights "$ck"
  ismoke B3 "$ck" --job B3 --ckpt "$ck" --limit 1 --seeds 2 --max-tokens 256
  HF_HUB_CACHE="$W/$ck" istep B3 --job B3 --ckpt "$ck"
  drop_weights "$ck"
done
echo "=== $(date +%T) B3-I done"
