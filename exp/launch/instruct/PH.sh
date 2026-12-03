#!/usr/bin/env bash
# PH-I (amendment 19, Tier 3; gate passed on Dec 3): B1-I / B5-I pre-answer text cut at the first sentence start at or after
# 25 / 50 / 75%, continued by RL and by DPO, 3 seeds. Needs B1-I and B5-I's D runs (RL main, Instruct-DPO), read from HF.
source "$(dirname "$0")/common.sh"
for ck in rlvr dpo; do
  only_weights "$ck"
  ismoke PH "$ck" --job PH --ckpt "$ck" --limit 2 --seeds 1
  HF_HUB_CACHE="$W/$ck" istep PH --job PH --ckpt "$ck"
  drop_weights "$ck"
done
echo "=== $(date +%T) PH-I done"
