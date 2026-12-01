#!/usr/bin/env bash
# B1-I (amendment 19, Tier 1): 48 A wordings x 20 seeds, own template, model-default sampling, 16,000 cap, fast path.
# Per checkpoint: vLLM generation (one process), then the HF response and answer-first readouts (another process).
# Order DPO, RL (the primary contrast), then SFT.
source "$(dirname "$0")/common.sh"
for ck in dpo rlvr sft; do
  only_weights "$ck"
  ismoke B1gen "$ck" --job B1 --ckpt "$ck" --engine fast --phase gen --limit 1 --seeds 2 --max-tokens 256
  ismoke B1read "$ck" --job B1 --ckpt "$ck" --engine fast --phase read --limit 1 --seeds 2 --max-tokens 256
  HF_HUB_CACHE="$W/$ck" istep B1 --job B1 --ckpt "$ck" --engine fast --phase gen
  HF_HUB_CACHE="$W/$ck" istep B1 --job B1 --ckpt "$ck" --engine fast --phase read
  drop_weights "$ck"
done
echo "=== $(date +%T) B1-I done"
