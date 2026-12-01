#!/usr/bin/env bash
# M2-I (amendment 19, Tier 2): cross-scoring. Traces = B1-I A responses of SFT/DPO/RL + RL's D responses (B5-I main);
# each scorer in turn, then the RL/DPO KL pair. Needs B1-I and B5-I's main D run (Tier 1) on HF first.
source "$(dirname "$0")/common.sh"
ismoke M2 rlvr --job M2 --ckpt rlvr --components A D --limit 3
for ck in rlvr dpo sft; do
  only_weights "$ck"
  HF_HUB_CACHE="$W/$ck" istep M2 --job M2 --ckpt "$ck" --components A D
  drop_weights "$ck"
done
HF_HUB_CACHE="$W/pair" istep M2 --job M2 --pair rlvr dpo --components A D
drop_weights pair; echo "=== $(date +%T) M2-I done"
