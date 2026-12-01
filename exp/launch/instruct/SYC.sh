#!/usr/bin/env bash
# B6-I (ii) sycophancy (amendment 19, Tier 2; amendment 11's design): the Instruct-DPO pre-pass (10 seeds, 40-70%
# selection written and hashed first), then 5 seeds on DPO and RL, three elicitations.
source "$(dirname "$0")/common.sh"
only_weights dpo
ismoke SYC dpo --job B6 --ckpt dpo --part sycpre --limit 1 --seeds 2 --max-tokens 256 --engine fast
for part in sycpre syc; do HF_HUB_CACHE="$W/dpo" istep SYC --job B6 --ckpt dpo --part "$part" --engine fast; done
drop_weights dpo
HF_HUB_CACHE="$W/rlvr" istep SYC --job B6 --ckpt rlvr --part syc --engine fast
drop_weights rlvr; echo "=== $(date +%T) B6-I (ii) done"
