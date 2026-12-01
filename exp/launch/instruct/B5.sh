#!/usr/bin/env bash
# B5-I (amendment 19, Tier 1): dose over Instruct RL steps. The 8 step branches + main (9th point); per point the B1
# protocol on A (10 seeds) and the 100 D items (10 seeds); sampling fixed to 0.6 / 0.95 (the branches set none).
# Then the Instruct-DPO D reference run (PI, Dec 1), and the step_400 vs main tensor comparison (--verify-last; streams one shard file at a time, CPU).
source "$(dirname "$0")/common.sh"
for s in step_050 step_100 step_150 step_200 step_250 step_300 step_350 step_400 main; do
  ck="rlvr@$s"
  only_weights "$ck"
  ismoke B5gen "$ck" --job B5 --ckpt "$ck" --engine fast --phase gen --limit 1 --seeds 2 --max-tokens 256
  ismoke B5read "$ck" --job B5 --ckpt "$ck" --engine fast --phase read --limit 1 --seeds 2 --max-tokens 256
  HF_HUB_CACHE="$W/${ck//@/_}" istep B5 --job B5 --ckpt "$ck" --engine fast --phase gen
  HF_HUB_CACHE="$W/${ck//@/_}" istep B5 --job B5 --ckpt "$ck" --engine fast --phase read
  HF_HUB_CACHE="$W/${ck//@/_}" istep B5 --job B5 --ckpt "$ck" --engine fast --part D
  drop_weights "$ck"
done
only_weights dpo                         # the Instruct-DPO D reference (note to amendment 19, Dec 1)
ismoke B5D dpo --job B5 --ckpt dpo --part D --engine fast --limit 1 --seeds 2 --max-tokens 256
HF_HUB_CACHE="$W/dpo" istep B5 --job B5 --ckpt dpo --part D --engine fast
drop_weights dpo
B5_DL="$W/_b5_dl" istep B5 --job B5 --verify-last
rm -rf "$W/_b5_dl"; echo "=== $(date +%T) B5-I done"
