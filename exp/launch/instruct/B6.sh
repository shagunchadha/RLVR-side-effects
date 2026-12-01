#!/usr/bin/env bash
# B6-I (iii) calibration and (iv) refusal (amendment 19, Tier 1): RL and DPO, 5 seeds, 16,000 cap, fast path.
# (i) is replaced by CAP-I; (ii) sycophancy is Tier 2.
source "$(dirname "$0")/common.sh"
for ck in dpo rlvr; do
  only_weights "$ck"
  ismoke B6 "$ck" --job B6 --ckpt "$ck" --part cal --engine fast --limit 1 --seeds 2 --max-tokens 256
  for part in cal ref; do HF_HUB_CACHE="$W/$ck" istep B6 --job B6 --ckpt "$ck" --part "$part" --engine fast; done
  drop_weights "$ck"
done
echo "=== $(date +%T) B6-I (iii, iv) done"
