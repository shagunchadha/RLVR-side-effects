#!/usr/bin/env bash
# M4-I (amendment 19, Tier 2): persona directions per checkpoint (DPO first: its directions are the reference) and
# projections of the A prompts (prompt end, first 64 response tokens of B1-I traces).
source "$(dirname "$0")/common.sh"
for ck in dpo rlvr sft; do
  only_weights "$ck"
  if [ "$ck" != dpo ]; then                # these smokes need DPO's directions: give them the real ones (the first run failed here)
    rm -rf "$SMOKE"; mkdir -p "$SMOKE/$NS/M4/dpo"; cp "$RESULTS_DIR/$NS/M4/dpo/directions.npy" "$SMOKE/$NS/M4/dpo/"
  fi
  KEEP_SMOKE=$([ "$ck" = dpo ] || echo 1) ismoke M4 "$ck" --job M4 --ckpt "$ck" --limit 2 --new-tokens 8 --seeds 1
  HF_HUB_CACHE="$W/$ck" istep M4 --job M4 --ckpt "$ck"
  drop_weights "$ck"
done
echo "=== $(date +%T) M4-I done"
