#!/usr/bin/env bash
# M6-I (amendment 19, Tier 2): linear CKA per layer, DPO<->RL and SFT<->DPO, A - D gap per pair with bootstrap, plus the
# between-pairs difference (F5's added test). One process loads the three models in turn.
source "$(dirname "$0")/common.sh"
ismoke M6 ladder --job M6 --limit 6 --think 4 --boot 20
HF_HUB_CACHE="$W/m6" M6_WORK="$W/m6_work" istep M6 --job M6
rm -rf "$W/m6" "$W/m6_work"; echo "=== $(date +%T) M6-I done"
