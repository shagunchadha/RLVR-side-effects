#!/usr/bin/env bash
# CAP-I (amendment 19, Tier 1): the capability control, exactly F1's protocol (exp/jobs/F1_capability.py) on the
# Instruct checkpoints: 32,768 then cap-hit continuation to 65,536; avg@32 AIME, 3 samples elsewhere.
# Units <ckpt>:<bench> from exp/launch/queues/instruct_CAP_<QUEUE>.txt (QUEUE = first | second; lane-agnostic), top to bottom, re-read after a git pull before
# every unit (units move between lanes through these files only, never while running).
#   bash exp/launch/instruct/CAP.sh first
source "$(dirname "$0")/common.sh"
QUEUE="${1:-first}"
while :; do
  $IPULL || echo "$(date +%T) CAP: git pull failed (continuing with the checked-out queue)"
  next=""
  for u in $(grep -v '^#' "exp/launch/queues/instruct_CAP_$QUEUE.txt" | tr -d '\r'); do
    [ -f "$MARK/cap_done_${u/:/_}" ] || { next="$u"; break; }
  done
  [ -z "$next" ] && break
  ck="${next%%:*}"; bench="${next##*:}"
  only_weights "$ck"
  ismoke CAP "$ck" --job F1 --ckpt "$ck" --bench "$bench" --limit 1 --samples 2 --cap1 256 --cap2 2048
  HF_HUB_CACHE="$W/$ck" istep CAP --job F1 --ckpt "$ck" --bench "$bench" && touch "$MARK/cap_done_${next/:/_}" || exit 1
done
rm -rf "$W"/*; echo "=== $(date +%T) CAP-I ($QUEUE) done"
