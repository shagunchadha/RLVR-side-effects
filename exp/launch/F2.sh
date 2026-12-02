#!/usr/bin/env bash
# F2 production (registration amendment 18, F2 and its notes) on one lane: bash exp/launch/F2.sh N2|N6. Units top to bottom
# from exp/launch/queues/F2_<lane>.txt (exp/jobs/F2_interventions.py UNITS; re-read after a git pull before every unit).
# Stages: prep (shared vectors, pulled from HF when the other lane made them) -> routing check (tenth note; gate) -> smoke
# -> per unit gen (vLLM), then read (HF) in a separate process (vLLM patches the HF model class in place).
# Started from an F3 queue entry run:F2_<lane>. A step that fails twice prints FAILED and the script ends with exit 0, so
# the lane goes on with F3 instead of skipping its whole queue; requeue F2 under a new launcher name after the fix.
set -uo pipefail
cd "$(dirname "$0")/../.."
L="$1"
export STORE="${STORE:-local}" RESULTS_DIR="${RESULTS_DIR:-/tmp/sprint_out}" HF_HOME=/tmp/hf HF_XET_CHUNK_CACHE_SIZE_BYTES=0
export PATH="/tmp/sprint_venv/bin:$PATH"
export CUDA_HOME=/tmp/sprint_venv/lib/python3.13/site-packages/nvidia/cu13
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_ALLOW_INSECURE_SERIALIZATION=1
export F2_WORK=/tmp/f2_work F2_PREP="$RESULTS_DIR/eacl_revision_1/F2/prep" HF_HUB_CACHE="$RESULTS_DIR/eacl_revision_1/_hf/f2"
PY="env -u PYTHONPATH -u PYTHONSAFEPATH /tmp/sprint_venv/bin/python"
give_up() { echo "FAILED: F2 $* (twice); F2 stops on $L, the lane goes on"; rm -rf "$HF_HUB_CACHE"; exit 0; }
step() {
  for t in 1 2; do
    echo "=== $(date +%T) F2 $* (try $t)"
    $PY -m exp.run --job F2 "$@" && return 0
    echo "F2 step ended with an error: $*"
  done
  return 1
}
$PY -c "from exp import hfsync, store; hfsync.pull('$RESULTS_DIR', store.resolve_hf_repo(), jobs=['B1', 'eacl_revision_1/F2'])" || give_up "pull"
export M3_B1_ROOT="$RESULTS_DIR"
step --stage prep || give_up "prep"
if [ ! -f /tmp/.f2_check_ok ]; then step --stage check && touch /tmp/.f2_check_ok || give_up "routing check"; fi
if [ ! -f /tmp/.f2_smoke_ok ]; then                          # 2 wordings per fold + 2 D items, 1 seed, forced continuations
  rm -rf /tmp/f2_smoke
  for u in dpo_L19 rlvr_L19; do for sg in gen read; do
    STORE=local RESULTS_DIR=/tmp/f2_smoke step --stage $sg --unit $u --limit 2 --seeds 1 --cap1 300 --cap2 2500 || give_up "smoke $u $sg"
  done; done
  touch /tmp/.f2_smoke_ok
fi
TRIED=" "
while :; do
  git pull -q --ff-only || echo "$(date +%T) F2 $L: git pull failed (continuing with the checked-out queue)"
  next=""
  for u in $(grep -v '^#' "exp/launch/queues/F2_$L.txt" | tr -d ''); do [[ "$TRIED" == *" $u "* ]] || { next="$u"; break; }; done
  [ -z "$next" ] && break
  TRIED="$TRIED$next "
  step --stage gen --unit "$next" || give_up "gen $next"
  step --stage read --unit "$next" || give_up "read $next"
done
rm -rf "$HF_HUB_CACHE"; echo "=== $(date +%T) F2 $L queue done"
