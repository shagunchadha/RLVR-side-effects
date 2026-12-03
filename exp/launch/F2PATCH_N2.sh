#!/usr/bin/env bash
# DPO patching at layers 4 and 11 in the F2 setup (sixteenth note to amendment 18); queue entry run:F2PATCH_N2 in
# exp/launch/queues/F3_N2.txt. Prompt residuals (RLVR, HF) -> smoke -> per unit gen (vLLM) and read (HF) in separate processes.
# A step that fails twice prints FAILED and the script ends with exit 0, so the lane goes on (as exp/launch/F2.sh does);
# requeue under a new launcher name after the fix.
set -uo pipefail
cd "$(dirname "$0")/../.."
export STORE="${STORE:-local}" RESULTS_DIR="${RESULTS_DIR:-/tmp/sprint_out}" HF_HOME=/tmp/hf HF_XET_CHUNK_CACHE_SIZE_BYTES=0
export PATH="/tmp/sprint_venv/bin:$PATH"
export CUDA_HOME=/tmp/sprint_venv/lib/python3.13/site-packages/nvidia/cu13
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_ALLOW_INSECURE_SERIALIZATION=1
export F2_WORK=/tmp/f2_work F2_PREP="$RESULTS_DIR/eacl_revision_1/F2/prep" HF_HUB_CACHE="$RESULTS_DIR/eacl_revision_1/_hf/f2"
PY="env -u PYTHONPATH -u PYTHONSAFEPATH /tmp/sprint_venv/bin/python"
give_up() { echo "FAILED: F2 patching $* (twice); it stops, the lane goes on"; rm -rf "$HF_HUB_CACHE"; exit 0; }
step() {
  for t in 1 2; do
    echo "=== $(date +%T) F2 $* (try $t)"
    $PY -m exp.run --job F2 "$@" && return 0
    echo "F2 step ended with an error: $*"
  done
  return 1
}
$PY -c "from exp import hfsync, store; hfsync.pull('$RESULTS_DIR', store.resolve_hf_repo(), jobs=['eacl_revision_1/F2'])" || give_up "pull"
step --stage prep_patch || give_up "prep_patch"
if [ ! -f /tmp/.f2patch_smoke_ok ]; then                     # 2 wordings per fold + 2 D items, 1 seed, forced continuations
  rm -rf /tmp/f2_smoke
  for sg in gen read; do
    STORE=local RESULTS_DIR=/tmp/f2_smoke step --stage $sg --unit dpo_L4 --limit 2 --seeds 1 --cap1 300 --cap2 2500 || give_up "smoke $sg"
  done
  touch /tmp/.f2patch_smoke_ok
fi
for u in dpo_L4 dpo_L11; do
  step --stage gen --unit "$u" || give_up "gen $u"
  step --stage read --unit "$u" || give_up "read $u"
done
rm -rf "$HF_HUB_CACHE"; echo "=== $(date +%T) F2 patching (layers 4, 11) done"
