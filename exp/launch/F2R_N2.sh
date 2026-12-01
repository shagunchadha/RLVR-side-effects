#!/usr/bin/env bash
# F2 step 0 on N2 (amendment 18, F2, Dec 1 parity notes): the submitted M5 design rerun on the vLLM eager hook path
# (exp/jobs/F2_m5repro.py), RLVR phase then DPO phase. Decides F2's engine (fourth Dec 1 note). A smoke first
# (2 items, 1,500 new tokens, so the readout runs, both phases, throwaway local dir) exercises every hook kind, including the flat-batch patch.
#   run by exp/launch/lane.sh (log /tmp/f2r_n2.log)
set -uo pipefail
cd "$(dirname "$0")/../.."
export STORE="${STORE:-local}" RESULTS_DIR="${RESULTS_DIR:-/tmp/sprint_out}" HF_HOME=/tmp/hf HF_XET_CHUNK_CACHE_SIZE_BYTES=0
export PATH="/tmp/sprint_venv/bin:$PATH"
export CUDA_HOME=/tmp/sprint_venv/lib/python3.13/site-packages/nvidia/cu13
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_ALLOW_INSECURE_SERIALIZATION=1
export F2R_WORK=/tmp/f2r_work HF_HUB_CACHE="$RESULTS_DIR/eacl_revision_1/_hf/f2r"
PY="env -u PYTHONPATH -u PYTHONSAFEPATH /tmp/sprint_venv/bin/python"
# parity v2 failed (Dec 1); per the fourth Dec 1 note the engine decision rests on this reproduction, so no parity gate
step() { echo "=== $(date +%T) F2R $*"; $PY -m exp.run --job F2R "$@" || { echo "FAILED: F2R $*"; exit 1; }; }
# the backtracking direction is fitted on B1 traces read from progress files: pull them into the main RESULTS_DIR once
# and point every run (the STORE=local smoke included) at them (M3_B1_ROOT); a smoke with STORE=local otherwise finds
# no traces (Dec 1)
$PY -c "from exp import hfsync, store; hfsync.pull('$RESULTS_DIR', store.resolve_hf_repo(), jobs=['B1'])"   || { echo "FAILED: F2R B1 pull"; exit 1; }
export M3_B1_ROOT="$RESULTS_DIR"
if [ ! -f /tmp/.f2r_smoke2_ok ]; then
  rm -rf /tmp/f2r_smoke
  for ph in rlvr dpo; do for sg in gen read; do
    STORE=local RESULTS_DIR=/tmp/f2r_smoke step --phase $ph --stage $sg --limit 2 --cap 1500 || exit 1
  done; done
  touch /tmp/.f2r_smoke2_ok
fi
# vLLM generation and HF readouts in separate processes (vLLM patches the HF model class in place)
for ph in rlvr dpo; do step --phase $ph --stage gen || exit 1; step --phase $ph --stage read || exit 1; done
rm -rf "$HF_HUB_CACHE"; echo "=== $(date +%T) F2R_N2 done"
