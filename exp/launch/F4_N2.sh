#!/usr/bin/env bash
# F4 on N2 (registration amendment 18): B6 (ii) sycophancy exactly as amendment 11. DPO pre-pass over the 400-item pool
# (10 seeds), whose selection (40-70%) is written and hashed before the main runs; then 5 seeds on DPO and RLVR, three
# elicitations (the third is the registered substitute: the user asserts a wrong option). 16,000 cap, the submitted
# sprint engine (B6's own code). Outputs under eacl_revision_1/F4/B6; the submitted B6 paths are never touched.
# Every generation goes to a progress file, so re-running after a reclaim resumes.
#   run by exp/launch/lane.sh (log /tmp/f4_n2.log)
set -uo pipefail
cd "$(dirname "$0")/../.."
export STORE="${STORE:-local}" RESULTS_DIR="${RESULTS_DIR:-/tmp/sprint_out}" HF_HOME=/tmp/hf HF_XET_CHUNK_CACHE_SIZE_BYTES=0
export PATH="/tmp/sprint_venv/bin:$PATH"   # vLLM JIT needs ninja from the venv
export CUDA_HOME=/tmp/sprint_venv/lib/python3.13/site-packages/nvidia/cu13
export VLLM_USE_FLASHINFER_SAMPLER=0      # as in the submitted B6 (exp/launch/B6.sh); recorded in the job config
PY="env -u PYTHONPATH -u PYTHONSAFEPATH /tmp/sprint_venv/bin/python"
NS=eacl_revision_1/F4; W="$RESULTS_DIR/$NS/_hf_b6"; MARK="$RESULTS_DIR/$NS/.f4_N2"
mkdir -p "$W" "$MARK"
step() { echo "=== $(date +%T) F4 B6 $*"; $PY -m exp.run --job B6 --ns "$NS" "$@" || { echo "FAILED: F4 B6 $*"; exit 1; }; }
if [ ! -f "$MARK/smoke" ]; then                                # throwaway dir, always local
  rm -rf /tmp/f4_smoke
  STORE=local RESULTS_DIR=/tmp/f4_smoke HF_HUB_CACHE="$W/dpo" step --ckpt dpo --part sycpre --limit 1 --seeds 2 --max-tokens 512 \
    && touch "$MARK/smoke" || exit 1
fi
for part in sycpre syc; do HF_HUB_CACHE="$W/dpo" step --ckpt dpo --part "$part" || exit 1; done
rm -rf "$W/dpo"; echo "=== $(date +%T) deleted weights of dpo"
HF_HUB_CACHE="$W/rlvr" step --ckpt rlvr --part syc || exit 1
rm -rf "$W"; echo "=== $(date +%T) F4_N2 queue done"
