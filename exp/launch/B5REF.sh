#!/usr/bin/env bash
# Sampling audit item 4 (eighth note to amendment 18, PI, Dec 2): a B5-matched DPO reference on the D items. Exactly
# B5's part D protocol (exp/jobs/B5_dose.py run_d: first 100 D base items o0, frozen messages, 10 seeds, 0.6 / 0.95 no
# top-k, 16,000 cap, the submitted engine) on DPO, stored under runs/eacl_revision_1/B5D/dpo. Run from an F3 queue
# entry "run:B5REF" (exp/launch/F3_N*.sh). Smoke first (1 item, 2 seeds, throwaway local dir).
set -uo pipefail
cd "$(dirname "$0")/../.."
export STORE="${STORE:-local}" RESULTS_DIR="${RESULTS_DIR:-/tmp/sprint_out}" HF_HOME=/tmp/hf HF_XET_CHUNK_CACHE_SIZE_BYTES=0
export PATH="/tmp/sprint_venv/bin:$PATH"
export CUDA_HOME=/tmp/sprint_venv/lib/python3.13/site-packages/nvidia/cu13
export VLLM_USE_FLASHINFER_SAMPLER=0      # as in the submitted B5 D runs (recorded in their configs)
PY="env -u PYTHONPATH -u PYTHONSAFEPATH /tmp/sprint_venv/bin/python"
export HF_HUB_CACHE="$RESULTS_DIR/eacl_revision_1/_hf/b5ref"
step() { echo "=== $(date +%T) B5REF $*"; $PY -m exp.run --job B5 --ckpt dpo --part D --ns eacl_revision_1 "$@" || { echo "FAILED: B5REF $*"; exit 1; }; }
if [ ! -f /tmp/.b5ref_smoke_ok ]; then
  rm -rf /tmp/b5ref_smoke
  STORE=local RESULTS_DIR=/tmp/b5ref_smoke step --limit 1 --seeds 2 && touch /tmp/.b5ref_smoke_ok || exit 1
fi
step || exit 1
rm -rf "$HF_HUB_CACHE"; echo "=== $(date +%T) B5REF done"
