#!/usr/bin/env bash
# F5 (registration amendment 18, F5): M6 (linear CKA) rerun with its bootstrap intervals stored (exp/jobs/F5_cka.py).
# Started from an F3 queue entry run:F5. Smoke first: every prompt, one layer, 4 think tokens, 20 resamples, so it reaches
# the interval code and the read-back check. Activations stay under /tmp/m6_work, so a retry reuses them.
set -uo pipefail
cd "$(dirname "$0")/../.."
export STORE="${STORE:-local}" RESULTS_DIR="${RESULTS_DIR:-/tmp/sprint_out}" HF_HOME=/tmp/hf HF_XET_CHUNK_CACHE_SIZE_BYTES=0
export PATH="/tmp/sprint_venv/bin:$PATH"
export CUDA_HOME=/tmp/sprint_venv/lib/python3.13/site-packages/nvidia/cu13
PY="env -u PYTHONPATH -u PYTHONSAFEPATH /tmp/sprint_venv/bin/python"
export HF_HUB_CACHE="$RESULTS_DIR/eacl_revision_1/_hf/f5"
step() { echo "=== $(date +%T) F5 $*"; $PY -m exp.run --job F5 "$@" || { echo "FAILED: F5 $*"; exit 1; }; }
if [ ! -f /tmp/.f5_smoke_ok ]; then
  rm -rf /tmp/f5_smoke /tmp/f5_smoke_work
  STORE=local RESULTS_DIR=/tmp/f5_smoke M6_WORK=/tmp/f5_smoke_work step --layers 19 --think 4 --boot 20
  touch /tmp/.f5_smoke_ok
fi
step
rm -rf "$HF_HUB_CACHE"; echo "=== $(date +%T) F5 done"
