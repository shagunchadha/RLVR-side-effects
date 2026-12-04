#!/usr/bin/env bash
# M2 scoring of the 8 continued RLVR traces (nineteenth note to amendment 18); queue entry run:F3M2 in
# exp/launch/queues/F3_N2.txt, after B4:base. Smoke first (one trace, throwaway local dir), then one step per process.
# RLVR and DPO stay on disk for their own steps and the pair step, then are deleted before SFT is downloaded.
set -uo pipefail
cd "$(dirname "$0")/../.."
export STORE="${STORE:-local}" RESULTS_DIR="${RESULTS_DIR:-/tmp/sprint_out}" HF_HOME=/tmp/hf HF_XET_CHUNK_CACHE_SIZE_BYTES=0
export PATH="/tmp/sprint_venv/bin:$PATH"
export CUDA_HOME=/tmp/sprint_venv/lib/python3.13/site-packages/nvidia/cu13
export F3_SOURCE_DIR=/tmp/f3_src
PY="env -u PYTHONPATH -u PYTHONSAFEPATH /tmp/sprint_venv/bin/python"
W="$RESULTS_DIR/eacl_revision_1/_hf/f3m2"
step() { echo "=== $(date +%T) F3M2 $*"; $PY -m exp.run --job F3M2 "$@" || { echo "FAILED: F3M2 $*"; exit 1; }; }
if [ ! -f /tmp/.f3m2_smoke_ok ]; then
  rm -rf /tmp/f3m2_smoke
  for s in rlvr pair; do STORE=local RESULTS_DIR=/tmp/f3m2_smoke HF_HUB_CACHE="$W/pair" step --step "$s" --limit 1; done
  touch /tmp/.f3m2_smoke_ok
fi
for s in rlvr dpo pair; do HF_HUB_CACHE="$W/pair" step --step "$s"; done
rm -rf "$W/pair"
HF_HUB_CACHE="$W/sft" step --step sft
rm -rf "$W"; echo "=== $(date +%T) F3M2 done"
