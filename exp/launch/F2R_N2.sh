#!/usr/bin/env bash
# F2 step 0 on N2 (amendment 18, F2, Dec 1 parity notes): the submitted M5 design rerun on the vLLM eager hook path
# (exp/jobs/F2_m5repro.py), RLVR phase then DPO phase. Runs only after parity v2 passed (parity_v2.json). A smoke first
# (2 items, 64 new tokens, both phases, throwaway local dir) exercises every hook kind, including the flat-batch patch.
#   run by exp/launch/lane.sh (log /tmp/f2r_n2.log)
set -uo pipefail
cd "$(dirname "$0")/../.."
export STORE="${STORE:-local}" RESULTS_DIR="${RESULTS_DIR:-/tmp/sprint_out}" HF_HOME=/tmp/hf HF_XET_CHUNK_CACHE_SIZE_BYTES=0
export PATH="/tmp/sprint_venv/bin:$PATH"
export CUDA_HOME=/tmp/sprint_venv/lib/python3.13/site-packages/nvidia/cu13
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_ALLOW_INSECURE_SERIALIZATION=1
export F2R_WORK=/tmp/f2r_work HF_HUB_CACHE="$RESULTS_DIR/eacl_revision_1/_hf/f2r"
PY="env -u PYTHONPATH -u PYTHONSAFEPATH /tmp/sprint_venv/bin/python"
V="$RESULTS_DIR/eacl_revision_1/F2/parity_v2.json"
[ -f "$V" ] && grep -q '"pass": true' <(python3 -c "import json;print(json.dumps({'pass':json.load(open('$V'))['v2']['pass']}))") \
  || { echo "FAILED: F2R needs a passed parity v2 ($V)"; exit 1; }
step() { echo "=== $(date +%T) F2R $*"; $PY -m exp.run --job F2R "$@" || { echo "FAILED: F2R $*"; exit 1; }; }
if [ ! -f /tmp/.f2r_smoke_ok ]; then
  rm -rf /tmp/f2r_smoke
  for ph in rlvr dpo; do STORE=local RESULTS_DIR=/tmp/f2r_smoke step --phase $ph --limit 2 --cap 64 || exit 1; done
  touch /tmp/.f2r_smoke_ok
fi
step --phase rlvr || exit 1
step --phase dpo || exit 1
rm -rf "$HF_HUB_CACHE"; echo "=== $(date +%T) F2R_N2 done"
