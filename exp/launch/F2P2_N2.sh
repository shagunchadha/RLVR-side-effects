#!/usr/bin/env bash
# F2 generation-path check, version 2 (amendment 18, second parity note of Dec 1, PI): top-20 P99 logit gap, top-1
# agreement and KL, each intervention effect within the baseline measured the same way; raw material saved under
# $RESULTS_DIR/eacl_revision_1/F2/parity_v2/ and the verdict in parity_v2.json (synced to HF progress).
#   run by exp/launch/lane.sh (log /tmp/f2p2_n2.log)
set -uo pipefail
cd "$(dirname "$0")/../.."
export STORE="${STORE:-local}" RESULTS_DIR="${RESULTS_DIR:-/tmp/sprint_out}" HF_HOME=/tmp/hf HF_XET_CHUNK_CACHE_SIZE_BYTES=0
export PATH="/tmp/sprint_venv/bin:$PATH"
export CUDA_HOME=/tmp/sprint_venv/lib/python3.13/site-packages/nvidia/cu13
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_ALLOW_INSECURE_SERIALIZATION=1
PY="env -u PYTHONPATH -u PYTHONSAFEPATH /tmp/sprint_venv/bin/python"
export HF_HUB_CACHE="$RESULTS_DIR/eacl_revision_1/_hf/f2p_rlvr"
echo "=== $(date +%T) F2 parity v2 (rlvr, layer 19)"
$PY -m exp.revision.f2_parity --ckpt rlvr --layer 19 --v2 --no-timing || { echo "FAILED: F2 parity v2"; exit 1; }
rm -rf "$HF_HUB_CACHE"; echo "=== $(date +%T) F2P2_N2 done"
