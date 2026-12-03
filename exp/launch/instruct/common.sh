#!/usr/bin/env bash
# Shared settings for the Instruct ladder launchers (registration amendment 19). Sourced, never run.
# Every job runs with --ladder instruct: stage keys resolve to the Instruct pins, outputs go to
# runs/eacl_revision_1_instruct/ and $RESULTS_DIR/eacl_revision_1_instruct/ (mirrored to progress/eacl_revision_1_instruct/).
# Weights live in $W/<ckpt>, outside $RESULTS_DIR (never mirrored), and are deleted when that checkpoint's work ends.
# Each checkpoint gets one smoke (throwaway dir, STORE=local, tiny caps) before its first full step (operations.md).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
export STORE="${STORE:-local}" RESULTS_DIR="${RESULTS_DIR:-/tmp/instruct_out}" HF_HOME=/tmp/hf HF_XET_CHUNK_CACHE_SIZE_BYTES=0
export PATH="/tmp/sprint_venv/bin:$PATH"   # vLLM JIT needs ninja from the venv
export CUDA_HOME=/tmp/sprint_venv/lib/python3.13/site-packages/nvidia/cu13
export VLLM_USE_FLASHINFER_SAMPLER=0      # as in every submitted and amendment-18 job; recorded in the job configs
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false MAX_JOBS=4 TORCHINDUCTOR_COMPILE_THREADS=1
PY="${INSTRUCT_PY:-env -u PYTHONPATH -u PYTHONSAFEPATH /tmp/sprint_venv/bin/python}"   # override: CPU dry-run test only
NS=eacl_revision_1_instruct
W="${INSTRUCT_W:-/tmp/instruct_w}"
MARK="$RESULTS_DIR/$NS/_marks"
IPULL="${INSTRUCT_PULL:-git pull -q --ff-only}"
SMOKE="${INSTRUCT_SMOKE:-/tmp/instruct_smoke}"
export M3_B1_ROOT="${M3_B1_ROOT:-$RESULTS_DIR}"   # jobs reading B1-I / B5-I traces (M2, M3, M4) read the real ones in smokes too
mkdir -p "$W" "$MARK"

# run one job step on the Instruct ladder; any failure ends the launcher with a FAILED line (the lane retries once)
istep() { local tag="$1"; shift; echo "=== $(date +%T) $tag $*"
          $PY -m exp.run --ladder instruct "$@" || { echo "FAILED: $tag $*"; exit 1; }; }

# smoke once per (job, ckpt): throwaway results dir, local store, the caller's tiny arguments
ismoke() { local tag="$1" ck="$2"; shift 2
           [ -f "$MARK/smoke_${tag}_${ck//@/_}" ] && return 0
           [[ "$tag" == *read || -n "${KEEP_SMOKE:-}" ]] || rm -rf "$SMOKE"   # a read smoke reads its gen smoke's progress
           STORE=local RESULTS_DIR="$SMOKE" HF_HUB_CACHE="$W/${ck//@/_}" istep "$tag smoke" "$@" \
             && touch "$MARK/smoke_${tag}_${ck//@/_}" || exit 1; }

# one model on disk: drop every other checkpoint's weights
only_weights() { for d in "$W"/*; do [ -e "$d" ] && [ "$(basename "$d")" != "${1//@/_}" ] && rm -rf "$d"; done; true; }
drop_weights() { rm -rf "$W/${1//@/_}"; echo "=== $(date +%T) deleted weights of $1"; }
