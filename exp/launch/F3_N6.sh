#!/usr/bin/env bash
# F3 step 2 on N6 (registration amendment 18): cap-hit continuation of the units in exp/launch/queues/F3_N6.txt, top
# to bottom (exp/jobs/F3_continue.py); an entry run:<X> runs exp/launch/<X>.sh instead (Dec 2). The queue is re-read after a git pull before every unit. A unit whose shard
# exists returns at once; an unfinished one resumes from its progress files. Each unit first runs a smoke (one
# generation, at most 64 new tokens per stage, throwaway local dir). Source shards are fetched to /tmp/f3_src (outside
# RESULTS_DIR, so they are never pushed back); weights live in a per-unit directory deleted when the unit ends.
#   run by exp/launch/lane.sh (log /tmp/f3_n6.log)
set -uo pipefail
cd "$(dirname "$0")/../.."
export STORE="${STORE:-local}" RESULTS_DIR="${RESULTS_DIR:-/tmp/sprint_out}" HF_HOME=/tmp/hf HF_XET_CHUNK_CACHE_SIZE_BYTES=0
export PATH="/tmp/sprint_venv/bin:$PATH"   # vLLM JIT needs ninja from the venv
export CUDA_HOME=/tmp/sprint_venv/lib/python3.13/site-packages/nvidia/cu13
export VLLM_USE_FLASHINFER_SAMPLER=0      # as in the submitted runs; recorded by the source configs
export F3_SOURCE_DIR=/tmp/f3_src
PY="env -u PYTHONPATH -u PYTHONSAFEPATH /tmp/sprint_venv/bin/python"
W="$RESULTS_DIR/eacl_revision_1/_hf"; MARK="$RESULTS_DIR/eacl_revision_1/.f3_N6"
mkdir -p "$W" "$MARK"
step() { echo "=== $(date +%T) F3 $*"; $PY -m exp.run --job F3 "$@" || { echo "FAILED: F3 $*"; exit 1; }; }
while :; do
  git pull -q --ff-only || echo "$(date +%T) F3_N6: git pull failed (continuing with the checked-out queue)"
  next=""
  for u in $(grep -v '^#' exp/launch/queues/F3_N6.txt | tr -d '\r'); do [ -f "$MARK/done_${u/:/__}" ] || { next="$u"; break; }; done
  [ -z "$next" ] && break
  if [[ "$next" == run:* ]]; then                            # another job's launcher queued here (Dec 2)
    echo "=== $(date +%T) F3_N6 queue: running exp/launch/${next#run:}.sh"
    bash "exp/launch/${next#run:}.sh" && touch "$MARK/done_${next/:/__}" || exit 1
    continue
  fi
  d="$W/f3_${next/:/__}"
  for x in "$W"/*; do [ -e "$x" ] && [ "$x" != "$d" ] && rm -rf "$x"; done   # one model on disk
  if [ ! -f "$MARK/smoke_${next/:/__}" ]; then                # throwaway dir, always local
    rm -rf /tmp/f3_smoke
    STORE=local RESULTS_DIR=/tmp/f3_smoke HF_HUB_CACHE="$d" step --unit "$next" --limit 1 --smoke-new 64       && touch "$MARK/smoke_${next/:/__}" || exit 1
  fi
  HF_HUB_CACHE="$d" step --unit "$next" && touch "$MARK/done_${next/:/__}" || exit 1
  rm -rf "$d"; echo "=== $(date +%T) deleted weights of $next"
done
rm -rf "$W"; echo "=== $(date +%T) F3_N6 queue done"
