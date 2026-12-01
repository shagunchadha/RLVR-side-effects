#!/usr/bin/env bash
# F4 on N6 (registration amendment 18): B4 RL-Zero Mix exactly as amendment 10 (its own chat template, 0.6 / 0.95,
# 5 seeds, 16,000 cap, the same items, parsing, length definition and analysis as the other four domains; the
# amendment-14 cut is lifted). B4's own code and the submitted sprint engine. Outputs under eacl_revision_1/F4/B4; the
# submitted B4 paths are never touched. Every generation goes to a progress file, so re-running after a reclaim resumes.
#   run by exp/launch/lane.sh (log /tmp/f4_n6.log)
set -uo pipefail
cd "$(dirname "$0")/../.."
export STORE="${STORE:-local}" RESULTS_DIR="${RESULTS_DIR:-/tmp/sprint_out}" HF_HOME=/tmp/hf HF_XET_CHUNK_CACHE_SIZE_BYTES=0
export PATH="/tmp/sprint_venv/bin:$PATH"   # vLLM JIT needs ninja from the venv
export CUDA_HOME=/tmp/sprint_venv/lib/python3.13/site-packages/nvidia/cu13
export VLLM_USE_FLASHINFER_SAMPLER=0      # as in the submitted B4 (exp/launch/B4.sh); recorded in the job config
PY="env -u PYTHONPATH -u PYTHONSAFEPATH /tmp/sprint_venv/bin/python"
NS=eacl_revision_1/F4; W="$RESULTS_DIR/$NS/_hf_b4"; MARK="$RESULTS_DIR/$NS/.f4_N6"; ck=rl_zero_mix
mkdir -p "$W" "$MARK"
step() { echo "=== $(date +%T) F4 B4 $*"; $PY -m exp.run --job B4 --ns "$NS" "$@" || { echo "FAILED: F4 B4 $*"; exit 1; }; }
if [ ! -f "$MARK/mix_check" ]; then                            # relabel check (amendment 18 note, Dec 1, PI)
  echo "=== $(date +%T) F4 Mix relabel check"
  HF_HUB_CACHE="$W/$ck" $PY -m exp.revision.mix_relabel_check && touch "$MARK/mix_check" || { echo "FAILED: F4 Mix relabel check"; exit 1; }
fi
if [ ! -f "$MARK/smoke" ]; then                                # throwaway dir, always local
  rm -rf /tmp/f4_smoke
  STORE=local RESULTS_DIR=/tmp/f4_smoke HF_HUB_CACHE="$W/$ck" step --ckpt "$ck" --phase gen --limit 2 --seeds 1 \
    && STORE=local RESULTS_DIR=/tmp/f4_smoke HF_HUB_CACHE="$W/$ck" step --ckpt "$ck" --phase read --limit 2 --seeds 1 \
    && touch "$MARK/smoke" || exit 1
fi
HF_HUB_CACHE="$W/$ck" step --ckpt "$ck" --phase gen && HF_HUB_CACHE="$W/$ck" step --ckpt "$ck" --phase read || exit 1
rm -rf "$W"; echo "=== $(date +%T) F4_N6 queue done"
