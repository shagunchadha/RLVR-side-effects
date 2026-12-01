#!/usr/bin/env bash
# Amendment 19, section 1b: SFT, DPO and RL must render every Tier 1 prompt to identical token ids. CPU only, tokenizer
# files only. Runs first in every Instruct lane queue; a FAIL stops the lane before any model is loaded.
source "$(dirname "$0")/common.sh"
echo "=== $(date +%T) render check"
$PY -m exp.revision.instruct_render_check || { echo "FAILED: render check (amendment 19, 1b)"; exit 1; }
