#!/usr/bin/env bash
# M1-I and M1b-I (amendment 19, Tier 2): weight-difference spectra RL - DPO vs DPO - SFT, then the bf16 follow-up.
# Safetensors are streamed one file at a time into $W/m1 (outside $RESULTS_DIR) and deleted as they are consumed.
source "$(dirname "$0")/common.sh"
ismoke M1 ladder --job M1 --max-tensors 2 --work-dir "$W/m1_smoke"
istep M1 --job M1 --work-dir "$W/m1"
istep M1 --job M1 --assemble
ismoke M1b ladder --job M1b --max-tensors 2 --work-dir "$W/m1b_smoke"
istep M1b --job M1b --work-dir "$W/m1b"
rm -rf "$W/m1" "$W/m1b" "$W/m1_smoke" "$W/m1b_smoke"; echo "=== $(date +%T) M1-I, M1b-I done"
