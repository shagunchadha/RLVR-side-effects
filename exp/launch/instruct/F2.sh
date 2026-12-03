#!/usr/bin/env bash
# F2-I (amendment 19, Tier 2, last): cross-fitted interventions at layers 19, 15, 23 with random-direction controls.
# prep (HF; vectors on HF, prompt residuals local) -> parity on Instruct RL (reported, does not decide) -> (a) routing and
# (b) null-intervention checks -> smoke -> layer-19 generations of both models -> (c) their baselines must reproduce B1-I ->
# readouts, then layers 15 and 23. gen = vLLM eager with the routed hook; read = HF, in a separate process.
# If (a), (b) or (c) fails, every stage refuses to run, retries included: F2-I stops and goes to the PI (note, Dec 3).
source "$(dirname "$0")/common.sh"
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_ALLOW_INSECURE_SERIALIZATION=1
export F2_WORK="${INSTRUCT_F2_WORK:-/tmp/instruct_f2_work}" F2_PREP="$RESULTS_DIR/$NS/F2/prep" HF_HUB_CACHE="$W/f2"
only_weights f2
istep "F2 prep" --job F2 --stage prep
if [ ! -f "$MARK/f2_parity" ]; then
  echo "=== $(date +%T) F2 parity"
  if $PY -m exp.revision.f2_parity --ladder instruct --ckpt rlvr --layer 19 --v2 --no-timing; then touch "$MARK/f2_parity"
  else echo "WARNING: F2 parity did not finish (Error above); reported only, F2-I goes on (tell the PI)"; fi
fi
[ -f "$MARK/f2_check" ] || { istep "F2 check" --job F2 --stage check; touch "$MARK/f2_check"; }
if [ ! -f "$MARK/smoke_F2" ]; then                 # 2 wordings per fold + 2 D items, 1 seed, forced continuations
  rm -rf "$SMOKE"
  for u in dpo_L19 rlvr_L19; do for sg in gen read; do
    STORE=local RESULTS_DIR="$SMOKE" istep "F2 smoke" --job F2 --stage $sg --unit $u --limit 2 --seeds 1 --cap1 60 --cap2 2500
  done; done
  touch "$MARK/smoke_F2"
fi
for u in rlvr_L19 dpo_L19; do istep "F2 gen" --job F2 --stage gen --unit $u; done
istep "F2 gate" --job F2 --stage gate
for u in rlvr_L19 dpo_L19; do istep "F2 read" --job F2 --stage read --unit $u; done
for u in rlvr_L15 dpo_L15 rlvr_L23 dpo_L23; do
  istep "F2 gen" --job F2 --stage gen --unit $u
  istep "F2 read" --job F2 --stage read --unit $u
done
drop_weights f2
echo "=== $(date +%T) F2-I done"
