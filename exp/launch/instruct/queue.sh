#!/usr/bin/env bash
# Queue runner for an Instruct lane (amendment 19). One job at a time, in the order of
# exp/launch/queues/instruct_<LANE>.txt, re-read after a git pull before every job. A job is
# exp/launch/instruct/<JOB>.sh (its log: /tmp/instruct_logs/<job>.log, ending in EXIT=<rc>), retried once (every job
# resumes from its progress files); after a second failure it is marked skipped and the queue moves on.
# State lives in $RESULTS_DIR/eacl_revision_1_instruct/_queue/<LANE>/ (mirrored to progress/eacl_revision_1_instruct/),
# never in the Think lanes' _queue/. An empty queue waits and re-reads every 5 min, so units can be appended.
#   started from the lane cell, only after the handover line exists in docs/eacl_revision_1/status.md:
#   $PY -m exp.hfsync run --jobs eacl_revision_1_instruct --lane instruct_N2 --log /tmp/instruct_logs/lane.log \
#       -- bash exp/launch/instruct/queue.sh N2
set -u
cd "$(dirname "$0")/../../.."
LANE="$1"
export RESULTS_DIR="${RESULTS_DIR:-/tmp/instruct_out}"
ST="$RESULTS_DIR/eacl_revision_1_instruct/_queue/$LANE"; LOGS=/tmp/instruct_logs
mkdir -p "$ST" "$LOGS"
while true; do
  git pull -q --ff-only || echo "$(date +%T) iqueue $LANE: git pull failed (continuing with the checked-out code)"
  next=""
  for JOB in $(grep -v '^\s*#' "exp/launch/queues/instruct_$LANE.txt" 2>/dev/null | tr -d '\r'); do
    { [ -f "$ST/$JOB.done" ] || [ -f "$ST/$JOB.skipped" ]; } && continue
    next="$JOB"; break                               # strict order
  done
  if [ -z "$next" ]; then echo "$(date +%T) iqueue $LANE: queue empty (tell the PI); re-reading in 5 min"; sleep 300; continue; fi
  if [ ! -f "exp/launch/instruct/${next%%:*}.sh" ]; then echo "$(date +%T) iqueue $LANE: $next has no launcher; waiting 5 min"; sleep 300; continue; fi
  LOG="$LOGS/$(echo "${next//:/_}" | tr 'A-Z' 'a-z').log"
  ok=0
  for attempt in 1 2; do
    [ -f "$LOG" ] && mv "$LOG" "$LOG.prev$attempt"
    echo "$(date +%T) iqueue $LANE: $next attempt $attempt"
    bash "exp/launch/instruct/${next%%:*}.sh" "$LANE" > "$LOG" 2>&1; RC=$?; echo "EXIT=$RC" >> "$LOG"
    [ $RC -eq 0 ] && { ok=1; break; }
    echo "$(date +%T) iqueue $LANE: $next attempt $attempt failed (rc=$RC): $(grep -E 'FAILED|Error' "$LOG" | tail -1 | cut -c1-200)"
    git pull -q --ff-only || true
  done
  if [ $ok -eq 1 ]; then touch "$ST/$next.done"; echo "$(date +%T) iqueue $LANE: $next done"
  else touch "$ST/$next.skipped"; echo "$(date +%T) iqueue $LANE: $next failed twice; SKIPPED (tell the PI)"
    [ "$next" = "CHECK" ] && { echo "$(date +%T) iqueue $LANE: render check failed; stopping the lane"; echo "EXIT=1"; exit 1; }
  fi
done
