#!/usr/bin/env bash
# Queue runner for an Instruct lane (amendment 19). Lane-agnostic (PI, Dec 1): queues are named by order, not by
# notebook. "first" runs on whichever lane is handed over first (expected N6), "second" on the other. The lane name
# only labels the logs. One job at a time, in the order of exp/launch/queues/instruct_<QUEUE>.txt, re-read after a git
# pull before every job. A job is
# exp/launch/instruct/<JOB>.sh (its log: /tmp/instruct_logs/<job>.log, ending in EXIT=<rc>), retried once (every job
# resumes from its progress files); after a second failure it is marked skipped and the queue moves on.
# State lives in $RESULTS_DIR/eacl_revision_1_instruct/_queue/<QUEUE>/ (keyed by queue, so a relaunched queue resumes
# at the right job on either notebook)
# Never idles (PI, Dec 1; operations.md: a lane with no running job is reclaimed within minutes): when the next job has
# no launcher yet (e.g. F2-I before the Think F2 engine verdict) or the queue is empty, the runner ENDS cleanly
# (EXIT=0, a "QUEUE END" line). When it starts the last job it can run, it logs "QUEUE ENDS AFTER <job>" first, so the
# PI is warned a full job ahead and can relaunch or hand the lane back. (mirrored to progress/eacl_revision_1_instruct/),
# never in the Think lanes' _queue/.
#   started from the lane cell, only after the handover line exists in docs/eacl_revision_1/status.md:
#   $PY -m exp.hfsync run --jobs eacl_revision_1_instruct --lane instruct_N2 --log /tmp/instruct_logs/lane.log \
#       -- bash exp/launch/instruct/queue.sh N2
set -u
cd "$(dirname "$0")/../../.."
QUEUE="$1"; LANE="${2:?lane name (N2 or N6), for the logs}"
case "$QUEUE" in first|second) ;; *) echo "queue must be first or second, not $QUEUE"; exit 2;; esac
export RESULTS_DIR="${RESULTS_DIR:-/tmp/instruct_out}"
ST="$RESULTS_DIR/eacl_revision_1_instruct/_queue/$QUEUE"; LOGS=/tmp/instruct_logs
mkdir -p "$ST" "$LOGS"
# machine-readable events for the queue-end prediction (exp.analysis.instruct_eta): UTC ISO time, queue, lane, job, event
ev() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ),$QUEUE,$LANE,$1,$2" >> "$ST/events.csv"; }
ev - lane_start
pending() {   # pending jobs in strict order (done / skipped ones removed)
  for J in $(grep -v '^\s*#' "exp/launch/queues/instruct_$QUEUE.txt" 2>/dev/null | tr -d '\r'); do
    { [ -f "$ST/$J.done" ] || [ -f "$ST/$J.skipped" ]; } || echo "$J"
  done
}
runnable() { [ -f "exp/launch/instruct/${1%%:*}.sh" ]; }
while true; do
  ${INSTRUCT_PULL:-git pull -q --ff-only} || echo "$(date +%T) iqueue $QUEUE@$LANE: git pull failed (continuing with the checked-out code)"
  mapfile -t P < <(pending)
  next="${P[0]:-}"
  if [ -z "$next" ]; then
    ev - queue_end
    echo "$(date +%T) iqueue $QUEUE@$LANE: QUEUE END: no jobs left (tell the PI: relaunch with new work or hand the lane back)"
    echo "EXIT=0"; exit 0
  fi
  if ! runnable "$next"; then
    ev "$next" queue_end_no_launcher
    echo "$(date +%T) iqueue $QUEUE@$LANE: QUEUE END: next job $next has no launcher yet (tell the PI: relaunch when it is ready or hand the lane back)"
    echo "EXIT=0"; exit 0
  fi
  after="${P[1]:-}"
  if [ -z "$after" ] || ! runnable "$after"; then
    echo "$(date +%T) iqueue $QUEUE@$LANE: QUEUE ENDS AFTER $next (then: ${after:-nothing queued}${after:+, no launcher yet}); warn the PI now"
  fi
  LOG="$LOGS/$(echo "${next//:/_}" | tr 'A-Z' 'a-z').log"
  ev "$next" start
  ok=0
  for attempt in 1 2; do
    [ -f "$LOG" ] && mv "$LOG" "$LOG.prev$attempt"
    echo "$(date +%T) iqueue $QUEUE@$LANE: $next attempt $attempt"
    bash "exp/launch/instruct/${next%%:*}.sh" "$QUEUE" > "$LOG" 2>&1; RC=$?; echo "EXIT=$RC" >> "$LOG"
    [ $RC -eq 0 ] && { ok=1; break; }
    echo "$(date +%T) iqueue $QUEUE@$LANE: $next attempt $attempt failed (rc=$RC): $(grep -E 'FAILED|Error' "$LOG" | tail -1 | cut -c1-200)"
    ${INSTRUCT_PULL:-git pull -q --ff-only} || true
  done
  if [ $ok -eq 1 ]; then touch "$ST/$next.done"; ev "$next" done; echo "$(date +%T) iqueue $QUEUE@$LANE: $next done"
  else touch "$ST/$next.skipped"; ev "$next" skipped; echo "$(date +%T) iqueue $QUEUE@$LANE: $next failed twice; SKIPPED (tell the PI)"
    [ "$next" = "CHECK" ] && { echo "$(date +%T) iqueue $QUEUE@$LANE: render check failed; stopping the lane"; echo "EXIT=1"; exit 1; }
  fi
done
