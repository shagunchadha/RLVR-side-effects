#!/usr/bin/env bash
# The one command an Instruct lane cell runs (docs/eacl_revision_1_instruct/lane_procedure.md):
#   bash exp/launch/instruct/start.sh <first|second> <N2|N6>
# Only after the handover line for that lane is in docs/eacl_revision_1/status.md on eacl_revision_1 (operations.md).
# Runs in the foreground until the queue ends. Checks the environment, then hfsync (pull this namespace, push every
# 5 min) around queue.sh. Same command after a sandbox restart: the queue resumes from HF.
set -euo pipefail
cd "$(dirname "$0")/../../.."
QUEUE="${1:?queue: first or second}"; LANE="${2:?lane: N2 or N6}"
case "$QUEUE" in first|second) ;; *) echo "REFUSED: queue must be first or second, not $QUEUE"; exit 2;; esac
case "$LANE" in N2|N6) ;; *) echo "REFUSED: lane must be N2 or N6, not $LANE"; exit 2;; esac
[ -n "${HF_TOKEN:-}" ] || { echo "REFUSED: HF_TOKEN is not set"; exit 2; }
[ -n "${HF_REPO:-}" ] || { echo "REFUSED: HF_REPO is not set"; exit 2; }
BR="$(git rev-parse --abbrev-ref HEAD)"
[ "$BR" = "eacl_revision_1_instruct" ] || { echo "REFUSED: checkout is on $BR, not eacl_revision_1_instruct"; exit 2; }
PY="${INSTRUCT_PY:-env -u PYTHONPATH -u PYTHONSAFEPATH /tmp/sprint_venv/bin/python}"
$PY -c "" || { echo "REFUSED: no sprint venv (bash exp/setup_env.sh first)"; exit 2; }
export STORE=hf RESULTS_DIR="${RESULTS_DIR:-/tmp/instruct_out}"    # hfsync and the jobs must use the same directory
LOGS="${INSTRUCT_LOGS:-/tmp/instruct_logs}"; mkdir -p "$LOGS" "$RESULTS_DIR"
exec $PY -m exp.hfsync run --root "$RESULTS_DIR" --jobs eacl_revision_1_instruct --lane "instruct_$LANE" \
     --log "$LOGS/lane.log" -- bash exp/launch/instruct/queue.sh "$QUEUE" "$LANE"
