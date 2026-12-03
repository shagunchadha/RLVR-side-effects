# Instruct lanes: launch, queue-end prediction and reporting

`docs/eacl_revision_1/operations.md` governs everything else (handover lines, watcher, staged launch). This file adds
the rules the PI set for the Instruct queues.

1. **The queue never idles.** `exp/launch/instruct/queue.sh` ends cleanly (`QUEUE END`) at a job with no launcher (F2-I
   before the Think F2 engine verdict) or when nothing is left. It logs `QUEUE ENDS AFTER <job>` when it starts its last
   runnable job. This applies to queues `first` and `second`.
2. **Predicted queue end, always in IST.** Computed with
   `python -m exp.analysis.instruct_eta --queue <first|second>` from the queue's events
   (`progress/eacl_revision_1_instruct/_queue/<queue>/events.csv`, UTC). It scales the prior per-job hours by the speed
   measured on finished jobs.
   - **At handover:** report it to the PI from the priors, with the range.
   - **After every finished job:** recompute it from the measured speeds and report it. The watcher sees the
     `<job> done` line in the lane log; the events file has the exact times.
   - **At once, whenever it changes materially:** shifts by more than 1 h, or the job that ends the queue changes.
3. **Night rule.** Tell the PI as soon as the predicted end (point estimate) falls between 00:00 and 08:00 IST, so they
   can plan around it. Also say when only the range reaches into that window. Early on, with priors only (+-25%), the
   range spans about a day and always does, so the point estimate is the trigger.
4. **One hour before.** The `QUEUE ENDS AFTER` line is the last warning, not the only one.

## Launch steps (added Dec 3)

**Before the handover (no GPU, no notebook):**

1. The branch is merged up to the head of `eacl_revision_1`, and pushed.
2. The CPU suite passes at the pushed commit. It includes the Think config snapshot (`test_instruct_ladder.py`).
3. The lane's queue file (and, for `second`, `instruct_CAP_second.txt`) is final, and every job up to the planned queue end has a launcher.
4. The Instruct revisions resolve on HF. No Instruct run or progress exists there that the queue doesn't know about.

**Launch (only after the handover line for that lane is pushed on `eacl_revision_1`):**

5. Read the handover line. The PI gives the notebook's new URL and token.
6. Clone the branch into its own directory, `/tmp/rlvr-instruct`, and never use the Think checkout:
   `git clone -b eacl_revision_1_instruct <repository> /tmp/rlvr-instruct`. Confirm the commit is the one tested.
7. Build the environment as a detached process with a log, and poll it: `bash exp/setup_env.sh`. Check versions, GPU,
   RAM and disk.
8. Put `HF_TOKEN` (over stdin, never in a file or cell) and `HF_REPO` in the kernel's environment. Print only
   `bool(...)`.
9. Start the `lane` cell through the notebook's run endpoint. It runs one command in the foreground, from
   `/tmp/rlvr-instruct`: `bash exp/launch/instruct/start.sh first N2` (N6: `start.sh second N6`, only after CHECK passed on the first
   lane). No code-mode request goes to that notebook while
   it runs.
10. Start the watcher. Then check on HF, in this order: CHECK passes, the B1-I smoke passes, the first full B1-I
    generations arrive (progress pushed every 5 min). Report the peak memory of each stage.
11. Give the PI the predicted queue end (rule 2 above).

**After a sandbox restart:** steps 6 to 10 again, with the same command. The queue resumes from HF.
