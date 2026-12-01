# Instruct lanes: queue-end prediction and reporting (PI, Dec 1)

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
