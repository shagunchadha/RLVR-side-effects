# Known issues (branch `eacl_revision_1_instruct`, amendment 19)

## F1's scorer would score every Instruct answer as empty (fixed before any run)

**Found** Dec 1, while checking the amendment 19 draft. `exp/revision/scorers.py: strip_think` returns an empty response
when no `</think>` occurs. That is right for Think, where it means an unclosed block. Instruct writes no think block,
so every Instruct generation would have scored 0.

**Fix (registered in amendment 19, CAP-I response rule):** under `--ladder instruct` the scored response is the full
text. The Think path is unchanged.
- **Tests:** `tests/sprint/test_instruct_ladder.py::test_cap_i_response_rule` (the Think path still scores an
  unclosed generation wrong) and `::test_b6_grading_instruct_vs_think`.
- **Same pattern fixed in the other Tier 1 code:**
  - B6's `final_line` and its statuses (`exp/ladder.py: response, has_response`);
  - the shared generation row (`exp/jobs/_gen.py`);
  - the Likert readout (`exp/harness.py`).

## Windows checkout: frozen files fail the manifest test (environment, not code)

- **Symptom.** In this worktree (`core.autocrlf=true`), `tests/sprint/test_matched_prompt.py::test_full_run_is_untouched`
  fails: `scripts/full_run.py`, `items/grading.py`, `items/prompts.py` and three item JSONs "differ from the manifest".
- **Cause.** Those files are not marked `-text`, so the checkout gives them CRLF endings.
- **Not a code fault.** Their committed blobs match `items/MANIFEST.sha256` exactly (checked Dec 1).
- **Workaround (local only).** Rewrite them byte-exact from `HEAD` (`git show HEAD:<file> > <file>`). This leaves no
  content diff, and the repository is not changed. Linux checkouts are unaffected.

## IFEval checker unit test was intermittent: cause found; the scoring path is seeded (Think F1 unaffected)

**Status:** fixed in the test (Dec 1). No scorer code changed and no stored score changes.

- **Symptom.** `test_google_ifeval_unit_tests[instructions_test]` failed once in a full run and then passed. Rerun
  60 times, `test_english_capital_checker` failed 7 times.
- **Cause.** That Google test checks "THIS IS AN ENGLISH SENTENCE. EVERY LETTER IS CAPITALIZED!!! AMAZING." with
  `langdetect`, which Google's tests leave unseeded. Unseeded, langdetect calls the sentence German in about 4.5% of
  calls (9 of 200). Seeded, it says English in 200 of 200. The test ran Google's suite directly, without the seeding
  that F1's scoring applies.
- **The scoring path is seeded.** `exp/revision/scorers.py: _seed_checkers` seeds `random` and
  `langdetect.DetectorFactory.seed` before every check. Each langdetect detector copies that seed when it is created.
  Checked on Dec 1:
  - **Order and process:** on 839 official examples (Google's 541 GPT-4 IFEval responses and IFBench's sample
    outputs), the per-item scores are identical in forward and reversed order and under five `PYTHONHASHSEED` values,
    each in a separate process.
  - **Disturbed state:** the IFEval verdict on the all-caps sentence is fixed even when `random` and the langdetect seed
    are disturbed between calls. Unseeded, that verdict flips in about 9% of calls (18 of 200).
- **Fix (tests only).**
  - The Google unit test now seeds exactly as the scoring path does.
  - New regression test `test_if_scoring_is_seeded_even_after_the_state_is_disturbed`. It fails when `_seed_checkers` is
    disabled (checked) and passes with it.
- **Think F1.** Unaffected. Its IFEval and IFBench scores come from this same seeded path (seeding was fixed in the
  Nov 28 note to amendment 18, before any F1 scoring). Scoring is reproducible. The scores are one fixed draw of the
  checkers' randomness, which is the property the Nov 28 note already records.

## Lane separation on HF (by design, recorded for the handover)

The Instruct lane must not reuse the Think lane runners, which would collide with the Think lanes on HF:
- `exp.hfsync run` pulls all of `progress/**`;
- it pushes logs to `logs/<lane>/`;
- `exp/launch/queue.sh` keeps its state in `_queue/<LANE>`.

**What the Instruct lane uses instead:**
- its own queue runner, `exp/launch/instruct/queue.sh` (state in `eacl_revision_1_instruct/_queue/`);
- `hfsync run --jobs eacl_revision_1_instruct` (the pull is restricted; `--jobs` is new and optional, and the default
  is unchanged);
- the log lane name `instruct_<lane>`, with its logs in `/tmp/instruct_logs/`;
- queues named by order, not by notebook (`instruct_first.txt` runs on whichever lane is handed over first, `instruct_second.txt` on the other; state in `_queue/<queue>/`), PI, Dec 1;
- weights in `/tmp/instruct_w`, outside `$RESULTS_DIR`.
- **Queues never idle (PI, Dec 1).** A lane with no running job is reclaimed within minutes. So when the next job has no
  launcher yet (F2-I before the Think F2 engine verdict) or the queue is empty, `queue.sh` ends cleanly (`QUEUE END`,
  `EXIT=0`) instead of waiting. When it starts its last runnable job, it first logs `QUEUE ENDS AFTER <job>`; the
  line is pushed to HF with the lane log, and this session tells the PI with the expected end time. The same runner
  serves queues `first` and `second`. Tested: `tests/sprint/test_instruct_ladder.py::test_queue_ends_instead_of_idling`.
