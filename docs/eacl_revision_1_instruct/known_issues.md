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

## IFEval checker unit test is intermittent

`tests/sprint/test_revision_scorers.py::test_google_ifeval_unit_tests[instructions_test]` failed once in a full run on
Dec 1, then passed alone, within its module, and in two more full runs. Google's checker draws unseeded random values
(Think known issue 3), and its own unit tests are not seeded. No scorer code is involved.

## Lane separation on HF (by design, recorded for the handover)

The Instruct lane must not reuse the Think lane runners, which would collide with the Think lanes on HF:
- `exp.hfsync run` pulls all of `progress/**`;
- it pushes logs to `logs/<lane>/`;
- `exp/launch/queue.sh` keeps its state in `_queue/<LANE>`.

**What the Instruct lane uses instead:**
- its own queue runner, `exp/launch/instruct/queue.sh` (state in `eacl_revision_1_instruct/_queue/`);
- `hfsync run --jobs eacl_revision_1_instruct` (the pull is restricted; `--jobs` is new and optional, and the default
  is unchanged);
- the log lane name `instruct_N2`, with its logs in `/tmp/instruct_logs/`;
- weights in `/tmp/instruct_w`, outside `$RESULTS_DIR`.
