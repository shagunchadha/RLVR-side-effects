# Instruct replication status (branch `eacl_revision_1_instruct`, registration amendment 19)

Each line records what ran, what changed, and anything that contradicts a claim in the paper. The Think revision
(amendment 18, branch `eacl_revision_1`) keeps its own `docs/eacl_revision_1/status.md`. Lane handovers are written
there, by the session handing the lane over, before this session touches the lane.

**Numbering (PI, Dec 1):** amendment 19 is the 7B Instruct replication. Further Think changes stay as dated notes under
amendment 18, not as new amendments.

| date | job | what ran | change vs submitted | contradicts a paper claim? |
|---|---|---|---|---|
| 2026-12-01 | Step 0 | Instruct checkpoints pinned (`docs/checkpoint_map.md` §5; unchanged since B0, Oct 27). `step_400` ≠ `main` (weights differ). Render check on CPU: SFT, DPO and RL give identical token ids on 39,292 renders of every frozen item set (vocabularies identical despite different SFT tokenizer file bytes). Found: F1's `strip_think` scores text without `</think>` as empty, so CAP-I needs an Instruct response rule (registered). | none (registration only) | no |
| 2026-12-01 | Step 0 | **Amendment 19 approved by the PI** and appended to the registration on this branch. Lanes: N2 handed over on Dec 4, N6 after F3. Nothing launched. Code started. | none | no |
| 2026-12-01 | Code (Tier 1) | **Ladder switch and Tier 1 code ready; nothing launched.** `--ladder instruct` (`exp/run.py`) resolves `sft`/`dpo`/`rlvr` (and `rlvr@<branch>`) to the Instruct pins; `Store` adds `"ladder": "instruct"` and the `eacl_revision_1_instruct/` prefix. Instruct text rules in `exp/ladder.py` (frozen parser on a virtual close; pre-answer split by amendment 10's rule; response and answer-first readouts; CAP-I full-text response). Adapted: B1, B8, B5 (8 steps + main, step_400 vs main), B2, B6 (iii, iv), F1; every other job refuses `--ladder instruct`. **Think configs and hashes unchanged:** 87 Think configs, snapshotted from the pre-change commit `af1a9e9`, are identical, and three submitted hashes reproduce (M1 `1452eadae569`, M5 `9d5ff778ba3d`, M6 `e209728a32f9`). Render check on the exact Tier 1 prompts: 8,611 renders, 0 mismatches. Launchers `exp/launch/instruct/` and queues `instruct_N2.txt` (CHECK → B1 → B8 → CAP → B5 → B2 → B6) and `instruct_CAP_N2.txt`, CPU dry-run tested. CPU suite: 169 passed, 1 skipped. | none | no |
