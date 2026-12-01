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
