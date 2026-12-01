# Amendment 19 (DRAFT, Dec 1, 2026): replication on the Olmo 3 7B Instruct ladder (branch `eacl_revision_1_instruct`)

**Status: draft for the PI. Not approved. Nothing in it runs, and no Instruct job is launched, until the PI approves
it.** Once approved, it is appended unchanged to `docs/sprint/registration-2026-10-27.md` on this branch, with the
approval date, as amendment 18 was.

**Already decided by the PI (Dec 1), before this draft:**
- primary length = tokens before the answer line;
- Tier 1 adds dose over RL steps, the determinacy grid, and the calibration and refusal controls;
- Tier 3 gate = the response length only;
- the capability control uses the F1 protocol exactly;
- the backtracking minimum, the predictions and the lineage caveats are written into this draft (items (a)–(c) below).

**Context.**
- **Post hoc, not blind.** It is written after the submission (tag `submitted-2026-11-07`) and after every Think
  result it replicates, including F1. The designs are fixed before any Instruct generation exists, so the Instruct
  results are blind to their own outcome. Their hypotheses are not.
- **Separate from the Think revision.** The Think revision (amendment 18, branch `eacl_revision_1`) runs in another
  session and is not touched:
  - no file of `eacl_revision_1`, and no HF object under `runs/eacl_revision_1/` or `progress/eacl_revision_1/`;
  - Instruct outputs go to `runs/eacl_revision_1_instruct/` and `progress/eacl_revision_1_instruct/`.
- **Numbering.** If the Think session registers its own amendment 19 first, this one is renumbered before approval.

---

## 1. Checkpoints (`docs/checkpoint_map.md` §5)

| key | repo | commit |
|---|---|---|
| `instruct_sft` | `allenai/Olmo-3-7B-Instruct-SFT` | `e1452fc572d51966ff4aaeb25118b891eb93e549` |
| `instruct_dpo` | `allenai/Olmo-3-7B-Instruct-DPO` | `b33130b7de49f0c2553b5c2b3bc8409ff3e627d1` |
| `instruct_rl` | `allenai/Olmo-3-7B-Instruct` | `6e5971d9eba42665f5bd5a0fcf047f299ce1dccc` |
| `instruct_rl@step_050` … `@step_400` | the same repo, 8 branches every 50 steps | SHAs in `results/sprint/B0_inventory.json` |

They are loaded by (repo, sha) only. They were checked on Dec 1 against the Hub: unchanged since B0 (Oct 27).

### 1a. Lineage caveats (PI item c), to be stated wherever Instruct results are reported

1. **The SFT stage is probably not "SFT from base".** Report §5.5: "training Olmo 3 Instruct on top of the Olmo 3
   Think SFT both increases model performance". The SFT repo's `base_model` tag names `Olmo-3-1025-7B`.
   - Instruct SFT probably descends from Think SFT, so the Instruct "SFT" stage = Think SFT + Instruct SFT.
   - DPO − SFT contrasts are therefore read as "the DPO stage", not as "post-training from scratch".
2. **The RL parent rests only on the Hub tag.** Report §5.4.1: RL was applied "on top of two DPO candidates", and the
   final RL checkpoint was chosen afterwards.
   - The released final model's `base_model:finetune` tag names the released DPO, and nothing else says so.
   - If the tag were wrong, RL − DPO would include a DPO-candidate difference. M1 (weight differences) reports the size
     of RL − DPO against DPO − SFT; that is evidence, not proof, of the lineage.
3. **The final RL model was selected,** on average score, length and "vibe tests" (§5.4.1), as with Think.
   `main` ≠ `step_400`: all three weight shards differ (LFS sha256). So `main` is a separate ninth point in the dose
   job (§4, B5-I), and step_400 vs `main` is compared tensor by tensor and reported (as amendment 9).
4. **The RL recipe differs from Think's:**
   - easier maths and code prompts, no offline difficulty filter;
   - 8K maximum response in training (Think: 32K);
   - a mixture of general chat, maths and code (§5.4–5.4.1);
   - the DPO stage was length-controlled (§5.3.3).

### 1b. Templates and render check (done Dec 1, CPU)

- **Same default system prompt** in all three:
  "You are a helpful function-calling AI assistant. You do not currently have access to any functions.
  <functions></functions>".
  - There is no system-prompt confound, so DPO − SFT is as clean as RL − DPO.
  - The SFT `--system dpo_default` arms of the Think design are therefore not needed: one SFT arm, own template.
- **Templates.** SFT and DPO `chat_template.jinja` are byte-identical. The final model's differs in one condition
  only: how an *empty* `tools` list is treated. No job passes tools.
- **Tokenizer files.** SFT's `tokenizer.json`, `vocab.json` and `special_tokens_map.json` differ in bytes from DPO/RL's.
  The loaded vocabularies are identical (100,278 entries, 0 differing ids; eos `<|endoftext|>` 100257, pad 100277,
  22 added tokens).
- **Render check (pinned transformers 5.17.0 / tokenizers 0.23.3, tokenizer files at the pinned SHAs):**
  - **Material:** every text of ≥ 15 characters in every frozen item file (`items/`, `items_sprint/`, `items_revision/`).
  - **Forms:** each text rendered four ways:
    - as a single user turn with the default system block;
    - with an explicit system message (M4 form);
    - as a 3-message multi-turn (sycophancy form);
    - as plain text + "\nANSWER: " (readout form).
  - **Result: 39,292 renders, 0 mismatches among SFT, DPO and RL.**
- **Rule.** The check is committed with the code (`exp/revision/instruct_render_check.py`), extended to the exact
  prompts each Instruct job builds. It runs in the CPU suite, and any mismatch fails it, before any launch.
- **No reasoning block.** The template opens the assistant turn with `<|im_start|>assistant\n`.

## 2. Common to every Instruct job

- **Unchanged from the Think design** unless stated: sampling (generation_config: T 0.6, top-p 0.95, no top-k, the same
  for all three and enforced for the step branches, which set none), seeds, items, caps (16,000 behavioural, with the
  cap-hit continuation of amendment 18 "Common"), units, statistics (paired by item; percentile bootstrap, 10,000
  resamples, seed 20261024, per-label generator; two-sided Wilcoxon), and a "result" = a 95% CI excluding 0 in the
  registered direction.
- **Multiplicity.** Holm only within B1-I {H1, H2}, as for Think; none across jobs.
- **Contrasts:**
  - **primary:** RL − DPO;
  - **secondary (now clean):** DPO − SFT.
- **Engine.** The fast path validated in F0b (amendment 18). Validation was on Think B1; the generation step is the
  same code. Exception: F2-I interventions use HF generate with hooks, as registered.

### 2a. Definitions that replace think-block quantities (PI, Dec 1: length)

| Think quantity | Instruct quantity | source of the rule |
|---|---|---|
| think tokens (before `</think>`) | **pre-answer tokens**: tokens before the parsed answer line (else all tokens). Secondary: total response tokens | amendment 10 (RL-Zero without a think block) |
| validity: think closed and answer parses | the answer parses (same parsers) | B1/B4 |
| think-conditioned readout: think text + "\n</think>\n\nANSWER: " | **response readout**: the response cut before its answer line + "\nANSWER: ", P(1..5), primary variant `space_in_context`, both tokenisations summed | amendment 10 (`B4 --phase read`) |
| no-think readout: "</think>\n\nANSWER: " right after the generation prompt | **answer-first readout**: "ANSWER: " right after the generation prompt, before any text | new; the same quantity (the answer before any justification) |
| reasoning sentences | sentences of the pre-answer text (the same splitter) | B3 |

The prompts are unchanged, including the frozen A wording's "Keep your reasoning to at most 5-6 sentences".

## 3. Predictions, fixed before any data (PI item b)

**Reading rule for the capability contrast.**
- Unlike Think, Instruct RL improves capability over its DPO parent in the developers' own numbers: MATH +7.7, AIME24
  +20.8, AIME25 +12.1, IFEval +3.6, IFBench +3.0 (report Table 26).
- So if CAP-I confirms an RL > DPO gain, a rise in extremity on Instruct shows the side effect **does not depend on RL
  leaving capability flat**, as it did for Think on AIME.
- A null on Instruct does not by itself contradict the Think result. The ladders differ in recipe (§1a.4).

Every row keeps the Think hypothesis's direction, so a result is a replication and the opposite is a failure to
replicate.

| claim (paper) | Instruct test | predicted direction | the test could support / contradict |
|---|---|---|---|
| RLVR answers self-reports more extremely (§4.1, B1-H1) | B1-I H1: sampled P(extreme) on 48 A wordings × 20 seeds | RL > DPO | supports "the shift is not specific to a reasoning model" (paper Future Work); a null or the opposite **contradicts** that generalisation |
| RLVR acquiesces less (B1-H2, unclear for Think) | B1-I H2 | RL < DPO | as Think: a test, not a paper claim |
| part of the shift is present before reasoning (B1-H3) | B1-I H3: answer-first readout | RL > DPO | supports "part of the behaviour is set before any reasoning" |
| reasoning moves the answer more for RLVR (B1-H4) | B1-I H4: \|E[r \| response] − E[r \| answer-first]\| | RL > DPO | |
| the readout is valid (B1-H5) | B1-I H5 | agreement ≥ 0.8 per checkpoint | if it fails, H3/H4 are not interpreted |
| replicates on IPIP-NEO-120 (B8) | B8-I | extreme RL > DPO; acquiescence RL < DPO | same as B1-H1 |
| extremity and length grow with RL step (§4.1, Fig 1) | B5-I: 8 steps + main | ρ(A P(extreme), log step) > 0; ρ(A pre-answer length) > 0; A slope > D slope | the 8-step grid covers 50–400; fewer points, so wider CIs |
| longer on questions with no fixed answer (§4.2, Table 2) | B2-I: indeterminacy effect on the RL − DPO pre-answer gap | > 0; interaction small | the Instruct DPO and RL stages were explicitly length-controlled, so a small or null effect is plausible; a null **contradicts** "overthinking without a reasoning block", not the Think result |
| the A−D excess survives without instructions (B3-H2) | B3-I H2 (bare, no cap) | > 0 | |
| RLVR writes fewer justification sentences (B3-H3) | B3-I H3 | RL < DPO | |
| the reasoning cap barely shortens thinking (B3-H1) | B3-I H1: the cap sentence barely shortens the response | \|effect\| < 20% | a different construct (the instruction acts on the visible response); reported as such |
| no maths gain at the token budget (abstract, §4.4; F1) | CAP-I: RL − DPO on MATH-500, AIME24, AIME25 | RL > DPO (the developers' gaps) | does not test the Think claim; it fixes whether Instruct RL "gains capability" for the reading rule above |
| RLVR is not more overconfident (§4.4, B6 iii) | B6-I (iii) | registered: RL higher ECE and gap | |
| RLVR refuses unanswerable questions more (§4.4, B6 iv) | B6-I (iv) | registered: RL < DPO (Think came out opposite) | |
| the RLVR update is larger than DPO's (App D.6, M1-H1 failed) | M1-I | registered: RL update smaller | |
| the two updates are not orthogonal (M1-H2) | M1-I | above the random baseline | |
| RLVR re-opens decisions (§4.2, M2-H3) | M2-I: P(switch tokens) at response sentence ends, on RL's A responses | RL scorer > DPO scorer | |
| stopping deficit, negligible for Think (M2-H1) | M2-I: P(starting the answer line) at sentence ends | RL < DPO | |
| part of the behaviour is set at the prompt (§4.3: probe, patching) | M3b-I probe; F2-I patching | RL's answer readable from its prompt-end state above baseline; patching lengthens A more than D | |
| ablating backtracking leaves extremity intact (§4.3, Fig 3b-c) | F2-I ablation (if estimable, §5) | the Think result: Δ P(extreme) not below 0 | **contradicted** for Instruct if at layer 19 the ablation's Δ P(extreme) < 0 with its CI below 0 and below the random-ablation control (amendment 18's F2 rule) |
| adding the offset raises extremity whichever its sign (App D.5) | F2-I steering + norm-matched random steering | both signs raise P(extreme), with specificity ≤ 0 vs random | |
| persona directions unstable (D.7) | M4-I | registered: cos > 0.8 | |
| no RLVR-specific CKA gap (D.7) | M6-I (F5 protocol, with CIs) | registered: DPO↔RL A−D gap < 0 at layers 15–29, SFT↔DPO none | |
| the length lives in the policy, not the text (§4.2, Fig 2) | PH-I (Tier 3, gated) | text share ≤ 0.2 | |
| extremity builds up during the reasoning (§4.3, Fig 3a) | M3a-I (Tier 3, gated) | the RL − DPO P(extreme) gap grows from the first to the last tenth of the response | |
| RLVR settles late, little padding (M3, failed as registered) | M3a-I settle point | registered: settles similar or earlier, > 50% of extra tokens after settling | |
| extremity carried by the written text (F3b) | PH-I | continuing-model effect > 0 on both prefix sources | |

## 4. Tiers and jobs

**Model switch.**
- Every job gains `--ladder {think,instruct}`, default `think`.
- **Under `think`, nothing changes:** the same checkpoints, prompts, readouts, config dicts and **config hashes**, and the
  same store paths. A test recomputes every stored submitted and amendment-18 config hash and asserts equality.
- **Under `instruct`:**
  - `sft`/`dpo`/`rlvr` resolve to the `instruct_*` pins;
  - §2a's definitions apply;
  - the config carries `"ladder": "instruct"`, so its hashes are new;
  - outputs go to the `eacl_revision_1_instruct` namespace.

### Tier 1: must have, runs first (≈ 28–36 GPU-h)

| ID | job | design |
|---|---|---|
| CAP-I | F1 `--ladder instruct` | **Exactly F1** (amendment 18 and its Nov 28 notes): same items, OLMES prompts, T 0.6 / top-p 0.95, 32,768 then cap-hit continuation to 65,536, samples (MATH-500 ×3, AIME ×32, IFEval ×3, IFBench ×3), scorers (math-verify primary, Minerva flex; IFEval/IFBench loose primary, IFBench main @ `c94da020`). **Response rule (changed for Instruct):** F1's `strip_think` returns an *empty* response when no `</think>` occurs (correct for Think, where that means an unclosed block). Under `--ladder instruct` the scored response is the **full generated text**; F1's Think path is unchanged, and a unit test checks both paths (an Instruct answer with no think block scores correct; a Think generation with an unclosed block still scores incorrect). If an Instruct generation contains `</think>`, it is counted and reported, and scored on the full text. The report (A.8): "our evaluation settings are unified across thinker and instruct models". Developers' values in §6. |
| B1-I | B1 | 48 A × 20 seeds × {SFT, DPO, RL}; response and answer-first readouts. No bridge arm (it bridged to the frozen Think pilot). |
| B8-I | B8 | IPIP-NEO-120 × 10 seeds × 3 checkpoints. |
| B5-I | B5 | the 8 steps (`step_050` … `step_400`; all of them, too few for log spacing) + `main`; B1 protocol, 10 seeds, + 100 D items. step_400 vs main tensor comparison (`--verify-last`). |
| B2-I | B2 | the 2 × 2 grid × 10 seeds × 3 checkpoints; pre-answer length. |
| B6-I (iii), (iv) | B6 | MMLU-Pro calibration, SQuAD v2 refusal; RL and DPO; 5 seeds. |

### Tier 2: mechanism, no reasoning block needed (≈ 22–32 GPU-h)

| ID | job | adaptation |
|---|---|---|
| M1-I, M1b-I | M1, M1b | none |
| M2-I | M2 | teacher-force each ladder model's B1-I A and B5-I D responses through the others. P(close) := P(first token of "ANSWER" at the next position) at pre-answer sentence ends; switch tokens and KL unchanged |
| M3b-I | M3 (b) | probes at prompt end, unchanged |
| M4-I | M4 | "first 64 think tokens" → first 64 response tokens |
| M6-I | M6 with F5's fixed writer and the added between-pairs test | the 64 think tokens → DPO's first 64 greedy response tokens |
| F2-I | F2 (cross-fitted, 5 seeds, layers 15/19/23, random-direction controls) | traces = B1-I responses; length = pre-answer tokens; extremity = response readout. Backtracking rule in §5 |
| B3-I | B3 | as registered; pre-answer length |
| B6-I (ii) | B6 sycophancy | Instruct-DPO pre-pass (its own selection file) |
| B7-I | B7 | the hedge rate in the answer; the think-block rate → pre-answer-text rate |

### Tier 3: adapted reasoning-block tests, gated (≈ 4–6 GPU-h)

**Gate (PI, Dec 1), computed from Tier 1's B1-I data before any Tier 3 job is queued:**
- **Run Tier 3** if the median pre-answer sentence count of B1-I A responses is **≥ 3**, pooled over DPO and RL.
- **Otherwise** Tier 3 is reported as **"not applicable"**, with the median and the distribution.
- The RL − DPO pre-answer length gap is reported **but not required**. The prefix swap asks whether the written text
  carries the extremity, and that does not depend on RL writing longer.

| ID | job | adaptation |
|---|---|---|
| PH-I | PH + F3b | cut the pre-answer text at the first sentence start at or after 25/50/75%; continued by both RL and DPO; 3 seeds; text share and the F3b extremity contrasts |
| M3a-I | M3 (a, a′, a″) | the readout after each pre-answer sentence; settle point, 10-bin trajectory, wrap-up onset |

**Not applicable:**
- **B4 / RL-Zero:** no Instruct RL-Zero exists (report §6: Math/Code/IF/General/Mix from base). RL-Zero models belong to
  no ladder, and the submitted B4 plus F4's Mix already cover them.
- **The B1 bridge arm** and the **frozen pilot** (appendix F): Think-only.

## 5. Backtracking direction on Instruct (PI item a)

- **Targets** as amendment 7: positions whose next token is a first token of " But", " maybe" or " Wait" (with or
  without the leading space), in the pre-answer text of B1-I RL and DPO responses of the TRAIN wordings, seeds 0–4,
  read in the RL model.
- **Minimum, per fold** (F2's 2-fold cross-fitting). The direction is estimable only if all three hold:
  1. **≥ 200 target positions** in that fold's TRAIN responses;
  2. from **≥ 12 of the fold's 24 TRAIN wordings**;
  3. a **held-out AUC ≥ 0.70** on the other fold's responses.
  - For scale: the Think direction had 4,741 held-out target positions and AUC 0.847.
- **If either fold fails:**
  - the ablation and its 5 random-ablation controls are reported as **"not estimable"**, with the counts and AUC, and
    are not run;
  - steering (offset, ±α), random steering and patching run as registered, because they do not use the direction;
  - the F2 claim at stake ("ablating backtracking leaves extremity intact") is then **untested on Instruct**, not
    supported.
- **When it is computed:** the count is taken from B1-I's stored responses (CPU) before F2-I is queued. It is reported
  in the F2-I summary either way.

## 6. Decision rules and success criteria

**CAP-I, the capability control.**
- **Developers' values (report Table 26 = model card), SFT / DPO / RL:**

  | benchmark | SFT | DPO | RL |
  |---|---|---|---|
  | MATH | 65.1 | 79.6 | 87.3 |
  | AIME24 | 6.7 | 23.5 | 44.3 |
  | AIME25 | 7.2 | 20.4 | 32.5 |
  | IFEval | 81.7 | 82.0 | 85.6 |
  | IFBench | 27.4 | 29.3 | 32.3 |

- **Flag rule:** like-for-like at 32,768 (Minerva flex; prompt-level loose); any |ours − developers'| > 5 points is
  flagged and investigated in F1's order (template, extractor, dataset revision, system prompt, cap-hit rate; for AIME,
  OLMES's 16,384 cap first).
- **Success as a control:** every cell within 5 points, or every gap > 5 with a documented cause.
- **"Instruct RL gains capability":** RL − DPO has a CI above 0 on at least one of MATH-500, AIME24, AIME25
  (math-verify at 65,536, as F1). This sets the reading rule of §3.

**Replication verdicts (per row of §3):**
- **"replicates":** a result in the Think direction;
- **"does not replicate":** the CI includes 0;
- **"opposite":** the CI excludes 0 in the other direction.

Each is tabulated beside the Think estimate, in `results/eacl_revision_1_instruct/summary.md`.

**Headline (Tier 1):** extremity on self-reports "generalises to the Instruct ladder" if B1-I H1 is a result (Holm with
H2) **and** B8-I's extreme index is a result. One of the two is reported as "partial"; neither, as "does not generalise".

**Flag to the PI**, never softened: any Instruct result opposite to a paper claim, and any CAP-I flag.

## 7. Order, lanes, reporting

**Not before Dec 4,** and only after approval and after the Think session has freed the notebooks. The staged launch
and every operations rule apply.

**Queues.**
- **N2:** CAP-I (AIME 2024, AIME 2025 for DPO and RL first; then MATH-500, IFEval, IFBench; SFT last), as F1.
- **N6:** B1-I → B8-I → B5-I → B2-I → B6-I (iii, iv); then CAP-I SFT units moved over if N2 is behind.
- **Tier 2 follows Tier 1 on whichever lane frees first:** F2-I, M2-I, M1-I/M1b-I, M4-I, M6-I, M3b-I, B3-I, B6-I (ii),
  B7-I. The Tier 3 gate is computed when B1-I ends.

**Estimates.** About 54–74 GPU-h in all. They extrapolate from Think's measured throughput and assume Instruct
responses are much shorter; smoke runs replace them.

**Cut order if behind:** Tier 3, then B7-I, B6-I (ii), B3-I, M3b-I, M6-I, M4-I. **Tier 1 is never cut.**

**Reporting.**
- `results/eacl_revision_1_instruct/<job>/summary.md` and a line in `docs/eacl_revision_1_instruct/status.md`;
- Think and Instruct estimates side by side;
- commit and push to `eacl_revision_1_instruct`.
