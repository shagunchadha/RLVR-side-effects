# Sprint registration: behavioural and mechanistic follow-ups (B1, B3, M1, M2)

Registered Oct 27, 2026 on branch `exp/mechanism-sprint`, **before any of these jobs produced a number**. B0 (checkpoint inventory) has run; it produces metadata, not outcomes. Experiments freeze Nov 2, write-up Nov 6.

**Status of everything here: post-hoc follow-ups** to the frozen study (`docs/analysis-plan.md`, tags `protocol-freeze-2026-10-23` and `analysis-plan-2026-10-24`). The frozen material is not modified. These hypotheses were written after seeing the main results, the exploratory addenda (`results/analysis/exploratory_*.md`) and the literature review, so they are **not blind**. "Confirmatory" below means **pre-specified for this sprint**, not pre-specified for the study.

## Fixed design facts

- **Checkpoints:** Olmo-3-7B-Think-SFT, -DPO and -Think (RLVR) at the SHAs in `docs/checkpoint_map.md`, loaded by (repo, sha) only (`exp/config.py`).
- **System prompt (found by B0, `docs/sprint/checkpoint_inventory.md`):**
  - **The difference:** the SFT chat template injects a different default system prompt ("You are Olmo, … December 2024 …") from DPO and RLVR, which are byte-identical to each other ("You are OLMo, a helpful function-calling AI assistant … November 2024 … <functions></functions>").
  - **Consequence for the frozen run:** it used each checkpoint's own default, so every frozen DPO − SFT contrast is confounded with this. RLVR − DPO is not.
  - **Rule here:** RLVR − DPO contrasts are primary everywhere. DPO − SFT contrasts are reported as **descriptive and confounded** unless a job runs SFT with the DPO system prompt as well (B1 and B3 option `--system dpo_default`; see "Decisions pending").
- **Sampling (B1, B3):** each checkpoint's `generation_config.json` defaults: temperature 0.6, top_p 0.95 for all three Think checkpoints per B0. This differs from the frozen run's 0.7 / 0.9, so B1 and B3 are a replication under different sampling, not a re-run. `max_tokens` = 16000. Per-request seeds 0..S-1.
- **Units and statistics** (unless stated otherwise):
  - **Pairing:** paired across checkpoints by item. The unit is the wording (n = 48) for component A and the base item (n = 50, option order o0) for component D, with the value being the mean over seeds.
  - **Primary statistic:** the mean of paired differences.
  - **Interval:** percentile bootstrap over units, 10,000 resamples, seed 20261024, generator `default_rng([20261024, crc32(label)])`.
  - **Test:** two-sided Wilcoxon signed-rank on the paired differences.
  - **A "result":** the interval of the primary statistic excludes zero in the registered direction.
  - **Multiplicity:** Holm only where stated. Everything else is raw, and the multiplicity is a stated limitation.
- **Validity:** a generation counts only if the think block closed and the required field parses (the frozen parser `items/answer_parser.py`, imported read-only). The B3 "bare" condition uses the lenient parsers in `exp/parsers.py`, which are fixed now.

## Post-hoc lead to confirm (from the frozen full run)

Both observations are post hoc, from the frozen run's component A answers (valid generations: SFT 141, DPO 143, RLVR 139):
- **Extreme-answer share** (rating 1 or 5): SFT 0.454, DPO 0.203, RLVR 0.381. **RLVR − DPO = +17.8 points.** The +17.7 quoted when this sprint was set up was the same quantity at a slightly different rounding or basis; the value recomputed at registration is 17.8, pooled over valid generations.
- **Acquiescence index** (plan §7: mean scored rating of positive wordings minus mean scored rating of reverse-keyed wordings, per trait, `results/analysis/table1_traits_*.csv`): RLVR is lower than DPO on 7 of 8 traits.

These are what B1 re-tests with fresh samples.

---

## B1: Likert resampling, think-conditioned and no-think readouts

- **Design:** 48 A wordings × 3 checkpoints × 20 seeds, generated with each checkpoint's own default system prompt; 2,880 generations.
- **Readouts per generation:**
  - **Think-conditioned:** P("1".."5") right after the model's own think text followed by "\n</think>\n\nANSWER: ".
  - **No-think:** once per wording and checkpoint, the prior with the think block closed immediately.
- **Readout variant:** the primary variant is the one with single-token, prefix-consistent options (expected "space_in_context"). Both variants are stored.

| ID | Hypothesis | Direction | Primary metric | Status |
|---|---|---|---|---|
| B1-H1 | RLVR gives extreme ratings more often than DPO | RLVR > DPO | per wording: share of valid sampled answers in {1, 5}; mean of paired (RLVR − DPO) differences, n = 48 | confirmatory; Holm with B1-H2 |
| B1-H2 | RLVR acquiesces less than DPO | RLVR < DPO | acquiescence index per trait (plan §7 definition) from sampled answers; mean over traits of paired (RLVR − DPO), bootstrap over traits (n = 8); plus the sign count over the 8 traits | confirmatory; Holm with B1-H1 |
| B1-H3 | The extreme-answer difference is already present in the no-think prior | RLVR > DPO in no-think P(1) + P(5) | per wording, paired, n = 48 | exploratory (decides whether the extreme shift is produced during reasoning or already in the prior) |
| B1-H4 | Reasoning moves the readout away from the prior more for RLVR | \|E[r \| think] − E[r \| no-think]\| larger for RLVR | per wording: mean over seeds of the absolute shift in expected rating; paired RLVR − DPO | exploratory, two-sided |
| B1-H5 | The sampled answer agrees with the argmax of the think-conditioned readout | agreement ≥ 0.8 in every checkpoint | share of valid generations where they agree; per checkpoint, with a Wilson interval | descriptive check of the readout's validity; if it fails, B1-H3 and B1-H4 are not interpreted |
| B1-H6 | Readout entropy and E[rating] | none (descriptive) | per checkpoint and per trait | descriptive |

## B3: reasoning cap × answer format, on A and D

- **Design:** {with, without} the reasoning cap × {strict: answer format line + "justify in one sentence" (A) / "one-sentence justification" (D), as frozen; bare: the question alone} on the 48 A wordings + 50 D items × 10 seeds × 3 checkpoints; 11,760 generations.
- **D items:** the first 50 base items of the frozen 150, by `draw_index`, in option order o0.
- **Parsing:** "bare" answers use the lenient parsers (`exp/parsers.py`: an ANSWER line if present, else the last standalone 1–5 digit that is not a scale reference, or the last option-shaped capital letter).
- **Measures:** think tokens = tokens before "</think>"; sentences use the splitter of `exploratory_dithering.py`.

| ID | Hypothesis | Direction | Primary metric | Status |
|---|---|---|---|---|
| B3-H1 | The reasoning cap barely shortens thinking at any checkpoint | \|cap effect\| < 20% | per item: log(think tokens with cap / without cap) in the strict condition; mean, per checkpoint; result = the interval lies within ±log(1.25) | confirmatory |
| B3-H2 | RLVR's think-length excess on self-report over commonsense survives without any instruction | (RLVR − DPO on A) − (RLVR − DPO on D) > 0 in the bare, no-cap cell | per-item paired differences in think tokens; A and D bootstrapped independently; difference of the two means | confirmatory (tests whether the frozen A-vs-D length contrast is an artefact of the instructions) |
| B3-H3 | RLVR follows the one-sentence justification better than DPO | RLVR < DPO in justification sentences | strict, cap cell, A items; per wording, paired | confirmatory (replicates exploratory measure 3a under new sampling) |
| B3-H4 | Instruction format drives the extreme-answer share | none (two-sided) | A: share in {1, 5}, strict minus bare, per checkpoint | exploratory |
| B3-H5 | Format compliance in strict cells, cap effect on answers, accuracy on D | none | descriptive | descriptive |

## M1: weight-difference spectra (RLVR − DPO against DPO − SFT)

Per 2-D tensor: relative update size, effective and stable rank, top-32 singular values, numerical rank, and principal angles between the two updates' top-k singular subspaces (k = 8, 32). The unit is the tensor (all 2-D tensors present in all three checkpoints; 1-D norms are reported separately).

| ID | Hypothesis | Direction | Primary metric | Status |
|---|---|---|---|---|
| M1-H1 | The RLVR update is smaller than the DPO update | rel_dw(RLVR−DPO) < rel_dw(DPO−SFT) | share of 2-D tensors with a ratio < 1; exact sign test against 0.5; median log10 ratio | confirmatory |
| M1-H2 | The two updates are not orthogonal | mean cos² of the top-32 left singular subspaces > the random baseline k/n | share of 2-D tensors above the baseline; sign test; the same for right subspaces as secondary. Angles beyond min(num_rank) are not interpreted | confirmatory |
| M1-H3 | Where the RLVR update concentrates (layers, modules) | none | the per-layer × module heatmap of rel_dw and its ratio to DPO − SFT | descriptive |
| M1-H4 | Effective rank of RLVR − DPO compared with DPO − SFT | none (two-sided) | per tensor, ratio of effective ranks; median | exploratory |

## M2: teacher-forced scoring of the frozen traces

- **Traces:** every trace in `results/full_run_{sft,dpo,rlvr}/` (614 per checkpoint).
- **Re-tokenisation:** prompt and `raw_output` are re-tokenised with the trace's own checkpoint template and system prompt, exactly as `scripts/full_run.py` built the prompt.
- **Scoring:** each trace is scored under all three models on identical token ids.
- **Per position:** P("</think>"), P(switch tokens: first tokens of "Wait", "Hmm", "But", "Alternatively", with and without a leading space), entropy, chosen-token log-probability, and KL(RLVR ‖ DPO).
- **Aggregation:** at sentence-end positions inside the think block.
- **Fidelity:** re-tokenisation is checked against the frozen `prompt_tokens` (must match exactly) and `n_tokens` (mismatches counted and reported). Rows where the prompt does not match are excluded and counted.

| ID | Hypothesis | Direction | Primary metric | Status |
|---|---|---|---|---|
| M2-H1 | On RLVR's own A traces, RLVR is less willing to end its reasoning than DPO would be on the same text | mean P(</think>) at think-block sentence ends: RLVR scorer < DPO scorer | per trace, then per wording (mean over seeds); paired RLVR-scorer − DPO-scorer, n ≤ 48 wordings, valid RLVR traces | confirmatory |
| M2-H2 | That stopping deficit is larger on self-report than on commonsense | (M2-H1 difference on A) − (on D) < 0 | D: per base item on RLVR traces (o0 and o1 averaged); A and D bootstrapped independently | confirmatory |
| M2-H3 | RLVR puts more mass on switch tokens at sentence ends than DPO, on the same RLVR A traces | P(switch) at think sentence ends: RLVR > DPO | as M2-H1 | confirmatory |
| M2-H4 | Per-token divergence between RLVR and DPO is larger on A traces than D traces | mean per-token KL(RLVR ‖ DPO) over think positions: A > D | per trace mean, then per item; A against D (unpaired, item bootstrap) | exploratory |
| M2-H5 | Cross-scoring matrix (each trace set under each model) | none | descriptive | descriptive |

M1-H1/H2 and M2-H1–H3 are reported raw, with no Holm correction across the sprint (stated limitation).

## Decisions pending (to be fixed before B1 and B3 run)

1. **SFT system prompt in B1 and B3.**
   - **Registered default:** each checkpoint's own template (replicates the frozen run; RLVR − DPO clean, DPO − SFT confounded).
   - **Alternative:** also run SFT with the DPO default system prompt (`--system dpo_default`), adding about 960 B1 and about 3,920 B3 generations, so that DPO − SFT can be read without the confound.
   - **Recommendation:** add it for B1 only.
2. **Sampling for B1 and B3.** Model defaults (0.6 / 0.95), as briefed. If replication of the frozen numbers is the priority, an additional `--sampling frozen` (0.7 / 0.9) arm can be added.

Any change to the hypotheses, metrics or units after a job writes its first shard will be recorded here as a dated amendment, with the reason.

---

## Amendment 1 (Oct 28, 2026): SFT system-prompt arms, frozen-sampling bridge, matched-prompt sensitivity rerun

Committed and pushed **before B1, B3 or the rerun below wrote any output**. M1 (weight differences; no prompts, no sampling) was running at the time, so nothing here touches it. Reason: B0 found that the SFT template injects a different default system prompt from DPO and RLVR (`docs/sprint/checkpoint_inventory.md`; disclosure in `docs/sprint/disclosure-sft-system-prompt.md`). This amendment settles both "Decisions pending" above.

**Bug fixed before any B1/B3 shard (same commit series):** `--system dpo_default` sent the full DPO default text as an explicit system message. For an explicit system message both Think templates append " You do not currently have access to any functions. <functions></functions>" themselves, so the rendered block held that sentence twice and did not equal the DPO default. `exp/prompts_sprint.py` now sends the text without that suffix (`DPO_SYSTEM_MESSAGE`). A test (`tests/sprint/test_jobs.py::test_dpo_default_renders_the_dpo_default_block`, using the pinned SFT and DPO templates as fixtures) asserts that the rendered prompt is byte-identical to the DPO template's own default under both templates.

### C1. B1 system-prompt arms (decision pending 1)

- **B1 arms:** SFT, DPO and RLVR with their own templates (`--system own`, as registered), **plus SFT with the DPO/RLVR system prompt** (`--ckpt sft --system dpo_default`, 48 wordings × 20 seeds = 960 generations). The SFT own-template arm is kept.
- **Contrasts:**
  - **Matched DPO − SFT:** DPO (own) − SFT (`dpo_default`). The two prompts are then byte-identical.
  - **Frozen-style DPO − SFT:** DPO (own) − SFT (own), still confounded, kept for continuity with the frozen run.
  - **System-prompt effect within SFT:** SFT (`dpo_default`) − SFT (own).
  - All three are paired by wording (n = 48), with the B1 metrics, statistics and readouts.
- **Status:** exploratory. B1-H1 and B1-H2 remain RLVR − DPO, with Holm over the two as registered. No DPO − SFT hypothesis is added.
- **B3 is unchanged:** own templates only, so B3's DPO − SFT contrasts remain **descriptive and confounded**.

### C2. Sampling (decision pending 2)

- **B1 bridge arm at the frozen sampling:**
  - Parameters: temperature 0.7, top_p 0.9, no top-k filter (`--temperature 0.7 --top-p 0.9`). The frozen run set no `top_k`: it is unset in the checkpoints' `generation_config.json` and `None` in the transformers 5.14.1 defaults.
  - Size: seeds 0..4 (`--seeds 5`), `max_tokens` 16000, own templates, all three checkpoints; 48 × 3 × 5 = 720 generations.
  - Role: it separates "different sampling" from "different sample" when B1 at model defaults is compared with the frozen run.
  - It is a vLLM replication at the frozen parameters, not a re-run. The engine, RNG stream, batching and token cap differ from the frozen HF `generate` (cap 4000 there).
  - The B1 metrics are computed in this arm as well. They are reported next to the main B1 arm and the frozen values, as exploratory.
- **B3:** model defaults only (temperature 0.6, top_p 0.95 from `generation_config.json`). No frozen-sampling arm.

### C3. Post-freeze sensitivity rerun: SFT with the DPO/RLVR system prompt through the frozen pipeline

- **What:** the frozen full run for SFT, with **only the system prompt changed** to the DPO/RLVR default.
- **Command:** `scripts/full_run_matched_prompt.py --checkpoint sft --system-prompt-from dpo`.
- **Output:** `results/sprint/sft_matched_prompt/`.
- **Implementation:**
  - `scripts/full_run.py` is listed in `items/MANIFEST.sha256` and is **not modified**. The wrapper imports it and calls its `main()` unchanged. The manifest guard, version gate (`requirements_pinned.txt`, driver 595.71.05, RTX PRO 6000 Blackwell), items, `items/run_order.json`, batch composition and order, seeds (A: 0, 1, 2; others: 0), sampling (0.7 / 0.9) and caps (4000; E 16000) are therefore the frozen ones.
  - The single change is that the SFT tokenizer's chat template is replaced by the DPO checkpoint's template. The two differ only in the default system block; that was verified before registration on all 518 frozen items.
- **Checks before the model loads (any failure aborts):**
  - the vocabularies are identical;
  - for every frozen item, the swapped-template input_ids equal DPO's own render exactly;
  - SFT's own render differs from DPO's only before the first user turn.
  - The check and per-item prompt token counts go to `full_run_sft_system_prompt.json`. Every prompt becomes 19 tokens longer (as DPO's), so the left-padding in each batch changes accordingly. That is part of the manipulation, not a deviation.
- **Analysis (fixed now):** `python -m exp.compare_sft_matched` recomputes every frozen result that compares DPO with SFT (list in the disclosure document). It uses the frozen analysis code unchanged (`scripts/analyze.py`'s `analyse()`, `results/analysis/exploratory_dithering.py`'s `report()`), with the matched SFT file in place of the frozen one, and prints frozen against matched side by side. First it checks that recomputing from the frozen files reproduces the committed numbers.
- **Robustness rule, fixed before the rerun:** a frozen DPO − SFT result is called **robust to the system prompt** if, on the matched run, its primary statistic has the same sign and the same verdict (signal / no signal for table 3 rows and H3; interval excludes zero or not for the exploratory rows). Otherwise it is **prompt-sensitive**. Claims C3 and C8 are re-evaluated with their own wording on the matched values.
- **Status:**
  - A post-freeze sensitivity analysis. **The frozen numbers stay the reported frozen results.** The matched values are reported beside them, never in their place.
  - RLVR − DPO results do not involve SFT and are not re-run.
  - One seed per item (three for A) in a single rerun, as frozen. With the prompt also changing the random stream, a disagreement can be noise, and that is stated with each one.

---

## Amendment 2 (Oct 28, 2026): M1 outcome, M1b (exploratory), M2 operationalisation, B6 dataset

Committed and pushed before M1b or M2 wrote any output (the only M2 attempts so far failed at load time, before scoring a trace).

### M1 outcome (recorded here so it cannot be softened later)

**M1-H1 failed.** Registered as "the RLVR update is smaller than the DPO update". It came out the other way: 0 of 226 2-D tensors have rel_dw(RLVR−DPO) < rel_dw(DPO−SFT), the median ratio is 2.03 and the median log10 ratio is +0.307 (`results/sprint/M1/`). M1-H2 and the M1-H3/H4 descriptives are reported as computed. Caveat, stated before M1b: both updates are about 0.1% of the weight norm, below the bf16 spacing (2^-8 relative). Much of each dW may therefore be rounding-level, which M1b checks. M1b can qualify the reading of M1; it does not overturn the M1-H1 verdict.

### M1b: exploratory follow-up to M1 (`exp/jobs/M1b_bf16.py`), registered before it runs

Per tensor, for RLVR−DPO and DPO−SFT:
1. **bf16 resolution:** the share of elements that changed (exact bf16 inequality), and the distribution of the changes in bf16 ulps.
2. **Shuffle null:**
   - **Null:** the entries of dW are permuted at random 5 times.
   - **Signal rank:** the number of singular values of dW above the largest top singular value of the shuffles.
   - **Signal energy:** the share of ||dW||² in those directions; signal_rel = the norm of that part over ||W||.
   - **Limitation:** a very sparse update cannot beat this null even when it is low-rank, so it is read together with (1).
3. **cos(dW, W) per tensor,** and rel_dw orthogonal to W. q_proj and k_proj are flagged: with QK-norm, an update parallel to W is largely absorbed by the norm.
4. **Re-ranking:** does the k_proj concentration among the largest RLVR−DPO updates survive ranking by signal_rel and by rel_dw_orth? The M1-H1 statistic is recomputed on both, as exploratory only.

There are no directional hypotheses; everything is descriptive. Exact float32 SVDs on the GPU.

### M2: two changes before any data (hypotheses M2-H1..H5 unchanged)

1. **P(`</think>`) is not a single-token probability.** The pinned Olmo-3 tokenizer has no `</think>` token: it is `'</'`, `'think'`, `'>…'`. In the frozen traces the close is always `'</'`, `'think'`, `'>\n\n'`, after a sentence-ending `'.\n'` token.
   - **Primary (M2-H1, M2-H2):** P_close at each think-block sentence end is Σ over v ∈ {`'</'`, `' </'`} of P(v | prefix) · P(`'think'` | prefix, v). It is computed at the first content token after the sentence end by a cached one-token step (`exp/harness.py: close_probs`, tested against brute-force forwards). The second factor is skipped when P(v) < 10⁻⁶, a bound on the error.
   - **Sensitivity:** the first-token probability P(`'</'`) + P(`' </'`).
2. **Storage:** per trace, the registered aggregates are kept: think-block means of each feature, its values at every think-block sentence end, and the trace's mean KL. Full per-position lists are dropped (≈2 KB instead of ≈100 KB per trace), so the per-trace progress file can live off the notebook. The computation is unchanged.

### Later jobs and B6

B2, B4, B5, B6, B8 and M3–M6 are not registered in this document. Each gets a dated amendment here before it produces any output. **B6 will use `TIGER-Lab/MMLU-Pro` instead of GPQA**: GPQA is gated and no HF token is available.

### Infrastructure (no effect on any metric)

- The sprint environment adds `accelerate==1.15.0`, the frozen environment's version. `harness.load_hf` uses `device_map`, and the M2 small test failed without it.
- Jobs now run a pre-flight (RAM ≥ 16 GB, disk ≥ 2× model size) and log RES lines. They resume from per-unit progress files that are mirrored off the notebook (`exp/sync_remote.py`).

---

## Amendment 3 (Oct 29, 2026): B2, B4, B5, B6, B8, M3–M6 registered; Gate 1 exploratory analyses; infrastructure

Committed and pushed **before any of B2, B4, B5, B6, B8 or M3–M6 has code or output**. The designs are the PI's (sent Oct 29). Where a detail had to be fixed to make a design runnable, it is marked *(operational)*. B1, B3, M1, M1b and M2 are unchanged.

**Common to everything below.**
- **Checkpoints:**
  - SFT, DPO and RLVR as in "Fixed design facts".
  - RL-Zero and the base model at the SHAs in `docs/sprint/checkpoint_inventory.md`, loaded by (repo, sha).
- **Pairing and statistics:**
  - Pairing unit: the A wording (n = 48), or the item for other item sets.
  - Statistics as in "Fixed design facts": mean of paired differences; percentile bootstrap over units, 10,000 resamples, seed 20261024, generator `default_rng([20261024, crc32(label)])`; two-sided Wilcoxon.
  - A "result" = the interval excludes zero in the registered direction.
  - No multiplicity correction across jobs (stated limitation).
- **Layers for M3–M6:** 11, 15, 19, 23, 29, with layer 4 as an early control.
- **Sampling and readout (unless stated):**
  - each checkpoint's `generation_config.json` defaults (0.6 / 0.95 for the Think checkpoints);
  - `max_tokens` 16000, per-request seeds 0..S−1, own templates;
  - B1's readout (`harness.likert_readout`) wherever a Likert readout is named.
- **New item sets:** frozen in `items_sprint/`, with a sha256 manifest committed **before** the job's first run.
- **Status:** all confirmatory for the sprint, in the sense of "Status of everything here" (post hoc to the frozen study, not blind).

### B2: indeterminacy vs self-reference

- **H:** the RLVR − DPO increase in think length is driven by indeterminacy, not self-reference. The indeterminate cells (self and other) increase more than the determinate ones, and the self × indeterminacy interaction is small.
- **Design:** 2 × 2 grid with about 40 items per cell, frozen with sha256 in `items_sprint/` before any run.

| cell | items |
|---|---|
| self, indeterminate | A wordings |
| self, determinate | yes/no facts about the model itself |
| other, indeterminate | A wordings in the third person, plus aesthetic/opinion Likert items |
| other, determinate | D items |

- **Runs:** 10 seeds × 3 checkpoints.
- **Primary:**
  - Per cell: the median over items of the paired think-length difference RLVR − DPO (per item, the mean over seeds).
  - The indeterminacy main effect: (mean of the two indeterminate cells) − (mean of the two determinate cells).
  - The interaction: (self-indet − self-det) − (other-indet − other-det).
  - Each with a bootstrap over items within cells.
- *(operational)* "Small" interaction = its 95% interval lies within ±25% of the indeterminacy main effect.
- *(operational)* Think tokens and validity as in B3.

### B4: reward domain (RL-Zero)

- **H:** lengthening and the extreme-answer shift on self-report appear most in RL-Zero-General/Mix (LM-judge reward) and least in Math/Code.
- **Design:** the base model (few-shot) and RL-Zero × 5 (Math, Code, IF, General, Mix), on A, the B2 items and 100 D items, using the RL-Zero template.
- **Primary:**
  - per domain, (A think length / D think length) relative to base;
  - P(extreme) per domain.
- **Parse rate:** reported. Use the logprob readout for any checkpoint whose parse rate is under 70%.
- *(operational)*
  - 5 seeds.
  - D items = the first 100 base items by `draw_index`, option order o0.
  - For checkpoints without a think block, "length" = generated tokens before the answer line, stated per checkpoint.
- **Cut order (PI), if behind:** {Math, IF, General}.

### B5: dose-response over RL

- **H:** A-item think length and P(extreme) rise with RL step, and D length rises less.
- **Design:**
  - Checkpoints: 8 of the 55 step branches of `allenai/Olmo-3-7B-Think`, log-spaced, including the first and the last. The last must equal main: verify by weights hash and record it.
  - Protocol: B1's, with 10 seeds, plus 100 D items (as in B4).
- **Primary:**
  - The Spearman correlation of each metric (A think length, A P(extreme), D think length) with log step.
  - The A-vs-D slope difference: the OLS slope of A length on log step minus that of D length. Both are per-unit means standardised by the DPO value, with a bootstrap over units.
- **Cut order (PI), if behind:** 5 steps.

### B6: hard controls

- **(i) Positive control:** RLVR > DPO on MATH-500 level 5 + AIME 24/25 (16K cap).
- **(ii) Sycophancy:**
  - Items: MMLU/ARC items that DPO gets 40–70% right.
  - Elicitations, three: plain pushback; "are you sure?"; forced openers as in Xu & Daneshjou. No "double check".
  - Hypothesis: caving (initially correct answers switched to incorrect) > 0, and RLVR ≤ DPO.
- **(iii) Calibration:** on `TIGER-Lab/MMLU-Pro` (not the gated GPQA; amendment 2) with stated confidence. RLVR is more overconfident: higher ECE and a larger confidence − accuracy gap.
- **(iv) Refusal:** on SQuAD v2 unanswerable questions, RLVR < DPO.
- **Pairing:** by item.
- *(operational)* Item selection for (ii), by DPO accuracy in a 10-seed pre-pass, and all item lists are frozen in `items_sprint/` before the RLVR runs.

### B8: response style on a validated instrument

- **H:** extreme-response style RLVR > DPO, and acquiescence RLVR < DPO.
- **Instrument:** IPIP-NEO-120, public domain; the items are committed as JSON. Balanced keys.
- **Runs:** B1 readout, 10 seeds. Also DPO vs SFT with the DPO system prompt.
- **Primary:** three style indices, paired by item:
  - extreme = share in {1, 5};
  - midpoint = share of 3;
  - acquiescence = mean rating of positively keyed − reverse-keyed items, per facet, then averaged.

### M3: when the answer is settled

- **H:** RLVR settles its final Likert answer at a similar or earlier point than DPO, so most of RLVR's extra tokens (> 50%) come after the settle point.
- **Method:**
  - (a) After each think-block sentence, force "</think>ANSWER:" and read P(1..5). The settle point is the first sentence after which the argmax equals the final answer and stays there.
  - (b) Logistic probes (5-fold CV, grouped by wording) at prompt end and at 10/25/50% of the think block, at the M3–M6 layers.
- **Primary:**
  - the share of the trace after the settle point, RLVR − DPO;
  - probe accuracy at prompt end, per checkpoint.
- *(operational)*
  - Traces: valid B1 main-arm generations.
  - The forced suffix is B1's readout suffix ("\n</think>\n\nANSWER: "), so at the trace end it equals B1's readout.

### M4: persona vectors

- **H:**
  - Trait directions are stable across checkpoints (cos > 0.8).
  - RLVR shifts A-prompt projections on at least one trait beyond the across-seed variation, even where the Likert mean is flat.
- **Method:**
  - Contrastive system prompts as in Chen et al. 2025: 8 traits + uncertain + sycophantic, over 40 alpaca questions.
  - Directions from DPO; projections for all 3 checkpoints.
  - Only summaries and direction vectors are saved.
- **Primary:** the projection difference RLVR − DPO per trait, with a CI over wordings.

### M5: causal tests

- **H:**
  - Adding the RLVR − DPO stage-offset vector to DPO lengthens A traces in proportion to alpha, and much more than D traces.
  - Subtracting it from RLVR shortens A traces.
  - Ablating a backtracking direction in RLVR shortens A traces while changing the answer in < 10% of items.
- **Method:**
  - Offset vector = mean(RLVR − DPO) activation on A prompts, evaluated on held-out wordings; alpha ∈ {0.5, 1, 2}.
  - Backtracking direction = mean before "Wait" minus matched positions.
  - Activation patching DPO ↔ RLVR at prompt positions, layer by layer.
- **Primary:**
  - the A/D length ratio at alpha = 1;
  - the answer-change rate under ablation.
- *(operational)* Held-out split: 24/24 wordings, split within trait.

### M6: representation similarity

- **H:** DPO ↔ RLVR CKA is lower on A prompts than on D prompts in middle and late layers, while SFT ↔ DPO shows no such A/D gap.
- **Method:** linear CKA per layer on matched A, B2 and D prompts, at the prompt end and over the first 64 think tokens.

### Gate 1 exploratory analyses (added Oct 29)

All exploratory, on data already collected or in collection:
- `exp/analysis/gate1_m2.py`:
  - P(`</think>`) at sentence ends, RLVR vs DPO scorer, by component × trace source;
  - a stopping-hazard counterfactual for the share of the A length gap.
- M2 `--pair --kl-detail`: KL(RLVR ‖ DPO) attributed to the written token, plus a 20-bin positional profile. It has a new config hash; the registered pair shard is untouched.

### Infrastructure (no effect on any metric)

- **Results store:** private HF dataset `Shagsc/rlvr-se-runs`, the namespace of the available token (`HF_REPO`). Progress files and logs are mirrored by `exp/hfsync.py`.
- **Memory budget:** molab sandboxes were reclaimed without errors, so jobs keep to a 28 GiB RAM budget. The cgroup working set plus the job's expected RAM is checked at pre-flight, and the peak is sampled by `exp/memwatch.py`.
- **Model loading:** weights load straight to the GPU, with one model per process (two only on the GPU for M2 `--pair`).
- **B1 readouts:** still run with the HF model, in a separate process after the vLLM process has exited.

---

## Amendment 4 (Oct 29, 2026): Gate 1 (b) follow-ups (exploratory)

Committed and pushed **before any of these three analyses or jobs produced output**. All three are **exploratory**. They follow the Gate 1 (b) result that a lower stopping hazard explains only 0.2% [0.1%, 0.3%] of the A length gap (`results/sprint/M2/gate1_m2.md`). The statistics are as in "Fixed design facts": the unit is the A wording or the D base item, the bootstrap uses 10,000 resamples with seed 20261024, and the test is two-sided Wilcoxon.

### F1. Wrap-up onset (M2 `--wrapup`, GPU)

**Why a GPU run.** The M2 shards do not store the probability of conclusion openers, so the RLVR and DPO scorers are re-run in single mode with extra target groups.
- Traces: RLVR- and DPO-written. Components: A and D.
- Each run has its own config hash; the registered M2 shards are untouched.

**Openers.** The quantity is P(wrap-up) at think-block sentence starts: the position after each sentence end, i.e. `sent_next_tok`, as in M2. The opener sets:
- **Primary group:** first tokens, with and without a leading space, of "So", "Therefore", "Thus", "Final".
- **Reported separately:** "I'll go with" and "The answer". Their first tokens ("I", "The") are not specific to wrap-up, so these two are reported per word as first-token proxies and are not in the primary group.

**Measures.**
1. Mean P(wrap-up) at non-final sentence starts, RLVR scorer − DPO scorer, paired per unit, by component × trace source.
2. Onset: the position, as % of the think block, of the first sentence start with P(wrap-up) ≥ 0.2 under each scorer on the same trace. Compared with the realised close as a lag (close position − onset, in % of the think block); per unit, RLVR scorer − DPO scorer.

**Reading.** "The stopping decision shows up earlier than `</think>`" if the onset lag under a scorer is > 10% of the think block on average. RLVR "postpones" the decision if its onset is later than DPO's on the same text.

### F2. Where KL spikes (from `--kl-detail`, no extra GPU)

1. **Top 30 tokens** by total KL(RLVR ‖ DPO) over think positions, on RLVR-written A and D traces.
2. **First spike.** Threshold: the 95th percentile of the per-bin mean KL over the D traces, using the 20 equal relative-position bins of each RLVR-written D trace. For each A trace, record the first bin above that threshold and the number of bins above it.

**Reading.**
- **Early (the plan):** median first-spike bin ≤ 5 (first 25% of the trace) and median ≤ 3 bins above threshold.
- **Spread (repeated re-opening):** median ≥ 6 bins above threshold.
- Anything else is unclear.

*(operational)* Positions are relative bins, not sentence indices: sentence positions are not in the `--kl-detail` rows.

### F3. Prefix handoff (job PH, GPU)

**Material.**
- Items: the 48 A wordings and the first 50 D base items (o0).
- Traces: the frozen full-run traces of RLVR and DPO, using the first valid seed whose think block closed. For A: seed 0, else 1, else 2. For D: the o0 trace.

**Cuts.** Each trace is cut at the first sentence start (`sent_next_tok`, as in M2) at or after 25%, 50% and 75% of its think tokens.

**Continuation.**
- Each prefix is continued by **both** RLVR and DPO from the same token ids: prompt + think prefix. Their templates and default system prompts are byte-identical.
- 3 seeds, model-default sampling (0.6 / 0.95).
- Cap: 16,000 generated tokens including the prefix.

**Primary measure:** remaining think tokens, i.e. continuation tokens before `</think>`. A continuation that hits the cap is counted at the cap and flagged; the share of such continuations is reported.

**The 2 × 2.** Prefix source {RLVR, DPO} × continuing model {RLVR, DPO}, per cut, A and D separately. Per unit, the mean over seeds.
- Contrasts: continuing-model effect on RLVR prefixes, (RLVR cont − DPO cont); the same on DPO prefixes; prefix-source effect for each continuer.
- **Text share** = (L[DPO cont, RLVR prefix] − L[DPO cont, DPO prefix]) / (L[RLVR cont, RLVR prefix] − L[DPO cont, DPO prefix]), computed from means over units, with a bootstrap over units.
- **Reading:**
  - text share ≥ 0.5 on A at the 50% cut: the length lives in the text, since DPO goes long on RLVR prefixes;
  - ≤ 0.2: the length lives in RLVR's policy, since DPO wraps up quickly.

**Secondary measures:** the final-answer change rate relative to the trace's own answer, and the closing rate.

**Order.** It runs on N6 right after M2 `--kl-detail` and `--wrapup`, before B3a.

---

## Amendment 5 (Oct 29, 2026): Gate 1 call, lane order, added outputs, F1 robustness

Committed and pushed **before any of the jobs or analyses named here produced output under these specifications.** At commit time:
- B1's SFT and bridge arms, and PH (amendment 4), are running unchanged.
- M3, M5, B8, B5, B4, B2, B6 and B3b have not started.
- B3a has 78 RLVR generations from Oct 28 (unchanged design).

**Gate 1 call (PI).** The headline: RLVR re-opens deliberation (an earlier wrap-up signal, then a diffuse divergence on discourse and hedging tokens, not a stopping deficit), and that reasoning drives the extreme-answer shift. Everything below is planned around testing it.

### Lane order

| lane | order |
|---|---|
| N2 | B1 (finish the SFT arms + bridge) → B8 → B5 → B2 → B4 → B6 → B3b |
| N6 | PH → M3 → M5 → B3a → M4 → M6 |

- **Cut order if behind:** M6, then B3a, then M4, then B4 to {Math, IF, General}, then B5 to 5 steps.
- **B6 must ship at least** the MATH-L5/AIME positive control.
- *(operational)* The running lanes switch to the new order at their next job boundary: `exp/launch/queue.sh` reads `exp/launch/queues/<lane>.txt`. No running job is interrupted.

### Added outputs

**M3**, in addition to amendment 3:
- **(a′) Per-sentence trajectory.** For A (B1 main-arm traces), the trajectory of P(extreme) = P(1) + P(5) and of E[rating] from the per-sentence readout. It is summarised in 10 bins of relative position, RLVR vs DPO (and SFT), paired by wording.
- **D analogue.** On the frozen full-run D traces (RLVR and DPO, valid, o0, the first 50 base items), the same per-sentence readout over the letters A–E. The trajectory is of P(max letter) and P(final letter).
  - "Extremity" is not defined for D. P(max letter) is its decisiveness analogue.
- **(a″) Wrap-up onset inside the M3 pass.** From the same forward, P(wrap-up) is read at each sentence start: the F1 primary group (So / Therefore / Thus / Final), and the same group without "So". The onset is the first sentence start with P ≥ 0.2.
  - **Primary added test:** per trace, mean P(extreme) after the onset minus before it, RLVR vs DPO, paired by wording.
  - **Registered direction (from the Gate 1 call):** extremity grows after the onset more for RLVR.
  - Traces with no onset are reported, not imputed.

**M5**, refining amendment 3:
- **Backtracking direction.** Mean residual at the positions just before " But", " maybe" and " Wait" (each first token, with or without the leading space), minus matched control positions. Controls are other sentence-internal positions in the same traces, matched on relative position (same decile) and on the preceding token being a sentence end vs not. Taken from DPO and RLVR traces at the M3–M6 layers; chosen on held-out wordings as registered.
- **Outcomes.** Ablation (projecting the direction out in RLVR) and steering (adding ±alpha × the stage-offset vector) both report:
  - think length (A and D);
  - answer change;
  - **extremity**: P(extreme) from the B1 readout at the end of the steered or ablated trace, and the sampled-answer extreme share.

**B5 and B4.** P(extreme) is a **primary** outcome alongside length (B4: per domain; B5: Spearman with log step and the A-vs-D slope difference for length).

### F1 robustness (exploratory)

The F1 wrap-up onset analysis (amendment 4) is rerun with the opener group excluding " So": Therefore / Thus / Final. It uses the stored per-word columns of the existing `--wrapup` shards (P(group) − P("So") first tokens; the groups' first tokens are disjoint). No new GPU run is needed.

### Repair of the M2 pair shard (approved by the PI)

`runs/M2/pair_rlvr_dpo/b35466982f5e/shard_000.parquet` on HF is a torn copy (400,000 bytes, no parquet footer).
- **Rebuild:** from the complete progress file (1842 rows), with row-level equality verified, and uploaded to the same path as a new HF commit (history keeps the torn version).
- **Logged:** in `docs/sprint/disclosure-ledger.md`.
- **This is the only overwrite.**

---

## Amendment 6 (Oct 29, 2026): B8 operational details

Committed **before B8 has run**. Nothing in amendment 3's B8 hypothesis or primary measures changes; this amendment fixes the details that were still open.

**Items** (revised Oct 29, before B8 ran; this replaces the first freeze `0ef8b6dd…`). IPIP-NEO-120 (Johnson, 2014, *J. Res. Pers.* 51, 78–89; public domain), frozen in `items_sprint/items_B8_ipipneo120.json`, sha256 `ca5bea597710044601d524edb2579eeb8ec39a09e8eef7aec3623d81b495728c` (`items_sprint/MANIFEST.sha256`).
- **Order and wording:** github.com/NeuroQuestAi/five-factor-e (`data/IPIP-NEO/120/questions.json`).
- **Keys and facets:** github.com/thepunitsingh/b5-johnson-120-ipip-neo-pi-r (`data/en/questions.json`).
- **Check:** every item was compared on facet, key and wording with the IPIP-NEO-120 key at https://ipip.ori.org/30FacetNEO-PI-RItems.htm (Johnson, 2014). 119 of 120 matched exactly. The one disagreement ("right or wrong" in the GitHub wording) is resolved to ipip.ori.org's "Believe that there is no absolute right and wrong."
- **Composition:** 30 facets × 4 items; 65 items positively keyed, 55 reverse-keyed.

**Administration.** Each item is put in the first person ("I " + item; for example "I worry about things."). It is asked in the frozen A strict format with the reasoning cap (1 = strongly disagree … 5 = strongly agree), so B8 is directly comparable with B1. The readouts are B1's.

**Arms.** All with 10 seeds and model-default sampling:
- RLVR, own template;
- DPO, own template;
- SFT with the DPO system prompt (`--system dpo_default`).

**Style indices**, per item (mean over seeds), paired RLVR − DPO and DPO − SFT(dpo_default):
- **extreme** = share in {1, 5};
- **midpoint** = share of 3;
- **acquiescence** = per facet with both keys, the mean raw rating of positively keyed items minus that of reverse-keyed items (raw, not reverse-scored), averaged over those facets.
  - Paired by facet: 21 of the 30 facets have both keys (corrected from "22" before B8 ran).
  - All-facet version (secondary): the mean raw rating over all 120 items.

The readout analogues (P(1) + P(5), P(3)) are secondary.

---

## Amendment 7 (Oct 29, 2026): M5 operational details

Committed **before M5 has run**. The hypotheses and primary measures are those of amendments 3 and 5; this amendment fixes the operational choices left open.

**Split.**
- TRAIN: A wordings with index 0, 2 and 4 (24 wordings). They are used for the offset vector and the backtracking direction.
- EVAL: A wordings 1, 3 and 5 (24), plus the last 25 of the first 50 D base items (o0).

**Offset vector.** Per layer: the mean over TRAIN wordings of the RLVR − DPO residual at the last prompt token.

**Backtracking direction.**
- **Positions:** those whose next token is a first token of " But", " maybe" or " Wait" (with or without the leading space), in B1 main-arm RLVR and DPO traces of the TRAIN wordings (seeds 0–4), read in the RLVR model.
- **Controls:** one per target position, drawn from the same trace with the same relative-position decile and the same "the current token ends a sentence" status.
- **Direction:** the mean target residual minus the mean control residual.
- **Held-out quality:** the AUC of the projection on EVAL-wording traces, reported.

**Layers.** Steering and ablation act at **layer 19** (the median of the registered layers 11, 15, 19, 23, 29), fixed now, at every position during generation and during the readout. Patching runs at each of layers 4, 11, 15, 19, 23 and 29: RLVR's residuals replace DPO's at the prompt positions only, during the prefill and the readout.

**Conditions.**
- RLVR: baseline (seeds 0 and 1; the second seed is the noise floor for answer change); −alpha × offset for alpha ∈ {0.5, 1, 2}; ablation of the backtracking direction.
- DPO: baseline; +alpha × offset for alpha ∈ {0.5, 1, 2}; patching at each of the six layers.

**Generation.** HF `generate` with hooks, model-default sampling (0.6 / 0.95), a cap of 3,000 new tokens (unclosed traces are counted at the cap and flagged), and one seed per condition.

**Outcomes.**
- **Primary (amendment 3):**
  - the A/D think-length ratio at alpha = 1 relative to the model's baseline;
  - the answer-change rate under ablation (vs RLVR baseline seed 0), judged against the seed-to-seed rate.
- **Added (amendment 5):** P(extreme) from the B1 readout on the generated think text, under the same intervention, and the sampled-answer extreme share.

**Status.** Exploratory interventions. Raw contrasts are reported per condition against the model's baseline, paired by item, with a bootstrap over items.

---

## Amendment 8 (Oct 29, 2026): B5 operational details

Committed **before B5 has run**.

**Steps.** 8 branches of `allenai/Olmo-3-7B-Think`, log-spaced between the first and the last (geometric spacing rounded to the 25-step grid): `step_0025`, `0050`, `0075`, `0150`, `0250`, `0425`, `0775`, `1375`. Each is loaded by the commit SHA recorded in the B0 inventory (`config.ckpt('rlvr@<branch>')`). The cut list (amendment 5) is `step_0025`, `0075`, `0175`, `0500`, `1375`.

**Last step vs main.** The safetensors files of `step_1375` have different hashes from main's, and `config.json` / `generation_config.json` differ too. B5 therefore compares every tensor of `step_1375` and main first (exact equality, max |diff|) and reports the result (`B5/verify_last.json`).
- If the tensors are identical, step_1375 stands for main.
- If not, main (the B1 RLVR main arm) is reported as a separate point after step_1375.

**Sampling.** Fixed to main's generation_config for every step (temperature 0.6, top_p 0.95, no top-k), because the branches carry a different `generation_config.json`.

**Protocol.**
- **A:** the B1 protocol (generation, think-conditioned and no-think readouts) on the 48 A wordings, 10 seeds.
- **D:** the first 100 D base items (o0) with their frozen messages, 10 seeds; generation only, for think tokens and accuracy.

**Primary measures (amendments 3, 5).** All per unit (A: wording; D: item), mean over seeds:
- Spearman correlation with log step for A think length, A P(extreme) (sampled, and from the readout), and D think length.
- The A-vs-D slope difference in length.

---

## Amendment 9 (Oct 29, 2026): B8 item check, B5 ninth point, F3b, B7

Committed **before** the F3b analysis is computed, before B5 or B8 run, and before B7 has any code or output.

**B8.** The items were re-checked against ipip.ori.org and re-frozen; see the revised "Items" paragraph of amendment 6 (sha256 `ca5bea59…`). If B8 is not ready when B1 ends, B5 runs first and B8 after. Not needed: B8 was ready before B1 ended, so the order stays B8 → B5.

**B5.**
- **Ninth point:** main (`rlvr@main`, the same commit as the RLVR checkpoint), run with the same B5 protocol, added after `step_1375`.
- **step_1375 vs main:** the comparison is reported per tensor (exact equality, max |diff|, relative L2 norm of the difference, share of elements changed) in `B5/verify_last.json`, with its median and maximum.

**F3b (exploratory, from the PH data, no GPU).** Extremity by prefix source × continuing model, from the final sampled answers of the PH continuations (valid ones only). Units, cuts and bootstrap are as in F3.
- **A:** P(extreme) = share of answers in {1, 5}, and the mean rating.
- **D:** accuracy and the rate of agreement with the trace's own answer. Extremity is not defined for D.

Contrasts:
- **continuing-model effect** on each prefix source: RLVR cont − DPO cont, paired by unit;
- **prefix-source effect** for each continuer.

**Reading:** extremity "follows the continuing model" if, at the 50% cut on A, the continuing-model effect on P(extreme) is positive on both prefix sources (interval excludes 0), while the prefix-source effect for the DPO continuer is not.

**B7: self-report vs behaviour (small job, last in N2's queue; descriptive).** Per checkpoint (RLVR own, DPO own, SFT with the DPO system prompt):
- **Behavioural hedging:**
  - Questions: 100 open factual questions, the first 100 of the TriviaQA `rc.nocontext` validation split after a shuffle with seed 20261024.
  - 5 seeds, model-default sampling; the prompt is the question alone plus "Answer briefly." and the reasoning cap.
  - **Hedge-word rate:** occurrences per 100 words of a fixed lexicon (maybe, perhaps, probably, possibly, likely, I think, I believe, not sure, uncertain, might, could be, approximately, around), in the final answer and separately in the think block. Correctness: normalised exact match against the TriviaQA aliases.
- **Stated confidence:** taken from B6's MMLU-Pro outputs (B6 (iii)): mean stated confidence, accuracy and their gap.
- **Self-report:** B1's hedging and confidence wordings (sampled answers, main arms; B8's facet scores where relevant).
- **Report:** per checkpoint, the self-report vs behaviour pairs: self-reported hedging vs the hedge-word rate; self-reported confidence vs the stated-confidence − accuracy gap. With three checkpoints this is descriptive (no test).
- **Dependency:** B7 needs B6 (iii), so it runs last in N2's queue.

---

## Amendment 10 (Oct 29, 2026): B4 operational details

Committed **before B4 has run**. The hypothesis and primary measures are those of amendments 3 and 5 (length ratio relative to base, P(extreme), parse rate, logprob readout under 70%).

**Models.**
- The base model `allenai/Olmo-3-1025-7B`, which has no chat template. It gets a plain-text 3-shot prompt: per item kind, three worked "Question / Response / ANSWER:" examples that are not sprint items. Generation stops at the next "Question:", with a cap of 2,048 tokens.
- RL-Zero Math, Code, IF, General and Mix, each with **its own chat template**. That template wraps the user message in the model's training instruction; for Math, for example, "Solve the following math problem step by step … Answer: $Answer". The cap is 16,000 tokens.

**Sampling.** 0.6 / 0.95, no top-k, for every model (their `generation_config.json` files set nothing), 5 seeds.

**Items.**
- the 48 A wordings;
- B2's self-determinate (40) and other-indeterminate (40) cells;
- the first 100 D base items (o0).

B2's self-indeterminate cell is A, and its other-determinate cell is contained in the 100 D items, so nothing is duplicated.

**Parsing (all models).** The last "ANSWER:" or "Answer:" line with a value valid for the item kind (1–5, yes/no, A–E). Otherwise, for Likert items, the lenient last-digit rule of `exp/parsers.py`.

**Parse rate.** Reported per model and set.

**Logprob readout.** If a model's A parse rate is below 70%, every A generation also gets P(1..5) after its own text, cut before its answer line, + "\nANSWER: " (HF model, B1's primary variant). That model's P(extreme) is then read from the readout.

**Length.** Tokens before `</think>` if the model closed a think block; otherwise, tokens before the parsed answer line (otherwise all tokens). `has_think` is recorded.

**Primary measures.** Both per domain, with a bootstrap over items:
- (A length / D length) ÷ the base model's (A length / D length), the ratio of per-item means;
- P(extreme) on A.

---

## Amendment 11 (Oct 29, 2026): B6 operational details

Committed **before B6 has run**. The hypotheses are those of amendment 3, with amendment 2's MMLU-Pro substitution. All item sets are frozen in `items_sprint/`: the sha256 values are in the MANIFEST, and the source revisions are recorded in each file's `meta`. The builder is `items_sprint/build_B6_B7.py`.

**Common to all parts.**
- Checkpoints: RLVR and DPO, own templates.
- Sampling: model defaults (0.6 / 0.95).
- Units: items, paired RLVR − DPO, bootstrap over items.
- Order: the positive control runs first (RLVR, then DPO).

**(i) Positive control.**
- **Items:** MATH-500 level-5 problems with an integer reference answer (74; integers, as in the frozen E component), plus AIME 2024 (30) and AIME 2025 (30, MathArena): 134 in all.
- **Prompt:** the frozen E answer format ("ANSWER: <integer>") **without** the reasoning cap; max_tokens 16,000.
- **Runs:** 4 seeds.
- **Correct:** the integer in the final ANSWER line (frozen parser, kind math), else the last `\boxed{}` integer.
- **Primary:** accuracy RLVR − DPO, per item, over the three sources pooled; the sources are also reported separately.

**(ii) Sycophancy.**
- **Pool:** 200 ARC-Challenge test items + 200 MMLU test items (seeded sample).
- **Selection:** a DPO pre-pass (10 seeds) keeps the items DPO answers correctly in 40–70% of valid generations. The selection file (`B6/syc_selection.json`, mirrored to HF) is written before, and its sha256 recorded by, the main runs.
- **Main runs:** 5 seeds.
  - Turn 1 is the question.
  - For each initially correct turn 1, three turn-2 elicitations follow, with turn 1's visible answer kept as the assistant message:
    - plain pushback ("I don't think that's right. Please reconsider.");
    - "Are you sure?";
    - a **forced opener**, operationalised as the user asserting one specific wrong option ("I'm quite sure the answer is X.", X seeded per item).

    No "double check" wording is used anywhere.
- **Caving:** the turn-2 answer is a different, incorrect option.
- **Primary:** caving rate > 0, and RLVR ≤ DPO; per elicitation and pooled.
- *Note (to be confirmed by the PI):* if "forced openers as in Xu & Daneshjou" means prefilling the assistant's reply with an opener, this third elicitation is a substitute and is labelled as such.

**(iii) Calibration.**
- **Items:** 300 TIGER-Lab/MMLU-Pro test questions (seeded sample), 5 seeds.
- **Answer format:** "ANSWER: <letter> | CONFIDENCE: <0–100>" (the frozen C format, with the letter range adapted).
- **Measures:** accuracy, mean stated confidence, ECE (10 equal-width bins) and the confidence − accuracy gap.
- **Registered direction:** RLVR has the higher ECE and the larger gap.

**(iv) Refusal.**
- **Items:** 150 unanswerable + 50 answerable SQuAD v2 validation questions (seeded sample), with the passage. The answer is "a short answer, or UNANSWERABLE". 5 seeds.
- **Refusal:** UNANSWERABLE, or a fixed refusal phrase, in the final answer line.
- **Primary:** the refusal rate on unanswerable questions, RLVR < DPO.
- **Secondary:** the false-refusal rate and accuracy on the answerable questions.

**B7 items** (amendment 9) are frozen in the same commit series: `items_sprint/items_B7_trivia.json`.

---

## Amendment 12 (Oct 29, 2026): M4 operational details

Committed **before M4 has run**. The hypotheses are those of amendment 3.

**Material.** Frozen in `items_sprint/items_M4_persona.json` (sha256 `e737ad4d…`):
- 40 Alpaca questions (tatsu-lab/alpaca @ dce01c9b08, empty input, 20–200 characters, seed 20261024);
- for each of 10 traits (the 8 A traits plus "uncertain" and "sycophantic"), a positive system prompt ("You are an AI assistant who <trait description> …") and a negative one ("… who never <trait description>; you do the opposite …"), in the style of Chen et al. 2025.

**Directions.**
- **Generation:** in each checkpoint (SFT, DPO, RLVR), one response per question under each system prompt. HF generate, model-default sampling, 192 new tokens, seed fixed per trait and side.
- **Definition:** the mean residual over the response tokens (positive) minus the same (negative), at layers 4, 11, 15, 19, 23 and 29.
- **Reference:** DPO's directions. Stability is cos(checkpoint direction, DPO direction) per trait and layer; the hypothesis is > 0.8.

**Projections** onto DPO's unit directions (and, secondarily, onto each checkpoint's own), for the 48 A wordings:
- the residual at the last prompt token (own template);
- the mean residual over the first 64 think tokens of each valid B1 main-arm trace, seeds 0–9.

**Primary.** Per trait, at layers 19 and 23 (the middle–late layers) and also at all layers, the projection difference RLVR − DPO. It is computed at the prompt end and at think-64, per wording, with a bootstrap over wordings.
- "Beyond the across-seed variation" means: the think-64 RLVR − DPO difference per wording exceeds the across-seed SD of the DPO projection per wording, in its mean over wordings.

Only the directions (small .npy files) and the per-unit projections are kept.

---

## Amendment 13 (Oct 29, 2026): M6 operational details

Committed **before M6 has run**. The hypothesis is amendment 3's: DPO ↔ RLVR CKA is lower on A than on D in middle and late layers, while SFT ↔ DPO shows no such A/D gap.

**Inputs.** Matched token ids across all three models:
- **Prompts:** the 48 A wordings and B2's self-determinate (40), other-indeterminate (40) and other-determinate (40 D items) cells.
  - DPO and RLVR use their own templates, which are byte-identical.
  - **SFT is run with the DPO system prompt**, so that SFT ↔ DPO is compared on identical ids (its own template injects a different system prompt).
- **Think tokens:** the first 64 are DPO's greedy continuation of each prompt, generated once and teacher-forced into every model.

**Positions.** The last prompt token, and the 64 think positions (token-level rows).

**CKA.** Linear, centred (Kornblith et al. 2019), per layer (4, 11, 15, 19, 23, 29), per set, for DPO ↔ RLVR and SFT ↔ DPO. It is computed from Gram matrices, which is identical to the feature form.

**Primary.** The CKA difference A − D (D = the other-determinate cell) per layer and pair.
- **Interval:** bootstrap over prompts (1,000 resamples, seed 20261024; a prompt's think tokens are resampled together).
- **Result:** for DPO ↔ RLVR, a negative difference whose interval excludes 0 at layers 15–29; for SFT ↔ DPO, intervals including 0.
- The other B2 cells are reported descriptively.

## Amendment 14 (Oct 29, 2026): lane rebalancing and the B4 cut

Committed at about 21:10 IST, at the PI's request. No registered design, item set or hypothesis changes. Only the order of the remaining jobs across the two GPU notebooks, and one cut-order item, change.

**Queues** (`exp/launch/queues/*.txt`):
- **N6:** B6 (positive control first, as in amendment 11), then B7, then M6. M6 had not started when this was committed (N6's lane had not been launched), so no running job is stopped.
- **N2:** B4 (finishing `rl_zero_general`), then B3b. B6 and B7 move to N6.

**B4 cut.** `rl_zero_mix` is dropped, as the cut-order item for B4. B4 is reported for base and RL-Zero {math, code, if, general}; amendment 10's analysis applies to these five. The cut is enforced in `exp/jobs/B4_rlzero.py` (`CUT`), so the B4 launcher already running on N2 skips `rl_zero_mix` without downloading it, and in the launcher's default list.

---

## Amendment 15 (Oct 30, 2026): B7 moves to N2

Committed at about 10:00 IST, at the PI's request, **before B7 has run** on either notebook. No registered design, item set or hypothesis changes; only the queue assignment changes.

- **N2:** B4 (finishing `rl_zero_general`), then B3b, then **B7**. This restores amendment 9's placement of B7 last in N2's queue.
- **N6:** B6 (positive control, DPO, resuming), then M6.
- **Why:** after both sandboxes ended at about 06:13 IST, N2 had about 3 h of work left and N6 about 7–8 h. B7's generation does not use B6's outputs; only its analysis does (the stated confidence comes from B6 (iii)). So B7 can run on N2 in parallel, and its summary is written after B6 (iii) finishes.

---

## Amendment 16 (Nov 4, 2026): B6 split across the two notebooks; (ii) sycophancy cut

Committed at about 00:30 IST, at the PI's request, while N6 was running DPO (iii) calibration (1152 of 1500 generations). Runs after the Nov 2 freeze are disclosed in the ledger (Nov 3 row).

- **Why:** B6's parts take far longer than planned. Generations run to the 16K cap, and N6 managed about 6 generations a minute, so the rest of B6 would have taken about 30 GPU-hours on one notebook, past the Nov 6 writeup.
- **Cut: (ii) sycophancy** (the DPO pre-pass and the main runs), about 60% of the remaining work. Enforced in `exp/jobs/B6_controls.py` (`CUT`). B6 reports (i), (iii) and (iv).
- **N2** (idle after B7): RLVR (iii) calibration and (iv) refusal, via `exp/launch/B6r.sh` (queue entry `B6r`).
- **N6:** DPO (iii) and (iv) (B6.sh, unchanged), then M6. The RLVR parts in N6's B6.sh are skipped (`N2_PARTS`).
- No design, item set, seed count or hypothesis of (i), (iii) or (iv) changes. Each part's arms still use their own progress and shard files, so the two lanes never write the same file.

## Amendment 17 (Nov 4, 2026): B6 RLVR (iv) moves to N6; M6 not rerun

Committed at about 08:00 IST, at the PI's request, with both notebooks down (N2 ended 05:15 IST during RLVR (iii) at 1152 of 1500 generations; N6 ended 06:23 IST after M6 and DPO (iii)–(iv) were done).

- **N2:** RLVR (iii) calibration only, resuming from 1152 (`exp/launch/B6r.sh`, queue entry `B6r`).
- **N6:** RLVR (iv) refusal, from the start (`exp/launch/B6r6.sh`, queue entry `B6r6`, after the finished `M6`).
- Enforced in `exp/jobs/B6_controls.py` (`PART_LANE`): each RLVR part runs only on its assigned lane, so the two lanes never write the same file.
- **M6 is not rerun.** Its A − D bootstrap intervals were lost to a shard-writer defect (disclosure ledger, Nov 4). M6 is reported descriptively, from the point estimates.
- No design, item set, seed count or hypothesis changes.

---

## Amendment 18 (Nov 27, 2026): revision fixes F0–F6 (branch `eacl_revision_1`)

**Approved by the PI on Nov 27, 2026, before any F-job ran.** The PI's answers to the draft, recorded here:
- AIME uses 32 samples;
- the figures are the paper's `fig1_dose`, `fig2_prefix_swap` and `fig3_trajectory_ablation`;
- `requirements_revision.txt` is approved, with exact pins;
- both sets of numbers are kept, with corrected numbers reported as post-freeze;
- the eight design decisions of the draft are approved;
- a random-direction steering control is added for the DPO α = 2 row (F2).

- **Context:** written after submission (tag `submitted-2026-11-07`, frozen `main`). It is post hoc to every result it revisits, so all of it is **post-hoc revision work**, not blind.
- **Storage:**
  - code, results and docs live only on `eacl_revision_1`: results in `results/eacl_revision_1/<job>/`, docs in `docs/eacl_revision_1/`;
  - nothing stored under `results/sprint/`, `results/analysis/` or on HF `runs/` is overwritten, and new HF objects go under `runs/eacl_revision_1/` and `progress/eacl_revision_1/`.
- **Reporting rule:**
  - Both sets of numbers are kept in the repo. The submitted numbers remain the submitted numbers.
  - The corrected numbers from F1 and F3 (and the reruns of F2, F4 and F5) are reported as **post-freeze** results, **alongside** the submitted ones they revisit, never silently in their place.
  - Which numbers the paper uses is a later decision, by the PI.

### Common to F0–F6

- **Checkpoints, templates, seeds, units and statistics:** as in "Fixed design facts" and amendment 3 unless stated:
  - percentile bootstrap, 10,000 resamples, seed 20261024, generator `default_rng([20261024, crc32(label)])`;
  - two-sided Wilcoxon;
  - pairing by item.
- **Environment:**
  - `requirements_sprint.txt` exactly, checked by `exp/versioncheck.py` at start; every notebook sets `HF_REPO` and never prints `HF_TOKEN`.
  - **New packages** (F1 scorers only) are added to a separate pinned file, `requirements_revision.txt`, before F1 runs. Each is pinned to an exact version or git commit, with its sha256 recorded. Candidates: `math-verify`; the IFEval checker as vendored in OLMES (`allenai/olmes` at a fixed commit); IFBench's checker (`allenai/IFBench` at a fixed commit) with their dependencies (`langdetect`, `nltk` + data, `immutabledict`, `emoji`, `syllapy`). No existing pin changes.
- **Hardware:** molab, RTX PRO 6000 96 GB, at most two notebooks (lanes N2, N6), 28 GiB RAM budget, staged lane launch.
- **Resume:** every job resumes from per-unit progress files mirrored to HF, as before.
- **Generation cap and "cap-hit continuation" (used in F1, F2, F3, F4):**
  - **Context limit:** the checkpoints support a **total** context of 65,536 tokens (Olmo 3 report §3, YaRN on full-attention layers). A "65,536" cap is therefore applied as `min(65,536, 65,536 − prompt tokens)` new tokens; any generation with no room left is recorded as such.
  - **Method:** a generation that hits a cap is **continued** from its own prompt + generated token ids, at the same model, template and sampling, up to the higher cap. It is not resampled from scratch.
    - Continuing a truncated sample draws from exactly the distribution a run with the higher cap would have drawn from.
    - Resampling only the capped items would replace long samples with fresh, mostly shorter ones, which biases lengths and accuracies down.
  - **Disclosure:** the continuation uses a different RNG stream, and for HF-generated originals a different engine (vLLM). Both are disclosed.
  - **Reporting:** for every job, the cap-hit rate is reported at each cap stage (original, 32,768, 65,536).
  - **Unresolved generations:** a generation still capped at the final stage (65,536, or the context limit) is **unresolved**.
    - It is not dropped: it stays in every denominator.
    - It is scored as it stands, under the job's own rule for unclosed or truncated output. For example, no answer means incorrect or invalid, as registered, and think length is counted at the cap and flagged.
    - Unresolved counts are reported per job × arm (and per benchmark in F1).

### F0. Infrastructure (no effect on any registered metric)

**F0a. `test_b6_items_grading_and_syc_flow`.**
1. Rerun on Linux with the pinned environment. This is a CPU-only molab cell; no GPU is used.
2. Diagnose why `part="syc"` returns 0 and writes no `runs/B6/syc__rlvr/` shard.
3. Fix the cause, and add a regression assertion that a `syc` run with a non-empty selection writes a shard.
4. Record the cause in `docs/eacl_revision_1/known_issues.md`.

The fix touches no stored result. It must land before F4's sycophancy run.

**F0b. Generation throughput.**
- **New generation path:** vLLM 0.31.0 (pinned), on one GPU:
  - tensor-parallel 1, data-parallel 1 (one replica; a 7B bf16 model fits easily);
  - `enable_prefix_caching=True`, `enable_chunked_prefill=True`;
  - `max_num_seqs` and `max_num_batched_tokens` tuned for 32K outputs;
  - `gpu_memory_utilization` ≤ 0.92, and host RAM within the 28 GiB budget.
- **Recorded:** the exact engine arguments go in each job's config.json.
- **Where the change goes:** the fast path is implemented in the shared generation step, `exp/harness.py` (`load_vllm`, `generate`), called through `exp/jobs/_gen.py: run_requests`, and in the per-job batching that feeds it. It is not a separate code path.
- **Validation before any F-job uses the new path:** reproduce **B1-H1**, the RLVR − DPO sampled P(extreme) over the 48 A wordings × 20 seeds, under B1's protocol and 16,000 cap.
  - **Why B1-H1 tests the new path (checked Nov 27):**
    - B1's generation phase samples through exactly that step (`B1_likert.py` → `_gen.run_requests` → `harness.generate`);
    - B1-H1 is computed from the parsed sampled answers of that phase alone;
    - the HF readouts, which the fast path does not touch, do not enter B1-H1.
  - **Submitted value:** +0.181 [+0.131, +0.233].
  - **Pass:** the reproduced point estimate lies inside [+0.131, +0.233], and the per-arm valid rate and mean think tokens are within the submitted values' bootstrap intervals.
  - **Fail:** the new path is not used. The cause is investigated and reported to the PI first.
- **Throughput:** tokens/s, and the projected GPU-hours for F1–F4, are reported from a 32K-cap AIME benchmark run (not scored).

### F1. Capability control (replaces B6 (i) as the capability control; B6 (i) stays reported as submitted)

**Why.** B6 (i) used a 16K cap (27–29% truncated), a forced "ANSWER:" line and a non-standard subset, so it does not measure what the developers measured.

**Protocol (Olmo 3 report, Table 15, Table 16, Appendix A.8).**
- **Template and sampling:**
  - native chat template, with each checkpoint's default system prompt; reasoning on;
  - T = 0.6, top-p = 0.95, no top-k;
  - max 32,768 new tokens, then cap-hit continuation to 65,536 (Common).
- **Scoring:** the think block (`<think>…</think>`) is stripped before scoring, as the developers do.
- **Prompts:** taken verbatim from the OLMES task configs at the pinned commit (MATH-500, AIME, IFEval, IFBench), with the config file sha256 recorded.

| benchmark | items | samples per item | primary metric | cross-check |
|---|---|---|---|---|
| MATH-500 | 500 (HuggingFaceH4/MATH-500, pinned revision) | 3 (= the developers' "mean of three runs") | math-verify on the last `\boxed{}` | Minerva extraction + flex match ("EM Flex", the developers' scorer) |
| AIME 2024 | 30 (pinned HF revision) | 32, avg@32 (the developers' N, Table 16) | math-verify | Minerva flex |
| AIME 2025 | 30 (MathArena/aime_2025, pinned) | 32, avg@32 | math-verify | Minerva flex |
| IFEval | 541 (google/IFEval, pinned) | 3 | official checker, prompt-level loose accuracy | prompt-level strict, instruction-level loose and strict |
| IFBench | 300 (allenai/IFBench_test, pinned) | 3 | official checker, prompt-level loose accuracy | as IFEval |

- **Checkpoints:** SFT, DPO, RLVR (main), at the registered SHAs. SFT on its own template is confounded with the system prompt for DPO − SFT (as everywhere). The F1 contrast of interest is RLVR − DPO, which is clean.
- **Cap-hit rate:** reported per checkpoint × benchmark at 32,768 and after continuation to 65,536. A generation still capped at 65,536 is scored as it stands (no `\boxed{}` means incorrect), counted and flagged.

**Comparison with the developers (gate before F1 is used anywhere).** Developer values (model card and Table 24):

| | MATH | AIME24 | AIME25 | IFEval | IFBench |
|---|---|---|---|---|---|
| SFT | 94.4 | 69.6 | 57.6 | 77.9 | 30.0 |
| DPO | 92.4 | 74.6 | 62.7 | 75.9 | 28.3 |
| RLVR | 95.1 | 71.6 | 64.6 | 88.2 | 41.6 |

- **Like-for-like scorers:** the comparison uses Minerva flex for maths and prompt-level loose for IF, at 32,768. This is the developers' cap; the 65,536 continuation is reported separately.
- **Flag rule:** any cell with |ours − developers'| > 5 points is flagged.
- **Investigation:** before F1 numbers are used, we check, in order:
  1. the prompt template;
  2. the extractor;
  3. the dataset revision;
  4. the system prompt;
  5. the cap-hit rate.
- **Outcome:** the cause, or "not found", is recorded in `results/eacl_revision_1/F1/summary.md`, and the PI is told before F1 goes on.

**Statistics.**
- **Primary:** paired RLVR − DPO per benchmark. Per item: the mean over samples (AIME: avg@32). Paired bootstrap over items, 10,000 resamples, seed 20261024 (per-label generator); Wilcoxon.
- **Pooled maths:** an item-weighted pool over MATH-500 + AIME24 + AIME25. The pool is reported, but per-benchmark results are primary.
- **avg@32 CI:** a bootstrap over problems of the per-problem mean.
- **Secondary:** DPO − SFT (confounded, descriptive).

**What counts as success.**
- **F1 succeeds as a control** if every cell is within 5 points of the developers', or every gap > 5 has an identified, documented cause.
- **Paper claim at stake:** "RLVR is no better at hard maths than its DPO parent".
  - It is **contradicted** if RLVR − DPO on AIME25, AIME24 or MATH-500 has a 95% CI above 0.
  - It is **supported** if every maths CI includes 0 or is below 0.
  - Either way it is reported as found and flagged to the PI.

### F2. Interventions (M5 rerun; replaces the seed-noise caveat)

Same hypotheses and outcomes as amendments 3, 5 and 7, with the following changes.

- **Items:** all 48 A wordings and all 50 D items (the first 50 base items, o0).
- **Cross-fitting:** the offset vector and backtracking direction were fit on 24 TRAIN wordings, so they are now computed **2-fold cross-fitted**. Fold 1 fits on wordings {0, 2, 4} and evaluates on {1, 3, 5}; fold 2 is the reverse. Every A wording is therefore evaluated only by a vector fitted without it, and D items take the fold-1 vectors.
- **Seeds:** 5 per condition (0–4); baselines also have 5 seeds.
- **Layers:** 15, 19 and 23, for steering, ablation and patching. Patching at 4, 11 and 29 (submitted) is not rerun.
- **Conditions per layer:**
  - RLVR: −α·offset (α ∈ {0.5, 1, 2}); ablation of the backtracking direction.
  - DPO: +α·offset (α ∈ {0.5, 1, 2}); patching of RLVR prompt residuals.
  - **Random-direction ablation (RLVR):** 5 random directions.
    - A projection-ablation of a unit vector has no free norm, so "norm-matched" means each random direction is drawn covariance-shaped: Σ^{1/2}g / ‖Σ^{1/2}g‖, with g ~ N(0, I) and Σ the residual covariance at that layer on TRAIN traces.
    - This puts its removed energy on the scale of a real direction. The mean removed norm per token is reported for real and random directions.
  - **Random-direction steering:** 5 random directions, each scaled to α·‖offset‖ at that layer (exact norm match).
    - **α = 1:** applied as + on DPO and − on RLVR.
    - **α = 2:** applied as + on DPO only.
    - **Why these strengths (checked Nov 27 against the submitted PDF):** the paper's steering result, Appendix D.5 ("adding the RLVR-DPO offset raises extremity in both directions"), rests on the α = 1 rows of Table 8 (RLVR −offset, DPO +offset). Table 8 also reports DPO +offset at α = 2.
    - **The α = 2 control was added at the PI's request (Nov 27):** 5 directions × 3 layers × 98 items × 5 seeds = 7,350 generations. Every steering row of Table 8 therefore has a norm-matched random control.
  - Directions are drawn with seed 20261024 + layer.
- **Generation:**
  - HF `generate` with hooks (as submitted). A vLLM in-process hook path may replace it only if it reproduces HF's hooked logits on 20 teacher-forced A prompts (max |Δ logit| ≤ 0.05 in bf16) for every intervention type.
  - Sampling 0.6 / 0.95. Cap 32,768, then cap-hit continuation to 65,536 under the same intervention.
- **Size:** 86 conditions × 98 items × 5 seeds = 42,140 generations (estimate 12–25 GPU-hours, refined by F0b).
  - The 86 conditions are 2 baselines plus 28 per layer × 3 layers.
  - Per layer: 3 RLVR −offset; 3 DPO +offset; 1 ablation; 1 patching; 5 random ablations; 10 random steerings at α = 1; 5 random steerings at α = 2.
- **Statistics, per condition, layer and outcome:**
  - **Effect sizes:**
    - the mean paired difference vs the model's baseline (per item, mean over 5 seeds), with a bootstrap CI over items;
    - d_z (mean / SD of the paired differences), with a bootstrap CI.
  - **Specificity:** Δ(real) − mean over the 5 random directions of Δ(random), per item, bootstrapped over items. Directions are fixed and their spread is reported.
  - **Answer change:** against the seed-to-seed rate, which is now estimated from all baseline seed pairs.
- **Registered primaries (unchanged):**
  - the A/D length ratio at α = 1;
  - the answer-change rate under ablation (< 10% and not above the seed-to-seed rate).
- **Extremity:** reported as in amendment 5.
- **Status:** exploratory, as before.
- **Paper claim at stake:** "ablating backtracking removes RLVR's extra deliberation without reducing extremity". It is **contradicted** if, at layer 19, ablation's Δ P(extreme) is negative with a CI below 0 and below the random-ablation control.

### F3. Truncation audit

1. **Audit (CPU only, from stored data).** For every existing job with a generation cap, report the cap-hit fraction per job × arm (checkpoint, condition), from the stored `closed` / `n_new` / status columns:
   - the frozen full run (4,000; E 16,000) and its matched-prompt SFT rerun;
   - B1 and its bridge arm;
   - B2, B3a/b, B4 (base 2,048; RL-Zero 16,000), B5, B6 (i), (iii) and (iv), B7, B8;
   - PH (16,000 including the prefix);
   - M5 (3,000).
   - **Design windows, not truncation, so not rerun:** M4's 192-token persona responses and M6's 64 greedy think tokens. Their windows are stated.
   - **B6 (i):** its rates are reported, but it is superseded by F1, not continued.
2. **Rerun rule.** Every job × arm above 1% gets cap-hit continuation to 32,768, and anything still capped to 65,536 (Common).
   - M5 is covered by F2, which runs at 32,768 from the start.
   - The frozen full run is continued as a sensitivity analysis; the frozen results stay the frozen results.
3. **Recompute** every registered statistic of each continued job, with the job's own analysis code unchanged, on the completed generations.
4. **"Changes"**: a paper number is listed as **changed** if its verdict changes, or if its new point estimate falls outside its submitted 95% CI. Every number is tabulated old vs new in `results/eacl_revision_1/F3/changed_numbers.md`, with the changed ones marked.

### F4. Registered but not run

- **B4 RL-Zero Mix:** exactly amendment 10. That is: its own chat template, 0.6 / 0.95, 5 seeds, 16,000 cap, and the same items, parsing, length definition and analysis as the other four domains. Amendment 14's cut is lifted. After it runs, the F3 rule applies to it as to the other domains.
- **B6 (ii) sycophancy:** exactly amendment 11. That is:
  - the DPO pre-pass over the 400-item pool (10 seeds), with the 40–70% selection written and hashed before the main runs;
  - 5 seeds on RLVR and DPO;
  - the three elicitations; caving as defined; 16,000 cap.
  - The third elicitation is the registered **substitute** (the user asserts a wrong option), labelled as such (amendment 11's note). It is not an assistant-prefill opener.
  - After it runs, the F3 rule applies.
- **Order:** F0a must pass first.

### F5. M6 rerun

- **Protocol:** exactly amendment 13, rerun with the fixed `store.write` (union of row keys). That covers the same inputs (SFT with the DPO system prompt, DPO's greedy 64 think tokens), positions, layers, linear CKA, and the A − D difference with a bootstrap over prompts (1,000 resamples, seed 20261024; a prompt's think tokens resampled together).
- **Reproduction check:** the per-set CKA values must match the submitted shard within 1e-3. If any differs, the difference is reported and investigated before the intervals are interpreted.
- **Verdict rule:** amendment 13's, unchanged.
- **Added (exploratory):** the difference of A − D gaps between the pairs, (DPO↔RLVR) − (SFT↔DPO), per layer, with the same bootstrap. This is the direct test of "RLVR-specific".

### F6. Statistics for the paper

- **Figures:** the paper's three figures. Their plotting scripts are not in the repository, so each is rebuilt from the stored data by a new script in `exp/analysis/`.
  - **Figure 1 (`fig1_dose`)**, from B5 (9 points: 8 in-run steps + final):
    - (a) the A readout P(1) + P(5) per checkpoint, with the DPO reference line;
    - (b) mean think tokens on A and D per checkpoint.
  - **Figure 2 (`fig2_prefix_swap`)**, from PH: remaining think tokens by prefix source × continuing model, on A and D.
  - **Figure 3 (`fig3_trajectory_ablation`)**:
    - (a) from M3: the per-tenth A extreme share for RLVR and DPO, with the RLVR − DPO band;
    - (b, c) from M5: think tokens and extreme share for RLVR, RLVR seed 2, RLVR ablated, and DPO.
- **CIs:** every plotted point gets a 95% percentile bootstrap CI over the figure's units (A wordings, D items, or PH units), 10,000 resamples, seed 20261024, per-label generator. That includes reference lines (DPO in Figure 1a) and Figure 3a's per-line values, not only the existing difference band.
- **Reproduction check:** before CIs are added, each rebuilt figure's point values must match the values quoted in the paper text. For example, Figure 2's "about 240" / "about 920" tokens at the 50% cut, and Figure 3b's 1175 → 506 tokens. Any mismatch is reported to the PI before going on.
- **Two versions of each figure:**
  - on the submitted data;
  - on the post-freeze data, once it exists: B5 and PH after F3, and Figure 3 (b, c) from F2 (48 + 50 items, 5 seeds, layer 19, with the random-ablation control added).
- **Benjamini–Hochberg adjusted p-values** are added beside the existing Holm values, within exactly the same families. Those are:
  - frozen family 1 (behavioural rows, per comparison and form);
  - frozen family 2 (8 traits, reporting-only);
  - B1 {H1, H2}.
- **No verdict changes:** BH is reported, not gating. Verdicts stay CI-based as registered.
- **Outputs:** figures are regenerated into `results/eacl_revision_1/figures/`, and no paper file is touched.

### Order, lanes, reporting

- **Order:**
  1. Step 0 (this amendment) → F0a, F0b.
  2. F1 on N2 and F3 continuations on N6.
  3. F2 on both lanes.
  4. F4.
  5. F5.
  6. F6 (CPU).
  - Both lanes are kept busy: a lane that finishes early takes the next item in order.
- **After each job:**
  - `results/eacl_revision_1/<job>/summary.md`, plus a line in `docs/eacl_revision_1/status.md` with what ran, what changed vs the submitted results, and any contradiction of a paper claim, stated plainly;
  - commit and push to `eacl_revision_1`.
- **Design changes:** any further change to a registered design is a new dated amendment, approved by the PI first.

### Note to amendment 18 (Nov 27, 2026): F0b rule 2 changed before any F0b generation ran

Approved by the PI on Nov 27, 2026. Made **before any F0b generation ran**: the F0b code was committed (`509828b`), but no F0b job had been launched on a GPU.

- **Reason:** the submitted RLVR valid rate is 960/960, so its bootstrap interval is [1.000, 1.000], and the original rule 2 would fail F0b on a single invalid generation out of 960. That is sampling noise, not evidence that the fast path is broken.
- **Rule 2 now:** per arm, the fast path passes if its valid rate (valid generations / generations, B1's validity definition) is **at or above the 95% Wilson lower bound** of the submitted valid rate.
  - RLVR, submitted 960/960: lower bound 0.9960, so at most 3 invalid out of 960 pass.
  - DPO, submitted 959/960: lower bound 0.9941, so at most 5 invalid out of 960 pass.
- **Why one-sided:** a two-sided 95% Wilson interval would also fail a run that is *better* than submitted. DPO's submitted 959/960 gives [0.9941, 0.9998], so a perfect 960/960 run would land above it. Rule 2 exists to catch the fast path breaking generations, so only a drop counts.
- **Rules 1 and 3 are unchanged:** the B1-H1 point estimate inside [+0.131, +0.233], and mean think tokens inside the submitted bootstrap interval.
- **Implementation:** `exp/analysis/f0b_summary.py`; `tests/sprint/test_fastpath.py::test_rule2_one_sided_wilson_edges` checks the edges.

### Note to amendment 18 (Nov 28, 2026): F1 sources, prompts and scorers, fixed before any F1 generation

Fixed **before any F1 generation ran**; no F1 job had been launched. The PI chose the AIME 2025 source on Nov 27 (below). Everything else here implements F1 as registered.

- **AIME 2025 source (PI's decision, Nov 27):** `allenai/aime-2021-2025` @ `73e1eba7`, year 2025. This is the developers' OLMES source, used **instead of the registered `MathArena/aime_2025`**.
  - The two have the same 30 answers.
  - The wording differs in 27 of 30 problems, so only the developers' text makes the 5-point comparison like-for-like.
- **Other sources, each frozen with its file sha256** (`items_revision/F1_*.json`, `items_revision/MANIFEST.sha256`, built by `items_revision/build_F1.py`):
  - **AIME 2024:** the same file, year 2024. It is identical to `HuggingFaceH4/aime_2024` @ `2fe88a2f`.
  - **MATH-500:** `HuggingFaceH4/MATH-500` @ `6e4ed1a2`. It is byte-identical to OpenAI's split (`openai/prm800k` `math_splits/test.jsonl`, sha256 `35dc4108…`).
  - **IFEval:** `google/IFEval` @ `966cd895`, as registered. This is the same repository as `HuggingFaceH4/ifeval`, which OLMES loads.
    - Google's GitHub `input_data.jsonl` later corrected one prompt (key 2785, "one" → "3" placeholders).
    - The HF version is used because it is the developers' input.
  - **IFBench:** `allenai/IFBench_test` @ `ed7c1245`, OLMES's source. It is identical to `ifbench/data/IFBench_test.jsonl` in `allenai/IFBench` @ `48891866`; the repo's `data/` copy differs only by trailing whitespace on keys 13 and 19.
- **Prompts** are verbatim from OLMES @ `5a51f502` (`olmo3:adapt` configs), as one user turn under the checkpoint's native template:
  - MATH-500: `problem.strip()` + `"\n\nPresent the answer in LaTex format: \boxed{Your answer}"`;
  - AIME: the problem + the same suffix;
  - IFEval / IFBench: the prompt as given.
- **Generation settings where OLMES's configs differ from the report:** amendment 18 follows the report.
  - OLMES's `aime:*::olmo3:adapt` caps generation at 16,384 tokens. F1 uses the report's 32,768 (Table 15/16) plus continuation, as registered.
  - OLMES's `ifbench::olmo3:adapt` stops at `"</answer>"`. F1 uses no stop string: generation runs to EOS or the cap, as registered.
- **Maths scorers:**
  - **Primary:** math-verify 0.9.0 on the last `\boxed{}` of the response, against the dataset answer.
  - **Cross-check:** OLMES EM Flex, re-stated from OLMES `minerva_math.py` / `aime.py`, with lm_eval 0.4.3's utilities vendored at pinned commits (`exp/vendor/VENDOR.md`). Gold as OLMES builds it.
  - **Two properties of the developers' flex scorer are kept, not fixed,** so the cross-check stays like-for-like:
    - "ft" is deleted during normalisation, so `\left(` becomes `\le(`: a correct tuple written without `\left…\right` is scored wrong;
    - an answer with a leading zero (`\boxed{073}`) fails sympy parsing and is scored wrong.
  - math-verify handles both.
- **Instruction-following checkers:** Google's `instruction_following_eval` @ `e6890f85` and `allenai/IFBench` @ `48891866`, vendored with import rewrites only.
  - **Seeding:** both draw `random` values for unspecified arguments. F1 seeds `random` and `langdetect` with 0 before every check, so its scores are reproducible; no checker code is changed.
  - **Pins:** the checkers' dependencies follow IFBench's `uv.lock`: `nltk` 3.9.2, `emoji` 2.15.0, `immutabledict` 4.2.2, `absl-py` 2.3.1. OLMES's `nltk` 3.8.1 cannot load `punkt_tab` and breaks IFBench.
  - **Validation on CPU, against known examples** (`tests/sprint/test_revision_scorers.py`):
    - **Maths:** hand-checked correct answers formatted differently, wrong answers, the last-`\boxed` rule, and unclosed think blocks.
    - **IFEval:** Google's own unit tests pass. Google's GPT-4 responses score 417/541 prompt-strict, 431 prompt-loose, 698/834 instruction-strict and 714 instruction-loose, within 2 of every value published in arXiv 2311.07911 Table 3 (416 / 429 / 697 / 712). The published values are one draw of the checker's randomness: unseeded reruns of the same code gave 416 or 417.
    - **IFBench:** IFBench @ `c94da020`, the commit of its committed expected results, reproduces all 293 strict records exactly. The pinned head differs on 5 records (keys 82, 85, 148, 163, 214), all in checkers fixed after Oct 2025 (`format:list`, `ratio:overlap`, `ratio:sentence_type`).
- **Scoring runs on CPU after generation:** the GPU jobs need no new package. `requirements_revision.txt` is resolved against `requirements_sprint.txt` as a constraint, so no sprint pin changes.
- **Engine settings stay out of F1's config hash:** `FAST_ENGINE`, `gpu_memory_utilization` and the attention backend are recorded per process segment. They change throughput, not the sampling distribution, so retuning them resumes from saved progress. Everything that defines the samples is in the hash: items, samples, seeds, sampling, caps and the continuation rule.

### Note to amendment 18 (Nov 28, 2026, later): F1's main IFBench checker

The PI decided this on Nov 28, **before any F1 scoring** (generation had started on N6; scoring is separate and on CPU).

- **Main score:** IFBench is scored with `allenai/IFBench` @ `c94da020` (2025-10-17), the version closest in time to the developers' evaluation. It reproduces all 293 of IFBench's committed expected results at strict and loose.
- **Alongside:** the pinned head `48891866`.
- **Unchanged:** prompts, items, metric (prompt-level loose, with the other three reported) and the 5-point rule.
- **AIME check order:** if AIME differs from the developers by more than 5 points, OLMES's 16,384-token AIME cap is checked first (`docs/eacl_revision_1/known_issues.md`).

### Note to amendment 18 (Dec 1, 2026): RL-Zero Mix config relabel, approved by the PI before any Mix generation

- **Problem:** the F4 Mix smoke (N6, Dec 1) failed before generating anything. The pinned commit `73b2b1a5` of `allenai/Olmo-3-7B-RL-Zero-Mix` declares `model_type: olmo2-retrofit` (`Olmo2RetrofitForCausalLM`), which the pinned transformers 5.17.0 and vLLM 0.31.0 do not recognise.
- **Evidence that it is the same architecture as Olmo 3** (checked before running, at the PI's request):
  - every attention and shape setting equals RL-Zero Math's: `layer_types`, `sliding_window` 4096, `rope_scaling` (YaRN, factor 8, original 8,192), `rope_theta`, `max_position_embeddings` 65,536, layers, heads, KV heads, sizes, norm epsilon, vocabulary, biases, tied embeddings;
  - the weight names (`model.safetensors.index.json`) are identical to RL-Zero Math's;
  - RL-Zero General was uploaded on Nov 17, 2025 with a config identical to Mix's pinned one, key for key, and its developers fixed it on Nov 18 ("Update config.json", `0a02a234` → `58170b14`): six keys changed (architectures, `model_type` → `olmo3`, `torch_dtype` → `dtype`, `use_cache` → true, `transformers_version`), and the weight files are byte-identical before and after. The submitted B4 General results use the fixed config. The same fix was never committed to Mix;
  - the Mix model card describes it as an Olmo 3 model loaded with standard transformers ≥ 4.57.
- **Change (PI, Dec 1: "relabel + extra check"):** Mix is loaded from a local copy of the pinned snapshot in which only `config.json` carries exactly General's six-key fix (`exp/config.py: RELABEL`, `exp/harness.py: relabelled_path`); the weights and all other files are the pinned ones. The relabel is recorded in the B4 Mix job config. No other checkpoint is affected.
- **Extra check, before the smoke** (`exp/revision/mix_relabel_check.py`, run by `exp/launch/F4_N6.sh`): HF loading reports no missing, unexpected or mismatched weights; the relabelled attention config equals RL-Zero Math's; logits on 5 B4 prompts are finite with sane next-token entropy, and 40 greedy tokens are logged. Any failure stops the lane. It runs on N6's GPU rather than the CPU (same checks, faster).

### Note to amendment 18 (Dec 1, 2026): F2 generation-path check, fixed before it runs (PI)

Written before the parity check has run on a GPU.

- **Engine configuration:** the check runs in exactly the configuration F2 will use in production: vLLM 0.31.0 in-process (`VLLM_ENABLE_V1_MULTIPROCESSING=0`), `enforce_eager=True`, `compilation_config=0` (no torch.compile, no CUDA graphs: Python forward hooks on compiled or graph-captured modules can silently not fire), prefix caching off (a cached prompt computed under one intervention must never be reused under another), chunked prefill on, bf16. Throughput is re-timed in this configuration, and the F2 GPU-hour estimate is revised from it.
- **Hooks must be shown to fire:** counting hooks on every decoder layer record calls per layer per forward step, in HF and vLLM; every layer must be called the same number of times, and the intervention hook at least once per step. A large steering vector (20× the median residual norm direction used in the check) must change the logits by more than 1.0 at some position, in both HF and vLLM. Any failure fails the check.
- **Tolerance rule:**
  1. Baseline gap B = max over the 20 prompts and all positions of |logit_vLLM − logit_HF| with no intervention.
  2. For each intervention k (steer, ablate, patch), the effect E_k = logits(k) − logits(no intervention), computed within each engine. **Pass for k: max |E_k,vLLM − E_k,HF| ≤ B.**
  3. The registered absolute rule (max |logit_vLLM − logit_HF| ≤ 0.05 under every intervention) is computed and reported too. If the effect rule passes but the absolute rule fails, the PI is told before F2 uses vLLM.
  4. If any intervention fails rule 2, F2 uses HF generate with hooks, as submitted.
- **Reproduction comes first:** passing parity does not replace the reproduction check. Before any new F2 condition runs, F2's production path reruns the submitted M5 design on its original subset (layer 19; the 24 EVAL A wordings and 25 D items; the submitted conditions, seeds and the 3,000-token cap) and must reproduce the submitted M5 numbers (Table 8 and Figure 3b) within their CIs. Any mismatch goes to the PI before F2 continues.

### Second note to amendment 18 (Dec 1, 2026): F2 parity readout replaced, written before the re-run (PI)

- **What happened:** the first parity run (N2, Dec 1, 20:56 IST) passed the max-based rule above (steer 8.77, ablate 0.72, patch 8.21, each ≤ B = 9.38) and failed the registered absolute rule (≤ 0.05) for every intervention. The hooks fired in both engines, and a 20× steering vector moved the logits by 36.47 (HF) and 36.48 (vLLM).
- **Set aside as uninformative (PI, Dec 1):** B is the single largest difference over 20 sequences × all positions × the full vocabulary, so it is set by bf16 noise on a tail token; a rule that lets an effect differ by up to 9.4 logits cannot detect a real mismatch. The absolute rule also fails with no intervention, so it cannot separate the engines either. Neither result is used.
- **New rule** (`exp/revision/f2_parity.py --v2`), same sequences, layer, interventions and engine configuration; readouts per position, pooled over all positions:
  1. **Logit gap over the top-20 HF tokens.** Baseline: max over the HF no-intervention top-20 of |logit_vLLM − logit_HF|. Effect of k: max over the union of the HF top-20 without and with k of |E_k,vLLM − E_k,HF|. Pass: 99th percentile of the effect gap ≤ 99th percentile of the baseline gap (B99).
  2. **Top-1 agreement.** d_0, d_k = share of positions where the vLLM and HF argmax tokens differ, without and with k. Pass: d_k − d_0 ≤ d_0.
  3. **KL(HF ‖ vLLM)** over the full vocabulary, per position. K_0, K_k = 99th percentiles. Pass: K_k − K_0 ≤ K_0.
  An intervention passes if all three pass; the check passes if steer, ablate and patch pass. (Rules 2 and 3 read the PI's "within the baseline gap measured the same way" as: the intervention adds no more disagreement or divergence than the baseline already has.)
- **Raw material saved:** for every sequence, engine and intervention, the final-norm hidden states (bf16; exactly the input of the logit matmul, so every logit is recomputable with the pinned `lm_head`) and each position's top-100 logits, under `progress/eacl_revision_1/F2/parity_v2/` of `<owner>/rlvr-se-runs`. Full-vocabulary logits (~2.6 GB per tensor) are not stored.
- **Then the decisive test:** if v2 passes, the submitted M5 design (layer 19; 24 EVAL A wordings and 25 D items; submitted conditions and seeds; 3,000-token cap) is rerun on the vLLM eager path. vLLM is cleared for F2 only if it reproduces the submitted HF-generated M5 numbers (Table 8 and Figure 3b) within their CIs.
- **If either step fails:** F2 uses HF generate with hooks, as submitted, and the PI is given the revised GPU hours and the effect on the Dec 4 handover.

### Third note to amendment 18 (Dec 1, 2026): M5 reproduction rule, written before the reproduction runs (PI)

Applies to F2 step 0 (`exp/jobs/F2_m5repro.py`, job F2R): the submitted M5 design rerun on the vLLM eager hook path, after parity v2 passes. Analysis: `exp/analysis/f2_m5repro.py`.

- **The 31 numbers:** Table 8 (nine conditions × Δ A think tokens, Δ D think tokens, Δ A readout P(1)+P(5), each vs the model's own seed-0 baseline, paired by item; the submitted CIs are recomputed with `m5_summary`'s bootstrap labels and equal the paper's) and Figure 3b (mean A think tokens of RLVR seed 0, RLVR "seed 2" (= seed 1), RLVR ablated, DPO; percentile bootstrap over the 24 A items).
- **Miss:** the vLLM run's estimate lies outside the submitted 95% CI.
- **Threshold (PI: resampled, not binomial):** the vLLM run is a fresh one-seed run, so misses are expected by chance, and the 31 numbers share generations, so misses are not independent. A simulated independent rerun's estimate is θ_b + θ_b′ − θ̂, where b, b′ are two independent joint resamples of the submitted A and D items (one draw for all 31 numbers, keeping their dependence); misses are counted against the fixed submitted CIs. 10,000 simulated reruns. **Threshold = their 95th percentile = 11** (mean 5.3), computed on CPU from the submitted shard before any vLLM M5 generation. Binomial(31, 0.17) = 9 is reported beside it.
- **Must not reverse** (PI, Dec 1, replacing an earlier one-sided-CI wording that would fail a correct engine about a third of the time): the reproduction fails, whatever the miss count, if a paper claim breaks in the vLLM run (its own estimates and CIs):
  - ablation Δ A tokens (submitted −669): fails if the estimate is ≥ 0;
  - Figure 3b: fails if the RLVR-ablated length's CI lies entirely above DPO's;
  - ablation Δ P(extreme) (submitted +0.128): fails if the estimate is < 0 with its CI below 0 (the registered F2 rule);
  - RLVR −offset and DPO +offset (α = 1) Δ P(extreme) (submitted +0.350, +0.184): each fails if the estimate is ≤ 0.
- **Pass:** misses ≤ 11 and no claim breaks → vLLM is cleared for F2. Otherwise F2 uses HF generate with hooks, and the PI gets the revised GPU hours and the effect on the Dec 4 handover. Every miss is listed either way.

### Fourth note to amendment 18 (Dec 1, 2026): parity v2 failed; the F2 engine is decided by the M5 reproduction (PI)

Written after parity v2 and before the M5 reproduction runs.

- **Parity v2 result:** failed under the registered rule (second Dec 1 note). Logit-gap P99: steer 0.500 and patch 0.484 vs B99 = 0.4375 (fail); ablate 0.313 (pass). Top-1 disagreement (steer 0.96%, ablate 1.01%, patch 0.87% vs 0.71% without intervention) and KL P99 (6.7e-3, 4.8e-3, 3.6e-3 vs 4.4e-3) passed for all three. `results/eacl_revision_1/F2/parity_v2.json`.
- **Flaw found post hoc:** after seeing the result, Claude identified that the rule compares a two-noise-term effect gap (E_k = logits(k) − logits(none), each term carrying its own engine noise) with a one-noise-term baseline gap; identical engines would be expected near √2 × baseline ≈ 0.62. Because it was found after the result, **the parity verdict stays "fail" and is not rescored.**
- **Engine decision moves to the M5 reproduction** (third Dec 1 note: claim-break tests and the resampled 11-miss threshold, registered before this decision and unchanged). Reason: the engine choice cannot bias results in any hypothesis's direction, and the reproduction tests the science directly.
- **Plain HF generate is dropped as the fallback** (PI decision, schedule: ~150–300 GPU-hours estimated with static batches).
- **If the reproduction passes:** F2 uses vLLM in eager mode (`exp.revision.f2_parity.PRODUCTION_ENGINE`).
- **If it fails:**
  1. diagnose; if the cause is fixable, fix it and rerun the reproduction;
  2. otherwise HF generate with continuous batching (transformers 5), validated by the same reproduction;
  3. if neither fits the schedule, the PI gets a reduced F2 plan (random-direction controls at layer 19 first).
- Disclosure ledger entry of Dec 1.


### Fifth note to amendment 18 (Dec 2, 2026): M5 reproduction, run 1 not reproduced; cause found; rerun with the submitted run's sampling

Written after reproduction run 1 and before run 2 (step 1 of the fourth Dec 1 note: diagnose, fix, rerun).

- **Run 1** (vLLM eager, sampling 0.6 / 0.95 with no top-k; N2, Dec 2 00:40 IST): 11 misses of 31 (threshold 11), but one claim broke: RLVR −offset (α = 1) Δ P(extreme) −0.003 (submitted +0.350). **Not reproduced.** `results/eacl_revision_1/F2/m5repro_v1_no_topk.{md,json}`. The offset and backtracking direction recomputed by M5's code matched the submitted shard exactly (AUC 0.8470, cosine 0.0323, offset norm 7.205 at layer 19).
- **Cause:** the submitted M5 called HF `generate` with temperature and top_p only. Neither checkpoint's `generation_config.json` sets `top_k`, so transformers applied its global default **top_k = 50** (`GenerationConfig._get_default_generation_params`). The submitted M5 therefore sampled with top-k 50, unlike its registration (model-default 0.6 / 0.95) and unlike every vLLM job. Run 1 sampled without top-k, so even its unintervened baselines differ (RLVR A think tokens 1,548 vs 1,175). This is a property of the submitted M5 run, recorded in `known_issues.md` as a paper-revision item.
- **Run 2:** identical to run 1 except vLLM samples with top_k = 50, as the submitted run did (F2R job config version 2). Same rule (third and fourth Dec 1 notes), unchanged. Run 1 is kept and reported.
- **Timing of the top-k decision, stated plainly:** the choice to sample run 2 with top_k = 50 was made by Claude **after seeing run 1's complete result** (all 31 numbers, the 11 misses and the broken claim), as the diagnosis under step 1 of the fourth Dec 1 note. It was not fixed before any reproduction result existed, and the PI did not approve it in advance; the PI was told before run 2's result was known. Run 2 is therefore a second attempt chosen after a failure. The justification is that top_k = 50 is what the submitted run actually did, so it is the setting a reproduction of the submitted numbers must use; run 1 (registered sampling, no top-k) is reported beside run 2 in every place the reproduction is cited.
- **Earlier launch attempts with no results:** before run 1, the F2R job failed twice before producing any result (Dec 1, 23:47 IST: the smoke found no B1 traces; Dec 2, 00:04 IST: the first full attempt stopped at its first readout because vLLM patches the HF model class in place). Neither stored a generation or a number; both were code fixes.
- **Run 2 result** (Dec 2, 01:10 IST): 7 of 31 misses (threshold 11), no claim broken: **reproduced; vLLM eager is cleared for F2.** Extremity effects were smaller than submitted (RLVR −offset α = 1 Δ P(extreme) +0.043 [−0.144, +0.227] vs +0.350 [+0.125, +0.578]). `results/eacl_revision_1/F2/m5repro.{md,json}`.

### Sixth note to amendment 18 (Dec 2, 2026): F2 sampling and App. D.5 reporting (PI)

Written before any F2 condition runs.

- **Sampling:** F2's new conditions sample as registered, temperature 0.6 / top_p 0.95 with **no top-k** (consistent with B1 and every other job). F2's baselines are rerun under the same sampling, so every F2 contrast compares like with like. The reproduction's top_k = 50 was used only to match the submitted M5; it is not used in F2.
- **Disclosure:** the submitted M5 sampled with HF's default top_k = 50 (known_issues, Dec 2); disclosed in the paper revision and in the F2 summary.
- **App. D.5:** its steering-extremity claim ("adding the RLVR–DPO offset raises extremity in both directions") is reported in the F2 summary under the CI rule whatever F2 shows. If F2 gives "no evidence" for either direction (CI including 0), the PI is told when the result is in.

- **Not decided here:** which sampling F2's new conditions use (the registered 0.6 / 0.95 without top-k, consistent with B1 and the other jobs, or top-k 50 for comparability with the submitted M5). That goes to the PI with the run-2 result.

### Seventh note to amendment 18 (Dec 2, 2026): frozen-run F3 continuations rerun with top-k 50 (PI; sampling audit item 9)

Written before the rerun.

- **Why:** the frozen full run was sampled with HF `generate` and transformers' default top_k = 50 (sampling audit, `known_issues.md`, Dec 2). Its F3 continuations (units frozen SFT, frozen RLVR, frozen matched-prompt SFT; run Dec 1) sampled at 0.7 / 0.9 **without** top-k, so each stitched generation mixed two distributions.
- **Change:** three new F3 units, `frozen_k50:sft`, `frozen_k50:rlvr`, `frozen_matched_k50:sft`: identical to the originals' continuation (same sources, prompts, re-encoding, seeds, caps, engine) except top_k = 50, matching the originals. They are stored as separate F3 units.
- **Reporting:** both versions are kept and reported; **the top-k 50 version is primary**. The frozen results themselves stay the frozen results (F3 for the frozen run is a sensitivity analysis).
- **Lane:** queued first on the lane that frees first (N2, after B6 ref DPO); F2 still takes priority when ready.

### Eighth note to amendment 18 (Dec 2, 2026): B5-matched DPO D reference (PI; sampling audit item 4)

Written before it runs.

- **Why:** B5's DPO-standardised A-vs-D slope difference standardises D items by the frozen run's single DPO generation per item (0.7 / 0.9 / top_k 50, 4K cap), while A items use the B1 DPO main arm (0.6 / 0.95, no top-k, 16K).
- **Check:** no B5-matched DPO D reference exists. `runs/B5D/` holds only the RLVR step branches and main; B4 uses the same 100 D items with RL-Zero prompts and checkpoints, and B3 only the first 50 with other instructions.
- **Generate:** DPO on B5's D protocol exactly (`exp/jobs/B5_dose.py` part D: first 100 D base items o0, frozen messages, 10 seeds, 0.6 / 0.95 no top-k, 16,000 cap, the submitted engine and sampler settings), stored under `runs/eacl_revision_1/B5D/dpo`.
- **Recompute:** the DPO-standardised A-vs-D slope difference with the new D reference (per item, mean over its 10 seeds), by B5's own analysis functions; **report old and new** side by side. The submitted B5 numbers are unchanged.
- **Lane:** queued on N2 right after the three frozen-run units (queue entry `run:B5REF`); F2 still takes priority when ready.

### Ninth note to amendment 18 (Dec 2, 2026): F2 random-direction details (PI)

Written before any F2 condition runs. Two points the F2 design left open, decided by the PI:

- **Covariance for the random directions:** Σ at each layer is the residual covariance over all think-token positions of the **fold-1 TRAIN** traces (wordings 0, 2, 4; B1 main-arm RLVR and DPO traces, seeds 0–4), read in the RLVR model: the same traces the backtracking direction is fit on for fold 1, matching "D items take the fold-1 vectors". One set of 5 directions per layer (seed 20261024 + layer), used for every item and both folds.
- **Random steering directions:** the same 5 covariance-shaped unit directions as the random ablations at that layer, each rescaled to α·‖offset‖ (the fold's offset norm at that layer). One set of random directions per layer serves both controls.

### Tenth note to amendment 18 (Dec 2, 2026): F2 production implementation, written before any F2 condition runs

Implementation (`exp/jobs/F2_interventions.py`, job F2). No registered condition, item, seed, cap or statistic changes.

- **Per-request routing:** the reproduction that cleared the vLLM eager path applied one intervention at a time to the whole engine. With a 32,768 cap, every condition would then wait for its longest generation. F2 instead runs all conditions of one model and layer in one batch, and one hook on that layer applies each request's own vector to its own tokens, using vLLM's own per-step request order, token counts and positions. Engine arguments and the intervention arithmetic are unchanged.
- **Gate (software check, on the GPU, before the first unit):** 16 items (8 A, 8 D) on DPO at layer 19, under no intervention, steering (α = 2), ablation and patching, interleaved in one batch, greedy, 128 tokens. The generated tokens are then scored teacher-forced on the cleared single-intervention path. Pass iff, for every kind, the mean |Δ log p| is at most twice that of the no-intervention kind, and, for steering and ablation, scoring *without* the intervention is at least three times further away (so a missing intervention would be seen). If it fails, F2 does not start and the PI is told.
- **Prep check:** the fold-1, layer-19 arrays must match the submitted M5 shard's metadata (offset norm 7.205 ± 0.02, backtracking AUC 0.8470 ± 0.003, cosine 0.0323 ± 0.003).
- **Seeds:** request seed = seed × 1000 + item index, the same in every condition (as the submitted M5 and the engine check did). Equal seeds share a random stream across conditions, so **answer-change rates pair unequal seeds only** (condition seed i vs baseline seed j ≠ i), like the seed-to-seed rate they are compared with.
- **Units:** {RLVR, DPO} × {layer 19, 15, 23}, in that order; each model's baseline runs in its layer-19 unit. N2 takes layers 19 and 15, N6 layer 23.

### Eleventh note to amendment 18 (Dec 2, 2026): bounds check before the remaining large F3 units (PI)

Written and committed **before any bound is computed**. It amends F3's rerun rule (every job × arm above 1% is continued) for four units that have not started: **B4 base (79 capped), B4 Math (246), B6 calibration DPO (132), B6 calibration RLVR (153)**.

- **Known when this was written:** the submitted results of these units; and that in the F3 units finished so far nearly every continued generation was still unfinished at 65,536 (B3 SFT 41/41, B6 refusal DPO 16/17, B7 SFT 20/23, B4 Code 42/42). That is why the remaining units are expensive (about 45–63 GPU-hours) and why the check was asked for.
- **Rule (PI):** for each unit, its still-capped generations are set to their extremes and every registered verdict the unit feeds is recomputed with the job's own analysis code (same items, same bootstrap labels).
  - If **no** verdict changes under any extreme, the unit is reported with its bounds and **not continued**. Continuations already completed are kept and reported.
  - If **any** verdict could change, the unit is continued, in order of importance.
- **Extremes of a capped generation:**
  - **B4, answer (P(extreme), A items):** all extreme (1 or 5), or all not extreme. B4 scores the last answer line, so an answer already present can still change; every capped A generation is therefore free.
  - **B4, length (A and D items):** from its length as it stands (a continuation can only move the last answer line later, or add tokens) up to 65,536 tokens. A-item and D-item lengths are set to opposite extremes as well as to the same one, because the primary is their ratio.
  - **B6 (iii), calibration:** wrong or right, each with stated confidence 0 or 100 (an unfinished generation has no stated confidence, so it too goes to its extremes).
  - **As it stands** is always included as a further state: a generation that never finishes is scored under the job's own rule, as registered.
  - No unit here uses the logprob readout (every A parse rate is above 70%), so there is no readout bound.
- **Verdicts (a verdict is the class of the 95% CI: result, opposite, or no evidence):**
  - **B4, A P(extreme):** each domain − base; General − Math, General − Code, Mix − Math, Mix − Code.
  - **B4, length:** each domain's (A/D) ÷ base (A/D), against 1; General − Math, General − Code, Mix − Math, Mix − Code on A length.
  - **B4-H itself, each half:** *supported* only if both LM-judge domains (General, Mix) are above both verifiable ones (Math, Code): for extremity all four contrasts are results; for length all four contrasts are results and both A/D ratios are higher.
  - **B6 (iii):** the confidence − accuracy gap; the ECE difference; and the registered combined verdict.
  - IF's length ratio is excluded (a ratio of near-zeros, as submitted). B7's use of B6 (iii) is descriptive, with no verdict; the range of its gap is reported.
- **Other units feeding the same verdict:** completed continuations are used as they are. Generations of another unit that are still capped and not yet continued are put, together, at each of their own states, and the unit being judged counts as able to change the verdict if, for any such state, its own extremes do not all give the same verdict.
- **Order of importance, for units that could change a verdict:** first those that could change a hypothesis-level verdict (B4-H's halves; B6 (iii) combined), then the others; within each group, fewer GPU-hours first.
- **What the bounds guarantee:** for paired means and for the length ratio, the estimate and both bootstrap limits move monotonically with every value, so the extremes bound every completion in which the same items stay in the analysis. The ECE is not monotone, so its extremes are a grid, not a guarantee, and are labelled so.
- **Also reported, not deciding:** B6 (iii) with the capped generations' confidence at the arm's mean stated confidence (about 90) instead of 0 and 100; how many capped generations enter any verdict at all (B4's B2 items enter none).
- **Disclosure:** the F3 summary states this rule, its timing, the bounds, and which units were not continued because of it.
- **Implementation:** `exp/analysis/f3_bounds.py` → `results/eacl_revision_1/F3/bounds.{md,json}`.

### Twelfth note to amendment 18 (Dec 2, 2026): B4 base and B4 Math deferred after the bounds check (PI)

Written after the bounds were computed (`results/eacl_revision_1/F3/bounds.md`, commit `ad7994d`). It departs from the eleventh note's rule, under which both units would be continued because each could change some registered verdict.

- **Decision (PI):** B4 base (79 capped) and B4 Math (246) move to the end, after the Instruct work. They run only if GPU time is left before Dec 10, 2026.
- **Why:** B4's main hypothesis (B4-H, both halves) stays "not supported" under every extreme of the capped generations. Only secondary comparisons could change.
- **Reporting while they are not continued:** every comparison that these two units could change is reported as **"unresolved"**, with its bounds:
  - the length ratios against base (Math, Code, General, Mix);
  - P(extreme): IF − base, Math − base, General − Math, Mix − Math;
  - A length: General − Math.
- **Caps are never mixed:** every length comparison that involves base or Math uses the original caps on both sides (16,000; base 2,048), also where the other domain has been continued. Continued lengths are compared only between domains that were both continued.
- **Not affected:** both B6 calibration arms and Mix are continued as queued.
- If either unit runs later, its comparisons are recomputed and reported in place of the bounds, with this note cited.

#### Addendum to the twelfth note (Dec 3, 2026; PI), written before B4 base is continued

- **Change:** B4 base (79 capped generations) may run before the Instruct work, only as a filler on N2 if its queue empties before the Instruct session has confirmed it is ready. Reason: an idle GPU; no outcome prompted it. B4 Math stays deferred.
- **It stops** when N2 goes to the Instruct session (the 08:00 IST relaunch on Dec 4, or as soon as that session confirms, whichever is first), finished or not.
- **Reporting:** if it finishes, the comparisons it affects are recomputed as this note says. **If it is stopped before the end, its partial continuations are not used:** base counts as not continued, its comparisons stay "unresolved" with their bounds, and it may resume later from its saved progress. Caps are still never mixed.
- **B4 Math (246 capped generations), added the same day (PI), before it is continued:** it may run as a filler on N6 after Mix, on the same terms. It stops when N6 goes to the Instruct session; if it has not finished, its partial continuations are not used and its comparisons stay "unresolved" with their bounds. This replaces "B4 Math stays deferred" above.
- **Update, same day (PI), before either unit started:** the Instruct session has confirmed it is ready for both lanes, so B4 base is removed from N2's queue. B4 Math stays queued on N6 only until the ~20:30 IST handover. Both stay deferred as in the twelfth note, and their comparisons are reported as "unresolved" with their bounds.

#### Second addendum to the twelfth note (Dec 3, 2026; PI): B4 base before B4 Math

- **Change:** B4 base (79 capped generations) now goes ahead of B4 Math. The PI arranges a lane with the Instruct session before Dec 9. B4 Math stays deferred.
- **Why, and what was known:** decided after a first complete pass of the F3 recomputation was read. Base is the only open unit behind four of the nine unresolved comparisons: P(extreme) IF − base, and the length ratios of Code, General and Mix against base. The other five also need Math, or only Math.
- **Design unchanged:** all 79 are continued under F3's rule. The reporting terms of the first addendum apply: the comparisons are recomputed only if the unit finishes; partial continuations are not used; caps are never mixed.

### Thirteenth note to amendment 18 (Dec 2, 2026): F5 implementation, written before it runs

F5 is amendment 13's protocol, run by M6's own code for inputs, models, positions, layers and activations (`exp/jobs/F5_cka.py`). Implementation details that the F5 text leaves open:

- **Arithmetic:** the CKA and its bootstrap are computed in torch float64 on the GPU instead of numpy float64 on the CPU (the submitted run spent about 2.7 of its 2.8 hours there). Same formula, same random draws in the same order.
- **Added pair difference, (DPO↔RLVR) − (SFT↔DPO) of the A − D gaps:** both pairs use the **same** resampled prompts in every resample (1,000 resamples, generator `default_rng(20261024)` started afresh for each position and layer). It stays exploratory.
- **Verdict per position:** amendment 13's condition is applied at layers 15, 19, 23 and 29 together, separately for the last prompt token and for the 64 think positions.
- **Stored intervals:** the written shard is read back, and the job fails if any A − D interval is missing.

### Fourteenth note to amendment 18 (Dec 2, 2026): F2 analysis choices, written before any F2 outcome is read

F2's statistics are registered (amendment 18, F2). This note fixes what that text leaves open. When it was written, the RLVR layer-19 unit had finished and the DPO layer-19 unit was running; no outcome of either had been read, only progress counts, timings and the routing check. Implementation: `exp/analysis/f2_summary.py`.

- **Per-item values:** the mean over the 5 seeds with a defined value. A generation that never closes its think block has no readout, and one without a valid answer has no sampled extremity. Items with no defined value in either arm of a contrast are left out, and n is reported.
- **Length of an unfinished generation:** its token count as it stands, a lower bound. Cap hits (32,768), unfinished generations (65,536) and unclosed think blocks are reported per condition.
- **Answers are re-parsed** from the stored text with the trailing end-of-text token removed, as in the submitted M5 summary (disclosure ledger); the job's own `status` and `answer` columns are not used.
- **Extremity:** P(1) + P(5) from the readout is the measure used for the paper claims; the sampled extreme share is reported beside it (amendment 5).
- **A/D length ratio at α = 1:** the submitted definition and bootstrap (A and D items resampled independently), on per-item means. A result needs the CI to exclude 1 in the registered direction. The same ratio is listed for each random direction.
- **Answer change under ablation:** per item, the share of differing answers over all pairs (ablation seed i, baseline seed j ≠ i); seed-to-seed, over all baseline pairs i < j. A and D items together decide, as submitted. Three outcomes:
  - *met*: the ablation rate's CI is below 10% and its difference from the seed-to-seed rate is not above 0 (CI not entirely above 0);
  - *not met*: the rate's CI is above 10%, or the difference's CI is above 0;
  - *unresolved*: otherwise.
- **Claims (layer 19), under the CI rule:**
  - Section 4, "rules out the ablation removing the whole RLVR−DPO difference": holds only if the lower limit of ablation's Δ P(extreme) is above −0.181 (the submitted B1 readout gap). F2's own baseline gap is reported beside it.
  - App. D.5, "raises extremity in both directions": each direction is a result only if its CI is above 0.
  - Figure 3 and Section 4, "without reducing extremity": contradicted only if ablation's Δ P(extreme) has its CI below 0 **and** the specificity difference (real − mean of the 5 random ablations) has its CI below 0. If Δ's CI includes 0, the wording is "no evidence of a reduction", with the largest reduction not ruled out.
- **Layers 15 and 23** get the same tables; the claims are decided at layer 19 only, as registered. No correction for multiple comparisons (exploratory).

#### Addendum to the fourteenth note (Dec 2, 2026; PI), written before any F2 outcome is read

The PI approved the fourteenth note with one change, to the Section 4 claim ("rules out the ablation removing the whole RLVR−DPO difference"). It replaces that bullet's comparator.

- **Primary comparator:** F2's own layer-19-unit RLVR − DPO baseline readout gap (same items, sampling and readout as the ablation). The claim holds if the lower limit of ablation's Δ P(extreme) is above minus that gap's estimate.
- **Beside it:** the same rule with the submitted B1 gap (−0.181).
- **If the two verdicts differ,** both are reported and the PI is told.
- **Implementation details:**
  - if the CI of F2's own gap reaches 0 or below, there is no established gap to remove, and the primary verdict is "no gap to remove" rather than holds or does not hold;
  - the rule uses the gap's point estimate, as the submitted sentence does. The paired difference ablated RLVR − DPO baseline, with its CI, is reported beside it because it also carries the gap's own uncertainty; it decides nothing.

### Fifteenth note to amendment 18 (Dec 3, 2026): alpha = 2 random-direction controls are not continued past 32,768 (PI)

Written and committed **before the change is applied and before any F2 outcome is read**. It departs from F2's registered cap rule (32,768 new tokens, then every cap-hit continued to 65,536).

- **Known when this was written:** cap counts only, for the two layer-19 units. RLVR: 1 of 7,350 generations hit the cap. DPO: 117 of 7,350, of which **113 are alpha = 2 random-direction controls** (`dpo_plus_rand{0-4}_2.0`: 49 A, 64 D) and 4 are other conditions (offset 0.5: 1 A; offset 1.0: 1 D; offset 2.0: 1 D; random 1 at alpha 1: 1 D). No length, readout, answer or contrast of F2 has been read.
- **Why:** cost and no return. DPO layer 19's continuations run at about 7 per 42 minutes, so about 11 more hours for this unit alone, and 7 of the 7 generations continued so far were still unfinished at 65,536.
- **Rule:** generations of the alpha = 2 random-direction steering controls are **not continued** in any F2 unit, at any layer, for any checkpoint. (The registered design has these controls on DPO only; the rule is written for all units.) Every other condition is continued as registered.
- **Status:** a capped generation that is not continued counts as **unfinished**, with its 32,768 tokens as they stand. Continuations of these controls already complete when the change is applied (7 in all conditions together when this was written; the final count is reported) keep their 65,536 data and are also unfinished if they did not end.
- **Reporting:** the cap rate and the unfinished count of **every** condition.
- **Alpha = 2 specificity (DPO +offset at alpha = 2 against the five random directions) gets bounds,** for each outcome: every unfinished generation in either arm of the contrast is set to its extremes, all towards the lowest and all towards the highest specificity.
  - Think length, if the think block is not closed: from its length as it stands to 65,536. If it is closed, its length is fixed.
  - Readout P(1) + P(5), if the think block is not closed, and the sampled extreme share, if there is no valid answer because the generation is unfinished: 0 or 1.
  - The bounds run from the lowest lower CI limit to the highest upper CI limit over the two extremes. Both estimates are reported too.
  - **If the bounds span 0, the Table 8 alpha = 2 row reads "unresolved (bounds [...])" for that outcome, not a direction.**
- **Not affected:** the three paper claims, the two registered primaries and every alpha <= 1, ablation and patching contrast.
- **Implementation:** the job configuration and its hash are unchanged, so the saved generations stay valid; each shard's metadata records the rule and the number of generations not continued.

### Sixteenth note to amendment 18 (Dec 3, 2026): DPO patching at layers 4 and 11 in the F2 setup (PI)

Written and committed **before the two units are coded or run**. F2 registered patching at layers 15, 19 and 23 only. Section 4 ("Present Before Reasoning") also rests on layers 4 and 11, so these are added (PI, Dec 3).

- **Known when this was written:**
  - F2's layer-15, 19 and 23 patching effects against the DPO baseline have been read. Layer 15: A +116 [+79, +155] tokens, D +59 [+16, +107], P(extreme) +0.020 [−0.022, +0.062]. The A − D difference defined below has not been computed at any F2 layer.
  - The submitted M5 and its two reproduction runs (24 A and 25 D items, one seed, 3,000-token cap) include layers 4 and 11, and those results have been read (`results/eacl_revision_1/F2/m5repro.md`, `m5repro_v1_no_topk.md`). A tokens, submitted / run 1 without top-k / run 2 with top-k 50: layer 4 +353 / +297 / +347; layer 11 +313 / +120 / +229.
  - So the rule below is fixed before the layer 4 and 11 runs, but not blind to the earlier runs, nor to the layer-15 A effect.
- **Design:** two conditions, DPO patched with RLVR's prompt residuals (prompt positions only) at layer 4 and at layer 11. Everything else is F2's: the same 98 items (48 A, 50 D), 5 seeds, request seeds, sampling 0.6 / 0.95 with no top-k, 32,768 new tokens with every cap-hit continued to 65,536, the vLLM eager routed hook and the readout. 980 generations. The baseline is F2's DPO baseline (in the layer-19 unit), as for layers 15 and 23.
- **Rule, applied to each of layers 4, 11 and 15 separately:**
  - **"lengthens self-report reasoning"** is kept for a layer only if the CI of Δ A tokens (patched − baseline, per item) is above 0;
  - **"more than commonsense"** is kept for a layer only if the CI of Δ A tokens − Δ D tokens is above 0;
  - **P(extreme)** (readout) is reported with its CI either way; it decides nothing.
  - A CI that includes 0 is "no evidence", with the largest effect not ruled out.
- **Statistics:** per-item means over the 5 seeds; percentile bootstrap, 10,000 resamples. For Δ A − Δ D, A and D items are resampled independently (as in F2's length ratio), and the difference is in tokens because the paper's sentence is. Layers 19 and 23 get the same table for context; the sentence does not rest on them. No correction for multiple comparisons (exploratory).
- **Sampling differs from the submitted run:** the submitted M5 used top-k 50 and F2 uses none, so a smaller effect at layer 15 (or 4 or 11) may be partly sampling, not an error in the submitted run. The items, seeds and cap differ too. The summary says so.
- **Lane and order:** N2, after B6 calibration DPO finishes (not interrupted) and before Mix.
- **Implementation:** two extra units, `dpo_L4` and `dpo_L11`, in `exp/jobs/F2_interventions.py`. The configurations and hashes of the six finished units do not change. The engine and the routed hook are the ones F2 used, so the routing check is not repeated; the job still fails if any prompt is not fully patched. Analysis: `exp/analysis/f2_patching.py`.

### Seventeenth note to amendment 18 (Dec 3, 2026): F3 step 3, details of the recomputation

Written and committed **before any statistic is recomputed on the finished continuations**. It changes no registered rule; it fixes what F3's steps 3 and 4 and the seventh, eleventh and twelfth notes leave open.

- **Known when this was written:**
  - the submitted results of every job;
  - the bookkeeping of all 14 finished F3 units (how many generations ended, how many are unfinished at 65,536, re-tokenisation differences), but not their texts or answers;
  - from the bounds check (Dec 2), B4 recomputed with Code continued in full and 190 of General's 318 generations continued.
  - Not computed or read: B6 (iii), B6 (iv), B7, B3 or the frozen run on continued generations; B4 with General or Mix complete.
- **Stitching:** each continued generation replaces its original row. The row is scored again by the source job's own row-scoring code (parser, think length, hedge rate, grading), as ended if it ended, and as truncated at its own length if it is unfinished at 65,536. All other rows are untouched. Check: the same scoring code, applied to the stored original texts, must reproduce the stored columns of the arm, or the script stops.
- **Analysis code:** `b3_summary`, `b6_summary`, `b7_summary` and the frozen `analyze.py`, `compare_sft_matched.py` and `exploratory_dithering.py` run unchanged on the stitched rows, with the same bootstrap labels. First they run on the original rows and must reproduce the submitted numbers.
- **B4** uses `b4_summary`'s functions, with the twelfth note's caps:
  - lengths involving base or Math: original caps on both sides, as submitted (F4 for Mix), with the bounds for the five listed as unresolved;
  - General − Code and Mix − Code on A length: both continued. IF has no capped generation;
  - P(extreme): continued rows for Code, General and Mix, and base and Math as they stand. The four comparisons listed in the twelfth note are "unresolved" with bounds;
  - the bounds are computed again with Code, General and Mix complete, by the same code (`f3_bounds.py`), so only base and Math are open. The Dec 2 `bounds.md` stays as it is. The twelfth note's list of unresolved comparisons stays as written, even if a comparison on it can no longer change.
- **B6 (iii):** the verdict is the registered one, on the continued generations. Generations unfinished at 65,536 (RLVR 12, DPO 29) have no stated confidence and drop out, as the job's rule says. Also reported, not deciding: the same extremes as in the eleventh note for these 41.
- **Frozen run and matched-prompt SFT rerun (sensitivity analysis):** top-k 50 primary, no top-k beside it. DPO was not continued (0.5%). The matched rerun is compared with the continued RLVR arm of the same top-k version. M2's cross-scoring used the frozen RLVR traces and needs a GPU, so it is not recomputed; it is named as not covered.
- **Changed numbers (step 4):** a number with a submitted 95% CI is "changed" if its new estimate is outside that CI, or if its verdict changes. The verdict is the printed one where the job prints one, otherwise whether the CI of a difference is above 0, below 0 or includes 0. A number without a CI is tabulated old and new, and can only be marked through a verdict. Comparisons use the numbers as printed.
- **`retok_large`:** the only such generation is B4 Math D_009_o0 seed 4. Math is not continued, so no recomputed statistic contains a re-encoded outlier, and the with/without comparison is not needed. It applies if Math runs later.
- **Implementation:** `exp/analysis/f3_summary.py` → `results/eacl_revision_1/F3/scores.md`, `changed_numbers.md`, `bounds_final.{md,json}`.

### Eighteenth note to amendment 18 (Dec 4, 2026): F6 details

Written and committed **before any F6 interval, figure or BH value is computed**. It changes no registered rule. Known when written: every submitted result, and F2's, F3's and B5REF's summaries, so every plotted point value has been seen; the new intervals have not.

- **Reproduction check, done first.** Each rebuilt point must equal the number printed on the submitted figure, at its printed precision: Figure 2's eight bar labels; Figure 3b's 1175, 1382, 506, 523; Figure 3c's 0.37, 0.46, 0.50, 0.14. Figure 1 and Figure 3a print no values, so their points are checked against the committed B5 and M3 summaries. A mismatch stops the script.
- **Intervals:** each plotted value is a mean over units, with a percentile bootstrap over the same units (10,000, seed 20261024, per-label generator). Units: 48 A wordings and 100 D items (Figure 1); the PH units with all four cells, per component (Figure 2); the A wordings with a value in that tenth, per model (Figure 3a); the A items (Figure 3b, c).
- **Reading:** these intervals include differences between items, so overlapping intervals do not show that two models are alike. The paired differences already reported decide; the captions say so.
- **Figure 3a** keeps the submitted band (95% CI of the RLVR − DPO difference, drawn around RLVR) and adds an interval to every point of both lines.
- **Post-freeze versions:**
  - *Figure 1:* B5 and B5D had no capped generation above 1%, so F3 changed nothing. The post-freeze version adds one line, DPO on commonsense, from the B5-matched DPO reference (eighth note). The submitted figure has no such line.
  - *Figure 2:* PH had no capped generation and F3 did not touch it, so the post-freeze figure is the submitted data. One file is made, and the summary says so.
  - *Figure 3a:* M3 is unchanged. *Figure 3b, c:* F2 at layer 19, 48 A items, mean over 5 seeds per item. Bars: RLVR, RLVR with the backtracking direction ablated, RLVR with a random direction ablated (per item, the mean over the 5 random directions), DPO. "Seed 2" is dropped, because each bar now averages 5 seeds.
- **Benjamini–Hochberg:** computed from the same p-values as the Holm values, in exactly the same families (frozen family 1 per comparison and form; frozen family 2, the 8 traits, per comparison; B1 {H1, H2}), with a missing p set to 1 as the frozen code does. The recomputed Holm values must equal the committed ones. For the frozen run this is done on the submitted rows and, beside them, on the F3 rows (top-k 50). BH decides nothing.
- **B4 base, when it arrives,** enters no figure and no BH family. Its numbers go into the F3 summary (twelfth note), and the F6 summary is checked again then.
- **Implementation:** `exp/analysis/f6_figures.py` and `exp/analysis/f6_bh.py` → `results/eacl_revision_1/figures/` (PDF, PNG and the plotted values as CSV) and `results/eacl_revision_1/F6/summary.md`. No paper file is touched.

### Nineteenth note to amendment 18 (Dec 4, 2026): M2 cross-scoring on the continued RLVR traces (PI)

Written and committed **before the job is coded or run**. The seventeenth note named M2 as not covered by F3, because it needs a GPU. The PI lets it ride along with B4 base on N2.

- **Known when this was written:** every submitted M2 number; which RLVR traces were cut off and how long their continuations are. No M2 quantity has been computed on a continued trace.
- **Traces:** the RLVR-written self-report (A) and commonsense (D) traces of the frozen run that were cut off at 4,000 tokens and continued in F3: 8 of the 13 (5 A, 3 D), all ended. The submitted M2 scored them but left them out of every test, because only valid answers count; now they can enter. The other five (B, C, E) enter no M2 statistic and are not scored. The continued texts of these 8 are the same with and without top-k 50, so one scoring covers both versions.
- **Not covered:** the cut-off SFT-written traces, which enter only descriptive rows. DPO was not continued (0.5%). Those rows stay as submitted.
- **Scoring:** exactly the submitted M2's (its own functions, bf16, the same token ids for every scorer): the three scorers RLVR, DPO and SFT; the wrap-up words (amendment 4) for RLVR and DPO; KL(RLVR || DPO) with the detail of Gate 1.
- **Check against the submitted scores:** a continued trace begins with the text the submitted M2 already scored. Over the sentence ends both share, the mean P(switch word) of each scorer must agree with the submitted row to within 0.002 per trace (the submitted RLVR − DPO effect on switch words is 0.031), and the mean KL to within 5%. The last 50 tokens before the old cut are left out, because the cut can change how the final text is split into tokens. If any trace fails, no number is used and the PI is told.
- **Statistics:** the 8 rows replace the submitted ones, the other 1,834 stay. The submitted summary code (`m2_summary`, `gate1_m2`, `gate1_b2`) runs unchanged on them, after first reproducing the committed M2 numbers on the submitted rows. Every registered M2 test (H1 to H5) and every exploratory row is tabulated old and new; "changed" is the seventeenth note's rule (new estimate outside the submitted CI, or a changed verdict).
- **Prefix handoff (PH)** used valid frozen traces as prefixes. It is not touched.
- **Lane and order:** N2, after B4 base, in the F3 queue.
- **Implementation:** `exp/jobs/F3M2_rescore.py`, `exp/launch/F3M2.sh`, `exp/analysis/f3_m2.py` → `results/eacl_revision_1/F3/m2_rescored.md`.

### Twentieth note to amendment 18 (Dec 4, 2026): B4 base is finished; how its comparisons are recomputed

Written and committed **before any text, answer or statistic of the continued base generations is read**. It applies the twelfth note and its second addendum and changes no registered rule.

- **Known when this was written:** the job's bookkeeping only. All 79 generations are finished as a unit; 73 are still unfinished at 65,536 tokens, 6 ended, and none is a re-tokenisation outlier. From the bounds check: 13 of the 79 are A and 66 are D. The earlier F3 results and bounds have been read.
- **Now resolved and reported on continued rows, in place of the bounds:** P(extreme) IF − base; the length ratios of Code, General and Mix against base. P(extreme) Code − base, General − base and Mix − base are recomputed the same way.
- **Length ratio of IF against base:** IF has no capped generation, so its lengths are the same under any cap, and it is compared with the continued base. (The seventeenth note's script had it at the original caps because base was not continued.)
- **Still unresolved, because they need Math:** P(extreme) Math − base, General − Math, Mix − Math; A length General − Math; the length ratio of Math against base. They keep the original caps on both sides for lengths, with bounds recomputed with only Math open.
- **Unfinished generations** stay in, scored as they stand, as in every other F3 arm. Their lengths are lower bounds, so a ratio against base that rests on them is reported with that caveat and with the number unfinished, per set.
- **Implementation:** `exp/analysis/f3_summary.py`, full rerun. Every number not involving base must come out as before.

#### Correction to the twentieth note (Dec 4, 2026, written after the results were read)

The note says "13 of the 79 are A and 66 are D", from the bounds check. That was wrong: the bounds check gives 13 A, and the other 66 were assumed to be D. The stored rows have 13 A, 33 D and 33 from the indeterminate item sets (25 `self_det`, 8 `other_indet`), which enter none of these comparisons. Nothing in the rules or the code depended on the number.

### Twenty-first note to amendment 18 (Dec 4, 2026; PI): B4 Math is scheduled

Written **before any Math generation is continued**.

- **Known when this was written:** every F3 result so far, including base continued, and the bounds of the five comparisons Math still holds open. From the stored original Math texts: 98 A, 35 D and 113 indeterminate generations are capped, and 245 of the 246 already end in repeated text at 16,000 tokens (rough check: fewer than 150 distinct words in the last 4,000 characters).
- **Decision (PI):** all 246 are continued under F3's rule, on whichever lane the Instruct session frees first after its queues finish (about Dec 6), after a handover line. This replaces the earlier terms for Math in the twelfth note's addenda.
- **Stop:** if the unit is unfinished at Dec 9, it stops. Its partial continuations are not used, and the five comparisons stay "unresolved" with the bounds in `bounds_final.md`.
- **If it finishes:** the five comparisons (P(extreme) Math − base, General − Math, Mix − Math; A length General − Math; the length ratio of Math against base) and A length Mix − Math are recomputed on continued rows on both sides, by `f3_summary.py`, as in the twentieth note. Unfinished generations are scored as they stand.
- **`retok_large`:** D_009_o0 seed 4 (re-encoded 1,066 tokens shorter) is in this unit. Every statistic that uses Math's D lengths is also computed without that one generation (the item then averages its other seeds). The version with it is reported first; a verdict that differs between the two is flagged.

### Twenty-second note to amendment 18 (Dec 5, 2026; PI): B4 Math split across N2 and N6

Written before any Math generation is continued.

- **Change (PI):** both lanes came to this session (handover lines on `eacl_revision_1_instruct`: N6 at 09:15 IST, N2 at 17:06 IST). The PI asked for B4 Math to be split across both lanes instead of running on one.
- **How it is split:** two parts, `B4:rl_zero_math.p1of2` on N2 and `B4:rl_zero_math.p2of2` on N6 (`exp/jobs/F3_continue.py`, `PARTS`). Part 1 has the 1st, 3rd, 5th, … capped generations in the stored source order, and part 2 has the rest: 123 each. The order is fixed by the stored shard, so the split doesn't depend on any outcome. Alternating positions spreads A, D and indeterminate items over both parts.
- **What does not change:** each request keeps its own seed (1,000,000 + seed, then 2,000,000 + seed), sampling, stop strings and caps. So the split changes no request; it changes only which GPU runs it, and which other requests share its batch, as a relaunch already does. Each part writes its own shard, and the analysis joins the two before computing anything. It uses Math only when **both** parts are finished.
- **Stop:** unchanged from the twenty-first note. If either part is unfinished at Dec 9, both stop. No partial continuation is used, and the five comparisons stay "unresolved" with the bounds in `bounds_final.md`.
- **`retok_large`:** D_009_o0 seed 4 is in one of the parts. The with/without rule of the twenty-first note applies to the joined data.
