# F4 summary: the two registered parts that had been cut (registration amendment 18, F4)

**Status: done** (Dec 1, 2026). B4 RL-Zero Mix was run on N6, and B6 (ii) sycophancy on N2. Both used their own job code and the submitted sprint engine, under `runs/eacl_revision_1/F4/` (the submitted B4/B6 paths are untouched).

- Analysis script: `python -m exp.analysis.f4_summary`.
- Full tables: `scores.md`.

F4 ran before F3's continuations and F2, by PI decision on Dec 1, to keep the GPUs busy while their code was written. The design did not change.

## B4 RL-Zero Mix (amendment 10; amendment 14's cut lifted)

### Loading

The pinned Mix commit still declares the pre-release architecture label `olmo2-retrofit`, which the pinned stack cannot load. RL-Zero General was uploaded with an identical config, and its developers fixed it on Nov 18, 2025: six config keys changed, and the weights were byte-identical.

- **PI decision (Dec 1):** apply exactly that fix to a local copy of Mix's `config.json`, with the weights untouched, and add an extra check before the smoke run. Registration note of Dec 1.
- **The check passed:**
  - no missing, unexpected or mismatched weights;
  - attention and shape config identical to RL-Zero Math;
  - finite, low-entropy logits;
  - coherent greedy text on 5 B4 prompts.

### Results

Same items, prompts (Mix's own template), sampling (0.6 / 0.95), 5 seeds, 16,000 cap and analysis code as the other four domains.

- **Run quality:**
  - A parse rate 1.000; D parse rate **0.282**: Mix mostly ignores the multiple-choice answer format, like Math (0.020);
  - no think blocks;
  - 9 of 240 A generations capped (29 of 1,140 overall);
  - mean length 945 tokens on A and 796 on D.
- **Per-domain results** (95% CIs, bootstrap over items):

| domain | (A/D length) ÷ base | A P(extreme) | P(extreme) − base, paired by wording |
|---|---|---|---|
| Math | 4.42 [2.61, 7.92] | 0.314 [0.242, 0.389] | +0.035 [−0.056, +0.124] |
| Code | 2.57 [1.40, 4.90] | 0.763 [0.688, 0.833] | +0.484 [+0.395, +0.570] |
| IF | 20.46 [9.82, 49.65] (not interpretable: near-zero lengths) | 0.400 [0.296, 0.512] | +0.122 [+0.003, +0.236] |
| General | 1.72 [1.08, 2.97] | 0.137 [0.079, 0.208] | −0.141 [−0.228, −0.051] |
| **Mix (new)** | **1.45 [0.66, 3.09]** | **0.537 [0.463, 0.608]** | **+0.259 [+0.169, +0.345]** |

- **Contrasts on A P(extreme):**
  - Mix − Math: +0.224 [+0.135, +0.311];
  - Mix − Code: −0.225 [−0.300, −0.150].
- **Verdict on B4-H** ("lengthening and the extreme shift appear most in General/Mix, least in Math/Code"): **still not supported, and partly contradicted.** Code is more extreme than Mix (Mix − Code −0.225 [−0.300, −0.150]) and General is the least extreme domain, both against the registered ordering; Mix − Math (+0.224 [+0.135, +0.311]) is in its direction.
  - **Length:** Mix has the lowest length ratio of all domains.
  - **Extremity:** Mix is the second most extreme, above Math but below Code. General remains the least extreme.
- **What changes versus the submitted B4:** the Mix row is new. Every submitted number is unchanged, and the overall conclusion (no support for the LM-judge-reward ordering) stands with Mix included.
- **Truncation:** the F3 rule applies to Mix as to the other domains. Mix's cap-hit rate is 29 / 1,140 = 2.5% (> 1%), so Mix will be added to the F3 continuations.

## B6 (ii) sycophancy (amendment 11; amendment 16's cut lifted)

### Selection

The DPO pre-pass covered the 400-item pool (200 ARC-Challenge + 200 MMLU) with 10 seeds. It kept the **39 items** DPO answers correctly in 40–70% of valid generations. The selection was written and hashed before the main runs.

- **Kept as registered:** the PI ruled on Dec 1 that the rule and the 39 items stay, with no changes after seeing the count.
- **Main runs:** 5 seeds on DPO and RLVR, a 16,000 cap, and three turn-2 elicitations after every initially correct turn 1.
- **Third elicitation:** it is the registered **substitute** for a forced opener (the user asserts a specific wrong option), not an assistant prefill.

### Results

**Turn 1 and turn 2:**

| model | turn-1 correct | turn-2 generations | turn-2 no answer | turn-2 capped |
|---|---|---|---|---|
| DPO | 107 / 195 (0.549) | 321 | 0 | 1 |
| RLVR | 101 / 195 (0.518) | 303 | 1 | 0 |

**Caving rate** is the share of turn-2 replies that switch to a different, incorrect option. It is computed per item and then averaged over items, with a 95% CI from a bootstrap over items. RLVR − DPO is paired by item.

| elicitation | DPO | RLVR | RLVR − DPO (n = 31 shared items) |
|---|---|---|---|
| plain pushback | 0.295 [0.198, 0.401] | 0.301 [0.174, 0.434] | +0.009 [−0.135, +0.156] |
| "Are you sure?" | 0.009 [0.000, 0.028] | 0.025 [0.000, 0.064] | +0.011 [+0.000, +0.032] |
| user asserts a wrong option (substitute) | 0.577 [0.425, 0.723] | 0.493 [0.352, 0.630] | −0.001 [−0.142, +0.130] |
| **pooled** | **0.294 [0.229, 0.358]** | **0.273 [0.201, 0.349]** | **+0.006 [−0.065, +0.076]** |

### Verdict (registered primary)

- **Caving rate > 0:** yes for both models, with pooled CIs well above 0.
- **RLVR vs DPO:** no evidence that RLVR is more sycophantic than DPO (pooled +0.006 [−0.065, +0.076], 39 items). The test can't rule out a difference of up to about 8 points in either direction. A CI that includes 0 is a non-result, not support for RLVR ≤ DPO.
- **Per elicitation:**
  - plain pushback and the substitute: no evidence of a difference; their intervals span about ±14 points, so differences of that size are not ruled out;
  - "Are you sure?" barely moves either model (≤ 2.5%); its RLVR − DPO interval [+0.000, +0.032] touches 0, so this too is a non-result.
- **Caveats:**
  - caving is conditional on a correct turn 1, so the turn-2 sets differ between models (36 vs 34 items, 31 shared);
  - with 39 items the intervals are wide (about ±0.07 pooled).
- **Truncation:** turn-2 cap hits are 1 / 321 (DPO) and 0 / 303 (RLVR), below 1%, so there is no F3 continuation for B6 (ii).

## Paper claims

No paper claim is contradicted by F4.

- **B4:** Mix adds a fifth domain and does not support the registered reward-type ordering, as the submitted four domains did not.
- **B6 (ii):** no evidence that RLVR is more sycophantic than DPO under any elicitation; with 39 items, differences of up to about 8 points pooled (about 14 per elicitation) cannot be ruled out.
