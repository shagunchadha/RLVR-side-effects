# B3-I: reasoning cap x answer format, Olmo 3 7B Instruct

Lengths are pre-answer tokens; the justification is counted on the full response (note to amendment 19, Dec 1, item 1); validity = the answer parses (2a).

| row | claim | estimate [95% CI] | Wilcoxon p | verdict | Think |
|---|---|---|---|---|---|
| B3-H1-sft-A | the cap barely shortens the response (SFT, A) | +0.5558 [+0.5031, +0.6107] | — | does not replicate | failed: ratios 0.63-0.81 |
| B3-H1-sft-D | the cap barely shortens the response (SFT, D) | +0.7167 [+0.6476, +0.7868] | — | does not replicate | failed: ratios 0.63-0.81 |
| B3-H1-dpo-A | the cap barely shortens the response (DPO, A) | +0.5179 [+0.482, +0.5539] | — | does not replicate | failed: ratios 0.63-0.81 |
| B3-H1-dpo-D | the cap barely shortens the response (DPO, D) | +0.9181 [+0.8183, +1.014] | — | does not replicate | failed: ratios 0.63-0.81 |
| B3-H1-rlvr-A | the cap barely shortens the response (RL, A) | +0.356 [+0.3167, +0.3954] | — | does not replicate | failed: ratios 0.63-0.81 |
| B3-H1-rlvr-D | the cap barely shortens the response (RL, D) | +0.8158 [+0.6852, +0.9243] | — | does not replicate | failed: ratios 0.63-0.81 |
| B3-H2 | the A-D excess survives without instructions (bare, no cap) | -94.84 [-120.7, -73.8] | — | opposite | +1149 [+942, +1353] tokens |
| B3-H3 | RL writes fewer justification sentences (strict, cap, A) | -0.6021 [-0.7188, -0.4874] | 8.42e-09 | replicates | -0.94 [-1.03, -0.85] |
