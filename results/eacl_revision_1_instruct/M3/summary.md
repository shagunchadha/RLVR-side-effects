# M3b-I: prompt-end probes, Olmo 3 7B Instruct

Probe accuracy (5-fold CV grouped by wording) at the last prompt token, predicting each valid B1-I trace's sampled answer; majority-class baseline in brackets.

| checkpoint | L4 | L11 | L15 | L19 | L23 | L29 |
|---|---|---|---|---|---|---|
| SFT | 0.352 (0.481) | 0.455 (0.481) | 0.546 (0.481) | 0.557 (0.481) | 0.561 (0.481) | 0.539 (0.481) |
| DPO | 0.303 (0.494) | 0.431 (0.494) | 0.583 (0.494) | 0.594 (0.494) | 0.610 (0.494) | 0.579 (0.494) |
| RL | 0.365 (0.485) | 0.500 (0.485) | 0.627 (0.485) | 0.622 (0.485) | 0.602 (0.485) | 0.623 (0.485) |

| row | claim | estimate [95% CI] | Wilcoxon p | verdict | Think |
|---|---|---|---|---|---|
| M3b-probe | RL's answer is readable from the prompt end above baseline, DPO's is not | probe accuracy against the majority baseline per layer (table above) | — | descriptive: above baseline at RL layers [11, 15, 19, 23, 29], DPO layers [15, 19, 23, 29] | RL 0.39 vs 0.19 baseline; DPO not above |
