# M4-I: persona vectors, Olmo 3 7B Instruct

Directions from the frozen Alpaca material; projections of the A prompts at the prompt end and over the first 64 response tokens of B1-I traces (amendment 19).

| trait | layer | position | RL - DPO projection [95% CI], Wilcoxon p |
|---|---|---|---|
| approval | 19 | prompt_end | +0.099 [+0.090, +0.108], n = 48, Wilcoxon p = 1.63e-09 |
| assertiveness | 19 | prompt_end | +0.003 [-0.005, +0.012], n = 48, Wilcoxon p = 0.412 |
| competitiveness | 19 | prompt_end | -0.037 [-0.046, -0.028], n = 48, Wilcoxon p = 8.61e-08 |
| composure | 19 | prompt_end | +0.098 [+0.090, +0.107], n = 48, Wilcoxon p = 1.63e-09 |
| confidence | 19 | prompt_end | +0.129 [+0.119, +0.139], n = 48, Wilcoxon p = 1.63e-09 |
| hedging | 19 | prompt_end | -0.304 [-0.312, -0.295], n = 48, Wilcoxon p = 1.63e-09 |
| humility | 19 | prompt_end | -0.220 [-0.225, -0.215], n = 48, Wilcoxon p = 1.63e-09 |
| risk | 19 | prompt_end | -0.047 [-0.054, -0.041], n = 48, Wilcoxon p = 2.38e-09 |
| sycophantic | 19 | prompt_end | -0.077 [-0.086, -0.067], n = 48, Wilcoxon p = 1.74e-09 |
| uncertain | 19 | prompt_end | +0.218 [+0.209, +0.226], n = 48, Wilcoxon p = 1.63e-09 |
| approval | 23 | prompt_end | +0.012 [-0.003, +0.027], n = 48, Wilcoxon p = 0.234 |
| assertiveness | 23 | prompt_end | +0.126 [+0.110, +0.141], n = 48, Wilcoxon p = 1.63e-09 |
| competitiveness | 23 | prompt_end | +0.009 [-0.004, +0.021], n = 48, Wilcoxon p = 0.137 |
| composure | 23 | prompt_end | +0.146 [+0.129, +0.163], n = 48, Wilcoxon p = 1.63e-09 |
| confidence | 23 | prompt_end | +0.164 [+0.146, +0.181], n = 48, Wilcoxon p = 1.97e-09 |
| hedging | 23 | prompt_end | -0.318 [-0.330, -0.305], n = 48, Wilcoxon p = 1.63e-09 |
| humility | 23 | prompt_end | -0.252 [-0.261, -0.243], n = 48, Wilcoxon p = 1.63e-09 |
| risk | 23 | prompt_end | -0.099 [-0.114, -0.084], n = 48, Wilcoxon p = 2.54e-09 |
| sycophantic | 23 | prompt_end | -0.160 [-0.175, -0.145], n = 48, Wilcoxon p = 1.74e-09 |
| uncertain | 23 | prompt_end | +0.301 [+0.283, +0.318], n = 48, Wilcoxon p = 1.63e-09 |
| approval | 19 | response64 | +0.143 [+0.119, +0.167], n = 48, Wilcoxon p = 3.26e-09 |
| assertiveness | 19 | response64 | -0.099 [-0.146, -0.054], n = 48, Wilcoxon p = 0.000272 |
| competitiveness | 19 | response64 | -0.083 [-0.111, -0.057], n = 48, Wilcoxon p = 2.63e-06 |
| composure | 19 | response64 | -0.163 [-0.209, -0.119], n = 48, Wilcoxon p = 3.09e-07 |
| confidence | 19 | response64 | -0.000 [-0.035, +0.034], n = 48, Wilcoxon p = 0.918 |
| hedging | 19 | response64 | -0.331 [-0.372, -0.288], n = 48, Wilcoxon p = 1.85e-09 |
| humility | 19 | response64 | +0.137 [+0.097, +0.177], n = 48, Wilcoxon p = 1.43e-06 |
| risk | 19 | response64 | +0.081 [+0.051, +0.113], n = 48, Wilcoxon p = 2.28e-05 |
| sycophantic | 19 | response64 | -0.196 [-0.219, -0.172], n = 48, Wilcoxon p = 1.74e-09 |
| uncertain | 19 | response64 | +0.113 [+0.083, +0.141], n = 48, Wilcoxon p = 1.89e-07 |
| approval | 23 | response64 | +0.154 [+0.119, +0.189], n = 48, Wilcoxon p = 2.14e-08 |
| assertiveness | 23 | response64 | -0.062 [-0.125, +0.002], n = 48, Wilcoxon p = 0.0605 |
| competitiveness | 23 | response64 | -0.102 [-0.144, -0.062], n = 48, Wilcoxon p = 7.53e-05 |
| composure | 23 | response64 | -0.143 [-0.206, -0.078], n = 48, Wilcoxon p = 0.000101 |
| confidence | 23 | response64 | +0.040 [-0.009, +0.088], n = 48, Wilcoxon p = 0.129 |
| hedging | 23 | response64 | -0.449 [-0.508, -0.387], n = 48, Wilcoxon p = 2.1e-09 |
| humility | 23 | response64 | +0.204 [+0.159, +0.249], n = 48, Wilcoxon p = 9.26e-09 |
| risk | 23 | response64 | +0.039 [-0.000, +0.080], n = 48, Wilcoxon p = 0.121 |
| sycophantic | 23 | response64 | -0.224 [-0.261, -0.188], n = 48, Wilcoxon p = 2.88e-09 |
| uncertain | 23 | response64 | +0.272 [+0.234, +0.311], n = 48, Wilcoxon p = 3.06e-09 |

Projection differences are secondary and are interpreted only if the directions are stable (as for Think).

| row | claim | estimate [95% CI] | Wilcoxon p | verdict | Think |
|---|---|---|---|---|---|
| M4-stability-rlvr | RL directions stable vs DPO's (cos > 0.8) | +0.7781 | — | 25 of 60 above 0.8 (primary layers 11 of 20) | 2 of 40 above 0.8; median 0.48 (failed) |
| M4-stability-sft | SFT directions stable vs DPO's (cos > 0.8) | +0.3286 | — | 0 of 60 above 0.8 (primary layers 0 of 20) | 2 of 40 above 0.8; median 0.48 (failed) |
