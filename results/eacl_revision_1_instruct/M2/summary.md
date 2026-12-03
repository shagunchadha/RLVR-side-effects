# M2-I: cross-scoring, Olmo 3 7B Instruct

From the M2-I progress files (`progress/eacl_revision_1_instruct/M2/`). On Instruct the close quantity is P(the answer line starts) at pre-answer sentence ends (amendment 19, 2a and section 4); the trace sets are B1-I (A) and the RL / DPO D runs. Valid traces; units and statistics as Think's M2 (`m2_summary`).

| row | claim | estimate [95% CI] | Wilcoxon p | verdict | Think |
|---|---|---|---|---|---|
| M2-H1 | RL less likely than DPO to start the answer line at A sentence ends (RL's traces) | +0.0856 [+0.07292, +0.09934] | 1.63e-09 | opposite |  |
| M2-H3 | RL puts more mass on switch tokens at A sentence ends (RL's traces) | -0.0012 [-0.001968, -0.0005829] | 9.39e-06 | opposite |  |
| M2-H2 | the stopping deficit is larger on A than D | +0.05277 [+0.03776, +0.06832] | — | opposite |  |
| M2-H4 | per-token KL(RL || DPO) larger on A than D (RL's traces; exploratory) | +0.04396 [+0.03924, +0.04867] | — | replicates |  |

- Valid RL traces with no pre-answer sentence end (answer first; kept, note to amendment 19 item 6): 0.
- Think: M2-H1 negligible result (-8.4e-5), M2-H2 no result, M2-H3 +0.031 [+0.027, +0.035].
