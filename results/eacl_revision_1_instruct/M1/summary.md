# M1-I: weight-difference spectra, Olmo 3 7B Instruct

From `results/eacl_revision_1_instruct/M1/` (written by `--ladder instruct --job M1 --assemble`). Lineage caveat (amendment 19, 1a): RL's DPO parent rests on the Hub tag only.

| row | claim | estimate [95% CI] | Wilcoxon p | verdict | Think |
|---|---|---|---|---|---|
| M1-H1 | RL update smaller than DPO's (share of 2-D tensors with ratio < 1) | +0.1239 | — | opposite | failed (opposite): 0 of 226, median ratio 2.03 |
| M1-H2 | the two updates are not orthogonal (share above the random baseline) | +1 | — | replicates | 226 of 226 above the baseline (result) |
