# M6-I: linear CKA, Olmo 3 7B Instruct

| pair | position | layer | A - D [95% CI] |
|---|---|---|---|
| dpo-rlvr | pe | 4 | -0.0021 [-0.0031, -0.0005] |
| dpo-rlvr | pe | 11 | +0.0034 [-0.0005, +0.0051] |
| dpo-rlvr | pe | 15 | +0.0048 [+0.0008, +0.0055] |
| dpo-rlvr | pe | 19 | -0.0006 [-0.0030, +0.0010] |
| dpo-rlvr | pe | 23 | -0.0054 [-0.0078, -0.0022] |
| dpo-rlvr | pe | 29 | -0.0070 [-0.0088, -0.0034] |
| dpo-rlvr | th | 4 | -0.0000 [-0.0000, -0.0000] |
| dpo-rlvr | th | 11 | +0.0000 [-0.0001, +0.0000] |
| dpo-rlvr | th | 15 | -0.0000 [-0.0004, +0.0002] |
| dpo-rlvr | th | 19 | -0.0019 [-0.0032, -0.0008] |
| dpo-rlvr | th | 23 | -0.0039 [-0.0057, -0.0026] |
| dpo-rlvr | th | 29 | -0.0027 [-0.0047, -0.0013] |
| sft-dpo | pe | 4 | -0.0043 [-0.0071, +0.0006] |
| sft-dpo | pe | 11 | -0.0931 [-0.1095, -0.0459] |
| sft-dpo | pe | 15 | -0.0428 [-0.0587, -0.0090] |
| sft-dpo | pe | 19 | +0.0442 [+0.0004, +0.0527] |
| sft-dpo | pe | 23 | -0.0069 [-0.0441, +0.0136] |
| sft-dpo | pe | 29 | -0.0535 [-0.0808, -0.0208] |
| sft-dpo | th | 4 | -0.0000 [-0.0000, -0.0000] |
| sft-dpo | th | 11 | -0.0001 [-0.0003, -0.0001] |
| sft-dpo | th | 15 | +0.0007 [+0.0002, +0.0008] |
| sft-dpo | th | 19 | +0.0023 [+0.0012, +0.0025] |
| sft-dpo | th | 23 | +0.0029 [+0.0010, +0.0029] |
| sft-dpo | th | 29 | +0.0051 [+0.0018, +0.0049] |
| between | pe | 4 | +0.0022 [-0.0020, +0.0049] |
| between | pe | 11 | +0.0966 [+0.0490, +0.1101] |
| between | pe | 15 | +0.0476 [+0.0123, +0.0614] |
| between | pe | 19 | -0.0449 [-0.0575, +0.0009] |
| between | pe | 23 | +0.0015 [-0.0180, +0.0406] |
| between | pe | 29 | +0.0466 [+0.0159, +0.0718] |
| between | th | 4 | +0.0000 [-0.0000, +0.0000] |
| between | th | 11 | +0.0001 [+0.0001, +0.0003] |
| between | th | 15 | -0.0007 [-0.0009, -0.0003] |
| between | th | 19 | -0.0042 [-0.0051, -0.0026] |
| between | th | 23 | -0.0068 [-0.0072, -0.0047] |
| between | th | 29 | -0.0078 [-0.0078, -0.0048] |

- Share of the 64 response positions past DPO's natural end (note to amendment 19, item 8): 0.10202752976190477.

| row | claim | estimate [95% CI] | Wilcoxon p | verdict | Think |
|---|---|---|---|---|---|
| M6-gap | DPO<->RL A-D CKA gap < 0 at layers 15-29, SFT<->DPO none | DPO<->RL all CIs below 0 at layers >= 15: False; SFT<->DPO all include 0: False | — | does not replicate | -0.022 vs -0.021 point estimates (CIs lost): not supported |
