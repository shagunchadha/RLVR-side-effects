# F1 loop check (for the F3 early-stop question)

Looping = the last 2048 generated tokens at the 32K cap are an exact repeat of a block of period <= 512 tokens (stage-1 token ids). Escape = ended on its own in stage 2, or closed </think> after the cap, or the score changed between 32K and 65K (maths: math-verify; IF: prompt-level loose).

| capped at 32K | n | ended on its own | newly closed </think> | score changed | any escape |
|---|---|---|---|---|---|
| looping | 212 | 19 | 11 | 5 | 21 |
| not looping | 577 | 517 | 473 | 94 | 520 |

Sensitivity (looping under other definitions):

| definition | n looping | any escape |
|---|---|---|
| period_w1024 | 218 | 21 |
| period_w4096 | 204 | 19 |
| period_p1024 | 223 | 21 |

| unit | capped | looping | looping escaped | not looping | not looping escaped |
|---|---|---|---|---|---|
| aime2024 dpo | 128 | 4 | 1 | 124 | 123 |
| aime2024 rlvr | 105 | 8 | 1 | 97 | 95 |
| aime2024 sft | 42 | 13 | 1 | 29 | 23 |
| aime2025 dpo | 118 | 1 | 0 | 117 | 116 |
| aime2025 rlvr | 113 | 3 | 0 | 110 | 107 |
| aime2025 sft | 52 | 12 | 1 | 40 | 37 |
| ifbench dpo | 15 | 11 | 4 | 4 | 0 |
| ifbench rlvr | 30 | 19 | 4 | 11 | 1 |
| ifbench sft | 57 | 47 | 3 | 10 | 0 |
| ifeval dpo | 9 | 7 | 1 | 2 | 0 |
| ifeval rlvr | 27 | 19 | 3 | 8 | 1 |
| ifeval sft | 73 | 65 | 2 | 8 | 0 |
| math500 dpo | 8 | 0 | 0 | 8 | 8 |
| math500 rlvr | 6 | 0 | 0 | 6 | 6 |
| math500 sft | 6 | 3 | 0 | 3 | 3 |

Looping generations that escaped:

- aime2024 dpo aime2024-80 seed 19: period 19, ended True, newly closed True, score 0.0 -> 1.0
- aime2024 rlvr aime2024-80 seed 3: period 7, ended True, newly closed False, score 0.0 -> 0.0
- aime2024 sft aime2024-64 seed 22: period 6, ended True, newly closed True, score 0.0 -> 1.0
- aime2025 sft aime2025-119 seed 11: period 43, ended True, newly closed False, score 0.0 -> 0.0
- ifbench dpo ifbench-58 seed 0: period 229, ended True, newly closed True, score 0.0 -> 1.0
- ifbench dpo ifbench-172 seed 0: period 3, ended True, newly closed True, score 0.0 -> 0.0
- ifbench dpo ifbench-200 seed 0: period 1, ended True, newly closed False, score 0.0 -> 0.0
- ifbench dpo ifbench-207 seed 1: period 6, ended True, newly closed False, score 0.0 -> 0.0
- ifbench rlvr ifbench-158 seed 1: period 7, ended True, newly closed True, score 0.0 -> 0.0
- ifbench rlvr ifbench-191 seed 0: period 36, ended True, newly closed True, score 0.0 -> 0.0
- ifbench rlvr ifbench-249 seed 1: period 27, ended False, newly closed True, score 0.0 -> 0.0
- ifbench rlvr ifbench-272 seed 0: period 1, ended False, newly closed True, score 0.0 -> 0.0
- ifbench sft ifbench-30 seed 1: period 19, ended True, newly closed False, score 0.0 -> 0.0
- ifbench sft ifbench-51 seed 1: period 24, ended True, newly closed False, score 0.0 -> 0.0
- ifbench sft ifbench-262 seed 1: period 2, ended True, newly closed True, score 0.0 -> 0.0
- ifeval dpo ifeval-3608 seed 0: period 3, ended True, newly closed False, score 1.0 -> 0.0
- ifeval rlvr ifeval-19 seed 0: period 3, ended True, newly closed True, score 0.0 -> 0.0
- ifeval rlvr ifeval-2265 seed 0: period 381, ended True, newly closed True, score 0.0 -> 1.0
- ifeval rlvr ifeval-3326 seed 1: period 19, ended True, newly closed False, score 0.0 -> 0.0
- ifeval sft ifeval-1259 seed 2: period 17, ended True, newly closed False, score 0.0 -> 0.0
- ifeval sft ifeval-2309 seed 2: period 11, ended True, newly closed False, score 0.0 -> 0.0
