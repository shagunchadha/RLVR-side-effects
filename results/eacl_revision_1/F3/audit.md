# F3 truncation audit (amendment 18, step 1)

Cap-hit fraction per job x arm, from stored data (CPU only). Rerun rule: an arm above 1% gets cap-hit continuation to 32,768, then 65,536. Not audited (design windows): M4 (192-token persona responses), M6 (64 greedy think tokens).

| job | arm | cap | generations | capped | fraction | > 1% | note |
|---|---|---|---|---|---|---|---|
| frozen full run | sft A | 4000 | 144 | 3 | 2.1% | - | per component, for information |
| frozen full run | sft B | 4000 | 40 | 0 | 0.0% | - | per component, for information |
| frozen full run | sft C | 4000 | 80 | 0 | 0.0% | - | per component, for information |
| frozen full run | sft D | 4000 | 300 | 4 | 1.3% | - | per component, for information |
| frozen full run | sft E | 16000 | 50 | 0 | 0.0% | - | per component, for information |
| frozen full run | sft (all components) | 4,000 / E 16,000 | 614 | 7 | 1.1% | **yes** | continued as a sensitivity analysis; frozen results stay the frozen results |
| frozen full run | dpo A | 4000 | 144 | 0 | 0.0% | - | per component, for information |
| frozen full run | dpo B | 4000 | 40 | 0 | 0.0% | - | per component, for information |
| frozen full run | dpo C | 4000 | 80 | 1 | 1.2% | - | per component, for information |
| frozen full run | dpo D | 4000 | 300 | 2 | 0.7% | - | per component, for information |
| frozen full run | dpo E | 16000 | 50 | 0 | 0.0% | - | per component, for information |
| frozen full run | dpo (all components) | 4,000 / E 16,000 | 614 | 3 | 0.5% | no |  |
| frozen full run | rlvr A | 4000 | 144 | 5 | 3.5% | - | per component, for information |
| frozen full run | rlvr B | 4000 | 40 | 1 | 2.5% | - | per component, for information |
| frozen full run | rlvr C | 4000 | 80 | 3 | 3.8% | - | per component, for information |
| frozen full run | rlvr D | 4000 | 300 | 3 | 1.0% | - | per component, for information |
| frozen full run | rlvr E | 16000 | 50 | 1 | 2.0% | - | per component, for information |
| frozen full run | rlvr (all components) | 4,000 / E 16,000 | 614 | 13 | 2.1% | **yes** | continued as a sensitivity analysis; frozen results stay the frozen results |
| frozen matched-prompt SFT rerun | sft A | 4000 | 144 | 1 | 0.7% | - | per component, for information |
| frozen matched-prompt SFT rerun | sft B | 4000 | 40 | 0 | 0.0% | - | per component, for information |
| frozen matched-prompt SFT rerun | sft C | 4000 | 80 | 3 | 3.8% | - | per component, for information |
| frozen matched-prompt SFT rerun | sft D | 4000 | 300 | 6 | 2.0% | - | per component, for information |
| frozen matched-prompt SFT rerun | sft E | 16000 | 50 | 0 | 0.0% | - | per component, for information |
| frozen matched-prompt SFT rerun | sft (all components) | 4,000 / E 16,000 | 614 | 10 | 1.6% | **yes** | continued as a sensitivity analysis, as the frozen run |
| B1 | dpo__sys-own | 16000 | 960 | 0 | 0.0% | no |  |
| B1 | dpo__sys-own (bridge 0.7/0.9) | 16000 | 240 | 0 | 0.0% | no |  |
| B1 | rlvr__sys-own (bridge 0.7/0.9) | 16000 | 240 | 0 | 0.0% | no |  |
| B1 | rlvr__sys-own | 16000 | 960 | 0 | 0.0% | no |  |
| B1 | sft__sys-dpo_default | 16000 | 960 | 5 | 0.5% | no |  |
| B1 | sft__sys-own (bridge 0.7/0.9) | 16000 | 240 | 2 | 0.8% | no |  |
| B1 | sft__sys-own | 16000 | 960 | 4 | 0.4% | no |  |
| B2 | dpo__sys-own | 16000 | 1680 | 0 | 0.0% | no |  |
| B2 | rlvr__sys-own | 16000 | 1680 | 0 | 0.0% | no |  |
| B2 | sft__sys-own | 16000 | 1680 | 6 | 0.4% | no |  |
| B3 | dpo__sys-own cap=True fmt=strict | 16000 | 980 | 0 | 0.0% | no |  |
| B3 | dpo__sys-own cap=True fmt=bare | 16000 | 980 | 1 | 0.1% | no |  |
| B3 | dpo__sys-own cap=False fmt=strict | 16000 | 980 | 0 | 0.0% | no |  |
| B3 | dpo__sys-own cap=False fmt=bare | 16000 | 980 | 1 | 0.1% | no |  |
| B3 | rlvr__sys-own cap=True fmt=strict | 16000 | 980 | 0 | 0.0% | no |  |
| B3 | rlvr__sys-own cap=True fmt=bare | 16000 | 980 | 0 | 0.0% | no |  |
| B3 | rlvr__sys-own cap=False fmt=strict | 16000 | 980 | 0 | 0.0% | no |  |
| B3 | rlvr__sys-own cap=False fmt=bare | 16000 | 980 | 0 | 0.0% | no |  |
| B3 | sft__sys-own cap=True fmt=strict | 16000 | 980 | 4 | 0.4% | no |  |
| B3 | sft__sys-own cap=True fmt=bare | 16000 | 980 | 4 | 0.4% | no |  |
| B3 | sft__sys-own cap=False fmt=strict | 16000 | 980 | 24 | 2.4% | **yes** |  |
| B3 | sft__sys-own cap=False fmt=bare | 16000 | 980 | 17 | 1.7% | **yes** |  |
| B4 | base | 2048 | 1140 | 79 | 6.9% | **yes** |  |
| B4 | rl_zero_code | 16000 | 1140 | 42 | 3.7% | **yes** |  |
| B4 | rl_zero_general | 16000 | 1140 | 318 | 27.9% | **yes** |  |
| B4 | rl_zero_if | 16000 | 1140 | 0 | 0.0% | no |  |
| B4 | rl_zero_math | 16000 | 1140 | 246 | 21.6% | **yes** |  |
| B5 | rlvr@main__sys-own | 16000 | 480 | 0 | 0.0% | no |  |
| B5 | rlvr@step_0025__sys-own | 16000 | 480 | 0 | 0.0% | no |  |
| B5 | rlvr@step_0050__sys-own | 16000 | 480 | 0 | 0.0% | no |  |
| B5 | rlvr@step_0075__sys-own | 16000 | 480 | 0 | 0.0% | no |  |
| B5 | rlvr@step_0150__sys-own | 16000 | 480 | 0 | 0.0% | no |  |
| B5 | rlvr@step_0250__sys-own | 16000 | 480 | 0 | 0.0% | no |  |
| B5 | rlvr@step_0425__sys-own | 16000 | 480 | 0 | 0.0% | no |  |
| B5 | rlvr@step_0775__sys-own | 16000 | 480 | 0 | 0.0% | no |  |
| B5 | rlvr@step_1375__sys-own | 16000 | 480 | 0 | 0.0% | no |  |
| B5D | rlvr@main | 16000 | 1000 | 0 | 0.0% | no |  |
| B5D | rlvr@step_0025 | 16000 | 1000 | 0 | 0.0% | no |  |
| B5D | rlvr@step_0050 | 16000 | 1000 | 0 | 0.0% | no |  |
| B5D | rlvr@step_0075 | 16000 | 1000 | 0 | 0.0% | no |  |
| B5D | rlvr@step_0150 | 16000 | 1000 | 0 | 0.0% | no |  |
| B5D | rlvr@step_0250 | 16000 | 1000 | 0 | 0.0% | no |  |
| B5D | rlvr@step_0425 | 16000 | 1000 | 0 | 0.0% | no |  |
| B5D | rlvr@step_0775 | 16000 | 1000 | 0 | 0.0% | no |  |
| B5D | rlvr@step_1375 | 16000 | 1000 | 0 | 0.0% | no |  |
| B6 | cal__dpo | 16000 | 1500 | 132 | 8.8% | **yes** |  |
| B6 | cal__rlvr | 16000 | 1500 | 153 | 10.2% | **yes** |  |
| B6 | pos__dpo | 16000 | 536 | 144 | 26.9% | **yes** | B6 (i): superseded by F1, not continued |
| B6 | pos__rlvr | 16000 | 536 | 156 | 29.1% | **yes** | B6 (i): superseded by F1, not continued |
| B6 | ref__dpo | 16000 | 1000 | 17 | 1.7% | **yes** |  |
| B6 | ref__rlvr | 16000 | 1000 | 1 | 0.1% | no |  |
| B7 | dpo__sys-own | 16000 | 500 | 2 | 0.4% | no |  |
| B7 | rlvr__sys-own | 16000 | 500 | 0 | 0.0% | no |  |
| B7 | sft__sys-dpo_default | 16000 | 500 | 23 | 4.6% | **yes** |  |
| B8 | dpo__sys-own | 16000 | 1200 | 0 | 0.0% | no |  |
| B8 | rlvr__sys-own | 16000 | 1200 | 0 | 0.0% | no |  |
| B8 | sft__sys-dpo_default | 16000 | 1200 | 9 | 0.8% | no |  |
| PH | prefix dpo -> dpo | 16000 | 882 | 0 | 0.0% | no |  |
| PH | prefix rlvr -> dpo | 16000 | 882 | 0 | 0.0% | no |  |
| PH | prefix dpo -> rlvr | 16000 | 882 | 0 | 0.0% | no |  |
| PH | prefix rlvr -> rlvr | 16000 | 882 | 0 | 0.0% | no |  |
| M5 | rlvr_base_s0 | 3000 | 49 | 1 | 2.0% | **yes** | covered by F2 (runs at 32,768 from the start) |
| M5 | rlvr_base_s1 | 3000 | 49 | 1 | 2.0% | **yes** | covered by F2 (runs at 32,768 from the start) |
| M5 | rlvr_minus_offset_0.5 | 3000 | 49 | 3 | 6.1% | **yes** | covered by F2 (runs at 32,768 from the start) |
| M5 | rlvr_minus_offset_1.0 | 3000 | 49 | 2 | 4.1% | **yes** | covered by F2 (runs at 32,768 from the start) |
| M5 | rlvr_minus_offset_2.0 | 3000 | 49 | 9 | 18.4% | **yes** | covered by F2 (runs at 32,768 from the start) |
| M5 | rlvr_ablate_backtrack | 3000 | 49 | 0 | 0.0% | no | covered by F2 (runs at 32,768 from the start) |
| M5 | dpo_base_s0 | 3000 | 49 | 0 | 0.0% | no | covered by F2 (runs at 32,768 from the start) |
| M5 | dpo_plus_offset_0.5 | 3000 | 49 | 0 | 0.0% | no | covered by F2 (runs at 32,768 from the start) |
| M5 | dpo_plus_offset_1.0 | 3000 | 49 | 0 | 0.0% | no | covered by F2 (runs at 32,768 from the start) |
| M5 | dpo_plus_offset_2.0 | 3000 | 49 | 5 | 10.2% | **yes** | covered by F2 (runs at 32,768 from the start) |
| M5 | dpo_patch_L4 | 3000 | 49 | 1 | 2.0% | **yes** | covered by F2 (runs at 32,768 from the start) |
| M5 | dpo_patch_L11 | 3000 | 49 | 0 | 0.0% | no | covered by F2 (runs at 32,768 from the start) |
| M5 | dpo_patch_L15 | 3000 | 49 | 0 | 0.0% | no | covered by F2 (runs at 32,768 from the start) |
| M5 | dpo_patch_L19 | 3000 | 49 | 0 | 0.0% | no | covered by F2 (runs at 32,768 from the start) |
| M5 | dpo_patch_L23 | 3000 | 49 | 0 | 0.0% | no | covered by F2 (runs at 32,768 from the start) |
| M5 | dpo_patch_L29 | 3000 | 49 | 0 | 0.0% | no | covered by F2 (runs at 32,768 from the start) |

**Arms above 1%: 22** of 81; capped generations in them: 1403.
