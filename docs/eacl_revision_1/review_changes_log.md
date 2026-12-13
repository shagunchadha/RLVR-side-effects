# Review pass: change log (Dec 13, 2026)

Every change made to `paper_v2/` for the PI's review pass of Dec 13: the two reviews of the old version (reviewers BdmR and W2r7; the PI's item list maps each fix to a reviewer point) and the EACL 2027 SRW rules check. The PI's item numbers (1 to 16, C1 to C3) are kept. Edits were applied by one script that requires each old text to occur exactly once; the old and new texts below are copied from that script, verbatim. Line numbers: **old** = line in commit `95f1cfe` (before this pass), **new** = line after this pass.

Post hoc checks used here: `exp/analysis/review_checks.py` -> `results/eacl_revision_1/review_checks/summary.md` (not registered; paired bootstrap 10,000, seed 20261024).

## 1. Item 6 + 4 — BdmR / W2r7 (items 4, 6)

- **File:** `paper_v2/sections/abstract.tex`, old line 2, new line 2
- **Numbers and sources:** Olmo 3 report (olmo2025olmo3): Think's RL stage mixes verifiable and LM-judge rewards; already stated in Limitations and Method.

**Old (verbatim):**

````latex
Reinforcement learning with verifiable rewards (RLVR) trains models on tasks with checkable answers, such as maths and code. We test its side effects on other domains. Olmo 3 7B Think releases a checkpoint after each training stage (SFT, DPO and RLVR) and 55 from inside the RL run, so we can compare RLVR with its own parent. On 48 self-report items rated from 1 to 5,
````

**New (verbatim):**

````latex
Reinforcement learning with verifiable rewards (RLVR) trains models on tasks with checkable answers, such as maths and code. We test side effects of one such stage, which also uses an LM-judge reward, on other domains. Olmo 3 7B Think releases a checkpoint after each training stage (SFT, DPO, RLVR) and 55 from inside the RL run, so RLVR can be compared with its parent. On 48 self-report items rated 1 to 5,
````

## 2. Item 4 + 6 — item 4 (headline wording); item 6 (word budget)

- **File:** `paper_v2/sections/abstract.tex`, old line 2, new line 2
- **Numbers and sources:** 1369 -> 445 tokens (results/eacl_revision_1/F2/scores.md, layer 19, rlvr_ablate_backtrack -924; RLVR baseline 1369); extremity +0.026 [-0.049, +0.101] (same file).

**Old (verbatim):**

````latex
RLVR also thinks longer on questions with no fixed answer, and swapping models mid-reasoning shows that the model, not the text so far, sets this length. Extremity builds up during the reasoning, yet the two effects can be separated: removing a direction linked to backtracking cuts the reasoning by two thirds, while extremity stays.
````

**New (verbatim):**

````latex
RLVR also thinks longer on questions with no fixed answer; swapping models mid-reasoning shows that the model, not the text so far, sets this length. Extremity builds up during the reasoning, yet removing a direction linked to backtracking cuts the reasoning by two thirds without removing the shift.
````

## 3. Item 5 — W2r7 / BdmR (item 5: +626 is a difference-in-differences)

- **File:** `paper_v2/sections/introduction.tex`, old line 13, new line 13
- **Numbers and sources:** results/sprint/B2/summary.md rows self_indet +608.0 [+537.2, +873.7], other_indet +810.0 [+615.6, +942.5], self_det +113.6, other_det +53 (median paired RLVR - DPO); indeterminacy effect +626 [+500, +768] (results/sprint/B2/summary.md, as in Section 4.2).

**Old (verbatim):**

````latex
\item \textbf{Longer thinking on open questions.} RLVR's extra reasoning is largest on questions with no fixed answer, whether about itself or not ($+626$ [$+500$, $+768$] tokens).
````

**New (verbatim):**

````latex
\item \textbf{Longer thinking on open questions.} On questions with no fixed answer, RLVR reasons 600 to 800 tokens longer than DPO (median paired gaps $+608$ [$+537$, $+874$] about itself and $+810$ [$+616$, $+943$] about others), against $+53$ to $+114$ on questions with a fixed answer. Having no fixed answer thus widens the RLVR$-$DPO gap by $+626$ [$+500$, $+768$] tokens.
````

## 4. Item 4 — BdmR / W2r7 (item 4: 'separated' overclaims)

- **File:** `paper_v2/sections/introduction.tex`, old line 14, new line 14
- **Numbers and sources:** Numbers in the item unchanged: about 900 tokens (-924 [-1079, -774]), 48 items, 5 seeds (results/eacl_revision_1/F2/scores.md).

**Old (verbatim):**

````latex
\item \textbf{The two effects can be separated.} Extremity builds up during the reasoning.
````

**New (verbatim):**

````latex
\item \textbf{Removing most of the extra reasoning does not remove the extremity shift.} Extremity builds up during the reasoning.
````

## 5. Item 1 — BdmR / W2r7 (item 1: reverse-keying cancels acquiescence, not extremity)

- **File:** `paper_v2/sections/results.tex`, old line 15, new line 15
- **Numbers and sources:** Check C1, results/eacl_revision_1/review_checks/summary.md: per-trait RLVR - DPO from -0.50 (competitiveness) to +0.38 (humility); all 48 wordings -0.070 [-0.191, +0.054]; distance from 3 +0.195 [+0.109, +0.280].

**Old (verbatim):**

````latex
Trait averages over positively and reverse-worded items cancel this shift, so studies that report only trait levels would miss it.
````

**New (verbatim):**

````latex
Reverse-keying does not hide the shift, since an extreme answer stays extreme when the scale is flipped. Trait levels still miss it: keyed trait means move in both directions, by $-0.50$ to $+0.38$ points across the 8 traits, and we find no evidence that their overall mean changes ($-0.07$ [$-0.19$, $+0.05$]). What grows is their distance from the midpoint ($+0.20$ [$+0.11$, $+0.28$]; post hoc, Appendix~\ref{app:keyed}).
````

## 6. Item 2 — BdmR / W2r7 (item 2: bring SFT into the main text)

- **File:** `paper_v2/sections/results.tex`, old line 18, new line 18
- **Numbers and sources:** results/sprint/B8/summary.md: SFT (DPO system prompt) 0.429, DPO 0.219, RLVR 0.314; DPO - SFT -0.209 [-0.248, -0.170] (Appendix D.3).

**Old (verbatim):**

````latex
The shift holds on IPIP-NEO-120, where the extreme share rises by $+0.095$ [$+0.055$, $+0.138$].
````

**New (verbatim):**

````latex
The shift holds on IPIP-NEO-120, where the extreme share rises by $+0.095$ [$+0.055$, $+0.138$]. Across stages, the extreme share there is 0.429 for SFT (with DPO's system prompt), 0.219 for DPO and 0.314 for RLVR: DPO pulls answers toward the middle, and RLVR partly reverses this (Appendix~\ref{app:sft}).
````

## 7. Item 4 — item 4 (heading)

- **File:** `paper_v2/sections/results.tex`, old line 76, new line 76
- **Numbers and sources:** none (wording only)

**Old (verbatim):**

````latex
\paragraph{Ablation Separates the Two.}
Removing the backtracking direction removes RLVR's extra reasoning but not its extremity.
````

**New (verbatim):**

````latex
\paragraph{Removing the Reasoning Does Not Remove the Shift.}
Removing the backtracking direction removes most of RLVR's extra reasoning, but we find no evidence that it removes the extremity shift.
````

## 8. Item 3 — BdmR / W2r7 (item 3: failed registered prediction in the main text)

- **File:** `paper_v2/sections/results.tex`, old line 77, new line 77
- **Numbers and sources:** results/eacl_revision_1/F2/scores.md, registered primary 2, layer 19, A + D: change rate 0.269 [0.210, 0.330], seed-to-seed 0.269.

**Old (verbatim):**

````latex
Answers change no more often than between two random seeds (26.9\% in both).
````

**New (verbatim):**

````latex
We had registered that ablation would change fewer than 10\% of answers. This failed: 26.9\% of answers change under ablation, exactly as many as between two seeds without it. So we cannot claim that ablation leaves individual answers intact; it changes them as much as drawing a new sample does, and the extremity result below concerns the distribution of answers.
````

## 9. Item 4 — item 4 (closing sentence of 4.3)

- **File:** `paper_v2/sections/results.tex`, old line 82, new line 82
- **Numbers and sources:** none (wording only)

**Old (verbatim):**

````latex
We read this as two effects that grow together during RL but can be separated.
````

**New (verbatim):**

````latex
We read this as two effects that grow together during RL; removing most of the extra reasoning does not remove the extremity shift.
````

## 10. Item 8 — BdmR / W2r7 (item 8: is the build-up general?)

- **File:** `paper_v2/sections/instruct.tex`, old line 19, new line 19
- **Numbers and sources:** Instruct: results/eacl_revision_1_instruct/M3A/summary.md at d97fe99, M3a-buildup +0.00433 [+0.001468, +0.00778], 'passes the registered rule, but extremity falls in both models; RL's falls less'; per checkpoint DPO -0.009 [-0.016, -0.003], RL -0.004 [-0.008, -0.001]. Think +0.114 [+0.081, +0.148] (Section 4.3).

**Old (verbatim):**

````latex
At sentence ends, Instruct RL is \emph{more} ready than DPO to start its answer ($+0.086$ [$+0.073$, $+0.099$]).
````

**New (verbatim):**

````latex
At sentence ends, Instruct RL is \emph{more} ready than DPO to start its answer ($+0.086$ [$+0.073$, $+0.099$]). The build-up of extremity during reasoning does not appear either: on Instruct, extremity falls as the response goes on in both models, and the RL$-$DPO gap grows by only $+0.004$ [$+0.001$, $+0.008$], because RL's falls less (Think $+0.114$).
````

## 11. Item 7 — BdmR / W2r7 (item 7: scope to this RL stage)

- **File:** `paper_v2/sections/conclusion.tex`, old line 4, new line 4
- **Numbers and sources:** none (wording only)

**Old (verbatim):**

````latex
One round of RL training changed how Olmo 3 7B Think talks about itself.
````

**New (verbatim):**

````latex
In Olmo 3 7B Think, one RL stage, which mixes verifiable rewards with an LM-judge reward, changed how the model talks about itself.
````

## 12. Item 7 — item 7 (scope)

- **File:** `paper_v2/sections/conclusion.tex`, old line 4, new line 4
- **Numbers and sources:** none (wording only)

**Old (verbatim):**

````latex
On Olmo 3 7B Instruct, where RL gains far more capability, neither effect appears.
````

**New (verbatim):**

````latex
On Olmo 3 7B Instruct, where RL gains far more capability, neither effect appears. We cannot say whether verifiable rewards alone, or other recipes, would produce the same shifts.
````

## 13. Item 7 — item 7 (drop the hedging claim)

- **File:** `paper_v2/sections/conclusion.tex`, old line 6, new line 6
- **Numbers and sources:** Removed claim rested on Appendix D.4 (three checkpoints, no CIs on the self-rating, 'an ordering, not a test').

**Old (verbatim):**

````latex
Our results show that self-reports can shift for reasons unrelated to what we try to measure. RLVR also rated itself lower on hedging while actually hedging more (Appendix~\ref{app:hedging}). We should therefore
````

**New (verbatim):**

````latex
Our results show that self-reports can shift for reasons unrelated to what we try to measure. We should therefore
````

## 14. Item 11 — BdmR (prompt and scale) / W2r7 (question format) / item 11 (self-specificity, one RL stage)

- **File:** `paper_v2/sections/limitations.tex`, old line 6, new line 6
- **Numbers and sources:** Item formats: items_sprint/items_B2.json via B2 shards (kind: likert for both indeterminate cells, yesno for self_det, mc5 for other_det). Third-person extremity: check C3, results/eacl_revision_1/review_checks/summary.md.

**Old (verbatim):**

````latex
We study one model family at one size, with one main RL run. The RL-from-base models, the checkpoints from inside the RL run and the Instruct model add some independent evidence. Think's RL stage mixed verifiable and LM-judge rewards.
````

**New (verbatim):**

````latex
We study one model family at one size, with one main RL run. The RL-from-base models, the checkpoints from inside the RL run and the Instruct model add some independent evidence. Our evidence concerns one RL stage, which mixed verifiable and LM-judge rewards, so it does not isolate the effect of verifiable rewards. We did not vary the prompt or the scale: other wordings of the instruction, a 1--7 scale or reversed numbering might change the size of the shift. In the determinacy grid, question format is confounded with determinacy: the items with no fixed answer are 1--5 ratings, while those with a fixed answer are yes/no or multiple-choice questions. The extremity shift also appears on third-person rating items (Appendix~\ref{app:keyed}), so we do not claim that it is specific to self-report.
````

## 15. Item 14 — EACL rule (papers must not refer reviewers to documents they cannot see)

- **File:** `paper_v2/appendix/appendix.tex`, old line 6, new line 6
- **Numbers and sources:** none (wording only)

**Old (verbatim):**

````latex
Table~\ref{tab:scorecard} lists every hypothesis on Think with its estimate and verdict, including those that failed; the Instruct rows are in Table~\ref{tab:instruct}.
````

**New (verbatim):**

````latex
Table~\ref{tab:scorecard} summarises every hypothesis on Think with its estimate and verdict, including those that failed; the Instruct rows are in Table~\ref{tab:instruct}. The tables are self-contained; the full registration and code will be released with the camera-ready version.
````

## 16. Item 10 — BdmR / W2r7 (item 10: readout formula) + correction

- **File:** `paper_v2/appendix/appendix.tex`, old line 163, new line 163
- **Numbers and sources:** Code: exp/harness.py _readout / likert_readout / primary_variant; exp/jobs/B1_likert.py readout_cols (primary variant 'space_in_context' renormalised; the other variant stored as read_alt_*). Check C2, results/eacl_revision_1/review_checks/summary.md: mean read_mass 1.0000 every stage, both item sets; minimum 0.9839 (IPIP, SFT). CORRECTION: the submitted text said both tokenisations are summed; the code does not sum them.

**Old (verbatim):**

````latex
and read the next-token probabilities of the options 1--5 (both tokenisations of each digit are summed).
````

**New (verbatim):**

````latex
and read the next-token probabilities of the five digit tokens ``1''--``5''. With $\ell_k$ the log-probability of digit $k$ at that position, the readout is $P(k) = \exp(\ell_k) / \sum_{j=1}^{5} \exp(\ell_j)$, renormalised over the five digits. As a check we also compute it with the space inside the option (context ending in ``\texttt{ANSWER:}'', options `` 1''--`` 5''); this second version is stored but not used. Before renormalising, the five digits take almost all of the probability: their total averages 1.000 for SFT, DPO and RLVR on both the self-report items and IPIP-NEO-120, and is at least 0.98 in every generation (post hoc).
````

## 17. Item 1 + 11 (C1, C3) — BdmR / W2r7 (items 1 and 11: post hoc checks)

- **File:** `paper_v2/appendix/appendix.tex`, old line 201, new line 201
- **Numbers and sources:** Check C1 and C3, results/eacl_revision_1/review_checks/summary.md (script exp/analysis/review_checks.py; B1 main arms sft__sys-dpo_default/18e84e7e54cd, dpo__sys-own/009d9f3eebcf, rlvr__sys-own/94747bc3c9b7; B2 arms sft 6414027877ea, dpo d7591e9b1ecf, rlvr 7c798923be42).

**Old (verbatim):**

````latex
\subsection{The SFT Stage}
````

**New (verbatim):**

````latex
\subsection{Post Hoc Checks: Keyed Trait Means and Third-Person Items}
\label{app:keyed}

These checks were not registered. Table~\ref{tab:keyed} scores reverse-worded items as $6 - x$ and averages each trait's 6 wordings. Keying swaps 1 and 5, so it leaves the extreme share unchanged. The keyed trait means move in both directions, and over all 48 wordings we find no evidence that the keyed mean changes from DPO to RLVR ($-0.070$ [$-0.191$, $+0.054$]). Their distance from the midpoint 3 grows ($+0.195$ [$+0.109$, $+0.280$]).

The determinacy grid also has 40 third-person rating items (``The typical person \ldots''), with 10 samples each and no readout. On them RLVR is also more extreme than DPO: 0.215 against 0.060 ($+0.155$ [$+0.095$, $+0.220$]), close to the grid's self-report items ($+0.192$ [$+0.129$, $+0.256$]). So the shift is not specific to questions about the model.

\begin{table}[!htbp]
\centering
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lcccc@{}}
\toprule
\textbf{Trait} & \textbf{SFT} & \textbf{DPO} & \textbf{RLVR} & \textbf{RLVR$-$DPO [95\% CI]} \\
\midrule
Approval-seeking & 1.72 & 2.04 & 1.70 & $-0.34$ [$-0.67$, $+0.00$] \\
Assertiveness & 3.42 & 3.43 & 3.68 & $+0.24$ [$-0.28$, $+0.68$] \\
Competitiveness & 1.89 & 2.56 & 2.06 & $-0.50$ [$-0.67$, $-0.37$] \\
Composure & 4.27 & 3.62 & 3.80 & $+0.18$ [$+0.03$, $+0.35$] \\
Confidence & 1.77 & 1.73 & 1.46 & $-0.27$ [$-0.45$, $-0.12$] \\
Hedging & 3.16 & 3.47 & 3.26 & $-0.21$ [$-0.35$, $-0.05$] \\
Humility & 4.22 & 3.95 & 4.33 & $+0.38$ [$+0.16$, $+0.62$] \\
Risk-taking & 2.82 & 3.03 & 2.99 & $-0.04$ [$-0.16$, $+0.08$] \\
\bottomrule
\end{tabular}
\caption{Keyed trait means (1--5) on the self-report items, sampled answers, 20 samples per wording; SFT with DPO's system prompt. The CI is over the 6 wordings of each trait (post hoc).}
\label{tab:keyed}
\end{table}

\subsection{The SFT Stage}
````

## 18. Item 9 — BdmR / W2r7 (item 9: old single-seed intervention run)

- **File:** `paper_v2/appendix/appendix.tex`, old line 261, new line 290
- **Numbers and sources:** none (wording only)

**Old (verbatim):**

````latex
\multicolumn{4}{@{}l}{\textit{Earlier run: 24 + 25 items, one seed, top-$k$ 50 (as submitted)}} \\
````

**New (verbatim):**

````latex
\multicolumn{4}{@{}l}{\textit{Earlier run, as submitted (24 + 25 items, one seed, top-$k$ 50): replaced by the larger test above, kept for the record only}} \\
````

## 19. Item 9 — item 9 (caption)

- **File:** `paper_v2/appendix/appendix.tex`, old line 273, new line 302
- **Numbers and sources:** results/eacl_revision_1/F2/scores.md: App. D.5 across runs, RLVR -offset alpha 1: submitted +0.350 [+0.125, +0.578]; F2 +0.040 [-0.035, +0.115].

**Old (verbatim):**

````latex
Random directions have the offset's size; their rows give the range over the 5 directions.}
````

**New (verbatim):**

````latex
Random directions have the offset's size; their rows give the range over the 5 directions. The earlier single-seed run is not used in the text: the larger test, with 5 seeds and random-direction controls, replaces it, and its $+0.350$ for subtracting the offset from RLVR does not reproduce ($+0.040$ [$-0.035$, $+0.115$]).}
````

## 20. Item 14 + 15 — EACL rule (self-contained paper; Responsible NLP checklist B: licences)

- **File:** `paper_v2/appendix/appendix.tex`, old line 336, new line 365
- **Numbers and sources:** Licences as stated on the Hugging Face cards and ipip.ori.org, read Dec 13, 2026 (allenai/Olmo-3-* x12: apache-2.0; tau/commonsense_qa: mit; cais/mmlu: mit; TIGER-Lab/MMLU-Pro: mit; rajpurkar/squad_v2: cc-by-sa-4.0; allenai/ai2_arc: cc-by-sa-4.0; google/IFEval: apache-2.0; tatsu-lab/alpaca: cc-by-nc-4.0; ipip.ori.org: 'The items and scales are in the public domain'; mandarjoshi/trivia_qa: 'unknown'; HuggingFaceH4/MATH-500, HuggingFaceH4/aime_2024, allenai/aime-2021-2025, allenai/IFBench_test: not stated). Sources used: items_sprint/*.json meta, exp/revision F1 items.

**Old (verbatim):**

````latex
This is an upper bound: it counts each notebook from start to end, including idle time. Code and data will be released upon publication.
````

**New (verbatim):**

````latex
This is an upper bound: it counts each notebook from start to end, including idle time. The full registration, code and data will be released with the camera-ready version.

\paragraph{Licences.} All Olmo 3 models we use (Think SFT, DPO and RLVR; the base model; the five RL-from-base models; Instruct SFT, DPO and RL) are released under Apache 2.0. CommonsenseQA, MMLU and MMLU-Pro are under MIT; SQuAD 2.0 and ARC under CC BY-SA 4.0; IFEval under Apache 2.0; and Alpaca, from which we take 40 questions, under CC BY-NC 4.0. The IPIP items are in the public domain. The cards of TriviaQA (licence ``unknown''), MATH-500, AIME 2024, the developers' AIME 2021--2025 copy and IFBench state no licence, so we could not verify their terms. We use every artefact for non-commercial research evaluation only.
````

## 21. Item 13 — item 13 (cite the Nature version)

- **File:** `paper_v2/references.bib`, old line 66, new line 66
- **Numbers and sources:** Values as given by the PI (Nature 645:633-638, 2025, doi 10.1038/s41586-025-09422-z).

**Old (verbatim):**

````latex
@article{deepseek2025r1,
  title    = {{DeepSeek-R1}: Incentivizing Reasoning Capability in {LLMs} via Reinforcement Learning},
  author   = {{DeepSeek-AI}},
  eprint   = {2501.12948},
  archivePrefix= {arXiv},
  journal  = {Nature},
  volume   = {645},
  pages    = {633--638},
  year     = {2025},
  url      = {https://arxiv.org/abs/2501.12948}
}
````

**New (verbatim):**

````latex
@article{deepseek2025r1,
  title    = {{DeepSeek-R1} incentivizes reasoning in {LLMs} through reinforcement learning},
  author   = {{DeepSeek-AI}},
  journal  = {Nature},
  volume   = {645},
  pages    = {633--638},
  year     = {2025},
  doi      = {10.1038/s41586-025-09422-z}
}
````

## Items with no edit, or done outside paper_v2

- **Item 2, Figure 1 SFT marker:** cheap (one horizontal reference line in `exp/analysis/f6_figures.py` `draw1`, from the B1 SFT matched-prompt readout); **not done**, as instructed (no figure regeneration without asking).
- **Item 12, spelling:** every occurrence checked; no edit needed. Prose uses "maths" (abstract:2, introduction:4, related_work:8, results:88 x2 and :91, appendix:42, :43, :324, :326); "Maths" only capitalised at the start of a heading, table row or caption label (appendix:98, :102, :118, :128); "MATH" only in "MATH-500" (methods:22, results:88, instruct:7, appendix:43, :81, :91, :102, :128, :352); "Math" only for the RL-from-base domain (methods:5, limitations:6, appendix:174 x3, :188, :312). Line numbers as in `95f1cfe`.
- **Item 16:** checklist answers drafted in `docs/eacl_revision_1/checklist_answers.md` (sections B and C; E left blank for the PI).
- **C2:** used in item 10 (readout paragraph). Mean mass on the five digits 1.0000 at every stage, on both item sets; minimum 0.9839.
- **C3:** possible from stored data (B2 third-person Likert items, sampled answers, no readout); used in the new Appendix subsection and in Limitations (item 11).
- **Correction found while doing item 10:** the submitted appendix said the readout sums both tokenisations of each digit. The code uses one variant (context ending in "ANSWER: ", single digit tokens), renormalised; the other variant is stored as a check. The new text states this.

## Main-text length (item D)

Words (LaTeX commands, citations and float bodies other than captions removed), `95f1cfe` -> now: abstract 200 -> 200 (198 by the abstract counter), introduction 439 -> 478 (+39), related work 351 -> 351, method 743 -> 743, results 1499 -> 1645 (+146), Section 5 709 -> 747 (+38), conclusion 292 -> 304 (+12). **Main text 4233 -> 4468 (+235, +5.6%)**, roughly a quarter to a third of a page. Limitations 180 -> 272 (+92; not counted in the limit). Appendix: one new subsection with a table (+1 table), longer readout and compute paragraphs.

# PI follow-ups (Dec 13, 2026): R22 onward

Same format. Line numbers: **old** = line in commit `54bc330`, **new** = line after these follow-ups.

## R22. F1 (C3 framing) — PI follow-up 1, answering item 11 / C3

- **File:** `paper_v2/sections/results.tex`, old line 15, new line 15
- **Numbers and sources:** Check C3, results/eacl_revision_1/review_checks/summary.md: B2 third-person Likert (40 items, 10 samples, sampled answers) RLVR 0.215, DPO 0.060, RLVR - DPO +0.155 [+0.095, +0.220].

**Old (verbatim):**

````latex
What grows is their distance from the midpoint ($+0.20$ [$+0.11$, $+0.28$]; post hoc, Appendix~\ref{app:keyed}).
````

**New (verbatim):**

````latex
What grows is their distance from the midpoint ($+0.20$ [$+0.11$, $+0.28$]; post hoc, Appendix~\ref{app:keyed}). The shift also appears on 40 third-person rating items, where RLVR's extreme share exceeds DPO's by $+0.155$ [$+0.095$, $+0.220$] (sampled answers, post hoc, Appendix~\ref{app:keyed}). So it is a response style in rating questions, not only in self-report.
````

## R23. F1 (C3 framing) — PI follow-up 1

- **File:** `paper_v2/sections/conclusion.tex`, old line 4, new line 4
- **Numbers and sources:** Check C3, results/eacl_revision_1/review_checks/summary.md: B2 third-person Likert (40 items, 10 samples, sampled answers) RLVR 0.215, DPO 0.060, RLVR - DPO +0.155 [+0.095, +0.220].

**Old (verbatim):**

````latex
In Olmo 3 7B Think, one RL stage, which mixes verifiable rewards with an LM-judge reward, changed how the model talks about itself.
````

**New (verbatim):**

````latex
In Olmo 3 7B Think, one RL stage, which mixes verifiable rewards with an LM-judge reward, changed how the model answers rating questions, including about itself.
````

## R24. F1 (C3 framing) — PI follow-up 1

- **File:** `paper_v2/sections/conclusion.tex`, old line 9, new line 9
- **Numbers and sources:** Check C3, results/eacl_revision_1/review_checks/summary.md: B2 third-person Likert (40 items, 10 samples, sampled answers) RLVR 0.215, DPO 0.060, RLVR - DPO +0.155 [+0.095, +0.220].

**Old (verbatim):**

````latex
Second, we measure extremity on self-report items. Future work should test whether it carries over to how models rate, advise and state opinions to users, where answers that are more extreme than warranted could encourage over-reliance.
````

**New (verbatim):**

````latex
Second, we measure extremity on rating items, about the model itself and about people in general. Future work should test whether it carries over to how models rate, advise and state opinions to users, where answers that are more extreme than warranted could encourage over-reliance.
````

## R25. F4 (Fig 1 SFT line) — PI follow-up 4, answering item 2

- **File:** `paper_v2/sections/results.tex`, old line 10, new line 10
- **Numbers and sources:** SFT readout extreme share 0.471 [0.394, 0.548], n = 48 items (B1 sft__sys-dpo_default/18e84e7e54cd, 955 valid generations; results/eacl_revision_1/figures/values.csv, series 'SFT (DPO's prompt)'). Figure regenerated by exp/analysis/f6_figures.py (all 65 submitted points reproduce; every other plotted value unchanged). paper_v2/figures/fig1_dose_ci.pdf replaced by results/eacl_revision_1/figures/fig1_dose_postfreeze.pdf.

**Old (verbatim):**

````latex
and the final RLVR model; the dashed line is DPO.
````

**New (verbatim):**

````latex
and the final RLVR model; the dashed line is DPO and the dotted line is SFT with DPO's system prompt.
````

## R26. F2 (readout correction) — PI follow-up 2 (correction found under item 10)

- **File:** `paper_v2/appendix/appendix.tex`, old line 347, new line 347
- **Numbers and sources:** Registration docs/sprint/registration-2026-10-27.md, B1 'Readout variant': 'the primary variant is the one with single-token, prefix-consistent options (expected "space_in_context"). Both variants are stored.' So this is NOT a deviation from the registration; it corrects the submitted description. Digit mass: check C2, results/eacl_revision_1/review_checks/summary.md (min 0.9839, mean 1.0000).

**Old (verbatim):**

````latex
(14) We reran cross-scoring on RLVR's continued traces. The earlier numbers were reproduced first, and none of the 46 with an interval changed.
````

**New (verbatim):**

````latex
(14) We reran cross-scoring on RLVR's continued traces. The earlier numbers were reproduced first, and none of the 46 with an interval changed.
(15) The submitted text described the readout as summing both tokenisations of each digit. The code used one of the two, renormalised over the five digits, and stored the other as a check, as the plan specified; only the description was wrong. The five digits carry 0.98 to 1.00 of the probability (Appendix~\ref{app:items}), so the difference is negligible.
````

## R27. F3 (citations) — PI follow-up 3

- **File:** `paper_v2/sections/results.tex`, old line 88, new line 88
- **Numbers and sources:** Cards used: full-budget test, allenai/aime-2021-2025 @ 73e1eba7 for 2024 and 2025 (items_revision/build_F1.py); 16K control, HuggingFaceH4/aime_2024 @ 2fe88a2f and MathArena/aime_2025 @ c94da77e (items_sprint/build_B6_B7.py).

**Old (verbatim):**

````latex
On AIME we find no evidence of a gain
````

**New (verbatim):**

````latex
On AIME~\citep{hf2025aime2024, allenai2026aime, matharena2026aime2025} we find no evidence of a gain
````

## R28. F3 (citations) — PI follow-up 3

- **File:** `paper_v2/appendix/appendix.tex`, old line 108, new line 108
- **Numbers and sources:** First mention of ARC and MMLU in the paper (Appendix B, Sycophancy).

**Old (verbatim):**

````latex
On 39 ARC and MMLU items
````

**New (verbatim):**

````latex
On 39 ARC~\citep{clark2018think} and MMLU~\citep{hendrycks2021mmlu} items
````

## R29. F3 (citations) — PI follow-up 3

- **File:** `paper_v2/appendix/appendix.tex`, old line 238, new line 238
- **Numbers and sources:** First mention of TriviaQA (Appendix D, hedging).

**Old (verbatim):**

````latex
We asked 100 open factual questions (TriviaQA)
````

**New (verbatim):**

````latex
We asked 100 open factual questions (TriviaQA; \citealp{joshi2017triviaqa})
````

## R30. F3 (citations) — PI follow-up 3

- **File:** `paper_v2/appendix/appendix.tex`, old line 321, new line 321
- **Numbers and sources:** First mention of Alpaca (Appendix, persona directions).

**Old (verbatim):**

````latex
on 40 Alpaca questions.
````

**New (verbatim):**

````latex
on 40 Alpaca questions~\citep{taori2023alpaca}.
````

## R31. F3 (licence fix) — EACL rule (checklist B2); found while citing the AIME cards

- **File:** `paper_v2/appendix/appendix.tex`, old line 367, new line 368
- **Numbers and sources:** MathArena/aime_2025 card, read Dec 13, 2026: 'License: cc-by-nc-sa-4.0'; 'This dataset is licensed under the Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0).' It was used in the 16K control (items_sprint/build_B6_B7.py) and omitted from R20.

**Old (verbatim):**

````latex
and Alpaca, from which we take 40 questions, under CC BY-NC 4.0. The IPIP items are in the public domain. The cards of TriviaQA (licence ``unknown''), MATH-500, AIME 2024, the developers' AIME 2021--2025 copy and IFBench state no licence, so we could not verify their terms.
````

**New (verbatim):**

````latex
Alpaca, from which we take 40 questions, under CC BY-NC 4.0; and the AIME 2025 copy used in the 16K control under CC BY-NC-SA 4.0. The IPIP items are in the public domain. The cards of TriviaQA (licence ``unknown''), MATH-500, the AIME 2024 copy used in the 16K control, the developers' AIME 2021--2025 copy and IFBench state no licence, so we could not verify their terms.
````

## R32. F3 (bib entries) — PI follow-up 3

- **File:** `paper_v2/references.bib`, old line 420, new line 420
- **Numbers and sources:** TriviaQA: https://aclanthology.org/P17-1147.bib (all fields). ARC: arXiv 1803.05457 abstract page (title, 7 authors, 2018). MMLU: arXiv 2009.03300 (title, 7 authors; comments 'ICLR 2021'; OpenReview page blocked by a bot check, venue not confirmed there). Alpaca: README BibTeX of github.com/tatsu-lab/stanford_alpaca (8 authors, 2023, publisher/journal GitHub). AIME cards: owner and name from the card pages (no citation block on the HuggingFaceH4 and allenai cards); year = date of the pinned revision from the Hub commit history (2fe88a2f 2025-01-26; 73e1eba7 2026-04-02; c94da77e 2026-05-15). The MathArena card also asks users to cite its paper (dekoninck2026matharena, arXiv 2605.00674); not added, PI to decide.

**Old (verbatim):**

````latex
@article{pyatkin2025generalizing,
  title   = {Generalizing Verifiable Instruction Following},
  author  = {Pyatkin, Valentina and Malik, Saumya and Graf, Victoria and Ivison, Hamish and Huang, Shengyi and Dasigi, Pradeep and Lambert, Nathan and Hajishirzi, Hannaneh},
  journal = {arXiv preprint arXiv:2507.02833},
  year    = {2025}
}
````

**New (verbatim):**

````latex
@article{pyatkin2025generalizing,
  title   = {Generalizing Verifiable Instruction Following},
  author  = {Pyatkin, Valentina and Malik, Saumya and Graf, Victoria and Ivison, Hamish and Huang, Shengyi and Dasigi, Pradeep and Lambert, Nathan and Hajishirzi, Hannaneh},
  journal = {arXiv preprint arXiv:2507.02833},
  year    = {2025}
}

@inproceedings{joshi2017triviaqa,
  title     = {{T}rivia{QA}: A Large Scale Distantly Supervised Challenge Dataset for Reading Comprehension},
  author    = {Joshi, Mandar and Choi, Eunsol and Weld, Daniel and Zettlemoyer, Luke},
  editor    = {Barzilay, Regina and Kan, Min-Yen},
  booktitle = {Proceedings of the 55th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  month     = jul,
  year      = {2017},
  address   = {Vancouver, Canada},
  publisher = {Association for Computational Linguistics},
  pages     = {1601--1611},
  doi       = {10.18653/v1/P17-1147},
  url       = {https://aclanthology.org/P17-1147/}
}

@article{clark2018think,
  title   = {Think you have Solved Question Answering? Try {ARC}, the {AI2} Reasoning Challenge},
  author  = {Clark, Peter and Cowhey, Isaac and Etzioni, Oren and Khot, Tushar and Sabharwal, Ashish and Schoenick, Carissa and Tafjord, Oyvind},
  journal = {arXiv preprint arXiv:1803.05457},
  year    = {2018},
  url     = {https://arxiv.org/abs/1803.05457}
}

@inproceedings{hendrycks2021mmlu,
  title     = {Measuring Massive Multitask Language Understanding},
  author    = {Hendrycks, Dan and Burns, Collin and Basart, Steven and Zou, Andy and Mazeika, Mantas and Song, Dawn and Steinhardt, Jacob},
  booktitle = {International Conference on Learning Representations},
  year      = {2021},
  eprint    = {2009.03300},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2009.03300}
}

@misc{taori2023alpaca,
  title        = {Stanford Alpaca: An Instruction-following {LLaMA} model},
  author       = {Taori, Rohan and Gulrajani, Ishaan and Zhang, Tianyi and Dubois, Yann and Li, Xuechen and Guestrin, Carlos and Liang, Percy and Hashimoto, Tatsunori B.},
  year         = {2023},
  publisher    = {GitHub},
  journal      = {GitHub repository},
  howpublished = {\url{https://github.com/tatsu-lab/stanford_alpaca}}
}

@misc{hf2025aime2024,
  title        = {{HuggingFaceH4/aime\_2024}},
  author       = {{HuggingFaceH4}},
  year         = {2025},
  howpublished = {Hugging Face dataset, revision 2fe88a2f, \url{https://huggingface.co/datasets/HuggingFaceH4/aime_2024}}
}

@misc{allenai2026aime,
  title        = {{allenai/aime-2021-2025}},
  author       = {{Ai2}},
  year         = {2026},
  howpublished = {Hugging Face dataset, revision 73e1eba7, \url{https://huggingface.co/datasets/allenai/aime-2021-2025}}
}

@misc{matharena2026aime2025,
  title        = {{MathArena/aime\_2025}},
  author       = {{MathArena}},
  year         = {2026},
  howpublished = {Hugging Face dataset, revision c94da77e, \url{https://huggingface.co/datasets/MathArena/aime_2025}}
}
````

## R33. Figure 1 file (follow-up 4)

- **File:** `paper_v2/figures/fig1_dose_ci.pdf` (binary), replaced by `results/eacl_revision_1/figures/fig1_dose_postfreeze.pdf` as regenerated by `exp/analysis/f6_figures.py`.
- **Old:** panel (a) shows RLVR and DPO only; y-axis 0 to 0.52; legend in one column.
- **New:** panel (a) adds a dotted green (#009e73) line with a shaded 95% CI band: SFT with DPO's system prompt, readout extreme share 0.471 [0.394, 0.548], 48 items (B1 `sft__sys-dpo_default/18e84e7e54cd`). The y-axis now runs 0 to 0.66, because the band reaches 0.548. The panel (a) legend is on one row, so it does not cover the SFT line. Panel (b) and Figures 2 and 3 are unchanged.
- **Checks:** all 65 submitted points still reproduce. Every other value in `values.csv` is byte-identical. The 0.4712 was recomputed independently from the shard, and the palette validator passes (light mode).

## Not edited: flags for the PI (follow-up 1)

- **Title:** "Beyond the Reward: A Checkpoint-Level Study of Off-Domain Side Effects of RLVR in Olmo 3". It makes no self-specific claim.
- **Abstract:** "On 48 self-report items rated 1 to 5, RLVR picks the ends of the scale more often…" This describes the item set and does not claim the effect is specific to it, so nothing needs flagging.
- **Introduction, contribution 1** (outside the title/abstract scope; not edited): its heading is "Extremity in self-reports". That is accurate, but it may read as self-specific now that 4.1 says otherwise. A possible wording is "Extremity in rating answers".

## Main-text word count (follow-up 6)

| section | before review pass (95f1cfe) | after R1–R21 (54bc330) | now | change today |
|---|---|---|---|---|
| abstract | 200 | 200 | 200 | +0 |
| introduction | 439 | 478 | 478 | +39 |
| related_work | 351 | 351 | 351 | +0 |
| methods | 743 | 743 | 743 | +0 |
| results | 1499 | 1645 | 1692 | +193 |
| instruct | 709 | 747 | 747 | +38 |
| conclusion | 292 | 304 | 316 | +24 |
| limitations | 180 | 272 | 272 | +92 |
| **main text (excl. Limitations)** | 4233 | 4468 | 4527 | +294 (+6.9%) |

