# Responsible NLP checklist: draft answers, sections B and C (Dec 13, 2026)

Draft for the PI, for the OpenReview checklist form of the EACL 2027 SRW submission (paper_v2). Section E (AI assistants) is deliberately left blank for the PI. Section, appendix and table names refer to paper_v2 as of the review pass; check the letters against the compiled PDF.

## B. Did you use or create scientific artifacts?

**Yes.** We use the Olmo 3 models and public benchmarks. We also create item sets (48 self-report wordings, the determinacy grid) and a registration with code.

- **B1. Did you cite the creators of artifacts you used?** Yes.
  - Olmo 3 models (Method; olmo2025olmo3).
  - CommonsenseQA (talmor2019commonsenseqa); IPIP-NEO-120 (johnson2014measuring).
  - SQuAD 2.0 (rajpurkar2018know); MMLU-Pro (wang2024mmlupro); MATH-500 (hendrycks2021measuring, lightman2023lets).
  - IFEval (zhou2023instruction); IFBench (pyatkin2025generalizing).
  - **To check:** TriviaQA, ARC, MMLU, AIME and Alpaca are named in the appendix but have no bib entry. Either add citations or answer "partly".
- **B2. Did you discuss the license or terms for use and/or distribution of any artifacts?** Yes. See the appendix "Implementation and Compute", paragraph "Licences". It was checked on the model and dataset cards on Dec 13, 2026.
  - Apache 2.0: the Olmo 3 models and IFEval.
  - MIT: CommonsenseQA, MMLU and MMLU-Pro.
  - CC BY-SA 4.0: SQuAD 2.0 and ARC.
  - CC BY-NC 4.0: Alpaca.
  - Public domain: the IPIP items.
  - Not stated on the card, so not verified: TriviaQA ("unknown"), MATH-500, AIME 2024, AIME 2021–2025 (developers' copy) and IFBench. The paper says so.
- **B3. Did you discuss if your use of existing artifacts was consistent with their intended use?** Yes, briefly. Every artefact is used for non-commercial research evaluation only (same paragraph). Alpaca's NC licence is met, because we use 40 of its questions for research only.
- **B4. Did you discuss the steps taken to check whether the data contains personally identifying information or offensive content?** Suggested answer: N/A, with justification. We collect no new human data, and our own items are short generic statements about traits ("I am someone who ..."). We did not run a separate check on the public benchmarks.
- **B5. Did you provide documentation of the artifacts?** Yes. See the appendix "Questions, Prompts and Readout": prompt template, example items, 8 traits × 6 wordings, reverse keying, IPIP-NEO-120 facets. All items are English. The full item files will be released with the camera-ready version.
- **B6. Did you report relevant statistics like the number of examples?** Yes. Table 1 in the Method gives the items and samples per set. The appendix gives the counts for the controls, the pilot and the Instruct rows.

## C. Did you run computational experiments?

**Yes.**

- **C1. Did you report the number of parameters, the total computational budget and the computing infrastructure?** Yes.
  - Parameters: all models are 7B (Olmo 3 7B).
  - Infrastructure: NVIDIA RTX PRO 6000 GPUs (96 GB), at most two at a time.
  - Budget:
    - about 70 GPU-hours for the submitted experiments;
    - at most about 360 GPU-hours of notebook time for the revision (about 300 for Think, 60 for Instruct; an upper bound). Sum by phase: `docs/eacl_revision_1/gpu_hours.md`.
  - Where: appendix "Implementation and Compute".
- **C2. Did you discuss the experimental setup, including hyperparameter search and best-found hyperparameter values?** Yes.
  - No training and no hyperparameter search; inference only.
  - Main sampling: the models' defaults, temperature 0.6 and top-p 0.95, with no top-k.
  - Token budgets:
    - 16K new tokens; capped answers continued to 32K and then 64K;
    - 32K for the capability test, continued to 64K.
  - Exceptions:
    - The earlier intervention run and the persona directions used Transformers `generate`, which applies top-k 50.
    - The pilot used temperature 0.7, top-p 0.9, top-k 50 and a 4K cap.
  - Interventions: layers 15, 19 and 23 (patching also at 4 and 11); α = 0.5, 1 and 2; five random directions of the same norm.
  - Where: Method ("Sampling and Length Limits", "Interventions") and the appendix "Questions, Prompts and Readout".
- **C3. Did you report descriptive statistics about your results (error bars, single run vs summary over runs)?** Yes.
  - Every key number has a 95% percentile bootstrap CI over items (10,000 resamples, fixed seed). Tests are two-sided Wilcoxon signed-rank tests on paired differences, with a Holm correction for the main pair.
  - Samples per item: 10 or 20 (B1: 20). Interventions: 5 seeds per condition.
  - A CI that includes 0 is reported as no evidence, with the bound that cannot be ruled out.
  - Figures state that their error bars include differences between items.
  - Where: Method ("Statistics"), the figure captions and the appendix tables.
- **C4. If you used existing packages, did you report the implementation, model, parameter settings used?** Yes.
  - vLLM for generation; Hugging Face Transformers for teacher-forced scoring and the hooks.
  - The developers' prompts and scorers for the capability test: Minerva answer matching and math-verify for maths; prompt-level loose accuracy for IFEval and IFBench.
  - Every checkpoint pinned to a fixed revision.
  - **Missing from the paper:** package versions. Add them to the appendix if wanted: vLLM 0.31.0 and math-verify 0.9.0. Transformers, by run (checked Dec 13 from the version each run recorded):
    - **5.14.1** (`requirements_pinned.txt`): the submitted pilot (`scripts/full_run.py`, its env reports under `results/full_run_*`) and the pilot's SFT rerun with DPO's system prompt (`results/sprint/sft_matched_prompt/full_run_sft_env.txt`).
    - **5.17.0** (`requirements_sprint.txt`): every other run. This covers all sprint experiments (B1–B8, prefix swap, M1–M6, including the earlier intervention run and the persona directions; recorded in every shard's metadata), every revision run (F0b, F1–F5, continued answers; shard metadata), and the Instruct replication (`results/eacl_revision_1_instruct/M1*/provenance.json` at d97fe99).
  - Suggested sentence for the appendix: "The pilot used Transformers 5.14.1; all other runs used Transformers 5.17.0, with vLLM 0.31.0 for generation where vLLM was used."

## E. Did you use AI assistants?

(left blank for the PI)
