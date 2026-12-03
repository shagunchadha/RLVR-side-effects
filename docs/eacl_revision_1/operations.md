# Operations runbook (branch `eacl_revision_1`)

Every session reads this file before acting and follows it. It is the only copy of the rules. When the PI sets a new rule, or something breaks and a fix is agreed, the rule goes in here **in the same commit as the fix**.

Rules marked *(added)* come from the sprint docs, the launch scripts, earlier notes, or tonight's fixes. They were not in the PI's list of Nov 28.

## Compute and molab

- **Account and notebooks:**
  - One molab account only. At most 2 GPU notebooks (N2, N6); never open a third, because opening one ends another. No other accounts.
  - *(added)* Sandboxes end after 12 h, and can be reclaimed silently earlier (HTTP 410). Plan relaunches; every job resumes from saved progress.
  - *(added Dec 2)* **Ending a sandbox early works:** "Shutdown notebook" on the molab dashboard, then reopening the notebook, gave a new sandbox (new ID, 1 min uptime; N2, Dec 2, 21:15 IST). Use it to move a relaunch to a convenient time; in-flight generations are lost as at any restart. **The new sandbox may not get a fresh 12 h:** N6, shut down and reopened on Dec 3 at 03:20 IST, ended between 04:15 and 04:30, about 12 h after its *previous* sandbox started (~16:15) and only ~1 h after its own start. One case, cause not proven (an early reclaim is also possible); until a counter-example is seen, plan for the original end time and relaunch after it.
  - *(added Dec 3)* **Counter-example:** a *copy* of the N2 notebook, started at 08:33 IST on Dec 3, outlived the old notebook's 12-h clock and ran until its queue was empty (~19:05). N6, reopened at 08:32 the same day, ran its full 12 h (410 at 20:35). To get a fresh 12 h, make a copy of the notebook, or reopen it after the old limit has passed.
  - *(added Dec 2)* **Check a sandbox with `/health`, not the root page:** after the shutdown the old root still answered 401, while `/health` answered 410 "sandbox terminated".
- **Lane cells:** each lane runs as a blocking foreground cell in its notebook. The cell runs until the lane writes `EXIT=`, so the notebook counts as busy even if the laptop dies. A lane is never a detached process with no running cell.
  - *(added)* The cell is named `lane`, uses only underscore-local names plus `lane_result`, and never overwrites the PI's cells (the HF-token cell and the older launch cells).
  - *(added)* **How to start it.** Start the `lane` cell through the notebook's own run endpoint, as the UI does. Do not run it from a code-mode or scratchpad request: when that request's stream ends (a long call, a proxy timeout), the cell run it started is interrupted. Tonight's first attempts were interrupted this way.
  - *(added Dec 2)* **Never send a code-mode request to a notebook while its `lane` cell is running.** On N6 (Dec 2) the lane cell was found interrupted after once-a-minute status checks, and a later check during the run ended without a result. The likely cause, not proven, is that such a request queues behind the cell and the kernel interrupts the cell when the request's stream ends. The detached lane survives, but the notebook no longer counts as busy. Check a running lane only through its HF logs. To restart an interrupted lane cell, POST its id and code to the run endpoint directly (no code-mode lookup); once `/tmp/lane.log` exists without `EXIT=`, the cell only waits. Before the lane has written `/tmp/lane.log` (the first restore from HF can take ~15 min), re-running the cell would start a second lane, so wait for the log first.
  - *(added)* **Monitoring.** While the lane cell runs, the kernel is busy, and scratchpad calls hang. Status comes from HF: lane logs and progress are pushed every 5 min. When the lane ends, its cell finishes, and the cell can be edited and restarted.
  - *(added)* **Long commands.** A long one-off command in a notebook, such as building the environment, is started as a detached process writing a log file, then polled. A long scratchpad call is cut when the stream ends, and its child processes die with it (the N6 env setup did on Nov 28).
- **Watcher:** one lightweight watcher for both notebooks. It polls every 5 min, reports status only, and never touches notebooks or runs.
  - *(added)* It reads HF, not the kernels: the last push per lane, `lane.log`, job-log events, failures. A lane with no push for more than 15 min is reported as stale.
  - *(added, Nov 29 fix)* **Alert-and-exit watcher.** The watcher runs as a background task that takes a baseline, polls HF every 5 min, and **exits** with one message on the first alert: a lane with no push for more than 15 min, a new unit start, a failure line, a `lane.log` change, or HF unreachable 3 times in a row. Its exit arrives as a task-completion notice; Claude Code handles the alert and starts a new watcher. Streaming events from a 30-min monitor were silently not delivered on Nov 29 (state files showed events at 00:17, 01:08 and 01:19 IST that never arrived).
  - *(added, Nov 29 fix)* **Don't rely on watcher events alone.** On Nov 29 the watcher detected both lanes as stale at 00:17-00:18 IST (written to its state files), but the event never reached Claude Code, and the deaths were found ~35 min later by a direct check. Fix: every time the watcher is re-armed (every 30 min), Claude Code also checks HF directly (last push per lane, latest progress line, failures) and reports a lane with no push for more than 15 min.
  - *(added, Nov 29 fix)* **Compute ages in `jq`.** Use `fromdateiso8601` after stripping fractional seconds (`sub("[.][0-9]+Z$"; "Z")`), never Git Bash's `date -d`. Git Bash misparsed HF's timestamps by about 23 h, so every age came out negative, and N6's death on Nov 29 (~01:06 UTC) went unreported for about 40 min. A missing or unparseable age counts as stale, never as fresh.
- *(added, PI, Dec 1)* **Ownership per lane.** Each lane (N2, N6) has exactly one owner session at a time. Only the owner launches, restarts or edits that lane's cells, and only its jobs write from that lane to HF. Each handover is one line in `docs/eacl_revision_1/status.md`, written before the new owner touches the lane, naming: the lane, the date and time, from which session to which, the lane's state (idle, or what is running and how it resumes), and the queued work left behind. Until that line exists, the new owner does no GPU work on that lane.
  - Planned handover (PI, Dec 1, re-planned the same evening): idle GPU time now is the worse loss, so F3's big units are split across both lanes (N2: both B6 calibration units, then B4 Math; N6: B4 General, then F4's Mix), and F2 pre-empts F3 on a lane the moment F2 is ready (F3 resumes later from saved progress). After F2, F4 and F5 (target Dec 4), the lane with the least F3 left is handed to the Instruct session first (expected: N6); the other follows when its F3 is done. If big F3 units are still running on Dec 4, the PI decides.
- *(added, PI, Dec 1)* **An empty lane is reclaimed within minutes.** On Dec 1, N2's lane wrote `queue empty` / `EXIT=0` at 20:07:29 IST (last HF push 20:07:32) and the sandbox answered HTTP 410 by 20:09:56. Rules:
  1. Expect a sandbox to be reclaimed a few minutes after its lane cell finishes. A queue must never run dry while the sandbox is meant to stay up.
  2. Never keep an idle GPU alive with dummy work.
  3. Before a lane's queue empties, tell the PI in advance, saying when that lane's next work will be ready, so the PI relaunches then rather than keeping it alive.
  4. If a lane would otherwise go idle, first put any ready work on it: for example, move units that have not started from the other lane's queue (F3 units from N6 to N2). A lane cell's job list is fixed when the cell starts, so list the follow-on job in `_JOBS` at launch (for example `["F2P_N2", "F3_N2"]`) rather than planning to add it later.
- **Idle notebooks:** never leave a notebook with no running cell for more than 60 min. Tell the PI when a queue is empty.
- **Sandbox recovery:**
  1. When a sandbox dies, the PI reopens the notebook and gives Claude Code the new URL and token.
  2. Claude Code restores `HF_TOKEN` (see Secrets), checks progress on HF, rebuilds the environment, and relaunches the lane, which resumes from saved progress.
  3. *(added)* Before relaunching, check on HF whether the previous sandbox's lane actually ran: its last push, `logs/<lane>/lane.log`, and any partial progress. Report what was lost.
  4. *(added Dec 2)* **What a sandbox death costs:** progress is saved per finished generation, so every generation in flight is lost, not one. In F3 stage b (32K to 65K tokens) the KV cache (about 305K tokens) holds roughly 5-9 at once. Count losses from the last *progress* push, not the last log push.
  5. *(added Dec 2)* **Re-arm the watcher before asking the PI a blocking question.** On Dec 2 a question was open while no watcher ran, and N6's end (~15:20 IST) went unreported for about 55 min.
- *(added Dec 2)* **F2 in an F3 queue:** `run:F2_<lane>` ends with exit 0 even when a step fails twice (it prints `FAILED: F2 ...`, which the watcher reports), so the lane goes on with F3. The queue then counts F2 as done on that lane; after a fix, requeue it under a new launcher name.
- **Laptop:** Claude Code runs with `CLAUDE_CODE_DISABLE_BG_SHELL_PRESSURE_REAP=1`. Keep watchers and background shells minimal, because low memory has killed them before. Runs on molab do not depend on the laptop.
- *(added)* **Staged launch:** setup → smoke (throwaway directory, `STORE=local`) → check the lane is alive → full lane. Report the peak memory at each stage.
- *(added)* **molab runs under gVisor:**
  - `ps` does not list detached processes, so read `/proc` instead;
  - only `memory.usage_in_bytes` exists in the cgroup;
  - the peak comes from `exp/memwatch.py` (`/tmp/mem_peak`).

## Resource safety (per job)

- **Pre-flight** before every job: free RAM, the memory limit, free disk and GPU memory (`exp/resources.py: preflight`). Abort if free RAM < 16 GB or free disk < 2× the size of the models the job needs.
  - Unit tests bypass the pre-flight (`tests/sprint/conftest.py`); real jobs never do.
  - The engine probe runs it too.
- **One at a time:** one job per notebook at a time. One model per process, except jobs registered to load a pair (M2 `--pair`).
- **Weights:** they go into a per-job directory, deleted when the job ends; `HF_XET_CHUNK_CACHE_SIZE_BYTES=0`.
  - In F1 the job is one checkpoint × benchmark unit, so its weights are deleted after each unit. A failed unit keeps them for the lane's one retry.
- **vLLM:** `max_model_len` = prompt + cap; `swap_space=0`; no CPU offload.
  - **The fast engine uses `gpu_memory_utilization` 0.92** instead of the sprint's 0.85. Why that's safe:
    - it budgets **GPU** memory only, and host RAM is unaffected;
    - each GPU runs one job and one model;
    - in the F0b engine log, weights and non-torch memory took 13.94 GiB, peak activations 1.08 GiB and CUDA graphs 0.16 GiB, against 94.97 GiB on the device. That leaves about 7.6 GiB below the device total beyond the 87.4 GiB budget;
    - 0.92 is vLLM's own default;
    - F0b ran both B1 arms and a 4-hour 32K bench at 0.92 with no out-of-memory error.
  - The sprint's 0.85 dated from jobs that shared the GPU with an HF model. Switch back if a job ever shares the GPU.
- **RES lines:** log a RES line (RAM, RSS, cgroup, disk, GPU) every few minutes in every job, including during long stretches with no finished generation. `harness.generate_stream` takes an `on_step` heartbeat for this.
- **Activation jobs** save only summaries and direction vectors, never raw activation dumps.
- **CPU and RAM:** notebooks have 4 CPUs and a 28 GiB RAM budget, so keep thread pools and compile workers small. `exp/launch/lane.sh` sets `OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4`, `TOKENIZERS_PARALLELISM=false`, `MAX_JOBS=4` and `TORCHINDUCTOR_COMPILE_THREADS=1`.
- *(added)* **Environment:** keep `PYTHONPATH` and `PYTHONSAFEPATH` unset; molab sets `PYTHONSAFEPATH`, which breaks `python -m exp...`. Generation jobs set `VLLM_USE_FLASHINFER_SAMPLER=0`, as in the submitted runs, and record it in their configs.

## Storage and data

- **Where results go:** `STORE=hf`; `HF_REPO` is set in every notebook. Raw outputs go to the HF dataset `<owner>/rlvr-se-runs` under `runs/eacl_revision_1/...`, and progress files under `progress/eacl_revision_1/...`.
- **Sync:** progress is synced to HF at least every 15 min during a unit. `exp.hfsync run` pushes progress and logs every 5 min, and once more at the end.
- **No overwrites:** shards are never overwritten. Jobs skip shards that exist and resume from progress files.
  - *(added)* A repair of a stored result happens only with the PI's approval, recorded in `docs/sprint/disclosure-ledger.md`.
- **Provenance:** every shard records the git SHA, the model repo + commit SHA, the full config and the package versions (`exp/store.py`).
  - *(added)* What defines the samples goes in the config hash: items, seeds, sampling, caps. Engine settings that change only throughput are recorded per process segment, outside the hash, so retuning them resumes instead of restarting (F1).
- **Pins:** model SHAs come from `docs/checkpoint_map.md`. Pinned package versions are used exactly: `requirements_sprint.txt`, with `requirements_revision.txt` on top for the CPU scorers only, resolved with the sprint file as a constraint.
- **Git:** summaries and docs go to git on `eacl_revision_1`. `main` and the `submitted-2026-11-07` tag are never touched.
- **Frozen material is never modified:** `items/` (manifest guard), `results/full_run_*`, the analysis plan, `results/sprint/`, and the existing tags.
- *(added)* **Lane separation:** two lanes never write the same file. Each unit or part belongs to one lane; units move between lanes only through the queue files, never while running. `exp/hfsync.py` pushes only files this notebook changed since its pull; on Oct 30 a stale copy from one lane overwrote another's progress.
- *(added Dec 1)* **Smoke runs read inputs like the main run:** a smoke with `STORE=local` and a throwaway `RESULTS_DIR` must still see the job's inputs that are read from progress files (e.g. B1 traces via `M3_B1_ROOT`). The launcher pulls them into the main `RESULTS_DIR` first and points the smoke at them. The first F2R smoke found no B1 traces and failed (Dec 1).
- *(added Dec 1)* **vLLM and HF in one process:** loading vLLM's Transformers backend patches the HF model class in place (compile decorator), so an HF model in the same process can no longer run a forward. Jobs that need both run them in separate processes (F2R: `--stage gen` in vLLM, `--stage read` in HF). Smoke caps must be long enough to reach every code path (the first F2R smoke, 64 tokens, never reached the readout).
- *(added Dec 2)* **Queues can run other jobs:** an F3 queue entry `run:<X>` runs `exp/launch/<X>.sh` at the next unit boundary, so ready work joins a running lane without killing its current unit. A launcher that is already running keeps the code it started with: after `F3_N*.sh` itself changes, the running copy fails on the first `run:` entry, and lane.sh's second attempt starts the new script. Put a `run:` entry where that one retry is acceptable.
- *(added)* **New data:** item sets come from pinned sources, with each source file's sha256 recorded, and are frozen with a `MANIFEST.sha256`. Item directories are byte-exact in git (`.gitattributes`: `-text`); `*.sh` files are `eol=lf`. Vendored code is fetched at pinned commits with import rewrites only (`exp/vendor/VENDOR.md`).

## Secrets and anonymity

- **HF_TOKEN:**
  - Copied into each sandbox from this machine's environment. Never printed, logged, committed, or written to a cell or file. Cells and tests that don't need it run without it.
  - *(added)* **How:** the code that sets it is piped over stdin into the marimo scratchpad, never written to a file. Only `bool(...)` is printed, plus an HF `whoami` status check.
- **molab sandbox tokens** go only to Claude Code. Claude Code keeps them outside the repository.
- **Committed files** contain no usernames, account names, sandbox IDs or emails. The HF dataset is referred to as `<owner>/rlvr-se-runs` in docs, and code takes it from `$HF_REPO`.
- **Anonymous mirror (PI, Nov 28):** before submission, build the anonymous mirror of the repository with all identifying terms hidden. That includes the two older files that still name the account, `docs/history/README_v1.md` and registration amendment 3, which stay unedited in the repo.

## Process

- **Registered design:** any change is written as a dated amendment note **before** it runs, with the PI's approval. Ask the PI before changing any registered decision.
- **Smoke test** before every full job. Exemption (PI, Nov 28): the engine probe, a 2 × 10-min diagnostic that writes no results, has no smoke step.
- **Engine changes:** any change to the engine or the generation path is validated with the F0b rule before use: B1-H1 within its submitted interval, plus the two per-arm checks (amendment 18 and its Nov 27 note).
- **Tests:** unit tests for every parser and readout (and every scorer). The CPU suite passes before every GPU launch.
- **CLI:** every job is a standalone CLI (`python -m exp.run --job ...`) with no marimo dependency.
- *(added)* **Scoring** runs on CPU after generation, so GPU jobs need no new packages.

## Reporting

- **Per job:** write `results/eacl_revision_1/<job>/summary.md` and add a line to `docs/eacl_revision_1/status.md`.
- **Side by side:** submitted and revised numbers are kept together. Nothing from the sprint is overwritten.
- **Contradictions:** anything that contradicts a paper claim is flagged to the PI, never softened or dropped.
- *(added, PI, Dec 1)* **A CI that includes 0 is a non-result,** never support for "no difference", "≤" or "holds". Write it as "no evidence that X (estimate [CI], n); the test can't rule out a difference of up to <the larger CI bound> ", in every summary and status line.
- **Git:** commit and push after each job, with the attribution line.

## Where the code or procedure did not follow these rules (Nov 28)

| rule | finding | status |
|---|---|---|
| lane = blocking foreground cell | N2's PROBE lane was started as a detached process; its `lane` cell only waited on it | resolved: N2's F1 lane (21:51 UTC) and N6's run from full `lane` cells |
| lane cells started reliably | starting the cell from code mode was interrupted when the request stream ended | fixed: started through the notebook's run endpoint |
| `CLAUDE_CODE_DISABLE_BG_SHELL_PRESSURE_REAP=1` | the current session was not started with it (a background shell was killed for low memory on Nov 28) | resolved: Claude Code restarted with the variable set (Nov 28, ~03:40 IST) |
| `HF_TOKEN` never written to a file | for N6 on Nov 28 the token went through a temporary file in Claude Code's scratchpad, deleted at once | fixed: stdin pipe only |
| weights deleted when the job ends | F1 launchers kept one checkpoint's weights across units | fixed: deleted after each unit |
| RES line every few minutes | F1, the F0b bench and the probe logged RES only when a generation finished | fixed: `on_step` heartbeat |
| pre-flight before every job | the engine probe had none | fixed |
| smoke before every full job | the engine probe (a 2 × 10-min diagnostic that writes no results) has no smoke step | resolved: exempt (PI, Nov 28) |
| `gpu_memory_utilization` 0.85 → 0.92 | not recorded before | recorded above (kept at 0.92) |
| no account names in committed files | `docs/history/README_v1.md` (a clone URL and dataset path with a username) and registration amendment 3 (the HF dataset's account name) | resolved: left as they are (PI, Nov 28); hidden in the anonymous mirror before submission |
| watcher reports a dead lane within 15 min | Git Bash `date -d` misparsed HF timestamps, so N6's death (Nov 29, ~01:06 UTC) was found only by a manual check after about 40 min | fixed: ages computed in `jq` (Nov 29) |
| watcher reports a dead lane within 15 min | both sandboxes reached their limit at ~00:00 IST Nov 29; the watcher wrote "stale" at 00:17 but its event was not delivered; found by a direct check ~35 min after the deaths | fixed: direct HF check at every re-arm; watcher now alerts by exiting, not by streamed events (Nov 29) |
