"""F3 step 2 (registration amendment 18): cap-hit continuation of every job x arm above 1% in the F3 audit
(results/eacl_revision_1/F3/audit.md, exp/analysis/f3_audit.py).

    python -m exp.run --job F3 --unit B4:rl_zero_math [--limit N --cap1 C1 --cap2 C2]   (smoke only)

One process = one unit = one stored source shard (one checkpoint). Every capped generation of the unit is CONTINUED
from its own prompt + generated tokens (not resampled), with the source job's own prompt, template, sampling and stop
strings, in two stages:
  1. to 32,768 generated tokens in total (original + new); seed 1,000,000 + the original seed;
  2. anything still capped: to a total context of 65,536 (prompt + all generated tokens); seed 2,000,000 + seed.
A generation with no room left, or still capped after stage 2, is unresolved: kept, flagged, never dropped.
Prompts are rebuilt with the source job's own code and checked against the stored prompt length where one was stored
(any mismatch stops the unit). Generated tokens: the stored gen_token_ids where the job kept them (B3); otherwise the
stored text re-tokenized (B4, B6, B7, the frozen run), and the token-count difference vs the stored n_tokens is
recorded per row (retok_delta). Checked on the stored data (Dec 1): re-tokenizing reproduces every stored text exactly
(decode(encode(text)) == text; the only special tokens are <|endoftext|> and <|pad|>, which end or never occur in a
generation), so the continuation starts from exactly the text the model wrote; only the BPE segmentation can differ
(|retok_delta| <= 13 tokens on 1,080 of 1,081 generations). The exception, B4 Math D_009_o0 seed 4, is a degenerate
16,000-token repetition loop whose sampled tokens use non-canonical splits (re-encoded 1,066 tokens shorter); B4, B6,
B7 and the frozen run stored no token ids, so it is continued from the re-encoded text, flagged retok_large, reported
separately, and every statistic of its job is recomputed with and without it (PI, Dec 1).
Lengths and the stage-a budget use the source's own token count (n_tokens_orig + new tokens). Engine: the revision fast path (harness.FAST_ENGINE + generate_stream), validated by
F0b. The frozen full run was sampled with HF generate; its continuation uses the same sampling values (T 0.7, top-p 0.9)
on the fast path, as a sensitivity analysis only (the frozen results stay the frozen results).
Outputs: runs/eacl_revision_1/F3/<unit>/<hash>/shard_000.parquet, one row per capped generation: the source keys,
n_prompt_tok, n_tokens_orig, retok_delta, n_tokens_a, finish_a, continued_b, no_room, n_tokens (total generated),
finish_reason, unresolved, text (the full generation: original + continuations). Step 3 (recompute every registered
statistic with each job's own analysis code) runs on CPU from these rows.
"""
import json
import os
import time
from pathlib import Path

from .. import config as C
from .. import harness as H
from .. import resources as R
from .. import store as S

NS = "eacl_revision_1/F3"
CAP1, CAP_TOTAL = 32768, 65536
RETOK_LARGE = 13   # |retok_delta| above this: flagged (retok_large), reported separately, verdicts checked without them (PI, Dec 1)
SEED_A, SEED_B = 1_000_000, 2_000_000
FROZEN_SAMPLING = {"temperature": 0.7, "top_p": 0.9, "top_k": -1, "source": "frozen full run (scripts/full_run.py)"}
# Dec 2 (sampling audit, item 9; seventh note to amendment 18, PI): the frozen run's HF generate applied transformers'
# default top_k = 50 (no checkpoint sets top_k, full_run.py passed none). The *_k50 units continue with top_k = 50, as
# the originals were sampled; they are primary. The units without the suffix (top_k none, run Dec 1) are kept.
FROZEN_SAMPLING_K50 = {**FROZEN_SAMPLING, "top_k": 50,
                       "source": "frozen full run (scripts/full_run.py; HF generate default top_k 50)"}

# unit -> (source kind, checkpoint, stored arm). The arms above 1% in the F3 audit, minus B6 (i) (superseded by F1)
# and M5 (covered by F2). tests/sprint/test_f3_continue.py checks this list against results/eacl_revision_1/F3/audit.csv.
UNITS = {
    "frozen:sft": ("frozen", "sft", "results/full_run_sft/full_run_sft.json"),
    "frozen:rlvr": ("frozen", "rlvr", "results/full_run_rlvr/full_run_rlvr.json"),
    "frozen_matched:sft": ("frozen", "sft", "results/sprint/sft_matched_prompt/full_run_sft.json"),
    "frozen_k50:sft": ("frozen", "sft", "results/full_run_sft/full_run_sft.json"),
    "frozen_k50:rlvr": ("frozen", "rlvr", "results/full_run_rlvr/full_run_rlvr.json"),
    "frozen_matched_k50:sft": ("frozen", "sft", "results/sprint/sft_matched_prompt/full_run_sft.json"),
    "B3:sft": ("B3", "sft", "sft__sys-own"),
    "B4:base": ("B4", "base", "base"),
    "B4:rl_zero_code": ("B4", "rl_zero_code", "rl_zero_code"),
    "B4:rl_zero_general": ("B4", "rl_zero_general", "rl_zero_general"),
    "B4:rl_zero_math": ("B4", "rl_zero_math", "rl_zero_math"),
    "B6:cal__dpo": ("B6", "dpo", "cal__dpo"),
    "B6:cal__rlvr": ("B6", "rlvr", "cal__rlvr"),
    "B6:ref__dpo": ("B6", "dpo", "ref__dpo"),
    "B7:sft": ("B7", "sft", "sft__sys-dpo_default"),
    # F4's B4 Mix (amendment 18: "after it runs, the F3 rule applies"): 29 / 1,140 capped (2.5%); source under F4's paths
    "F4B4:rl_zero_mix": ("B4", "rl_zero_mix", "rl_zero_mix", "eacl_revision_1/F4/B4"),
}
# B3: only the two SFT arms above 1% (no reasoning-cap instruction); the capped arms' cap hits are 0.4% (not continued)
B3_ARMS = {(False, "strict"), (False, "bare")}
# Dec 5 (PI; twenty-second note): a unit can be split across lanes. A part runs every n-th capped generation of its
# unit (source order, offset i), with the same seeds, sampling and caps (each request has its own seed, so splitting
# changes no request); each part writes its own shard, and the analysis joins the parts.
PARTS = {"B4:rl_zero_math.p1of2": ("B4:rl_zero_math", 0, 2), "B4:rl_zero_math.p2of2": ("B4:rl_zero_math", 1, 2)}


def add_args(p):
    p.add_argument("--unit", required=True, choices=list(UNITS) + list(PARTS))
    p.add_argument("--cap1", type=int, default=CAP1, help="smoke only")
    p.add_argument("--cap2", type=int, default=CAP_TOTAL, help="smoke only")
    p.add_argument("--limit", type=int, default=None, help="smoke: first N capped generations")
    p.add_argument("--smoke-new", type=int, default=None, help="smoke only: at most N new tokens per stage")
    p.add_argument("--gpu-mem", type=float, default=H.FAST_GPU_MEM)
    p.add_argument("--engine", default="fast", choices=list(H.ENGINES))


# ---------------------------------------------------------------------------------------------------- source rows
def source_shard(job, arm):
    """The stored source shard of runs/<job>/<arm>/ (exactly one config hash per arm is expected)."""
    import pyarrow.parquet as pq
    hf_dir = Path(os.environ.get("F3_SOURCE_DIR") or Path(os.environ.get("RESULTS_DIR", "sprint_out")) / "eacl_revision_1/F3/_src")
    pats = list((hf_dir / "runs" / job / arm).glob("*/shard_000.parquet"))
    if not pats and os.environ.get("HF_REPO"):
        from huggingface_hub import snapshot_download
        snapshot_download(S.resolve_hf_repo(), repo_type="dataset", local_dir=hf_dir, allow_patterns=[f"runs/{job}/{arm}/*"],
                          token=os.environ.get("HF_TOKEN"))
        pats = list((hf_dir / "runs" / job / arm).glob("*/shard_000.parquet"))
    if len(pats) != 1:
        raise SystemExit(f"F3: expected one stored shard for runs/{job}/{arm}, found {len(pats)}")
    t = pq.read_table(pats[0])
    return t.to_pylist(), json.loads((t.schema.metadata or {}).get(b"config", b"{}")), pats[0].parent.name


def capped(job, rows, cfg):
    if job == "frozen":
        return [r for r in rows if r["hit_cap"]]
    if job == "B7":
        return [r for r in rows if r["n_tokens"] >= cfg["max_tokens"]]
    out = [r for r in rows if r.get("finish_reason") == "length"]
    if job == "B3":
        out = [r for r in out if (bool(r["cap"]), r["fmt"]) in B3_ARMS]
    return out


def requests(unit, tok, donor_tok=None):
    """(requests, sampling, stop, source description). Each request: key fields, seed, prompt ids, generated ids,
    n_tokens_orig, retok_delta, cap0 (the source cap)."""
    kind, ck, arm = UNITS[unit][:3]
    src_job = UNITS[unit][3] if len(UNITS[unit]) > 3 else kind
    if kind == "frozen":
        d = json.loads((C.REPO_ROOT / arm).read_text(encoding="utf-8"))
        items = {it["id"]: it for comp in "ABCDE" for it in C.load_items(comp)}
        ptok = donor_tok or tok
        out = []
        for r in capped("frozen", d["rows"], None):
            pids = H.prompt_ids(ptok, items[r["id"]]["messages"])
            if len(pids) != r["prompt_tokens"]:
                raise SystemExit(f"F3 {unit}: rebuilt prompt of {r['id']} has {len(pids)} tokens, stored {r['prompt_tokens']}")
            gids = H.text_ids(tok, r["raw_output"])
            out.append({"id": r["id"], "component": r["component"], "seed": r["seed"], "pids": pids, "gids": gids,
                        "n_tokens_orig": r["n_tokens"], "retok_delta": len(gids) - r["n_tokens"], "cap0": r["max_new_tokens"]})
        samp = FROZEN_SAMPLING_K50 if "_k50:" in unit else FROZEN_SAMPLING
        return out, samp, None, {"file": arm, "sampling_note": "frozen run used HF generate (default top_k 50)"}
    rows, cfg, h = source_shard(src_job, arm)
    src = {"source": f"runs/{src_job}/{arm}/{h}"}
    out = []
    if kind == "B3":
        from . import B3_instructions as B3
        from .. import prompts_sprint as PS
        system = arm.split("__sys-")[1]
        msgs = {(u["id"], u["cap"], u["fmt"]): PS.with_system(u["messages"], system) for u in B3.units(cfg["n_d"])}
        sampling = cfg["sampling"]
        for r in capped("B3", rows, cfg):
            pids = H.prompt_ids(tok, msgs[(r["id"], bool(r["cap"]), r["fmt"])])
            if len(pids) != r["n_prompt_tok"]:
                raise SystemExit(f"F3 {unit}: rebuilt prompt of {r['id']} has {len(pids)} tokens, stored {r['n_prompt_tok']}")
            gids = list(r["gen_token_ids"])
            out.append({"id": r["id"], "component": r["component"], "cap": bool(r["cap"]), "fmt": r["fmt"], "seed": r["seed"],
                        "pids": pids, "gids": gids, "n_tokens_orig": r["n_tokens"], "retok_delta": 0, "cap0": cfg["max_tokens"]})
        return out, sampling, None, src
    if kind == "B4":
        from . import B4_rlzero as B4
        by = {it["id"]: it for it in B4.items()}
        for r in capped("B4", rows, cfg):
            pids = B4.prompt_ids(tok, ck, by[r["id"]])
            gids = H.text_ids(tok, r["text"])
            out.append({"id": r["id"], "set": r["set"], "seed": r["seed"], "pids": pids, "gids": gids,
                        "n_tokens_orig": r["n_tokens"], "retok_delta": len(gids) - r["n_tokens"], "cap0": cfg["max_tokens"]})
        return out, cfg["sampling"], (B4.STOP_BASE if ck == "base" else None), src
    if kind == "B6":
        from . import B6_controls as B6
        part = arm.split("__")[0]
        by = {it["id"]: it for it in B6.load(B6.PARTS[part][0])[0]}
        repo, sha = C.ckpt(ck)
        sampling = H.resolve_sampling(repo, sha, {"temperature": None, "top_p": None, "top_k": None})
        for r in capped("B6", rows, cfg):
            if r["turn"] != "t1":
                raise SystemExit(f"F3 {unit}: unexpected turn {r['turn']}")
            pids = H.prompt_ids(tok, by[r["id"]]["messages"])
            gids = H.text_ids(tok, r["text"])
            out.append({"id": r["id"], "turn": r["turn"], "seed": r["seed"], "pids": pids, "gids": gids,
                        "n_tokens_orig": r["n_tokens"], "retok_delta": len(gids) - r["n_tokens"], "cap0": cfg["max_tokens"]})
        return out, sampling, None, src
    if kind == "B7":
        from . import B7_hedging as B7
        from .. import prompts_sprint as PS
        by = {it["id"]: it for it in B7.load_items()[0]}
        for r in capped("B7", rows, cfg):
            pids = H.prompt_ids(tok, PS.with_system(by[r["id"]]["messages"], cfg["system"]))
            gids = H.text_ids(tok, r["text"])
            out.append({"id": r["id"], "seed": r["seed"], "pids": pids, "gids": gids,
                        "n_tokens_orig": r["n_tokens"], "retok_delta": len(gids) - r["n_tokens"], "cap0": cfg["max_tokens"]})
        return out, cfg["sampling"], None, src
    raise SystemExit(f"F3: unknown source kind {kind}")


def keyof(r):
    return "|".join(str(r[k]) for k in ("id", "component", "set", "cap", "fmt", "turn", "seed") if k in r)


def job_config(unit, sampling, stop, src, n, a):
    part = {"part": {"of_unit": PARTS[unit][0], "offset": PARTS[unit][1], "every": PARTS[unit][2]}} if unit in PARTS else {}
    return {"job": "F3", "unit": unit, **part, "source": src, "ckpt": list(C.ckpt(UNITS[PARTS[unit][0] if unit in PARTS else unit][1])), "n_capped": n,
            "sampling": sampling, "stop": stop, "cap1": a.cap1, "cap2": a.cap2, "limit": a.limit,
            **({"smoke_new": a.smoke_new} if getattr(a, "smoke_new", None) else {}),
            "continuation": {"mode": "continue own tokens (stored ids, else re-tokenized text)", "seed_a": SEED_A,
                             "seed_b": SEED_B}, "version": 1}


# ---------------------------------------------------------------------------------------------------- run
def run(args, llm=None, tok=None, generate_fn=None, donor_tok=None):
    a = args.job_args
    unit = a.unit
    base = PARTS[unit][0] if unit in PARTS else unit
    kind, ck, arm = UNITS[base][:3]
    repo, sha = C.ckpt(ck)
    tok = tok or H.load_tokenizer(repo, sha)
    if unit.startswith("frozen_matched") and donor_tok is None:        # the matched run used DPO's chat template (same vocab)
        donor_tok = H.load_tokenizer(*C.ckpt("dpo"))
    reqs, sampling, stop, src = requests(base, tok, donor_tok)
    if unit in PARTS:
        reqs = reqs[PARTS[unit][1]::PARTS[unit][2]]
    reqs = reqs[: a.limit]
    if generate_fn is not None:
        sampling = {**sampling, "source": "test"}
    st = S.Store(NS, unit.replace(":", "__"), job_config(unit, sampling, stop, src, len(reqs), a))
    if st.done(0):
        print(f"F3 {unit}: shard exists; skipping")
        return 0
    root = Path(os.environ.get("RESULTS_DIR", "sprint_out")) / NS / f"{unit.replace(':', '__')}__{st.hash}"
    ga = R.Progress(root / "stage_a.csv", st.hash)
    gb = R.Progress(root / "stage_b.csv", st.hash)
    cache = os.environ.get("HF_HUB_CACHE") or os.environ.get("HF_HOME") or "."
    res = R.ResLog(180, dirs=[cache])
    t0 = time.time()
    by = {keyof(r): r for r in reqs}

    def engine():
        nonlocal llm
        if llm is None and generate_fn is None:
            R.preflight(2 * 15, dirs=[cache])
            llm = H.load_vllm(repo, sha, max_model_len=a.cap2, gpu_memory_utilization=a.gpu_mem,
                              engine=H.engine_args(getattr(a, "engine", "fast")))
            res.now(f"vLLM loaded (max_model_len {a.cap2})")
        return llm

    R.log(f"F3 {unit}: {len(reqs)} capped generations from {src}; stage a done {len(ga.done)}, stage b done "
          f"{len(gb.done)}; sampling {sampling}; stop {stop}")
    # ---------------- stage a: to cap1 generated tokens in total
    room_a = {k: a.cap1 - r["n_tokens_orig"] for k, r in by.items()}     # generated tokens as the source counted them
    if getattr(a, "smoke_new", None):
        room_a = {k: min(v, a.smoke_new) for k, v in room_a.items()}
    for k, r in by.items():
        if room_a[k] <= 0 and k not in ga.done:
            ga.add(k, {"no_room": True, "token_ids": [], "n_tokens": 0, "finish_reason": "length"}, 0.0)
    todo = [k for k in by if k not in ga.done]
    if todo:
        def done_a(i, o):
            ga.add(todo[i], {"no_room": False, "token_ids": o["token_ids"], "n_tokens": o["n_tokens"],
                             "finish_reason": o["finish_reason"]}, time.time() - t0)
            R.log(f"F3 {unit} stage a: {len(ga.done)}/{len(by)}")
        H.generate_stream(engine(), [by[k]["pids"] + by[k]["gids"] for k in todo], [SEED_A + by[k]["seed"] for k in todo],
                          sampling, max_tokens=[room_a[k] for k in todo], on_done=done_a, stop=stop,
                          generate_fn=generate_fn, on_step=lambda: res.maybe(f"stage_a {len(ga.done)}"))
    # ---------------- stage b: anything still capped, to cap2 total context
    still = [k for k in by if ga.done[k]["finish_reason"] == "length"]
    room_b = {k: a.cap2 - len(by[k]["pids"]) - len(by[k]["gids"]) - len(ga.done[k]["token_ids"]) for k in still}
    if getattr(a, "smoke_new", None):
        room_b = {k: min(v, a.smoke_new) for k, v in room_b.items()}
    for k in still:
        if room_b[k] <= 0 and k not in gb.done:
            gb.add(k, {"no_room": True, "token_ids": [], "n_tokens": 0, "finish_reason": "length"}, 0.0)
    todo = [k for k in still if k not in gb.done]
    if todo:
        R.log(f"F3 {unit} stage b: continuing {len(todo)} generations to {a.cap2} total")

        def done_b(i, o):
            gb.add(todo[i], {"no_room": False, "token_ids": o["token_ids"], "n_tokens": o["n_tokens"],
                             "finish_reason": o["finish_reason"]}, time.time() - t0)
        H.generate_stream(engine(), [by[k]["pids"] + by[k]["gids"] + ga.done[k]["token_ids"] for k in todo],
                          [SEED_B + by[k]["seed"] for k in todo], sampling, max_tokens=[room_b[k] for k in todo],
                          on_done=done_b, stop=stop, generate_fn=generate_fn,
                          on_step=lambda: res.maybe(f"stage_b {len(gb.done)}"))
    # ---------------- assemble
    rows = []
    for k, r in by.items():
        ra, rb = ga.done[k], gb.done.get(k)
        if k in still and rb is None:
            raise SystemExit(f"F3 {unit}: {k} still capped but not continued; rerun to resume")
        ids = r["gids"] + ra["token_ids"] + (rb["token_ids"] if rb else [])
        fin = rb["finish_reason"] if rb else ra["finish_reason"]
        rows.append({**{f: r[f] for f in ("id", "component", "set", "cap", "fmt", "turn", "seed") if f in r},
                     "n_prompt_tok": len(r["pids"]), "n_tokens_orig": r["n_tokens_orig"], "retok_delta": r["retok_delta"],
                     "retok_large": abs(r["retok_delta"]) > RETOK_LARGE, "cap0": r["cap0"], "n_tokens_a": ra["n_tokens"], "finish_a": ra["finish_reason"],
                     "continued_b": rb is not None, "no_room": bool(ra["no_room"] or (rb and rb["no_room"])),
                     "n_tokens": r["n_tokens_orig"] + ra["n_tokens"] + (rb["n_tokens"] if rb else 0), "finish_reason": fin, "unresolved": fin == "length",
                     "text": tok.decode(ids, skip_special_tokens=True)})
    res.now("done")
    meta = {"env_report": args.env_report or {}, "unresolved": sum(r["unresolved"] for r in rows),
            "retok_nonzero": sum(r["retok_delta"] != 0 for r in rows),
            "retok_large": [f"{r['id']}|{r['seed']}" for r in rows if r["retok_large"]], "wall_s": round(time.time() - t0, 1)}
    loc = st.write(0, 1, rows, model_repo=repo, model_sha=sha, extra_meta=meta)
    print(f"wrote {loc}: {len(rows)} rows; unresolved {meta['unresolved']}, re-tokenization differs on {meta['retok_nonzero']}")
    return 0
