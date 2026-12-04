"""F3 for M2 (nineteenth note to amendment 18): the submitted M2 scoring, on the RLVR-written A and D traces of the frozen
run that were cut off and then continued in F3.

    python -m exp.run --job F3M2 --step rlvr|dpo|sft|pair [--limit N]      (--limit: smoke only)

One process = one step. A scorer step stores M2's single-model row, with the wrap-up words for RLVR and DPO; the pair step
stores KL(RLVR || DPO) with Gate 1's detail. All scoring functions are M2's own (exp/jobs/M2_tracescore.py, unchanged).
Outputs: runs/eacl_revision_1/F3M2/<step>/<hash>/shard_000.parquet; keys and columns as in M2.
"""
import json
import os
import time
from pathlib import Path

import numpy as np

from .. import config as C
from .. import harness as H
from .. import parsers as P
from .. import resources as R
from .. import store as S
from . import F3_continue as F3
from . import M2_tracescore as M2

NS = "eacl_revision_1/F3M2"
UNIT = "frozen_k50__rlvr"                      # the 8 A and D texts are the same without top-k 50 (nineteenth note)
COMPONENTS = ("A", "D")
N_TRACES = 8
STEPS = ("rlvr", "dpo", "sft", "pair")


def add_args(p):
    p.add_argument("--step", required=True, choices=STEPS)
    p.add_argument("--chunk", type=int, default=1024)
    p.add_argument("--limit", type=int, default=None, help="smoke: first N traces")


def traces(cont, frozen, items):
    """Frozen rows with the continued text in place, scored by the frozen parser (as f3_summary.stitched_json)."""
    by = {(r["id"], r["seed"]): r for r in frozen}
    out = []
    for c in sorted(cont, key=lambda c: (c["component"], c["id"], c["seed"])):
        if c["component"] not in COMPONENTS:
            continue
        r = by[(c["id"], c["seed"])]
        if not r["hit_cap"] or not c["text"].startswith(r["raw_output"][:-20]):
            raise SystemExit(f"F3M2: the continuation of {c['id']} seed {c['seed']} does not extend its frozen trace")
        n, ended = c["n_tokens"], not c["unresolved"]
        z = P._frozen_parser().parse_generation(c["text"], items[c["id"]]["parser_kind"], n, n + 1 if ended else n, ended)
        out.append({**r, "raw_output": c["text"], "n_tokens": n, "hit_eos": ended, "status": z["status"]})
    return out


def load():
    cont, _, h = F3.source_shard("eacl_revision_1/F3", UNIT)
    frozen = json.loads(Path(C.FULL_RUN["rlvr"]).read_text(encoding="utf-8"))["rows"]
    ts = traces(cont, frozen, M2.items_by_id())
    if len(ts) != N_TRACES:
        raise SystemExit(f"F3M2: {len(ts)} traces, expected {N_TRACES}")
    return ts, h


def job_config(a, src):
    return {"job": "F3M2", "step": a.step, "source": f"runs/eacl_revision_1/F3/{UNIT}/{src}", "components": list(COMPONENTS),
            "ladder": {k: list(C.ckpt(k)) for k in M2.LADDER}, "switch_words": list(C.SWITCH_WORDS),
            "wrapup": {"primary": list(M2.WRAPUP_PRIMARY), "proxy": M2.WRAPUP_PROXY}, "kl_bins": M2.KL_BINS,
            "kl_top": M2.KL_TOP, "limit": a.limit, "version": 1}


def score_trace(step, models, tok, groups, close, item, r, chunk):
    prep = M2.prepare(tok, item, r, tok.convert_tokens_to_ids(tok.eos_token))
    if not prep["prompt_tok_match"]:
        raise SystemExit(f"F3M2: rebuilt prompt of {r['id']} differs from the stored one")
    ids, gs = prep["prompt_ids"] + prep["gen_ids"], len(prep["prompt_ids"])
    row = {"trace_ckpt": "rlvr", "id": r["id"], "seed": r["seed"], "component": r["component"], "status": r["status"],
           "n_tokens_frozen": r["n_tokens"], "n_gen_tok": prep["n_gen_tok"]}
    if step == "pair":
        out = H.score(models[0], ids, gs, pair_model=models[1], chunk=chunk)
        return {**row, "scorer_a": "rlvr", "scorer_b": "dpo", **M2.summarize(prep, out, pair=True), **M2.kl_detail(prep, out["kl"])}
    out = H.score(models[0], ids, gs, target_groups=groups, chunk=chunk)
    row.update(scorer=step, n_prompt_tok=prep["n_prompt_tok"], prompt_tok_match=True, gen_tok_match=prep["gen_tok_match"],
               sent_end_tok=prep["sent_end_tok"], **M2.summarize(prep, out))
    pc, _ = H.close_probs(models[0], ids, [gs + k for k in row["sent_next_tok"]], *close)
    return {**row, "p_close_at_sent": pc, "mean_p_close_at_sent": float(np.mean(pc)) if pc else None}


def run(args, models=None, tok=None, data=None):
    a = args.job_args
    ts, src = data or load()
    ts = ts[: a.limit]
    st = S.Store(NS, a.step, job_config(a, src))
    if st.done(0):
        print(f"F3M2 {a.step}: shard exists; skipping")
        return 0
    if tok is None:
        toks = {k: H.load_tokenizer(*C.ckpt(k)) for k in M2.LADDER}
        M2.check_same_vocab(toks)
        tok = toks["rlvr"]                                             # M2 tokenizes a trace with its writer's tokenizer
    names = ["rlvr", "dpo"] if a.step == "pair" else [a.step]
    prog = R.Progress(Path(os.environ.get("RESULTS_DIR", "sprint_out")) / NS / f"{a.step}__{st.hash}" / "progress.csv", st.hash)
    key = lambda r: f"rlvr|{r['id']}|{r['seed']}"  # noqa: E731
    cache = os.environ.get("HF_HUB_CACHE") or os.environ.get("HF_HOME") or "."
    res = R.ResLog(180, dirs=[cache])
    todo = [r for r in ts if key(r) not in prog.done]
    if todo and models is None:
        R.preflight(2 * M2.MODEL_GB * len(names), dirs=[cache])
        models = [H.load_hf(*C.ckpt(k)) for k in names]
        res.now("models loaded")
    groups, close = M2.target_groups(tok, wrapup=a.step != "sft"), H.close_ids(tok, C.THINK_END)
    by_id = M2.items_by_id()
    for r in todo:
        t0 = time.time()
        prog.add(key(r), score_trace(a.step, models, tok, groups, close, by_id[r["id"]], r, a.chunk), time.time() - t0)
        R.log(f"F3M2 {a.step}: {len(prog.done)}/{len(ts)}")
        res.maybe(f"{len(prog.done)}/{len(ts)}")
    res.now("done")
    loc = st.write(0, 1, [prog.done[key(r)] for r in ts], model_repo=";".join(C.ckpt(k)[0] for k in names),
                   model_sha=";".join(C.ckpt(k)[1] for k in names), extra_meta={"env_report": args.env_report or {}})
    print(f"wrote {loc}: {len(ts)} rows")
    return 0
