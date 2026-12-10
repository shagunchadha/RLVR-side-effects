"""F1 capability control (registration amendment 18, F1): score the finished units and compare with the developers.

    python -m exp.analysis.f1_summary [--local DIR] [--no-fetch] [--out results/eacl_revision_1/F1]

Inputs (HF dataset $HF_REPO, fetched into results/eacl_revision_1/_hf/, git-ignored):
  runs/eacl_revision_1/F1/<bench>__<ckpt>/<hash>/shard_000.parquet  final text (stage 1, or stage 1 + continuation
                                                                    to 65,536 total), one row per generation
  progress/eacl_revision_1/F1/<bench>__<ckpt>__<hash>/gen_32k.csv   stage-1 text (the generation as it stood at the
                                                                    developers' 32,768 cap)
A unit is scored only when its shard exists (unfinished units are listed as pending).

Scoring (registration, F1):
  maths  primary math-verify on the last \\boxed{} of the response (think block stripped); cross-check OLMES EM Flex
         (Minerva extraction + flex match, the developers' scorer). Per item: mean over samples (AIME avg@32).
  IF     official checkers; primary prompt-level loose; also prompt-level strict, instruction-level loose / strict.
         IFBench main = IFBench @ c94da020 (PI, Nov 28); the pinned head is reported alongside.
Comparison with the developers: like for like = Minerva flex (maths) / prompt-level loose (IF) at 32,768 (stage-1
text). |ours - developers'| > 5 points is flagged. The 65,536 numbers are reported separately.
Statistics: per-benchmark mean of per-item means with a percentile bootstrap over items (10,000, seed 20261024,
per-label generator); paired RLVR - DPO and DPO - SFT over items, bootstrap + Wilcoxon (sprint_common).
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

from . import sprint_common as SC
from ..revision import scorers as SCO

ROOT = Path(__file__).resolve().parents[2]
NS = "eacl_revision_1/F1"
BENCHES = ["math500", "aime2024", "aime2025", "ifeval", "ifbench"]
CKPTS = ["sft", "dpo", "rlvr"]
DEV = {  # registration, F1: model card and Table 24
    "sft": {"math500": 94.4, "aime2024": 69.6, "aime2025": 57.6, "ifeval": 77.9, "ifbench": 30.0},
    "dpo": {"math500": 92.4, "aime2024": 74.6, "aime2025": 62.7, "ifeval": 75.9, "ifbench": 28.3},
    "rlvr": {"math500": 95.1, "aime2024": 71.6, "aime2025": 64.6, "ifeval": 88.2, "ifbench": 41.6},
}
# Instruct ladder (amendment 19, CAP-I): the developers' Olmo 3 Instruct 7B values, report Table 26 = model card
DEV_INSTRUCT = {
    "sft": {"math500": 65.1, "aime2024": 6.7, "aime2025": 7.2, "ifeval": 81.7, "ifbench": 27.4},
    "dpo": {"math500": 79.6, "aime2024": 23.5, "aime2025": 20.4, "ifeval": 82.0, "ifbench": 29.3},
    "rlvr": {"math500": 87.3, "aime2024": 44.3, "aime2025": 32.5, "ifeval": 85.6, "ifbench": 32.3},
}
NS_INSTRUCT = "eacl_revision_1_instruct/F1"
FLAG = 5.0
MATHS = ("math500", "aime2024", "aime2025")


def items(bench):
    d = json.loads((ROOT / "items_revision" / f"F1_{bench}.json").read_text(encoding="utf-8"))
    return {it["id"]: it for it in d["items"]}


def fetch(local):
    from huggingface_hub import HfApi, hf_hub_download
    repo = SC._repo()
    files = HfApi().list_repo_files(repo, repo_type="dataset")
    want = [f for f in files if (f.startswith(f"runs/{NS}/") and f.endswith("shard_000.parquet"))
            or (f.startswith(f"progress/{NS}/") and f.endswith("gen_32k.csv"))]
    for f in sorted(want):
        hf_hub_download(repo, f, repo_type="dataset", local_dir=str(local))


def units(local):
    """{(bench, ckpt): (shard rows, {key: stage-1 row})} for every unit with a shard."""
    csv.field_size_limit(2 ** 31 - 1)
    out = {}
    for f in sorted(Path(local).glob(f"runs/{NS}/*__*/*/shard_000.parquet")):
        bench, ck = f.parts[-3].split("__")
        h = f.parts[-2]
        rows = SC.read(f)
        p = Path(local) / "progress" / NS / f"{bench}__{ck}__{h}" / "gen_32k.csv"
        s1 = {}
        if p.exists():
            with open(p, encoding="utf-8", newline="") as fh:
                for r in csv.DictReader(fh):
                    if r["config_hash"] == h:
                        s1[r["key"]] = json.loads(r["row_json"])
        out[(bench, ck)] = (rows, s1)
    return out


def score_unit(bench, rows, s1):
    """Per generation scores at 32K (stage-1 text) and 65K (final text). Returns {metric: {item id: [values]}}."""
    its = items(bench)
    per = {}

    def add(m, iid, v):
        per.setdefault(m, {}).setdefault(iid, []).append(float(v))

    for r in rows:
        it = its[r["id"]]
        r1 = s1.get(f"{r['id']}|{r['seed']}")
        t32 = r1["text"] if r1 is not None else (r["text"] if not r["continued"] else None)
        for tag, text in (("32k", t32), ("65k", r["text"])):
            if text is None:
                continue
            if bench in MATHS:
                kind = "aime" if bench.startswith("aime") else "math"
                add(f"mv_{tag}", r["id"], SCO.math_verify_correct(text, it["gold"]))
                add(f"flex_{tag}", r["id"], SCO.minerva_flex_correct(text, it["olmes_gold"], kind))
            else:
                fns = {"ifeval": [("", SCO.ifeval_scores)],
                       "ifbench": [("", SCO.ifbench_scores), ("head_", SCO.ifbench_scores_head)]}[bench]
                for pre, fn in fns:
                    o = fn(it, text)
                    add(f"{pre}prompt_loose_{tag}", r["id"], o["prompt_loose"])
                    add(f"{pre}prompt_strict_{tag}", r["id"], o["prompt_strict"])
                    add(f"{pre}inst_loose_{tag}", r["id"], np.mean(o["inst_loose"]))
                    add(f"{pre}inst_strict_{tag}", r["id"], np.mean(o["inst_strict"]))
    return {m: {i: float(np.mean(v)) for i, v in d.items()} for m, d in per.items()}


def caps(rows):
    n = len(rows)
    c32 = sum(r["finish_32k"] == "length" for r in rows)
    unres = sum(bool(r["unresolved"]) for r in rows)
    return {"n": n, "capped_32k": c32, "unresolved_65k": unres,
            "mean_tokens": float(np.mean([r["n_tokens"] for r in rows])) if n else float("nan"),
            # Instruct (amendment 19): generations containing a stray '</think>' (scored on the full text regardless)
            "with_think_tag": sum("</think>" in (r["text"] or "") for r in rows)}


def like_metric(bench):
    return "flex_32k" if bench in MATHS else "prompt_loose_32k"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", default=str(ROOT / "results" / "eacl_revision_1" / "_hf"))
    ap.add_argument("--no-fetch", action="store_true")
    ap.add_argument("--out", default=None, help="default results/eacl_revision_1/F1 (think) or .../eacl_revision_1_instruct/CAP-I")
    ap.add_argument("--ladder", default="think", choices=["think", "instruct"],
                    help="instruct = CAP-I (amendment 19): Instruct shards, Table 26 values, full-text response rule")
    a = ap.parse_args(argv)
    global NS, DEV
    if a.ladder == "instruct":
        from .. import config as C
        C.set_ladder("instruct")             # scorers: the full text is the response (no think block)
        NS, DEV = NS_INSTRUCT, DEV_INSTRUCT
        if a.local == str(ROOT / "results" / "eacl_revision_1" / "_hf"):
            a.local = str(ROOT / "results" / "eacl_revision_1_instruct" / "_hf")
    a.out = a.out or str(ROOT / "results" / ("eacl_revision_1_instruct/CAP-I" if a.ladder == "instruct" else "eacl_revision_1/F1"))
    if not a.no_fetch:
        fetch(a.local)
    us = units(a.local)
    scored, capinfo = {}, {}
    for (bench, ck), (rows, s1) in sorted(us.items()):
        print(f"scoring {bench} {ck}: {len(rows)} generations, stage-1 rows {len(s1)}", file=sys.stderr)
        scored[(bench, ck)] = score_unit(bench, rows, s1)
        capinfo[(bench, ck)] = caps(rows)

    L = ["# F1 capability control: scores so far", "",
         "Generated by `python -m exp.analysis.f1_summary`. Units without a shard are pending. Scores are percentages: "
         "the mean over items of the per-item mean over samples, with a 95% percentile bootstrap over items "
         "(10,000 resamples, seed 20261024).", ""]
    L += ["## Comparison with the developers (like for like: Minerva flex / prompt-level loose, at 32,768)", "",
          "| checkpoint | benchmark | ours @32K | developers | gap | flag (> 5) |", "|---|---|---|---|---|---|"]
    flags = []
    for ck in CKPTS:
        for b in BENCHES:
            if (b, ck) not in scored:
                L.append(f"| {ck.upper()} | {b} | pending | {DEV[ck][b]:.1f} | | |")
                continue
            d = scored[(b, ck)][like_metric(b)]
            m, lo, hi = SC.ci_mean(list(d.values()), f"F1 {b} {ck} {like_metric(b)}")
            gap = 100 * m - DEV[ck][b]
            fl = abs(gap) > FLAG
            if fl:
                flags.append((ck, b, gap))
            L.append(f"| {ck.upper()} | {b} | {100*m:.1f} [{100*lo:.1f}, {100*hi:.1f}] | {DEV[ck][b]:.1f} | "
                     f"{gap:+.1f} | {'**FLAG**' if fl else 'no'} |")
    L += ["", "## All metrics per unit", "",
          "| unit | metric | @32K | @65K |", "|---|---|---|---|"]
    for (b, ck), s in sorted(scored.items()):
        bases = sorted({m.rsplit("_", 1)[0] for m in s})
        for base in bases:
            cells = []
            for tag in ("32k", "65k"):
                d = s.get(f"{base}_{tag}")
                if not d:
                    cells.append("")
                    continue
                m, lo, hi = SC.ci_mean(list(d.values()), f"F1 {b} {ck} {base}_{tag}")
                cells.append(f"{100*m:.1f} [{100*lo:.1f}, {100*hi:.1f}]")
            L.append(f"| {b} {ck.upper()} | {base} | {cells[0]} | {cells[1]} |")
    L += ["", "## Cap hits", "", "| unit | generations | mean tokens (final) | capped at 32,768 | still capped at 65,536 (unresolved, scored as they stand) |",
          "|---|---|---|---|---|"]
    for (b, ck), c in sorted(capinfo.items()):
        L.append(f"| {b} {ck.upper()} | {c['n']} | {c['mean_tokens']:.0f} | {c['capped_32k']} ({100*c['capped_32k']/c['n']:.1f}%) | "
                 f"{c['unresolved_65k']} ({100*c['unresolved_65k']/c['n']:.1f}%) |")
    if a.ladder == "instruct":
        L += ["", "Instruct generations containing a stray `</think>` (scored on the full text, amendment 19 CAP-I): "
              + ", ".join(f"{b} {ck.upper()} {c['with_think_tag']}" for (b, ck), c in sorted(capinfo.items())) + "."]
    L += ["", "## Paired contrasts (per item; bootstrap over items, Wilcoxon)", "",
          "Primary: RLVR - DPO. Paper claim at stake: \"RLVR is no better at hard maths than its DPO parent\" is "
          "contradicted if RLVR - DPO on AIME25, AIME24 or MATH-500 has a 95% CI above 0 (primary metric, math-verify).", "",
          "| benchmark | contrast | metric | difference (points) |", "|---|---|---|---|"]
    contradict, cap_rows = [], []
    if a.ladder == "instruct":
        L[-4] = ("Primary: RL - DPO. Amendment 19 reading rule: Instruct RL \"gains capability\" if RL - DPO has a 95% CI "
                 "above 0 on at least one of MATH-500, AIME24, AIME25 (math-verify at 65,536).")
    for b in BENCHES:
        prim = [f"mv_65k", "flex_32k"] if b in MATHS else ["prompt_loose_65k", "prompt_loose_32k"]
        for x, y in (("rlvr", "dpo"), ("dpo", "sft")):
            if (b, x) in scored and (b, y) in scored:
                for met in prim:
                    r = SC.paired(scored[(b, x)][met], scored[(b, y)][met], f"F1 {b} {x}-{y} {met}")
                    r100 = {**r, "mean": 100 * r["mean"], "lo": 100 * r["lo"], "hi": 100 * r["hi"]}
                    L.append(f"| {b} | {x.upper()} - {y.upper()} | {met} | {SC.fmt(r100, 1)} |")
                    if x == "rlvr" and met == "mv_65k" and b in MATHS and r["lo"] > 0:
                        contradict.append(b)
                    if a.ladder == "instruct" and x == "rlvr" and met in ("mv_65k", "prompt_loose_65k"):
                        from . import instruct_common as IC
                        cap_rows.append(IC.row(f"CAP-{b}", f"RL - DPO on {b} ({met}, points)", r100,
                                               +1 if b in MATHS else None, "item"))
    if SCO.RETRIED or SCO.TIMEOUTS:
        cnt = lambda d: ", ".join(f"{k.lstrip('_')} {d.get(k, 0)}" for k in ("_math_verify_correct", "_minerva_flex_correct"))
        L += ["", f"Windows time limit for the maths checks (scorers.py; amendment 19 note of Dec 10): checks that ran out of "
              f"{SCO.WIN_LIMIT_S} s and were retried at {SCO.WIN_RETRY_S} s: {cnt(SCO.RETRIED)}; ran out again and counted as "
              f"not correct (as Linux's 5 s limits do): {cnt(SCO.TIMEOUTS)}."]
    L += ["", "## Status", "",
          f"- **Flags (> 5 points):** {', '.join(f'{ck.upper()} {b} ({g:+.1f})' for ck, b, g in flags) or 'none so far'}."]
    if a.ladder == "instruct":
        L += [f"- **Instruct RL gains capability (reading rule, amendment 19 section 3):** "
              f"{'yes, on ' + ', '.join(contradict) if contradict else 'not established on the units scored so far'}.", ""]
        from . import instruct_common as IC
        IC.write_rows("CAP-I", cap_rows)
    else:
        L += [f"- **Paper claim contradicted:** {', '.join(contradict) + ' (RLVR - DPO CI above 0)' if contradict else 'not on the units scored so far'}.",
              ""]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "scores_so_far.md").write_text("\n".join(L), encoding="utf-8")
    (out / "per_item_scores.json").write_text(json.dumps(
        {f"{b}__{ck}": s for (b, ck), s in scored.items()}, indent=0, sort_keys=True), encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
