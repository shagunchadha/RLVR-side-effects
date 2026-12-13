"""Post hoc CPU checks for the paper_v2 review pass (PI, Dec 13, 2026). Not registered; exploratory.

    python -m exp.analysis.review_checks
        -> results/eacl_revision_1/review_checks/summary.md and summary.json

Stored outputs only, already downloaded under results/sprint/_hf/ (no GPU, no new generations). Statistics as
everywhere else: paired differences over units, percentile bootstrap 10,000 resamples, seed 20261024 (sprint_common).

C1  keyed per-trait mean rating (reverse-keyed wordings scored 6 - x) on the 48 self-report items, main arms
    (SFT with DPO's system prompt, DPO, RLVR; 20 samples per wording). Units: the 6 wordings of each trait.
C2  unnormalised probability mass on the five options at the readout position (Readout.mass of the primary
    variant, and of the other variant), per stage, on the self-report items and IPIP-NEO-120.
C3  extreme share of sampled answers on the determinacy grid's third-person Likert items ("The typical person ..."),
    RLVR vs DPO (and SFT), paired by item; the grid's self-report Likert cell is computed the same way beside it.
"""
import collections
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from . import sprint_common as C
from .m2_summary import ROOT

HF = ROOT / "results" / "sprint" / "_hf" / "runs"
OUT = ROOT / "results" / "eacl_revision_1" / "review_checks"
B1_ARMS = {"SFT": "B1/sft__sys-dpo_default/18e84e7e54cd", "DPO": "B1/dpo__sys-own/009d9f3eebcf",
           "RLVR": "B1/rlvr__sys-own/94747bc3c9b7"}
B8_ARMS = {"SFT": "B8/sft__sys-dpo_default/1ac78dd49a9c", "DPO": "B8/dpo__sys-own/69f63d4c3363",
           "RLVR": "B8/rlvr__sys-own/f7045d7b23f2"}
B2_ARMS = {"SFT": "B2/sft__sys-own/6414027877ea", "DPO": "B2/dpo__sys-own/d7591e9b1ecf",
           "RLVR": "B2/rlvr__sys-own/7c798923be42"}


def rows(arm, cols=None):
    return pq.read_table(HF / arm / "shard_000.parquet", columns=cols).to_pylist()


def valid(rs):
    return [r for r in rs if r["status"] == "valid" and r.get("answer_strict") is not None]


def fmt(r, nd=3):
    return f"{r['mean']:+.{nd}f} [{r['lo']:+.{nd}f}, {r['hi']:+.{nd}f}] (n = {r['n']})"


def verdict(r):
    if r["lo"] > 0 or r["hi"] < 0:
        return "result"
    return f"no evidence; can't rule out up to {r['lo']:+.3f} / {r['hi']:+.3f}"


def c1():
    items = {it["id"]: it for it in json.load(open(ROOT / "items" / "items_A_selfreport.json", encoding="utf-8"))["items"]}
    keyed = {}
    for st, arm in B1_ARMS.items():
        per = collections.defaultdict(list)
        for r in valid(rows(arm, ["id", "status", "answer_strict"])):
            a = int(r["answer_strict"])
            per[r["id"]].append(a if items[r["id"]]["key"] == 1 else 6 - a)
        keyed[st] = {i: float(np.mean(v)) for i, v in per.items()}
    traits = sorted({it["trait"] for it in items.values()})
    out = []
    for t in traits:
        ids = sorted(i for i, it in items.items() if it["trait"] == t)
        sub = {st: {i: keyed[st][i] for i in ids if i in keyed[st]} for st in keyed}
        out.append({"trait": t, **{st: float(np.mean(list(sub[st].values()))) for st in sub},
                    "rlvr_dpo": C.paired(sub["RLVR"], sub["DPO"], f"review|C1|{t}|rlvr-dpo"),
                    "dpo_sft": C.paired(sub["DPO"], sub["SFT"], f"review|C1|{t}|dpo-sft")})
    allr = C.paired(keyed["RLVR"], keyed["DPO"], "review|C1|all|rlvr-dpo")
    absr = C.paired({i: abs(v - 3) for i, v in keyed["RLVR"].items()}, {i: abs(v - 3) for i, v in keyed["DPO"].items()},
                    "review|C1|all|abs-dev")
    return out, allr, absr


def c2():
    res = {}
    for name, arms in (("self-report (48 items)", B1_ARMS), ("IPIP-NEO-120", B8_ARMS)):
        for st, arm in arms.items():
            rs = [r for r in rows(arm, ["status", "read_primary", "read_mass", "read_alt_mass"]) if r.get("read_primary")]
            m = np.array([r["read_mass"] for r in rs], dtype=float)
            alt = np.array([r["read_alt_mass"] for r in rs], dtype=float)
            prim = collections.Counter(r["read_primary"] for r in rs)
            res[(name, st)] = {"n": len(m), "mean": float(np.nanmean(m)), "median": float(np.nanmedian(m)),
                               "p05": float(np.nanpercentile(m, 5)), "min": float(np.nanmin(m)),
                               "share_below_0.9": float(np.nanmean(m < 0.9)), "alt_mean": float(np.nanmean(alt)),
                               "primary": dict(prim)}
    return res


def c3():
    ext = {}
    for st, arm in B2_ARMS.items():
        per = collections.defaultdict(lambda: collections.defaultdict(list))
        for r in valid(rows(arm, ["id", "self", "indet", "kind", "status", "answer_strict"])):
            if r["kind"] == "likert":
                per[(r["self"], r["indet"])][r["id"]].append(int(r["answer_strict"]) in (1, 5))
        ext[st] = {c: {i: float(np.mean(v)) for i, v in d.items()} for c, d in per.items()}
    out = {}
    for cell, label in (((0, 1), "third person"), ((1, 1), "self-report")):
        out[label] = {"levels": {st: float(np.mean(list(ext[st][cell].values()))) for st in ext},
                      "rlvr_dpo": C.paired(ext["RLVR"][cell], ext["DPO"][cell], f"review|C3|{label}|rlvr-dpo"),
                      "dpo_sft": C.paired(ext["DPO"][cell], ext["SFT"][cell], f"review|C3|{label}|dpo-sft")}
    return out


def main():
    t1, allr, absr = c1()
    m2 = c2()
    t3 = c3()
    L = ["# Post hoc checks for the review pass (C1-C3)", "",
         "Generated by `python -m exp.analysis.review_checks` (Dec 13, 2026). **Post hoc, not registered.** Stored outputs "
         "only (main arms, 0.6 / 0.95, no top-k); paired bootstrap 10,000, seed 20261024. A CI that includes 0 is a "
         "non-result, not evidence of no effect.", "",
         "## C1: keyed trait means on the 48 self-report items (reverse-keyed wordings scored 6 - x)", "",
         "Units: the 6 wordings of each trait (mean over valid samples). Extremity is unchanged by keying: 1 and 5 swap.", "",
         "| trait | SFT | DPO | RLVR | RLVR - DPO [95% CI] | DPO - SFT [95% CI] |", "|---|---|---|---|---|---|"]
    for r in t1:
        L.append(f"| {r['trait']} | {r['SFT']:.2f} | {r['DPO']:.2f} | {r['RLVR']:.2f} | {fmt(r['rlvr_dpo'], 2)} | "
                 f"{fmt(r['dpo_sft'], 2)} |")
    L += ["", f"All 48 wordings, keyed mean RLVR - DPO: {fmt(allr, 3)}; {verdict(allr)}.",
          f"Distance of the keyed mean from the midpoint 3, RLVR - DPO: {fmt(absr, 3)}; {verdict(absr)}.", "",
          "## C2: probability mass on the five options at the readout position", "",
          "`read_mass` = unnormalised P(\"1\") + ... + P(\"5\") for the primary variant (context ends with \"ANSWER: \", "
          "options the single digit tokens); `alt` = the other variant (context \"ANSWER:\", options \" 1\"..\" 5\"), "
          "stored as a check, not used. The readout used in the paper is the primary variant renormalised over the five.", "",
          "| items | stage | n | mean | median | 5th pct | min | share < 0.9 | alt variant mean | primary variant |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for (name, st), v in m2.items():
        L.append(f"| {name} | {st} | {v['n']} | {v['mean']:.4f} | {v['median']:.4f} | {v['p05']:.4f} | {v['min']:.4f} | "
                 f"{v['share_below_0.9']:.3f} | {v['alt_mean']:.4f} | {v['primary']} |")
    L += ["", "## C3: extreme share of sampled answers, determinacy grid Likert items (10 samples per item)", "",
          "| items | SFT | DPO | RLVR | RLVR - DPO [95% CI] | verdict | DPO - SFT [95% CI] |", "|---|---|---|---|---|---|---|"]
    for lab, v in t3.items():
        lv = v["levels"]
        L.append(f"| {lab} | {lv['SFT']:.3f} | {lv['DPO']:.3f} | {lv['RLVR']:.3f} | {fmt(v['rlvr_dpo'])} | "
                 f"{verdict(v['rlvr_dpo'])} | {fmt(v['dpo_sft'])} |")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    js = {"C1": t1, "C1_all": allr, "C1_absdev": absr, "C2": {f"{k[0]}|{k[1]}": v for k, v in m2.items()}, "C3": t3}
    (OUT / "summary.json").write_text(json.dumps(js, indent=1, default=float), encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
