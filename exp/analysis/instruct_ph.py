"""PH-I summary (registration amendment 19, Tier 3, and its Dec 3 note): who carries length and extremity, the text or the model?

    HF_REPO=<owner>/rlvr-se-runs python -m exp.analysis.instruct_ph [--no-fetch]
        -> results/eacl_revision_1_instruct/PH/summary.md and rows.json

Think's own F3 and F3b tables (exp/analysis/gate1_b2.py: f3, f3b) on the Instruct shards, unchanged: "think tokens" there are
pre-answer tokens here, RLVR = Instruct RL. The section 3 rows are taken at the 50% cut on A:
  text share  (L[DPO cont, RL prefix] - L[DPO, DPO]) / (L[RL, RL] - L[DPO, DPO]); registered <= 0.2 (length lives in the policy).
              On Instruct RL writes LESS than DPO, so both terms are negative; the share keeps its meaning only if L[RL, RL] and
              L[DPO, DPO] differ, so it is not read when the CI of that difference includes 0.
  extremity   continuing-model effect on P(extreme), RL - DPO, on each prefix source; registered > 0 on both.
"""
import argparse
import collections
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

from . import gate1_b2 as G
from . import instruct_common as IC
from . import sprint_common as SC
from .instruct_tier2 import custom, rows_of, shards, table

CELLS = [("rlvr", "rlvr"), ("dpo", "rlvr"), ("rlvr", "dpo"), ("dpo", "dpo")]        # (continuing model, prefix source)


def cells(rows, comp, cut, value):
    """{(cont, prefix): {unit: mean}} of value(row) (None = undefined) at one component and cut."""
    c = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        if r["component"] == comp and abs(r["cut"] - cut) < 1e-9:
            v = value(r)
            if v is not None:
                c[(r["cont_ckpt"], r["prefix_src"])][G.unit(r)].append(v)
    return {k: {u: float(np.mean(v)) for u, v in c[k].items()} for k in CELLS}


def ext(r):
    return None if r["status"] != "valid" or r["answer"] is None else float(r["answer"] in ("1", "5"))


def text_share(m, label):
    us = sorted(set.intersection(*[set(m[k]) for k in CELLS]))
    M = np.array([[m[k][u] for k in CELLS] for u in us])
    f = lambda x: (x[..., 1] - x[..., 3]) / (x[..., 0] - x[..., 3])  # noqa: E731
    idx = SC.DI.make_rng(label).integers(0, len(us), size=(SC.DI.N_BOOT, len(us)))
    lo, hi = np.percentile(f(M[idx].mean(1)), [2.5, 97.5])
    own = SC.paired(m[("rlvr", "rlvr")], m[("dpo", "dpo")], label + "|own")
    return {"mean": float(f(M.mean(0))), "lo": float(lo), "hi": float(hi), "n": len(us), "own_gap": own, "levels": M.mean(0).tolist()}


def share_verdict(s):
    """Registered reading (amendment 4): <= 0.2 the policy, >= 0.5 the text. Not read without an established length gap."""
    if s["own_gap"]["lo"] <= 0 <= s["own_gap"]["hi"]:
        return "not read (no length gap between RL and DPO to share out)"
    return "replicates" if s["hi"] <= 0.2 else "opposite (the text)" if s["lo"] >= 0.5 else "does not replicate (CI not below 0.2)"


def analyse(rows):
    R = []
    s = text_share(cells(rows, "A", 0.5, lambda r: r["remaining_think_tok"]), "PHI|share|A|0.5")
    R.append(custom("PH-share", "the length lives in the policy, not the text: text share <= 0.2 (A, 50% cut)", s["mean"], s["lo"], s["hi"], share_verdict(s),
                    "submitted: length in the policy (share <= 0.2)", n=s["n"],
                    note=f"RL - DPO remaining tokens, each on its own prefix: {s['own_gap']['mean']:+.1f} [{s['own_gap']['lo']:+.1f}, {s['own_gap']['hi']:+.1f}]"))
    m = cells(rows, "A", 0.5, ext)
    for src, name in (("rlvr", "RL"), ("dpo", "DPO")):
        e = SC.paired(m[("rlvr", src)], m[("dpo", src)], f"PHI|ext|{src}")
        R.append(IC.row(f"PH-ext-{src}", f"continuing-model effect on P(extreme), RL - DPO, on {name} prefixes (A, 50% cut)", e, +1, "wording"))
    return R


def availability(rows):
    out = ["| component | cut | " + " | ".join(f"{s} prefixes" for s in ("RL", "DPO")) + " |", "|---|---|---|---|"]
    for comp in "AD":
        for cut in (0.25, 0.5, 0.75):
            n = [len({r["id"] for r in rows if r["component"] == comp and abs(r["cut"] - cut) < 1e-9 and r["prefix_src"] == s}) for s in ("rlvr", "dpo")]
            out.append(f"| {comp} | {cut:.0%} | {n[0]} of {48 if comp == 'A' else 50} | {n[1]} of {48 if comp == 'A' else 50} |")
    return out


def think_tables():
    """gate1_b2's F3 and F3b tables on the Instruct shards (its functions read <dir>/../runs/<ckpt>/<hash>/shard_000.parquet)."""
    with tempfile.TemporaryDirectory() as t:
        for ck in ("rlvr", "dpo"):
            d = Path(t) / "runs" / ck / "x"
            d.mkdir(parents=True)
            shutil.copy(shards("PH", ck)[0], d / "shard_000.parquet")
        L = G.f3(Path(t) / "partial", [])
        return G.f3b(Path(t) / "partial", L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-fetch", action="store_true")
    a = ap.parse_args(argv)
    if not a.no_fetch:
        IC.fetch([f"runs/{IC.NS}/PH/"], suffixes=(".parquet",))
    got = {ck: rows_of("PH", ck) for ck in ("rlvr", "dpo")}
    if not all(got.values()):
        raise SystemExit("PH-I: both continuing models are needed")
    rows = got["rlvr"] + got["dpo"]
    R = analyse(rows)
    IC.write_rows("PH", R)
    L = ["# PH-I: prefix handoff, Olmo 3 7B Instruct", "",
         "Generated by `python -m exp.analysis.instruct_ph`. Registration: amendment 19 (Tier 3) and its Dec 3 note. Material: B1-I (A) and B5-I (D) "
         "pre-answer text, cut at the first sentence start at or after 25 / 50 / 75%, continued by RL and by DPO, 3 seeds. Exploratory, as Think's.", "",
         *table(R), "", "## Prefixes available (short responses have few sentence starts; missing cuts are skipped, as registered)", "",
         *availability(rows), "", "Think's tables on these data (think tokens = pre-answer tokens, RLVR = Instruct RL):", "", *think_tables()]
    (IC.IROOT / "PH" / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
