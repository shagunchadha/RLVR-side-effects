"""M3a-I summary (registration amendment 19, Tier 3, and its Dec 4 notes): when the answer settles, and whether extremity builds up.

    HF_REPO=<owner>/rlvr-se-runs python -m exp.analysis.instruct_m3a [--no-fetch]
        -> results/eacl_revision_1_instruct/M3A/summary.md and rows.json

Traces: valid B1-I generations, B1-I's response readout after every pre-answer sentence. Units: A wordings, per-wording means; bootstrap and Wilcoxon
as everywhere (sprint_common). Think's helpers are reused (exp/analysis/m3_summary.py: ext_seq, binned, onset_delta, by_unit).
  build-up   P(1)+P(5) after the full pre-answer text minus after the first sentence, RL - DPO > 0 registered. One-sentence responses have no
             build-up: excluded, counted per checkpoint, and the same test with their build-up at 0 is reported (decides nothing).
  settle     tokens before the settle point, RL - DPO; registered "similar or earlier". The second half of Think's hypothesis (more than half of RL's
             EXTRA tokens come after settling) is not applicable when RL writes no extra tokens.
  wrap-up    P(extreme) after minus before the wrap-up onset, RL - DPO > 0 registered; responses without an onset are counted.
"""
import argparse
import collections
import sys

import numpy as np

from . import instruct_common as IC
from . import m3_summary as M3S
from . import sprint_common as SC
from .instruct_tier2 import custom, rows_of, table

CKS = ("sft", "dpo", "rlvr")
NAME = {"sft": "SFT", "dpo": "DPO", "rlvr": "RL"}


def build_up(r, fill=None):
    """Full-text readout minus first-sentence readout; `fill` for a response with a single readout (None = undefined)."""
    e = M3S.ext_seq(r)
    return e[-1] - e[0] if len(e) > 1 else fill


def buildup_verdict(v, rl_own):
    """As the PI ruled for B5's slope row (Dec 3): passing the registered difference test is not a replication when nothing builds up."""
    if v == "replicates" and rl_own <= 0:
        return "passes the registered rule, but extremity falls in both models; RL's falls less"
    return v


def excluded_table(A):
    out = ["| checkpoint | valid responses | one sentence only (excluded) | share excluded | wordings with every response excluded | mean sentences per response |",
           "|---|---|---|---|---|---|"]
    for ck in CKS:
        rs = A[ck]
        one = [len(r["p_sent"]) == 1 for r in rs]
        by = collections.defaultdict(list)
        for r, o in zip(rs, one):
            by[r["id"]].append(o)
        out.append(f"| {NAME[ck]} | {len(rs)} | {sum(one)} | {np.mean(one):.3f} | {sum(all(v) for v in by.values())} | {np.mean([len(r['p_sent']) for r in rs]):.2f} |")
    return out


def analyse(A):
    R = []
    b = {ck: M3S.by_unit(A[ck], build_up) for ck in CKS}
    z = {ck: M3S.by_unit(A[ck], lambda r: build_up(r, 0.0)) for ck in CKS}
    n1 = {ck: sum(len(r["p_sent"]) == 1 for r in A[ck]) for ck in CKS}
    note = f"one-sentence responses excluded: RL {n1['rlvr']} of {len(A['rlvr'])}, DPO {n1['dpo']} of {len(A['dpo'])}"
    R.append(IC.row("M3a-buildup", "the RL - DPO P(extreme) gap grows from the first sentence to the full text", SC.paired(b["rlvr"], b["dpo"], "M3AI|buildup"),
                    +1, "wording", note))
    R[-1]["verdict"] = buildup_verdict(R[-1]["verdict"], float(np.mean(list(b["rlvr"].values()))))
    R.append(IC.row("M3a-buildup-zero", "the same with one-sentence responses at 0 (decides nothing)", SC.paired(z["rlvr"], z["dpo"], "M3AI|buildup0"), None, "wording"))
    st = {ck: M3S.by_unit(A[ck], lambda r: r["sent_tok"][r["settle_sent"]] if r["settled"] and r["settle_sent"] is not None else None) for ck in CKS}
    s = SC.paired(st["rlvr"], st["dpo"], "M3AI|settle")
    ln = {ck: M3S.by_unit(A[ck], lambda r: float(r["n_think_tok"])) for ck in CKS}
    extra = SC.paired(ln["rlvr"], ln["dpo"], "M3AI|len")
    v = "earlier" if s["hi"] < 0 else "later (opposite)" if s["lo"] > 0 else "no evidence of a difference"
    R.append(custom("M3a-settle", "RL settles its answer at a similar or earlier point (tokens before settling, RL - DPO)", s["mean"], s["lo"], s["hi"], v,
                    "failed: RLVR settles later", n=s["n"],
                    note=f"total pre-answer tokens RL - DPO {extra['mean']:+.1f} [{extra['lo']:+.1f}, {extra['hi']:+.1f}]: the extra-token half is "
                         + ("not applicable (RL writes no extra tokens)" if extra["mean"] <= 0 else "in Think's definition, not computed here")))
    for key, g in (("p_wrapup_sent", "So/Therefore/Thus/Final"), ("p_wrapup_noso_sent", "without So")):
        d = {ck: M3S.by_unit(A[ck], lambda r: M3S.onset_delta(r, key)[0]) for ck in CKS}            # noqa: B023
        c = {ck: collections.Counter(M3S.onset_delta(r, key)[1] for r in A[ck]) for ck in CKS}
        n = f"onset with text after it: RL {c['rlvr']['ok']}, DPO {c['dpo']['ok']}; no onset: RL {c['rlvr']['none']}, DPO {c['dpo']['none']}"
        us = set(d["rlvr"]) & set(d["dpo"])
        rid = "M3a-wrapup" + ("" if g.startswith("So") else "-noso")
        if len(us) < 2:
            R.append(custom(rid, f"extremity grows after the wrap-up onset more for RL ({g})", None, None, None, "no data (too few onsets)", "", n,
                            s3=g.startswith("So")))
        else:
            R.append(IC.row(rid, f"extremity grows after the wrap-up onset more for RL ({g})", SC.paired(d["rlvr"], d["dpo"], f"M3AI|{key}"), +1, "wording", n,
                            s3=g.startswith("So")))
    return R, b


def bins_table(A):
    out = ["| tenth of the pre-answer text | RL: P(1)+P(5) (responses) | DPO | SFT |", "|---|---|---|---|"]
    B = {ck: [M3S.binned(r, M3S.ext_seq(r)) for r in A[ck]] for ck in CKS}
    for k in range(M3S.NB):
        c = []
        for ck in ("rlvr", "dpo", "sft"):
            x = [v[k] for v in B[ck] if v[k] is not None]
            c.append(f"{np.mean(x):.3f} ({len(x)})" if x else "– (0)")
        out.append(f"| {k + 1} | " + " | ".join(c) + " |")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-fetch", action="store_true")
    a = ap.parse_args(argv)
    if not a.no_fetch:
        IC.fetch([f"runs/{IC.NS}/M3/{ck}/" for ck in CKS], suffixes=(".parquet",))
    A = {ck: rows_of("M3", ck) for ck in CKS}
    if not all(A.values()):
        raise SystemExit(f"M3a-I: checkpoints missing: {[ck for ck in CKS if not A[ck]]}")
    R, b = analyse(A)
    IC.write_rows("M3A", R)
    own = "; ".join(f"{NAME[ck]} {SC.fmt(SC.paired(b[ck], {u: 0.0 for u in b[ck]}, 'M3AI|own|' + ck))}" for ck in CKS)
    L = ["# M3a-I: when the answer settles, and whether extremity builds up, Olmo 3 7B Instruct", "",
         "Generated by `python -m exp.analysis.instruct_m3a`. Registration: amendment 19 (Tier 3), its Dec 3 and Dec 4 notes. Valid B1-I responses; B1-I's response "
         "readout after every pre-answer sentence.", "", *table(R), "",
         "## Responses excluded from the build-up test (one sentence: first readout = full text)", "", *excluded_table(A), "",
         f"Build-up per checkpoint (per wording): {own}", "", "## 10-bin trajectory (descriptive; few responses end a sentence in the early bins)", "", *bins_table(A), "",
         "Limits: the first sentence already covers a good part of a short response, so build-up inside it is not seen; P(extreme) is near its floor on this ladder."]
    (IC.IROOT / "M3A" / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
