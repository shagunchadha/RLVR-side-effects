"""F3 for M2 (nineteenth note to amendment 18): the M2 reports with the 8 continued RLVR traces in place, old against new.

    HF_REPO=<owner>/rlvr-se-runs python -m exp.analysis.f3_m2 [--check-only]
        -> results/eacl_revision_1/F3/m2_rescored.md

1. The submitted summary code must reproduce the committed M2 numbers from the stored per-trace rows.
2. On the sentence ends a continued trace shares with the text already scored, the new scores must agree with the submitted
   ones (P(switch word) within 0.002, KL within 5%), or the script stops.
3. The 8 rows replace the submitted ones; the same code runs again; every number is compared (f3_summary.diff_md).
"""
import argparse
import contextlib
import csv
import io
import json
import re
import tempfile
from pathlib import Path

import numpy as np

from . import f3_summary as F3S
from . import gate1_b2, gate1_m2, m2_summary
from . import sprint_common as C

M2DIR = C.ROOT / "results" / "sprint" / "M2"
OUT = C.ROOT / "results" / "eacl_revision_1" / "F3" / "m2_rescored.md"
LABELS = {"rlvr": ("rlvr", "rlvr_wrapup"), "dpo": ("dpo", "dpo_wrapup"), "sft": ("sft",),
          "pair": ("pair_rlvr_dpo", "pair_rlvr_dpo_kldetail")}
TOL_SWITCH, TOL_KL, EDGE, OLD_CAP, N = 0.002, 0.05, 50, 4000, 8
SCI = re.compile(r"[+\-]?\d+(?:\.\d+)?e[+\-]\d+")


def plain(md):
    """Scientific notation written out and bold removed, so that diff_md reads it."""
    def f(m):
        s, e = m.group(0).split("e")
        d = len(s.split(".")[1]) if "." in s else 0
        return f"{float(m.group(0)):{'+' if s[0] == '+' else ''}.{max(0, d - int(e))}f}"
    return SCI.sub(f, md.replace("**", ""))


def reports(S, tmp):
    """{name: markdown} of the three M2 reports, from {label: {key: row}}."""
    tmp = Path(tmp)
    for lab, rows in S.items():
        (tmp / lab).mkdir(parents=True, exist_ok=True)
        with open(tmp / lab / "progress_shard0of1.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["config_hash", "key", "seconds", "row_json"])
            w.writerows(["x", k, "0", json.dumps(r)] for k, r in rows.items())
    with contextlib.redirect_stdout(io.StringIO()):
        m2_summary.main(["--dir", str(tmp), "--out", str(tmp)])
        gate1_m2.main(["--dir", str(tmp), "--out", str(tmp / "gate1_m2.md")])
        gate1_b2.main(["--m2", str(tmp), "--out", str(tmp / "gate1_b2.md")])
    return cut({n: (tmp / f"{n}.md").read_text(encoding="utf-8") for n in ("m2_summary", "gate1_m2", "gate1_b2")})


def cut(md):
    """Without the parts M2 does not enter (PH, in gate1_b2) or that were never committed (gate1_m2 part 3, the same KL rows
    as gate1_b2 F2)."""
    head = re.compile(r"^Scorer files:.*$", re.M)                        # lists every file present, so it varies
    return {"m2_summary": head.sub("", md["m2_summary"]), "gate1_m2": md["gate1_m2"].split("## 3. ")[0],
            "gate1_b2": md["gate1_b2"].split("## F3. ")[0]}


def shared(old, new, feat):
    """Means of a per-sentence feature over the sentence ends both rows have, before the old cut."""
    a, b = (dict(zip(r["sent_next_tok"], r[f"{feat}_at_sent"])) for r in (old, new))
    ks = [k for k in a if k in b and k < OLD_CAP - EDGE]
    if len(ks) < 10:
        raise SystemExit(f"F3 M2: only {len(ks)} shared sentence ends in {new['id']}")
    return float(np.mean([a[k] for k in ks])), float(np.mean([b[k] for k in ks])), len(ks)


def check_shared(S, new):
    """Table rows (step, trace, n, old, new); stops on a disagreement."""
    out, bad = [], []
    for step, rows in new.items():
        feat = "kl" if step == "pair" else "p_switch"
        for k, r in rows.items():
            o, n, m = shared(S[LABELS[step][0]][k], r, feat)
            out.append((step, k, m, o, n))
            if abs(n - o) > (TOL_KL * o if step == "pair" else TOL_SWITCH):
                bad.append(out[-1])
    if bad:
        raise SystemExit(f"F3 M2: the new scores do not match the submitted ones on the shared text; tell the PI: {bad}")
    return out


def merge(S, new):
    out = {lab: dict(rows) for lab, rows in S.items()}
    for step, rows in new.items():
        if len(rows) != N:
            raise SystemExit(f"F3 M2: {len(rows)} rows for {step}, expected {N}")
        for lab in LABELS[step]:
            for k, r in rows.items():
                if k not in out[lab] or out[lab][k]["status"] == "valid":
                    raise SystemExit(f"F3 M2: {k} in {lab} is not a cut-off trace")
                out[lab][k] = r
    return out


def submitted():
    d = {}
    for f in C.fetch("progress/M2/", ".csv"):
        d[f.parent.name] = f.parent.parent
    root, = set(d.values())
    S = m2_summary.load(root)
    if set(S) != {x for v in LABELS.values() for x in v}:
        raise SystemExit(f"F3 M2: unexpected M2 files {sorted(S)}")
    return S


def rescored():
    out = {}
    for step in LABELS:
        fs = C.fetch(f"runs/eacl_revision_1/F3M2/{step}/")
        if len(fs) != 1:
            raise SystemExit(f"F3 M2: {len(fs)} shards for {step}, expected 1")
        out[step] = {f"rlvr|{r['id']}|{r['seed']}": r for r in C.read(fs[0])}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check-only", action="store_true", help="only step 1 (no rescored rows needed)")
    a = ap.parse_args(argv)
    S = submitted()
    with tempfile.TemporaryDirectory() as t:
        old = reports(S, Path(t) / "old")
        com = cut({n: (M2DIR / f"{n}.md").read_text(encoding="utf-8") for n in old})
        for n in old:
            if old[n].split() != com[n].split():
                x = next((p, q) for p, q in zip(com[n].splitlines(), old[n].splitlines()) if p.split() != q.split())
                raise SystemExit(f"F3 M2: {n} is not reproduced: {x}")
        print("the submitted M2 reports are reproduced")
        if a.check_only:
            return 0
        new = rescored()
        chk = check_shared(S, new)
        now = reports(merge(S, new), Path(t) / "new")
    recs = [r for n in old for r in F3S.diff_md(n, plain(old[n]), plain(now[n])) if "[" in r["old"] or r["why"]]
    ch = [r for r in recs if r["why"]]
    L = ["# M2 with the continued RLVR traces, old against new", "",
         "Generated by `exp/analysis/f3_m2.py` (nineteenth note to amendment 18). 8 of the RLVR-written traces (5 self-report, "
         "3 commonsense) were cut off and left out of every M2 test; they now enter with their full text. The submitted reports "
         "are reproduced first.", "",
         f"**{len(ch)} of {len(recs)} numbers with a CI changed** (new estimate outside the submitted CI, or a changed verdict).", "",
         "## Scores on the text both runs scored", "",
         "| scorer | trace | sentence ends | submitted | now |", "|---|---|---|---|---|"]
    L += [f"| {s} | {k.replace('|', ' ')} | {m} | {o:.5f} | {n:.5f} |" for s, k, m, o, n in chk]
    L += ["", "Scorer rows: mean P(switch word). `pair` rows: mean KL(RLVR \\|\\| DPO).", ""]
    for title, rs in (("## Changed numbers", ch), ("## Every number with a CI", recs)):
        L += [title, "", "| report | section | quantity | column | submitted | now | changed |", "|---|---|---|---|---|---|---|"]
        L += ["| " + " | ".join(str(r[c]).replace("|", "\\|") for c in ("job", "section", "quantity", "column", "old", "new", "why")) + " |"
              for r in rs] + [""]
    OUT.write_text("\n".join(L), encoding="utf-8", newline="\n")
    print(f"{len(ch)} of {len(recs)} changed -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
