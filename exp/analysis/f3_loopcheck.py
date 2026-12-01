"""F3 early-stop question (PI, Dec 1): on the F1 continuations (32,768 -> 65,536), did any generation that was LOOPING
at the 32K cap later escape the loop?

    python -m exp.analysis.f3_loopcheck        (after exp.analysis.f1_summary has fetched the F1 data into _hf)

Looping (fixed before looking at outcomes): the last W = 2,048 generated tokens at the cap are an exact repeat of a
block of period p <= 512 tokens, i.e. ids[n-W+i] == ids[n-W+i+p] for every 0 <= i < W-p, on the stage-1 token ids
stored for every capped generation (gen_32k.csv). The smallest such p is recorded. Sensitivity: W in {1024, 4096},
p <= 1024.
Escape, per looping generation (any one counts):
  - it ended on its own in stage 2 (finish_reason "stop" before 65,536);
  - it closed </think> after the cap when it had not before;
  - its score changed between 32K and 65K (maths: math-verify correct; IF: prompt-level loose).
Writes results/eacl_revision_1/F3/loopcheck.{md,json}.
"""
import json
from pathlib import Path

import numpy as np

from exp.analysis import f1_summary as F1
from exp.revision import scorers as SCO

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/eacl_revision_1/F3"
W, PMAX = 2048, 512


def loop_period(ids, w=W, pmax=PMAX):
    """Smallest p <= pmax such that the last w ids are periodic with period p; None if none (or fewer than w ids)."""
    if len(ids) < w:
        return None
    t = np.asarray(ids[-w:])
    for p in range(1, pmax + 1):
        if np.array_equal(t[:-p], t[p:]):
            return p
    return None


def gen_score(bench, it, text):
    if bench in F1.MATHS:
        return float(SCO.math_verify_correct(text, it["gold"]))
    fn = SCO.ifeval_scores if bench == "ifeval" else SCO.ifbench_scores
    return float(fn(it, text)["prompt_loose"])


def main():
    data = F1.units(F1.LOCAL if hasattr(F1, "LOCAL") else ROOT / "results/eacl_revision_1/_hf")
    rows_out = []
    for (bench, ck), (rows, s1) in sorted(data.items()):
        its = F1.items(bench)
        for r in rows:
            if not r["continued"]:
                continue
            r1 = s1[f"{r['id']}|{r['seed']}"]
            ids = r1["token_ids"]
            closed32 = "</think>" in r1["text"]
            closed65 = "</think>" in r["text"]
            sc32, sc65 = gen_score(bench, its[r["id"]], r1["text"]), gen_score(bench, its[r["id"]], r["text"])
            rows_out.append({"bench": bench, "ckpt": ck, "id": r["id"], "seed": r["seed"],
                             "period": loop_period(ids), "period_w1024": loop_period(ids, 1024),
                             "period_w4096": loop_period(ids, 4096), "period_p1024": loop_period(ids, W, 1024),
                             "ended": r["finish_reason"] == "stop", "closed32": closed32,
                             "newly_closed": closed65 and not closed32, "score32": sc32, "score65": sc65,
                             "score_changed": sc32 != sc65, "n_tokens": r["n_tokens"]})
    for r in rows_out:
        r["escaped"] = r["ended"] or r["newly_closed"] or r["score_changed"]

    def summ(sel):
        return {"n": len(sel), "ended": sum(r["ended"] for r in sel), "newly_closed": sum(r["newly_closed"] for r in sel),
                "score_changed": sum(r["score_changed"] for r in sel), "escaped": sum(r["escaped"] for r in sel)}
    looping = [r for r in rows_out if r["period"] is not None]
    other = [r for r in rows_out if r["period"] is None]
    res = {"definition": {"W": W, "pmax": PMAX}, "looping": summ(looping), "not_looping": summ(other),
           "sensitivity": {k: summ([r for r in rows_out if r[k] is not None])
                           for k in ("period_w1024", "period_w4096", "period_p1024")},
           "per_unit": {}, "escaped_looping": [r for r in looping if r["escaped"]]}
    for (bench, ck) in sorted({(r["bench"], r["ckpt"]) for r in rows_out}):
        u = [r for r in rows_out if (r["bench"], r["ckpt"]) == (bench, ck)]
        res["per_unit"][f"{bench} {ck}"] = {"capped": len(u), "looping": summ([r for r in u if r["period"] is not None]),
                                             "not_looping": summ([r for r in u if r["period"] is None])}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "loopcheck.json").write_text(json.dumps({**res, "rows": rows_out}, indent=1))
    L = ["# F1 loop check (for the F3 early-stop question)", "",
         f"Looping = the last {W} generated tokens at the 32K cap are an exact repeat of a block of period <= {PMAX} "
         "tokens (stage-1 token ids). Escape = ended on its own in stage 2, or closed </think> after the cap, or the "
         "score changed between 32K and 65K (maths: math-verify; IF: prompt-level loose).", "",
         "| capped at 32K | n | ended on its own | newly closed </think> | score changed | any escape |",
         "|---|---|---|---|---|---|"]
    for name, s in (("looping", res["looping"]), ("not looping", res["not_looping"])):
        L.append(f"| {name} | {s['n']} | {s['ended']} | {s['newly_closed']} | {s['score_changed']} | {s['escaped']} |")
    L += ["", "Sensitivity (looping under other definitions):", "", "| definition | n looping | any escape |", "|---|---|---|"]
    for k, s in res["sensitivity"].items():
        L.append(f"| {k} | {s['n']} | {s['escaped']} |")
    L += ["", "| unit | capped | looping | looping escaped | not looping | not looping escaped |", "|---|---|---|---|---|---|"]
    for k, u in res["per_unit"].items():
        L.append(f"| {k} | {u['capped']} | {u['looping']['n']} | {u['looping']['escaped']} | {u['not_looping']['n']} | "
                 f"{u['not_looping']['escaped']} |")
    if res["escaped_looping"]:
        L += ["", "Looping generations that escaped:", ""]
        L += [f"- {r['bench']} {r['ckpt']} {r['id']} seed {r['seed']}: period {r['period']}, ended {r['ended']}, "
              f"newly closed {r['newly_closed']}, score {r['score32']} -> {r['score65']}" for r in res["escaped_looping"]]
    (OUT / "loopcheck.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
