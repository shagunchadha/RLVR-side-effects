"""F2 step 0 verdict: does the vLLM eager hook path reproduce the submitted M5 numbers (Table 8, Figure 3b)?
(registration amendment 18, F2; third Dec 1 note, PI)

    HF_REPO=<owner>/rlvr-se-runs python -m exp.analysis.f2_m5repro [--null-only]
        -> results/eacl_revision_1/F2/m5repro.md (+ .json)

The 31 numbers: Table 8, nine conditions x (delta A think tokens, delta D think tokens, delta A readout P(1)+P(5)),
each vs the model's own seed-0 baseline, paired by item (exp.analysis.m5_summary's labels, so the submitted CIs are
the paper's); Figure 3b, mean A think tokens of RLVR seed 0, RLVR seed 1 ("seed 2" in the figure), RLVR ablated and
DPO, with a percentile bootstrap CI over the 24 A items.
Miss: the vLLM run's estimate lies outside the submitted 95% CI.
Threshold: under the fresh-run model (an independent rerun of the same design with the same per-item distribution),
a simulated rerun estimate is theta_b + theta_b' - theta_hat, with b, b' two independent joint resamples of the
submitted A and D items (the same draw for all 31 numbers, so their dependence through shared generations is kept);
misses are counted against the fixed submitted CIs. 10,000 simulated reruns (per-label generator, seed 20261024);
the threshold is the 95th percentile of the simulated miss count. Binomial(31, 0.17) (= 9) is reported beside it.
Must-not-reverse (PI, Dec 1; replaces a one-sided-CI reading): the vLLM run fails whatever the miss count if a paper
claim breaks in it: ablation delta A tokens >= 0; Figure 3b, the RLVR-ablated length's CI lies entirely above DPO's;
ablation delta P(extreme) < 0 with its CI below 0 (the registered F2 rule); RLVR -offset or DPO +offset (alpha 1)
delta P(extreme) <= 0. (CIs here are the vLLM run's own.)
Pass: misses <= the resampled threshold and no claim breaks. Every miss is listed either way.
"""
import argparse
import json
import sys

import numpy as np

from . import sprint_common as C

ROWS = [("rlvr_base_s1", "rlvr_base_s0", "RLVR, new seed only"),
        ("rlvr_ablate_backtrack", "rlvr_base_s0", "RLVR, ablate backtracking"),
        ("rlvr_minus_offset_1.0", "rlvr_base_s0", "RLVR, -offset (α = 1)"),
        ("dpo_plus_offset_1.0", "dpo_base_s0", "DPO, +offset (α = 1)"),
        ("dpo_plus_offset_2.0", "dpo_base_s0", "DPO, +offset (α = 2)")] + \
       [(f"dpo_patch_L{li}", "dpo_base_s0", f"DPO, patch RLVR prompt, layer {li}") for li in (4, 11, 15, 19)]
COLS = [("lenA", "think_tok", "A"), ("lenD", "think_tok", "D"), ("rext", "read_ext", "A")]
FIG = [("rlvr_base_s0", "RLVR"), ("rlvr_base_s1", "RLVR seed 2"), ("rlvr_ablate_backtrack", "RLVR ablated"),
       ("dpo_base_s0", "DPO")]
# claims that must not break in the vLLM run: name -> test on the vLLM estimates {name: (est, lo, hi)} -> True = breaks
MUST = {"ablation Δ A tokens >= 0": lambda E: E["rlvr_ablate_backtrack|lenA"][0] >= 0,
        "Fig. 3b: RLVR-ablated CI entirely above DPO's":
            lambda E: E["fig3b|rlvr_ablate_backtrack"][1] > E["fig3b|dpo_base_s0"][2],
        "ablation Δ P(extreme) < 0 with CI below 0":
            lambda E: E["rlvr_ablate_backtrack|rext"][0] < 0 and E["rlvr_ablate_backtrack|rext"][2] < 0,
        "RLVR −offset (α = 1) Δ P(extreme) <= 0": lambda E: E["rlvr_minus_offset_1.0|rext"][0] <= 0,
        "DPO +offset (α = 1) Δ P(extreme) <= 0": lambda E: E["dpo_plus_offset_1.0|rext"][0] <= 0}
NSIM = 10000


def load(prefix, version=None):
    """The shard under prefix (for the vLLM reproduction: the one whose job config has this version)."""
    import pyarrow.parquet as pq
    f = C.fetch(prefix)
    if version is not None:
        f = [x for x in f if json.loads(pq.ParquetFile(x).schema_arrow.metadata.get(b"config", b"{}")).get("version") == version]
    if not f:
        return None
    rows = C.read(f[0], ["condition", "id", "component", "think_tok", "read_ext"])
    by = {}
    for r in rows:
        by.setdefault(r["condition"], {})[r["id"]] = r
    return by


def per_item(by):
    """{number name: (unit kind 'A'/'D', {item: value})}: per-item paired differences or levels."""
    out = {}
    for c, base, _ in ROWS:
        for lab, col, comp in COLS:
            v = {u: float(by[c][u][col]) - float(by[base][u][col]) for u in by[c]
                 if by[c][u]["component"] == comp and u in by[base]
                 and by[c][u][col] is not None and by[base][u][col] is not None}
            out[f"{c}|{lab}"] = (comp, v)
    for c, _ in FIG:
        out[f"fig3b|{c}"] = ("A", {u: float(r["think_tok"]) for u, r in by[c].items() if r["component"] == "A"})
    return out


def estimates(P, label_of):
    """{name: (est, lo, hi)} with the submitted labels (Table 8 = m5_summary's)."""
    out = {}
    for n, (_k, v) in P.items():
        x = np.array([v[u] for u in sorted(v)])
        out[n] = C.ci_mean(x, label_of(n))
    return out


def label_of(n):
    c, lab = n.split("|")
    return f"M5|fig3b|{lab}" if c == "fig3b" else f"M5|{c}|{lab}"


def miss_side(est, lo, hi):
    return "hi" if est > hi else "lo" if est < lo else None


def null_misses(P, cis, nsim=NSIM):
    """Simulated miss counts of an independent rerun (fresh-run model; module docstring)."""
    ids = {k: sorted({u for kk, v in P.values() if kk == k for u in v}) for k in ("A", "D")}
    rng = C.DI.make_rng("F2R|null")
    draws = [{k: rng.integers(0, len(ids[k]), size=(nsim, len(ids[k]))) for k in ids} for _ in range(2)]
    counts = np.zeros(nsim, dtype=int)
    for n, (k, v) in P.items():
        col = np.array([v.get(u, np.nan) for u in ids[k]])
        th = np.nanmean(col)
        t1 = np.nanmean(col[draws[0][k]], axis=1)
        t2 = np.nanmean(col[draws[1][k]], axis=1)
        new = t1 + t2 - th
        _e, lo, hi = cis[n]
        counts += ((new < lo) | (new > hi)).astype(int)
    return counts


def binom_q95(n=31, p=0.17):
    from math import comb
    acc = 0.0
    for k in range(n + 1):
        acc += comb(n, k) * p ** k * (1 - p) ** (n - k)
        if acc >= 0.95:
            return k


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--null-only", action="store_true", help="threshold from the submitted shard only")
    ap.add_argument("--version", type=int, default=2, help="F2R job version (1: no top-k, 2: top-k 50 as submitted)")
    ap.add_argument("--out", default="m5repro")
    a = ap.parse_args(argv)
    sub = load("runs/M5/")
    Ps = per_item(sub)
    cis = estimates(Ps, label_of)
    counts = null_misses(Ps, cis)
    thr = int(np.percentile(counts, 95))
    res = {"n_numbers": len(Ps), "threshold_resampled_p95": thr, "threshold_binomial": binom_q95(len(Ps)),
           "null_mean_misses": float(counts.mean()), "submitted": {n: list(v) for n, v in cis.items()}}
    L = ["# F2 step 0: M5 reproduction on the vLLM eager hook path", "",
         "Generated by `python -m exp.analysis.f2_m5repro`. Rule: registration amendment 18, third Dec 1 note.", "",
         f"- Numbers compared: {len(Ps)} (Table 8: 27; Figure 3b: 4).",
         f"- Miss threshold: **{thr}** (95th percentile of {NSIM:,} simulated independent reruns; mean "
         f"{counts.mean():.1f} misses); Binomial({len(Ps)}, 0.17) gives {res['threshold_binomial']}.", ""]
    new = None if a.null_only else load("runs/eacl_revision_1/F2/M5repro/", a.version)
    if new is None:
        L.append("vLLM run: pending." if not a.null_only else "Threshold only (--null-only).")
    else:
        Pn = per_item(new)
        est = {n: C.ci_mean(np.array([v[u] for u in sorted(v)]), "F2R|" + label_of(n)) for n, (_k, v) in Pn.items()}
        L += ["| number | submitted [95% CI] | vLLM [95% CI] | miss |", "|---|---|---|---|"]
        misses = []
        for n in Ps:
            e, lo, hi = cis[n]
            ne = est[n]
            side = miss_side(ne[0], lo, hi)
            if side:
                misses.append(n)
            nd = 0 if not n.endswith("rext") else 3
            L.append(f"| {n} | {e:+.{nd}f} [{lo:+.{nd}f}, {hi:+.{nd}f}] | {ne[0]:+.{nd}f} [{ne[1]:+.{nd}f}, {ne[2]:+.{nd}f}] | "
                     f"{('**' + side + '**') if side else ''} |")
        rev = [k for k, f in MUST.items() if f(est)]
        L += ["", "| claim that must not break | breaks? |", "|---|---|"] +              [f"| {k} | {'**YES**' if k in rev else 'no'} |" for k in MUST]
        ok = len(misses) <= thr and not rev
        res.update(vllm={n: list(v) for n, v in est.items()}, misses=misses, reversed=rev, pass_=ok)
        L += ["", f"- Misses: {len(misses)} of {len(Ps)} (threshold {thr}; binomial {res['threshold_binomial']}): "
              + (", ".join(misses) or "none") + ".",
              f"- Claims broken: {', '.join(rev) or 'none'}.",
              f"- **Verdict: {'REPRODUCED: vLLM cleared for F2' if ok else 'NOT REPRODUCED: diagnose, fix or fall back as in the fourth Dec 1 note'}.**"]
    out = C.ROOT / "results/eacl_revision_1/F2"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.out}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (out / f"{a.out}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
