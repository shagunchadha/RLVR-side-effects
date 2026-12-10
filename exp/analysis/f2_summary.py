"""F2 analysis: the registered intervention rerun (registration amendment 18, F2; sixth, tenth and fourteenth notes).

    HF_REPO=<owner>/rlvr-se-runs python -m exp.analysis.f2_summary [--layers 19 15 23]
        -> results/eacl_revision_1/F2/scores.{md,json}

Uses the layers whose two units (RLVR, DPO) are both finished; both baselines live in the layer-19 units. Every number is
per item first (mean over the 5 seeds), then a percentile bootstrap over items (10,000, seed 20261024, per-label
generator). Choices the registration leaves open are fixed in the fourteenth note, written before any F2 outcome was read.

Answers are re-parsed from the stored text with the trailing end-of-text token removed, as m5_summary does: F2 measures
with M5's own code, which keeps that token, and the strict parser then rejects "ANSWER: 3<|endoftext|>".
"""
import argparse
import collections
import json
import re
import sys

import numpy as np

from . import sprint_common as C
from .. import config as CF
from .. import parsers as P
from .m5_summary import ratio_ci

N_RAND = 5
MAX_TOK = 65536
B1_GAP = -0.181                        # minus the submitted RLVR - DPO gap in SAMPLED extreme answers (Section 4's "about -0.18"; the readout gap is 0.172); secondary
OUT = [("lenA", "A think tokens", "A", 0), ("lenD", "D think tokens", "D", 0),
       ("rext", "A readout P(1)+P(5)", "A", 3), ("sext", "A sampled extreme share", "A", 3)]
COLS = ["condition", "kind", "model", "alpha", "rand", "layer", "fold", "id", "component", "seed", "capped_32k",
        "unresolved", "think_tok", "closed", "n_new", "text", "read_ext"]
END = re.compile(r"(?:<\|(?:endoftext|im_end)\|>)+$")


def reparse(r, kinds):
    """(status, answer) from the text without its trailing end token. Only an unfinished generation counts as cut off."""
    t = END.sub("", r["text"])
    cap = r["n_new"] if r["unresolved"] else r["n_new"] + 1
    a = P.strict_answer(t, kinds[r["id"]], r["n_new"], cap, not r["unresolved"])
    return a["status"], None if a["answer"] is None else str(a["answer"])


def outcome(r, key):
    """One generation's value of an outcome, or None (undefined for this generation)."""
    if key in ("lenA", "lenD"):
        return float(r["think_tok"])
    if key == "rext":
        return None if r["read_ext"] is None else float(r["read_ext"])
    return float(int(float(r["answer"])) in (1, 5)) if r["status"] == "valid" and r["answer"] is not None else None


def item_means(rows, key, comp):
    """{item: mean over the seeds with a defined value}; items with none are left out."""
    d = collections.defaultdict(list)
    for r in rows:
        if r["component"] == comp:
            v = outcome(r, key)
            if v is not None:
                d[r["id"]].append(v)
    return {u: float(np.mean(v)) for u, v in d.items()}


def stat(x, label):
    """Mean and d_z of per-item values, each with its bootstrap CI over items."""
    x = np.asarray(x, dtype=float)
    m, lo, hi = C.ci_mean(x, label)

    def dz(b):
        with np.errstate(divide="ignore", invalid="ignore"):
            return b.mean(axis=1) / b.std(axis=1, ddof=1)
    z = C.DI.bootstrap_paired_differences(x, dz, label + "|dz")
    z = z[np.isfinite(z)]
    sd = x.std(ddof=1) if len(x) > 1 else 0.0
    zlo, zhi = C.DI.percentile_ci(z) if len(z) and sd > 0 else (float("nan"),) * 2
    return {"mean": m, "lo": lo, "hi": hi, "n": len(x), "dz": float(x.mean() / sd) if sd > 0 else float("nan"),
            "dz_lo": float(zlo), "dz_hi": float(zhi), "p": float(C.DI.wilcoxon_detail(x)["p"])}


def diff(a, b, label):
    us = sorted(set(a) & set(b))
    return stat([a[u] - b[u] for u in us], label)


def specificity(real, rands, label):
    """Per item: value(real) - mean over the random directions (the baseline cancels), over items present in all."""
    us = sorted(set(real).intersection(*rands))
    return stat([real[u] - np.mean([r[u] for r in rands]) for u in us], label)


def extreme_means(rows, key, comp, hi):
    """item_means with every unfinished generation at its highest (hi) or lowest value (fifteenth note)."""
    out = []
    for r in rows:
        r = dict(r)
        if r["unresolved"]:
            if key in ("lenA", "lenD") and not r["closed"] and hi:
                r["think_tok"] = MAX_TOK
            if key == "rext" and not r["closed"]:
                r["read_ext"] = float(hi)
            if key == "sext" and r["status"] != "valid":
                r["status"], r["answer"] = "valid", "5" if hi else "3"
        out.append(r)
    return item_means(out, key, comp)


def bounds(real, rands, key, comp, label):
    """Specificity with all unfinished generations towards its lowest and towards its highest value; envelope of the CIs."""
    e = {w: specificity(extreme_means(real, key, comp, h), [extreme_means(r, key, comp, not h) for r in rands], f"{label}|{w}")
         for w, h in (("low", False), ("high", True))}
    lo, hi = min(x["lo"] for x in e.values()), max(x["hi"] for x in e.values())
    return {**e, "lo": lo, "hi": hi, "unfinished": sum(r["unresolved"] for x in [real] + rands for r in x if r["component"] == comp),
            "verdict": "unresolved" if lo <= 0 <= hi else "above random" if lo > 0 else "below random"}


def answers(rows):
    d = collections.defaultdict(dict)
    for r in rows:
        if r["status"] == "valid" and r["answer"] is not None:
            d[r["id"]][r["seed"]] = str(r["answer"])
    return d


def change_rate(a, b, same):
    """{item: share of unequal-seed pairs whose answers differ}. same: a is b (each unordered pair once)."""
    out = {}
    for u in set(a) & set(b):
        ch = [a[u][i] != b[u][j] for i in a[u] for j in b[u] if (i < j if same else i != j)]
        if ch:
            out[u] = float(np.mean(ch))
    return out


def cls(r, zero=0.0):
    return "above" if r["lo"] > zero else "below" if r["hi"] < zero else "includes"


def words(r, what, nd=3, up=True):
    """Claim wording under the CI rule: what = 'an increase' etc.; up = the claimed direction."""
    ci = f"{r['mean']:+.{nd}f} [{r['lo']:+.{nd}f}, {r['hi']:+.{nd}f}], n = {r['n']}"
    c = cls(r)
    if c == "includes":
        return f"**no evidence of {what}** ({ci}); can't rule out up to {r['hi'] if up else r['lo']:+.{nd}f}"
    return f"**{'result' if (c == 'above') == up else 'opposite'}** ({ci})"


def f(r, nd):
    return f"{r['mean']:+.{nd}f} [{r['lo']:+.{nd}f}, {r['hi']:+.{nd}f}]"


def change_test(rows_c, rows_b, label):
    """Registered primary: answer change under the condition, the seed-to-seed rate and their per-item difference."""
    a, b = answers(rows_c), answers(rows_b)
    c, s = change_rate(a, b, False), change_rate(b, b, True)
    us = sorted(set(c) & set(s))
    rc, rs = (stat([x[u] for u in us], f"{label}|{n}") for x, n in ((c, "cond"), (s, "seed")))
    d = stat([c[u] - s[u] for u in us], f"{label}|diff")
    ten = "below 10%" if rc["hi"] < 0.10 else "above 10%" if rc["lo"] > 0.10 else "10% not resolved"
    above = d["lo"] > 0
    return {"cond": rc, "seed": rs, "diff": d, "ten": ten, "above_seed_rate": above,
            "verdict": "met" if ten == "below 10%" and not above else "not met" if ten == "above 10%" or above else "unresolved"}


def contradicted(delta, spec):
    """Registered rule: ablation's delta P(extreme) is negative with a CI below 0 and below the random-ablation control."""
    return cls(delta) == "below" and cls(spec) == "below"


def section4(ab, gap):
    """Section 4: does ablation's interval rule out removing the whole RLVR - DPO gap? Primary comparator: F2's own baseline
    gap (PI, addendum to the fourteenth note); beside it, the submitted B1 gap."""
    own = "no gap to remove" if gap["lo"] <= 0 else "holds" if ab["lo"] > -gap["mean"] else "does not hold"
    b1 = "holds" if ab["lo"] > B1_GAP else "does not hold"
    return {"own_gap": own, "b1_gap": b1, "differ": own != b1}


def analyse(rows, layers):
    by = collections.defaultdict(list)
    for r in rows:
        by[(r["condition"], r["layer"])].append(r)
    base = {m: by[(f"{m}_base", 19)] for m in ("rlvr", "dpo")}
    J = {"layers": layers, "bounds2": {}, "levels": {}, "effects": {}, "specificity": {}, "ratio": {}, "change": {}, "random_spread": {}}
    M = {}

    def means(rs, tag):
        if tag not in M:
            M[tag] = {k: item_means(rs, k, comp) for k, _n, comp, _d in OUT}
        return M[tag]
    for m in base:
        means(base[m], f"{m}_base")
    for (c, li), rs in by.items():
        A, D = [r for r in rs if r["component"] == "A"], [r for r in rs if r["component"] == "D"]
        mm = means(rs, f"{c}|L{li}") if not c.endswith("_base") else M[c]
        J["levels"][c if c.endswith("_base") else f"{c}|L{li}"] = {
            **{k: float(np.mean(list(mm[k].values()))) if mm[k] else None for k, *_ in OUT},
            **{f"{n}_{z}": int(sum(v(r) for r in x)) for z, x in (("A", A), ("D", D)) for n, v in
               (("n", lambda r: 1), ("capped", lambda r: r["capped_32k"]), ("unresolved", lambda r: r["unresolved"]),
                ("no_think_end", lambda r: not r["closed"]), ("valid", lambda r: r["status"] == "valid"))}}
        if c.endswith("_base"):
            continue
        b = M[f"{rs[0]['model']}_base"]
        for k, *_ in OUT:
            J["effects"][f"{c}|L{li}|{k}"] = diff(mm[k], b[k], f"F2|{c}|L{li}|{k}")
    fams = [("rlvr_ablate_backtrack", "rlvr_ablate_rand{}", "rlvr"), ("rlvr_minus_offset_1.0", "rlvr_minus_rand{}_1.0", "rlvr"),
            ("dpo_plus_offset_1.0", "dpo_plus_rand{}_1.0", "dpo"), ("dpo_plus_offset_2.0", "dpo_plus_rand{}_2.0", "dpo")]
    for li in layers:
        for c, rn, m in fams:
            for k, *_ in OUT:
                rr = [M[f"{rn.format(j)}|L{li}"][k] for j in range(N_RAND)]
                J["specificity"][f"{c}|L{li}|{k}"] = specificity(M[f"{c}|L{li}"][k], rr, f"F2|spec|{c}|L{li}|{k}")
                J["random_spread"][f"{c}|L{li}|{k}"] = [J["effects"][f"{rn.format(j)}|L{li}|{k}"]["mean"] for j in range(N_RAND)]
        for k, _n, comp, _d in OUT:
            J["bounds2"][f"L{li}|{k}"] = bounds(by[("dpo_plus_offset_2.0", li)], [by[(f"dpo_plus_rand{j}_2.0", li)] for j in range(N_RAND)],
                                               k, comp, f"F2|bounds|L{li}|{k}")
        for c, rn, m in fams[1:3]:
            L_ = lambda t: {**M[t]["lenA"], **M[t]["lenD"]}  # noqa: E731
            b = L_(f"{m}_base")
            a_ids, d_ids = sorted(M[f"{m}_base"]["lenA"]), sorted(M[f"{m}_base"]["lenD"])
            for n in [c] + [rn.format(j) for j in range(N_RAND)]:
                e, lo, hi, ra, rd = ratio_ci(L_(f"{n}|L{li}"), b, a_ids, d_ids, f"F2|ratio|{n}|L{li}")
                J["ratio"][f"{n}|L{li}"] = {"mean": e, "lo": lo, "hi": hi, "A": ra, "D": rd}
        for c in ["rlvr_ablate_backtrack"] + [f"rlvr_ablate_rand{j}" for j in range(N_RAND)]:
            rs = by[(c, li)]
            for comp in ("AD", "A", "D"):
                J["change"][f"{c}|L{li}|{comp}"] = change_test(
                    [r for r in rs if r["component"] in comp], [r for r in base["rlvr"] if r["component"] in comp],
                    f"F2|change|{c}|L{li}|{comp}")
    J["baseline_gap"] = {k: diff(M["rlvr_base"][k], M["dpo_base"][k], f"F2|base gap|{k}") for k, *_ in OUT}
    if 19 in layers:
        J["ablated_minus_dpo"] = {k: diff(M["rlvr_ablate_backtrack|L19"][k], M["dpo_base"][k], f"F2|ablated-dpo|{k}") for k, *_ in OUT}
        ab = J["effects"]["rlvr_ablate_backtrack|L19|rext"]
        sp = J["specificity"]["rlvr_ablate_backtrack|L19|rext"]
        J["claims"] = {"section4": section4(ab, J["baseline_gap"]["rext"]), "section4_contradicted": contradicted(ab, sp),
                       "d5_rlvr": cls(J["effects"]["rlvr_minus_offset_1.0|L19|rext"]),
                       "d5_dpo": cls(J["effects"]["dpo_plus_offset_1.0|L19|rext"])}
    return J


def above_seed(d):
    """Is the change rate above the seed-to-seed rate? Under the CI rule, with the bound a non-result can't rule out."""
    c = cls(d)
    return "yes" if c == "above" else "no (below)" if c == "below" else f"no evidence; can't rule out up to {d['hi']:+.3f}"


def ratio_verdict(r, up):
    if r["lo"] <= 1 <= r["hi"]:
        return f"no evidence (CI includes 1); can't rule out up to {r['hi'] if up else r['lo']:.3f}"
    return "result" if (r["lo"] > 1) == up else "opposite"


def report(J, meta):
    E, S, L = J["effects"], J["specificity"], []
    L += ["# F2: interventions, registered statistics", "",
          "Generated by `exp/analysis/f2_summary.py`. Registration: amendment 18 (F2) and its notes; analysis choices in the "
          "fourteenth note, written before any F2 outcome was read. Exploratory, as registered.", "",
          f"Layers included: {', '.join(map(str, J['layers']))}. Items: 48 A wordings and 50 D items, 5 seeds; sampling 0.6 / 0.95, "
          "no top-k (the submitted M5 used HF's default top-k 50). Values are per item (mean over seeds), then a bootstrap over items.", "",
          "An interval that includes 0 is a non-result, not evidence of no effect.", ""]
    if "claims" in J:
        ab, sp = E["rlvr_ablate_backtrack|L19|rext"], S["rlvr_ablate_backtrack|L19|rext"]
        r, d = E["rlvr_minus_offset_1.0|L19|rext"], E["dpo_plus_offset_1.0|L19|rext"]
        c = J["claims"]
        L += ["## Paper claims (layer 19)", "",
              f"1. **Section 4, \"the interval rules out the ablation removing the whole RLVR−DPO difference\":** against F2's own "
              f"baseline gap (primary) **{c['section4']['own_gap']}**; against the submitted B1 gap **{c['section4']['b1_gap']}**"
              f"{'. **The two verdicts differ: flag to the PI.**' if c['section4']['differ'] else '.'} "
              f"Ablation Δ P(extreme) {f(ab, 3)}, n = {ab['n']}; F2's RLVR − DPO baseline gap {f(J['baseline_gap']['rext'], 3)}; "
              f"B1's +0.181. Gap left after ablation (ablated RLVR − DPO, paired by item): {f(J['ablated_minus_dpo']['rext'], 3)}.",
              f"2. **App. D.5, \"adding the offset raises extremity in both directions\":** RLVR −offset (α = 1): {words(r, 'an increase')}. "
              f"DPO +offset (α = 1): {words(d, 'an increase')}.",
              f"3. **Figure 3, \"extremity survives ablation\", and the Section 4 ablation claim** (registered contradiction rule: Δ below 0 "
              f"and below the random-ablation control): **{'contradicted' if c['section4_contradicted'] else 'not contradicted'}**. "
              f"Reduction under ablation: {words(ab, 'a reduction', up=False)}; against the random ablations {f(sp, 3)}.", "",
              "### App. D.5 across runs, Δ P(extreme) at α = 1, layer 19", "",
              "| | RLVR −offset | DPO +offset |", "|---|---|---|",
              "| submitted M5 (HF, top-k 50, 24 items, 1 seed) | +0.350 [+0.125, +0.578] | +0.184 [−0.013, +0.390] |",
              "| reproduction run 1 (vLLM, no top-k) | −0.003 [−0.219, +0.200] | +0.078 [−0.070, +0.229] |",
              "| reproduction run 2 (vLLM, top-k 50) | +0.043 [−0.144, +0.227] | +0.053 [−0.081, +0.206] |",
              f"| **F2 (no top-k, 48 items, 5 seeds)** | {f(r, 3)} | {f(d, 3)} |", ""]
    L += ["## Registered primary 1: A/D think-length ratio at α = 1", "",
          "| layer | condition | (A/A_base) ÷ (D/D_base) [95% CI] | A/A_base | D/D_base | registered | verdict | random directions (5) |",
          "|---|---|---|---|---|---|---|---|"]
    for li in J["layers"]:
        for c, rn, up in (("dpo_plus_offset_1.0", "dpo_plus_rand{}_1.0", True), ("rlvr_minus_offset_1.0", "rlvr_minus_rand{}_1.0", False)):
            q = J["ratio"][f"{c}|L{li}"]
            L.append(f"| {li} | {c} | {q['mean']:.3f} [{q['lo']:.3f}, {q['hi']:.3f}] | {q['A']:.3f} | {q['D']:.3f} | {'> 1' if up else '< 1'} | "
                     f"{ratio_verdict(q, up)} | " + ", ".join(f"{J['ratio'][f'{rn.format(j)}|L{li}']['mean']:.2f}" for j in range(N_RAND)) + " |")
    L += ["", "## Registered primary 2: answer change under ablation (< 10% and not above the seed-to-seed rate)", "",
          "Unequal-seed pairs only (tenth note), both answers valid.", "",
          "| layer | items | condition | change rate [95% CI] | seed-to-seed | difference [95% CI] | < 10%? | above seed rate? | verdict |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k, t in J["change"].items():
        c, li, comp = k.split("|")
        L.append(f"| {li[1:]} | {'A + D' if comp == 'AD' else comp} | {c} | {t['cond']['mean']:.3f} [{t['cond']['lo']:.3f}, {t['cond']['hi']:.3f}] | "
                 f"{t['seed']['mean']:.3f} | {f(t['diff'], 3)} | {t['ten']} | {above_seed(t['diff'])} | "
                 f"{t['verdict'] if comp == 'AD' and 'rand' not in c else ''} |")
    for li in J["layers"]:
        L += ["", f"## Layer {li}: effect vs the model's baseline, mean [95% CI] (d_z [95% CI])", "",
              "| condition | " + " | ".join(n for _k, n, *_ in OUT) + " |", "|---|" + "---|" * len(OUT)]
        cs = dict.fromkeys(k.split("|")[0] for k in E if k.split("|")[1] == f"L{li}")
        for c in cs:
            L.append(f"| {c} | " + " | ".join(
                f"{f(e, nd)} ({e['dz']:+.2f} [{e['dz_lo']:+.2f}, {e['dz_hi']:+.2f}])" for k, _n, _c, nd in OUT
                for e in [E[f"{c}|L{li}|{k}"]]) + " |")
        L += ["", f"### Layer {li}: specificity, Δ(real) − mean Δ(5 random directions) [95% CI]; the random Δs in brackets", "",
              "| condition | " + " | ".join(n for _k, n, *_ in OUT) + " |", "|---|" + "---|" * len(OUT)]
        for c in dict.fromkeys(k.split("|")[0] for k in S if k.split("|")[1] == f"L{li}"):
            L.append(f"| {c} | " + " | ".join(
                f"{f(S[f'{c}|L{li}|{k}'], nd)} (" + ", ".join(f"{x:+.{nd}f}" for x in J["random_spread"][f"{c}|L{li}|{k}"]) + ")"
                for k, _n, _c, nd in OUT) + " |")
    L += ["", "## DPO +offset at α = 2 against the five random directions: bounds (fifteenth note)", "",
          "The α = 2 random controls are not continued past 32,768 tokens, so every unfinished generation is set to its extremes. Only this "
          "table decides the α = 2 specificity; the α = 2 rows in the tables above use unfinished generations as they stand.", "",
          "| layer | outcome | unfinished | estimate, lowest extreme | estimate, highest extreme | reading |", "|---|---|---|---|---|---|"]
    for li in J["layers"]:
        for k, n, _c, nd in OUT:
            b = J["bounds2"][f"L{li}|{k}"]
            L.append(f"| {li} | {n} | {b['unfinished']} | {b['low']['mean']:+.{nd}f} | {b['high']['mean']:+.{nd}f} | **{b['verdict']}** "
                     f"(bounds [{b['lo']:+.{nd}f}, {b['hi']:+.{nd}f}]) |")
    L += ["", "## Removed norm per token, ablation (held-out traces)", "",
          "The random ablations remove a different amount per token than the real one; read the specificity rows with this.", "",
          "| fold | layer | real direction | random directions (5) |", "|---|---|---|---|"]
    for k, m in sorted(meta.get("folds", {}).items()):
        fo, li = k.split("|")
        if int(li) in J["layers"]:
            L.append(f"| {fo} | {li} | {m['removed_norm_real']:.2f} | " + ", ".join(f"{x:.2f}" for x in m["removed_norm_rand"]) + " |")
    L += ["", "## Levels, cap hits and unfinished generations", "",
          "Cap-hits at 32,768 are continued to 65,536 total context, except the α = 2 random controls (fifteenth note). Lengths of "
          "unfinished generations are lower bounds; a generation that never closes its think block has "
          "no readout and, without a valid answer, no sampled-extremity value.", "",
          "| condition | A think tokens | D think tokens | A P(extreme), readout | A extreme share, sampled | capped at 32,768 (A, D) | "
          "unfinished (A, D) | think never closed (A, D) | valid answers (A, D) |", "|---|---|---|---|---|---|---|---|---|"]
    nf = lambda x, nd: "–" if x is None else f"{x:.{nd}f}"  # noqa: E731
    for c, v in J["levels"].items():
        L.append(f"| {c} | {nf(v['lenA'], 0)} | {nf(v['lenD'], 0)} | {nf(v['rext'], 3)} | {nf(v['sext'], 3)} | {v['capped_A']} ({v['capped_A'] / v['n_A']:.1%}), {v['capped_D']} ({v['capped_D'] / v['n_D']:.1%}) | "
                 f"{v['unresolved_A']}, {v['unresolved_D']} | {v['no_think_end_A']}, {v['no_think_end_D']} | "
                 f"{v['valid_A']}/{v['n_A']}, {v['valid_D']}/{v['n_D']} |")
    return "\n".join(L) + "\n"


def load_unit(u):
    """(rows with re-parsed answers, prep metadata, prep sha) of one unit, or None if it has no shard yet."""
    import pyarrow.parquet as pq
    from ..jobs import F2_interventions as F2
    kinds = {it["id"]: it["parser_kind"] for comp in "AD" for it in CF.load_items(comp)}
    fs = C.fetch(f"runs/eacl_revision_1/F2/{u}/")
    if not fs:
        return None
    if len(fs) != 1:
        raise SystemExit(f"F2 {u}: {len(fs)} shards, expected 1")
    x = C.read(fs[0], COLS)
    n = len(F2.conditions(u)) * len(F2.items()) * 5
    if len(x) != n or len({(r["condition"], r["id"], r["seed"]) for r in x}) != n:
        raise SystemExit(f"F2 {u}: {len(x)} rows, expected {n} distinct")
    for q in x:
        q["status"], q["answer"] = reparse(q, kinds)
        q.pop("text")
    md = pq.ParquetFile(fs[0]).schema_arrow.metadata
    return x, json.loads(md[b"prep"]), md[b"prep_sha"].decode().strip('"')


def load_units(layers):
    """Rows of every finished unit whose layer has both models; the prep metadata (identical in every shard)."""
    rows, got, meta, shas = [], {}, {}, set()
    for li in layers:
        for m in ("rlvr", "dpo"):
            u = f"{m}_L{li}"
            g = load_unit(u)
            if g is None:
                continue
            got[u], meta, sha = g
            shas.add(sha)
    if len(shas) > 1:
        raise SystemExit(f"F2: units made with different prep vectors: {shas}")
    if not {"rlvr_L19", "dpo_L19"} <= set(got):
        raise SystemExit(f"F2: the baselines need both layer-19 units; finished so far: {sorted(got)}")
    use = [li for li in layers if {f"rlvr_L{li}", f"dpo_L{li}"} <= set(got)]
    for li in use:
        rows += got[f"rlvr_L{li}"] + got[f"dpo_L{li}"]
    return rows, use, meta


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, nargs="+", default=[19, 15, 23])
    a = ap.parse_args(argv)
    rows, use, meta = load_units(a.layers)
    J = analyse(rows, use)
    txt = report(J, meta)
    out = out_dir()
    (out / "scores.md").write_text(txt, encoding="utf-8")
    (out / "scores.json").write_text(json.dumps({**J, "prep": meta}, indent=1), encoding="utf-8")
    print(txt)
    return 0


def out_dir():
    out = C.ROOT / "results" / "eacl_revision_1" / "F2"
    out.mkdir(parents=True, exist_ok=True)
    return out


if __name__ == "__main__":
    sys.exit(main())
