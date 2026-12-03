"""F2-I summary (registration amendment 19, sections 3 to 5, and its F2-I notes of Dec 3).

    HF_REPO=<owner>/rlvr-se-runs python -m exp.analysis.instruct_f2 [--no-fetch]
        -> results/eacl_revision_1_instruct/F2/summary.md and rows.json

Refuses to read any intervention row unless the routing + null check and the B1-I reproduction gate both passed. The
statistics are Think's F2 ones (exp/analysis/f2_summary.py, fourteenth and fifteenth notes to amendment 18): per-item means
over the seeds with a defined value, paired differences to the model's own baseline, specificity against the mean of the 5
random directions, percentile bootstrap over items (10,000). Instruct measures (section 2a): length = pre-answer tokens as they
stand, all generations (as Think's F2); readout and sampled extremity from valid generations only (PI, Dec 1). The
claims are decided at layer 19; layers 15 and 23 get the same tables. Ablation rows exist only where the
backtracking direction was estimable.
"""
import argparse
import collections
import json
import sys

import numpy as np

from . import f2_summary as FS
from . import instruct_common as IC
from . import sprint_common as SC
from .instruct_tier2 import custom, meta_of, rows_of, shards

N_RAND = 5
OUT = [("lenA", "A pre-answer tokens", "A", 1), ("lenD", "D pre-answer tokens", "D", 1),
       ("rext", "A readout P(1)+P(5), valid", "A", 3), ("sext", "A sampled extreme share, valid", "A", 3)]
FAMS = [("rlvr_ablate_backtrack", "rlvr_ablate_rand{}", "rlvr"), ("rlvr_minus_offset_1.0", "rlvr_minus_rand{}_1.0", "rlvr"),
        ("dpo_plus_offset_1.0", "dpo_plus_rand{}_1.0", "dpo"), ("dpo_plus_offset_2.0", "dpo_plus_rand{}_2.0", "dpo")]


def load_gates():
    d = IC.LOCAL / "progress" / IC.NS / "F2"
    g = {}
    for k in ("routing_check", "baseline_reproduction"):
        f = d / f"{k}.json"
        if not f.exists():
            raise SystemExit(f"F2-I: {k}.json is not on HF; no intervention row is read")
        g[k] = json.loads(f.read_text(encoding="utf-8"))
        if not g[k]["pass"]:
            raise SystemExit(f"F2-I: {k} did not pass; no intervention row is read; goes to the PI")
    p = d / "parity_v2.json"
    g["parity"] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    return g


def prep_sha(unit):
    """Stored as a plain string in the shard metadata (exp.store writes strings as they are)."""
    import pyarrow.parquet as pq
    return pq.ParquetFile(shards("F2", unit)[0]).schema_arrow.metadata[b"prep_sha"].decode()


def analyse(rows, layers):
    by = collections.defaultdict(list)
    for r in rows:
        if r["status"] != "valid":
            r = {**r, "read_ext": None}
        by[(r["condition"], r["layer"])].append(r)
    M = {k: {o: FS.item_means(rs, o, comp) for o, _n, comp, _d in OUT} for k, rs in by.items()}
    base = {m: M[(f"{m}_base", 19)] for m in ("rlvr", "dpo")}
    J = {"levels": {}, "effects": {}, "specificity": {}, "bounds2": {}, "ratio": {}, "change": {}, "patch": {}}
    for (c, li), rs in by.items():
        n = len(rs)
        J["levels"][f"{c}|{li}"] = {**{o: float(np.mean(list(v.values()))) if v else None for o, v in M[(c, li)].items()},
                                    "n": n, "valid": sum(r["status"] == "valid" for r in rs),
                                    "capped": sum(r["capped_32k"] for r in rs), "unfinished": sum(r["unresolved"] for r in rs)}
        if not c.endswith("_base"):
            b = base[rs[0]["model"]]
            for o, *_ in OUT:
                J["effects"][f"{c}|{li}|{o}"] = FS.diff(M[(c, li)][o], b[o], f"F2I|{c}|L{li}|{o}")
    for li in layers:
        for c, rn, m in FAMS:
            if (c, li) not in M:
                continue
            rk = [(rn.format(j), li) for j in range(N_RAND)]
            for o, _n, comp, _d in OUT:
                J["specificity"][f"{c}|{li}|{o}"] = {**FS.specificity(M[(c, li)][o], [M[k][o] for k in rk], f"F2I|spec|{c}|L{li}|{o}"),
                                                     "random": [J["effects"][f"{k[0]}|{li}|{o}"]["mean"] for k in rk]}
                if c.endswith("_2.0"):
                    J["bounds2"][f"{li}|{o}"] = FS.bounds(by[(c, li)], [by[k] for k in rk], o, comp, f"F2I|bounds|L{li}|{o}")
            if c.endswith("offset_1.0"):
                L_ = lambda q: {**q["lenA"], **q["lenD"]}  # noqa: E731
                for name in [c] + [k[0] for k in rk]:
                    e, lo, hi, ra, rd = FS.ratio_ci(L_(M[(name, li)]), L_(base[m]), sorted(base[m]["lenA"]), sorted(base[m]["lenD"]),
                                                    f"F2I|ratio|{name}|L{li}")
                    J["ratio"][f"{name}|{li}"] = {"mean": e, "lo": lo, "hi": hi, "A": ra, "D": rd}
            if c == "rlvr_ablate_backtrack":
                J["change"][str(li)] = FS.change_test(by[(c, li)], by[("rlvr_base", 19)], f"F2I|change|L{li}")
        J["patch"][str(li)] = a_minus_d(M[("dpo_patch", li)], base["dpo"], f"F2I|patch|L{li}")
    J["baseline_gap"] = {o: FS.diff(base["rlvr"][o], base["dpo"][o], f"F2I|base gap|{o}") for o, *_ in OUT}
    return J


def a_minus_d(m, b, label):
    """Delta A - delta D in tokens against the baseline; A and D items resampled independently (sixteenth note, Think)."""
    dA, dD = (np.array([m[o][u] - b[o][u] for u in sorted(set(m[o]) & set(b[o]))]) for o in ("lenA", "lenD"))
    iA, iD = (SC.DI.make_rng(f"{label}|{c}").integers(0, len(x), (SC.DI.N_BOOT, len(x))) for c, x in (("A", dA), ("D", dD)))
    lo, hi = SC.DI.percentile_ci(dA[iA].mean(1) - dD[iD].mean(1))
    return {"mean": float(dA.mean() - dD.mean()), "lo": float(lo), "hi": float(hi), "n": len(dA), "dA": float(dA.mean()), "dD": float(dD.mean())}


def rows_s3(J, estimable, counts):
    E, Sp, R = J["effects"], J["specificity"], []
    for rid, c, who in (("F2-steer-RL", "rlvr_minus_offset_1.0", "RL - offset"), ("F2-steer-DPO", "dpo_plus_offset_1.0", "DPO + offset")):
        e, s = E[f"{c}|19|rext"], Sp[f"{c}|19|rext"]
        R.append(IC.row(rid, f"adding the offset raises readout P(extreme) whichever its sign: {who}, alpha 1, layer 19", e, +1, "wording",
                        f"against the random directions {s['mean']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}] (registered: not above 0)"))
        R[-1]["think"] = {"F2-steer-RL": "submitted +0.350", "F2-steer-DPO": "submitted +0.184"}[rid]
    p = J["patch"]["19"]
    R.append(custom("F2-patch", "patching RL's prompt residuals into DPO lengthens A more than D (tokens), layer 19", p["mean"], p["lo"], p["hi"],
                    IC.replication_verdict(p, +1), "layer 19: see results/eacl_revision_1/F2/patching.md",
                    f"delta A {p['dA']:+.1f}, delta D {p['dD']:+.1f}", n=p["n"]))
    if estimable.get("19"):
        e, s = E["rlvr_ablate_backtrack|19|rext"], Sp["rlvr_ablate_backtrack|19|rext"]
        bad = FS.contradicted(e, s)
        R.append(custom("F2-ablation", "ablating backtracking leaves extremity intact, layer 19", e["mean"], e["lo"], e["hi"],
                        "contradicted" if bad else "not contradicted", "not contradicted", n=e["n"]))
    else:
        R.append(custom("F2-ablation", "ablating backtracking leaves extremity intact", None, None, None, "untested (direction not estimable)", "",
                        f"target positions per fold {counts} (minimum 200)"))
    return R


def report(J, R, g, meta, layers):
    f = lambda r, nd: f"{r['mean']:+.{nd}f} [{r['lo']:+.{nd}f}, {r['hi']:+.{nd}f}]"  # noqa: E731
    b = g["baseline_reproduction"]
    L = ["# F2-I: interventions on the Instruct ladder", "",
         "Generated by `python -m exp.analysis.instruct_f2`. Registration: amendment 19, its F2-I notes of Dec 3, and Think's F2 notes. "
         "48 A wordings and 50 D items, 5 seeds. An interval that includes 0 is a non-result, not evidence of no effect.", "",
         f"Layers finished: {', '.join(map(str, layers))}.", "", "## Checks that had to pass first", "",
         "- (a) routing and (b) null intervention: passed.",
         *[f"- (c) baselines reproduce B1-I, {k}: RL - DPO {b[k]['F2-I']:+.3f}, allowed [{b[k]['range'][0]:+.3f}, {b[k]['range'][1]:+.3f}] "
           f"(B1-I {b[k]['B1-I']:+.3f})." for k in ("extreme", "pre_tokens")],
         "- Parity on Instruct RL (reported, does not decide): " + ("no result on HF." if g["parity"] is None else
                                                                    f"{'passed' if g['parity']['v2']['pass'] else 'failed'} Think's v2 rule."),
         "- Limit: none of these compares an intervention's effect between vLLM and HF on Instruct.", "",
         f"- Backtracking direction estimable per layer: {meta['backtracking']['estimable']}; targets per fold: {meta['backtracking']['train_counts']}.", "",
         "## Replication rows (layer 19)", "", "| row | claim | estimate [95% CI] | verdict | Think | note |", "|---|---|---|---|---|---|"]
    for x in R:
        e = "n/a" if x["estimate"] is None else f"{x['estimate']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}]"
        L.append(f"| {x['id']} | {x['claim']} | {e} | {x['verdict']} | {x['think']} | {x['note']} |")
    L += ["", "## Registered primary: A/D length ratio at alpha = 1, (A/A_base) / (D/D_base)", "", "| layer | condition | ratio [95% CI] | reading |", "|---|---|---|---|"]
    for k, q in J["ratio"].items():
        c, li = k.split("|")
        up = c.startswith("dpo")
        L.append(f"| {li} | {c} | {q['mean']:.3f} [{q['lo']:.3f}, {q['hi']:.3f}] | {'random direction' if 'rand' in c else FS.ratio_verdict(q, up)} |")
    for li, t in J["change"].items():
        L.append(f"\nAnswer change under ablation, layer {li}: {t['cond']['mean']:.3f}, seed-to-seed {t['seed']['mean']:.3f}: {t['verdict']}.")
    for li in layers:
        for title, D in (("effect vs the model's own baseline", J["effects"]), ("specificity: effect minus the mean of the 5 random directions", J["specificity"])):
            L += ["", f"## Layer {li}: {title}", "", "| condition | " + " | ".join(n for _o, n, *_ in OUT) + " |", "|---|" + "---|" * len(OUT)]
            for c in dict.fromkeys(k.split("|")[0] for k in D if k.split("|")[1] == str(li)):
                L.append(f"| {c} | " + " | ".join(f(D[f"{c}|{li}|{o}"], nd) for o, _n, _c, nd in OUT) + " |")
    L += ["", "## DPO + offset at alpha = 2 against the random directions: bounds over unfinished generations (fifteenth note)", "",
          "| layer | outcome | unfinished | bounds | reading |", "|---|---|---|---|---|"]
    for k, q in J["bounds2"].items():
        li, o = k.split("|")
        L.append(f"| {li} | {o} | {q['unfinished']} | [{q['lo']:+.3f}, {q['hi']:+.3f}] | {q['verdict']} |")
    L += ["", "## Levels, validity and cap hits", "", "| condition | layer | " + " | ".join(n for _o, n, *_ in OUT) + " | valid | capped at 32,768 | unfinished |",
          "|---|---|" + "---|" * (len(OUT) + 3)]
    for k, v in J["levels"].items():
        c, li = k.split("|")
        L.append(f"| {c} | {li} | " + " | ".join("n/a" if v[o] is None else f"{v[o]:.{nd}f}" for o, _n, _c, nd in OUT) +
                 f" | {v['valid']}/{v['n']} | {v['capped']} | {v['unfinished']} |")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-fetch", action="store_true")
    a = ap.parse_args(argv)
    if not a.no_fetch:
        IC.fetch([f"progress/{IC.NS}/F2/{x}" for x in ("routing_check", "baseline_reproduction", "parity_v2.json")], suffixes=(".json",))
    g = load_gates()                                              # before any intervention row is fetched or read
    if not a.no_fetch:
        IC.fetch([f"runs/{IC.NS}/F2/"], suffixes=(".parquet",))
    got = {f"{m}_L{li}": rows_of("F2", f"{m}_L{li}") for li in (19, 15, 23) for m in ("rlvr", "dpo")}
    layers = [li for li in (19, 15, 23) if got[f"rlvr_L{li}"] and got[f"dpo_L{li}"]]
    if 19 not in layers:
        raise SystemExit("F2-I: the baselines need both layer-19 units")
    if len({prep_sha(f"{m}_L{li}") for li in layers for m in ("rlvr", "dpo")}) != 1:
        raise SystemExit("F2-I: units made with different prep vectors")
    meta = meta_of("F2", "rlvr_L19", "prep")
    J = analyse([r for li in layers for m in ("rlvr", "dpo") for r in got[f"{m}_L{li}"]], layers)
    R = rows_s3(J, meta["backtracking"]["estimable"], {k: v["n_target"] for k, v in meta["backtracking"]["train_counts"].items()})
    IC.write_rows("F2", R)
    (IC.IROOT / "F2" / "summary.md").write_text(report(J, R, g, meta, layers), encoding="utf-8")
    (IC.IROOT / "F2" / "scores.json").write_text(json.dumps(J, indent=1, default=float), encoding="utf-8")
    print(report(J, R, g, meta, layers))
    return 0


if __name__ == "__main__":
    sys.exit(main())
