"""F3 bounds check before the remaining large units (registration amendment 18, eleventh note).

    python -m exp.analysis.f3_bounds          -> results/eacl_revision_1/F3/bounds.{md,json}

For B4 base, B4 Math and the two B6 calibration arms: the still-capped generations are set to their extremes and every
registered verdict the unit feeds is recomputed with the job's own analysis functions and bootstrap labels. A unit can
change a verdict if, for some state of the other units that are still open, its own states do not all give one verdict.
Completed F3 continuations (B4 Code; the finished part of B4 General) are scored by B4's own rule on the stitched text.
"""
import csv
import itertools
import json

import numpy as np

from . import b4_summary as B4S
from . import b6_summary as B6S
from . import sprint_common as C

CAP = 65536.0
DOMS = ("base", "rl_zero_math", "rl_zero_code", "rl_zero_if", "rl_zero_general", "rl_zero_mix")
SHORT = {"base": "base", "rl_zero_math": "Math", "rl_zero_code": "Code", "rl_zero_if": "IF", "rl_zero_general": "General",
         "rl_zero_mix": "Mix"}
CAL_STATES = [None] + [(k, c) for k in (0, 1) for c in (0, 100)]          # None = as it stands; (correct, confidence)


def cls(lo, hi, null=0.0):
    return "no data" if np.isnan(lo) else "result" if lo > null else "opposite" if hi < null else "no evidence"


def movers(units, states, fn):
    """(units that can change the verdict fn({unit: state}), all verdicts reached). states: {unit: [its states]} (a
    closed unit has one). A unit can change it if, with the others fixed at some state, its states give > 1 verdict."""
    tab = {combo: fn(dict(zip(units, combo))) for combo in itertools.product(*(states[u] for u in units))}
    out = []
    for i, u in enumerate(units):
        seen = {}
        for combo, v in tab.items():
            seen.setdefault(combo[:i] + combo[i + 1:], set()).add(v)
        if any(len(s) > 1 for s in seen.values()):
            out.append(u)
    return out, sorted(set(tab.values()))


# ------------------------------------------------------------------------------------------------------------ B4
def tokenizer(ck):
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    from ..config import CHECKPOINTS
    repo, sha = CHECKPOINTS[ck]
    return Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json", revision=sha))


def rescore(r, text, tok):
    """B4's own scoring (exp/jobs/B4_rlzero.py) of a continued generation."""
    from ..jobs.B4_rlzero import parse
    ans, rule, off = parse(text, r["kind"])
    pre = text.split("</think>", 1)[0] if "</think>" in text else (text[:off] if off is not None else text)
    return {**r, "answer": ans, "parse_rule": rule, "length_tok": len(tok.encode(pre, add_special_tokens=False).ids)}


def progress(path):
    csv.field_size_limit(2 ** 31 - 1)
    out = {}
    for r in csv.DictReader(open(path, encoding="utf-8")):
        try:
            out[r["key"]] = json.loads(r["row_json"])
        except (TypeError, ValueError):
            continue
    return out


def rkey(r):
    return "|".join(str(r[x]) for x in ("id", "set", "seed"))


def load_b4():
    """({domain: rows with 'open' = still capped and not continued}, the submitted rows, what was completed)."""
    cols = B4S.COLS + ["text"]
    R = {f.parts[-3]: C.read(f, cols) for f in C.fetch("runs/B4/")}
    R["rl_zero_mix"] = C.read(C.fetch("runs/eacl_revision_1/F4/B4/rl_zero_mix/")[0], cols)
    note = {}
    for d in DOMS:
        for r in R[d]:
            r["open"] = r["finish_reason"] == "length"
    sub = {d: [dict(r) for r in R[d]] for d in DOMS}
    for d in DOMS:
        fs = C.fetch(f"runs/eacl_revision_1/F3/B4__{d}/") + C.fetch(f"runs/eacl_revision_1/F3/F4B4__{d}/")
        parts = [C.fetch(f"runs/eacl_revision_1/F3/B4__{d}.p{i}of2/") for i in (1, 2)]   # Math split in two (22nd note)
        if all(parts):                                                  # used only when both parts are finished
            fs = [p[0] for p in parts]
        if fs:                                                          # completed: the F3 shard(s)
            tok, done = tokenizer(d), {}
            for f in fs:
                for x in C.read(f, ["id", "set", "seed", "text", "unresolved"]):
                    if rkey(x) in done:
                        raise SystemExit(f"F3: {d} {rkey(x)} continued twice")
                    done[rkey(x)] = x
            if {rkey(r) for r in R[d] if r["open"]} != set(done):
                raise SystemExit(f"F3: {d}: the continued rows are not exactly the capped ones")
            R[d] = [{**rescore(r, done[rkey(r)]["text"], tok), "open": False} if r["open"] else r for r in R[d]]
            note[d] = f"continued in full: {len(done)}, {sum(x['unresolved'] for x in done.values())} unresolved at 65,536"
            continue
        pa = C.fetch(f"progress/eacl_revision_1/F3/B4__{d}__", "stage_a.csv")
        if pa:                                                          # partly continued (B4 General, running)
            a, b = progress(pa[0]), {}
            for p in C.fetch(f"progress/eacl_revision_1/F3/B4__{d}__", "stage_b.csv"):
                b = progress(p)
            tok, n = tokenizer(d), [0, 0]
            for i, r in enumerate(R[d]):
                x = a.get(rkey(r))
                if not r["open"] or x is None or (x["finish_reason"] == "length" and rkey(r) not in b):
                    continue
                y = b.get(rkey(r))
                ids = x["token_ids"] + (y["token_ids"] if y else [])
                R[d][i] = {**rescore(r, r["text"] + tok.decode(ids, skip_special_tokens=True), tok), "open": False}
                n[0] += 1
                n[1] += bool(y and y["finish_reason"] == "length")
            note[d] = f"continued so far: {n[0]} ({n[1]} unresolved at 65,536), still open: {sum(r['open'] for r in R[d])}"
    return R, sub, note


def measures(rows, st):
    """{'ext','lenA','lenD'} per item with the open generations in state (P(extreme), A length, D length)."""
    e, la, ld = st

    def ext(r):
        return e if r["open"] and e is not None else B4S.extreme(r)

    def ln(v):
        return lambda r: max(v, B4S.length(r)) if r["open"] and v is not None else B4S.length(r)
    return {"ext": B4S.per_item(rows, "A", ext), "lenA": B4S.per_item(rows, "A", ln(la)),
            "lenD": B4S.per_item(rows, "D", ln(ld))}


def triple(r):
    return r["mean"], r["lo"], r["hi"]


def b4(R):
    has = {d: {s: any(r["open"] and r["set"] == s for r in R[d]) for s in ("A", "D")} for d in DOMS}
    st_e = {d: [None, 0.0, 1.0] if has[d]["A"] else [None] for d in DOMS}
    st_a = {d: [None, CAP] if has[d]["A"] else [None] for d in DOMS}
    st_ad = {d: [(a, x) for a in st_a[d] for x in ([None, CAP] if has[d]["D"] else [None])] for d in DOMS}
    mem, cache, out = {}, {}, []

    def M(d, e=None, a=None, x=None):
        if (d, e, a, x) not in mem:
            mem[(d, e, a, x)] = measures(R[d], (e, a, x))
        return mem[(d, e, a, x)]

    def memo(key, f):
        if key not in cache:
            cache[key] = f()
        return cache[key]

    def ext_contrast(x, y, label, sx, sy):
        return memo((label, sx, sy), lambda: triple(C.paired(M(x, e=sx)["ext"], M(y, e=sy)["ext"], label)))

    def len_contrast(x, y, label, sx, sy):
        return memo((label, sx, sy), lambda: triple(C.paired(M(x, a=sx)["lenA"], M(y, a=sy)["lenA"], label)))

    def ratio(d, sd, sb):
        md, mb = M(d, a=sd[0], x=sd[1]), M("base", a=sb[0], x=sb[1])
        return memo(("ratio", d, sd, sb),
                    lambda: B4S.ratio_boot(md["lenA"], md["lenD"], mb["lenA"], mb["lenD"], f"B4|ratio|{d}"))

    def add(name, level, units, states, est, verdict):
        mv, vs = movers(units, states, verdict)
        s0, rng = {u: states[u][0] for u in units}, None
        if est:
            e = [est(dict(zip(units, c))) for c in itertools.product(*(states[u] for u in units))]
            rng = [min(x[0] for x in e), max(x[0] for x in e), min(x[1] for x in e), max(x[2] for x in e)]
        out.append({"name": name, "level": level, "units": list(units), "stands": est(s0) if est else None,
                    "verdict": verdict(s0), "possible": vs, "range": rng, "can_change": mv})

    def measure(name, units, states, f, null=0.0):
        add(name, "measure", units, states, f, lambda s: cls(*f(s)[1:], null=null))

    for d in DOMS[1:]:
        measure(f"P(extreme): {SHORT[d]} − base", (d, "base"), st_e,
                lambda s, d=d: ext_contrast(d, "base", f"B4|ext-base|{d}", s[d], s["base"]))
    for d in DOMS[1:]:
        if d != "rl_zero_if":
            measure(f"Length ratio (A/D) ÷ base: {SHORT[d]}, against 1", (d, "base"), st_ad,
                    lambda s, d=d: ratio(d, s[d], s["base"]), null=1.0)
    four = ("rl_zero_general", "rl_zero_mix", "rl_zero_math", "rl_zero_code")
    pairs = [(g, v, f"{'B4|gen' if g == 'rl_zero_general' else 'F4|mix'}-{v}") for g in four[:2] for v in four[2:]]
    for g, v, lb in pairs:
        measure(f"P(extreme): {SHORT[g]} − {SHORT[v]}", (g, v), st_e,
                lambda s, g=g, v=v, lb=lb: ext_contrast(g, v, lb + "|ext", s[g], s[v]))
    for g, v, lb in pairs:
        measure(f"A length: {SHORT[g]} − {SHORT[v]}", (g, v), st_a,
                lambda s, g=g, v=v, lb=lb: len_contrast(g, v, lb + "|len", s[g], s[v]))

    def half_ext(s):
        ok = all(cls(*ext_contrast(g, v, lb + "|ext", s[g], s[v])[1:]) == "result" for g, v, lb in pairs)
        return "supported" if ok else "not supported"

    def raw(d, s):
        m = M(d, a=s[0], x=s[1])
        return np.mean(list(m["lenA"].values())) / np.mean(list(m["lenD"].values()))

    def half_len(s):
        ok = all(cls(*len_contrast(g, v, lb + "|len", s[g][0], s[v][0])[1:]) == "result" for g, v, lb in pairs)
        ok = ok and min(raw(g, s[g]) for g in four[:2]) > max(raw(v, s[v]) for v in four[2:])
        return "supported" if ok else "not supported"
    add("B4-H, extreme-shift half", "hypothesis", four, st_e, None, half_ext)
    add("B4-H, length half", "hypothesis", four, st_ad, None, half_len)
    return out


# ------------------------------------------------------------------------------------------------------------ B6 (iii)
def cal_points(rows, st):
    """{item: [(confidence, correct)]} of valid generations; the capped ones in state st = None or (correct, confidence)."""
    by = {}
    for r in rows:
        if r["finish_reason"] == "length" and st is not None:
            by.setdefault(r["id"], []).append((st[1], float(st[0])))
        elif r["status"] == "valid" and r["confidence"] is not None:
            by.setdefault(r["id"], []).append((r["confidence"], float(bool(r["correct"]))))
    return by


def cal_stats(P, Q):
    """b6_summary.calibration's two statistics (RLVR points P, DPO points Q); the ECE bootstrap is vectorised."""
    def gap(B):
        return {u: float(np.mean([c / 100 - k for c, k in v])) for u, v in B.items()}
    rg = triple(C.paired(gap(P), gap(Q), "B6|cal|gap"))
    us = sorted(set(P) & set(Q))

    def sums(B):
        n, d = np.zeros((len(us), 10)), np.zeros((len(us), 10))
        for i, u in enumerate(us):
            for c, k in B[u]:
                b = min(int(c / 100.0 * 10), 9)
                n[i, b] += 1
                d[i, b] += c / 100.0 - k
        return n, d
    pick = C.DI.make_rng("B6|cal|ece").integers(0, len(us), size=(10000, len(us)))
    W = np.vstack([np.ones(len(us)), np.stack([np.bincount(x, minlength=len(us)) for x in pick])])
    e = [np.abs(W @ d).sum(1) / (W @ n).sum(1) for n, d in (sums(P), sums(Q))]
    x = e[0] - e[1]
    lo, hi = C.DI.percentile_ci(x[1:])
    return rg, (float(x[0]), float(lo), float(hi)), len(us)


def combined(gap, ece):
    """The registered combined verdict of b6_summary.calibration."""
    v = [cls(*gap[1:]), cls(*ece[1:])]
    return "result" if v == ["result", "result"] else "opposite" if "opposite" in v else "no evidence"


def cal():
    A = B6S.arms("cal", B6S.CAL_COLS)
    mem, units, out = {}, ("rlvr", "dpo"), []

    def stat(s):
        k = (s["rlvr"], s["dpo"])
        if k not in mem:
            mem[k] = cal_stats(cal_points(A["rlvr"], k[0]), cal_points(A["dpo"], k[1]))
        return mem[k]
    states = {u: CAL_STATES for u in units}
    for name, level, i in (("Confidence − accuracy gap, RLVR − DPO", "measure", 0),
                           ("ECE, RLVR − DPO (grid, not a guarantee)", "measure", 1),
                           ("B6 (iii) combined: RLVR more overconfident", "hypothesis", None)):
        def fn(s, i=i):
            return combined(*stat(s)[:2]) if i is None else cls(*stat(s)[i][1:])
        mv, vs = movers(units, states, fn)
        s0, rng = {u: None for u in units}, None
        if i is not None:
            e = [stat(dict(zip(units, c)))[i] for c in itertools.product(CAL_STATES, CAL_STATES)]
            rng = [min(x[0] for x in e), max(x[0] for x in e), min(x[1] for x in e), max(x[2] for x in e)]
        out.append({"name": name, "level": level, "units": [f"cal__{u}" for u in units],
                    "stands": stat(s0)[i] if i is not None else None, "verdict": fn(s0), "possible": vs, "range": rng,
                    "can_change": [f"cal__{u}" for u in mv]})
    # not deciding: capped generations wrong / right with confidence at the arm's mean stated confidence
    mc = {u: float(np.mean([c for v in cal_points(A[u], None).values() for c, _k in v])) for u in units}
    names, side = ("stands", "wrong", "right"), []
    soft = {u: (None, (0, mc[u]), (1, mc[u])) for u in units}
    for i, j in itertools.product(range(3), range(3)):
        g, e, n = cal_stats(cal_points(A["rlvr"], soft["rlvr"][i]), cal_points(A["dpo"], soft["dpo"][j]))
        side.append({"rlvr": names[i], "dpo": names[j], "gap": g, "ece": e, "combined": combined(g, e), "n": n})
    info = {u: {"capped": sum(r["finish_reason"] == "length" for r in A[u]), "n": len(A[u]),
                "capped_already_valid": sum(r["finish_reason"] == "length" and r["status"] == "valid" for r in A[u]),
                "mean_confidence": mc[u]} for u in units}
    return out, side, info


# ------------------------------------------------------------------------------------------------------------ report
def fmt(x, nd):
    return "—" if x is None else f"{x[0]:+.{nd}f} [{x[1]:+.{nd}f}, {x[2]:+.{nd}f}]"


def main():
    R, sub, note = load_b4()
    chk = {d: {m: float(np.mean(list(v.values()))) for m, v in measures(sub[d], (None, None, None)).items()} for d in DOMS}
    for d, (e, la) in {"base": (0.278, 142), "rl_zero_math": (0.314, 7799), "rl_zero_general": (0.137, 5879)}.items():
        if abs(chk[d]["ext"] - e) > 6e-4 or abs(chk[d]["lenA"] - la) > 0.6:
            raise SystemExit(f"bounds: {d} as it stands does not reproduce the submitted B4 table: {chk[d]}")
    v4 = b4(R)
    vc, side, info = cal()
    g0, e0 = vc[0]["stands"], vc[1]["stands"]
    if max(abs(a - b) for a, b in zip(g0 + e0, (-0.022, -0.047, 0.001, -0.023, -0.049, 0.003))) > 6e-4:
        raise SystemExit(f"bounds: B6 (iii) as it stands does not reproduce the submitted summary: {g0} {e0}")
    cnt = {}
    for d in DOMS:
        o = [r["set"] for r in R[d] if r["open"]]
        cnt[d] = {"open": len(o), "A": o.count("A"), "D": o.count("D")}
    units = {"B4:base": "base", "B4:rl_zero_math": "rl_zero_math", "B6:cal__dpo": "cal__dpo", "B6:cal__rlvr": "cal__rlvr"}
    allv = v4 + vc
    dec = {u: {lv: [v["name"] for v in allv if v["level"] == lv and k in v["can_change"]] for lv in ("hypothesis", "measure")}
           for u, k in units.items()}
    L = ["# F3 bounds check before the remaining large units", "",
         "Generated by `exp/analysis/f3_bounds.py`. Rule: registration amendment 18, eleventh note, written before any bound "
         "was computed. Still-capped generations are set to their extremes; a unit is continued only if it could change a "
         "registered verdict.", "", "## Per unit", "",
         "| unit | still capped | of them in a registered verdict | hypothesis-level verdicts it could change | "
         "other verdicts it could change |", "|---|---|---|---|---|"]
    for u, k in units.items():
        n, m = (cnt[k]["open"], cnt[k]["A"] + cnt[k]["D"]) if k in cnt else (info[k.split("__")[1]]["capped"],) * 2
        L.append(f"| {u} | {n} | {m} | {'; '.join(dec[u]['hypothesis']) or 'none'} | {'; '.join(dec[u]['measure']) or 'none'} |")
    L += ["", "B4 units as used here: " + "; ".join(
        f"{SHORT[d]}: {note.get(d, 'not continued')} (open A {cnt[d]['A']}, D {cnt[d]['D']})" for d in DOMS) + ".",
        "", "## Every verdict", "",
        "\"As it stands\" uses completed continuations. The range is over all states of all open units together.", "",
        "| quantity | as it stands | verdict | estimate range | widest CI limits | possible verdicts | units that can change it |",
        "|---|---|---|---|---|---|---|"]
    for v in allv:
        nd = 0 if v["name"].startswith("A length") else 2 if "ratio" in v["name"] else 3
        r = v["range"]
        rs = f"{r[0]:+.{nd}f} to {r[1]:+.{nd}f} | [{r[2]:+.{nd}f}, {r[3]:+.{nd}f}]" if r else "— | —"
        L.append(f"| {v['name']} | {fmt(v['stands'], nd)} | {v['verdict']} | {rs} | {', '.join(v['possible'])} | "
                 f"{', '.join(SHORT.get(u, u) for u in v['can_change']) or 'none'} |")
    L += ["", "## B6 (iii), not deciding: capped generations wrong or right at the arm's mean stated confidence", "",
          f"Mean stated confidence: RLVR {info['rlvr']['mean_confidence']:.1f}, DPO {info['dpo']['mean_confidence']:.1f}.", "",
          "| RLVR capped | DPO capped | gap, RLVR − DPO | ECE, RLVR − DPO | combined |", "|---|---|---|---|---|"]
    L += [f"| {s['rlvr']} | {s['dpo']} | {fmt(s['gap'], 3)} | {fmt(s['ece'], 3)} | {s['combined']} |" for s in side]
    out = C.ROOT / "results" / "eacl_revision_1" / "F3"
    (out / "bounds.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (out / "bounds.json").write_text(json.dumps({"decision": dec, "verdicts": allv, "counts": cnt, "notes": note,
                                                 "calibration": info, "calibration_mean_confidence": side}, indent=1),
                                     encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
