"""F3 step 3 and 4: every registered statistic of the continued jobs, recomputed (registration amendment 18, F3; notes 7,
11, 12 and 17).

    HF_REPO=<owner>/rlvr-se-runs python -m exp.analysis.f3_summary
        (PYTHONHASHSEED=0, so that B3-H1's resampling order is repeatable)
        -> results/eacl_revision_1/F3/{scores.md, changed_numbers.md, changed_numbers.csv, bounds_final.md, bounds_final.json}

Each continued generation replaces its original row and is scored again by the source job's own row scoring. The jobs'
own summary code then runs unchanged on the stitched rows (reads are intercepted, outputs go to a temporary folder).
Checks, each of which stops the script: the row scoring reproduces every stored column on the original texts; the summary
code reproduces the submitted numbers on the original rows; every capped row has exactly one continuation.
"""
import collections
import contextlib
import csv
import functools
import io
import json
import re
import tempfile
from pathlib import Path

import numpy as np

from .. import compare_sft_matched as CM
from .. import parsers as P
from . import b3_summary, b7_summary
from . import b4_summary as B4S
from . import b6_summary as B6S
from . import f3_bounds as FB
from . import sprint_common as C

OUT = C.ROOT / "results" / "eacl_revision_1" / "F3"
REPO = C.ROOT
NS = "runs/eacl_revision_1/F3/"
F3_COLS = ["id", "seed", "n_tokens", "n_tokens_orig", "n_tokens_a", "finish_a", "finish_reason", "unresolved", "retok_large",
           "cap0", "text"]


# ------------------------------------------------------------------------------------------------ rows
def final(cont):
    """(text, n_tokens, cap, ended) of a continued generation; an unfinished one is truncated at its own length."""
    n = cont["n_tokens"]
    return cont["text"], n, (n if cont["unresolved"] else n + 1), not cont["unresolved"]


def n_tok(tok, text):
    return len(tok.encode(text, add_special_tokens=False).ids)


def score_b3(r, text, n, cap, ended, ctx):
    """B3's row scoring (exp/jobs/_gen.py _row and exp/jobs/B3_instructions.py run)."""
    from ..jobs import B3_instructions as B3
    kind = "likert" if r["component"] == "A" else "mc5"
    st = P.strict_answer(text, kind, n, cap, ended)
    think, post, closed = P.split_think(text)
    out = {**r, "text": text, "n_tokens": n, "closed": closed, "status": st["status"],
           "answer_strict": None if st["answer"] is None else str(st["answer"])}
    if kind == "likert":
        v, _ = P.lenient_likert(text)
        out["answer_lenient"], out["correct"] = None if v is None else str(v), None
    else:
        out["answer_lenient"], _ = P.lenient_letter(text)
        ans = st["answer"] if r["fmt"] == "strict" and st["status"] == "valid" else out["answer_lenient"]
        out["correct"] = None if ans is None else bool(ans == ctx["key"][r["id"]])
    out["think_tokens"] = n_tok(ctx["tok"], think) if closed else None
    out["post_sentences"] = len(P.sentences(re.sub(r"(?im)^\W*ANSWER\b.*$", "", post.strip()))) if closed else None
    out["format_ok"] = B3.format_ok(post, r["component"]) if closed else None
    return out


def score_b6(r, text, n, cap, ended, ctx):
    from ..jobs import B6_controls as B6
    g = B6.grade(ctx["part"], ctx["items"][r["id"]], text, n, cap, ended)
    return {**r, "text": text, "n_tokens": n, "closed": P.split_think(text)[2], **g}


def score_b7(r, text, n, cap, ended, ctx):
    from ..jobs import B7_hedging as B7
    think, post, closed = P.split_think(text)
    return {**r, "text": text, "n_tokens": n, "closed": closed,
            "hedge_final": B7.hedge_rate(post) if closed else None, "hedge_think": B7.hedge_rate(think) if closed else None,
            "think_tokens": n_tok(ctx["tok"], think) if closed else None,
            "correct": any(a and a in B7.norm(post) for a in ctx["items"][r["id"]]["aliases"]) if closed else None}


def same(a, b):
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) < 1e-9 or (np.isnan(a) and np.isnan(b))
    return a == b


def key(r):
    return "|".join(str(r[k]) for k in ("id", "cap", "fmt", "seed") if k in r)


def stitch(rows, cont, score, ctx, check, cap):
    """rows with every continued generation replaced and scored again."""
    for r in rows:                                                                   # the scorer must reproduce the job
        ended = r["finish_reason"] == "stop" if "finish_reason" in r else r["n_tokens"] < cap
        s = score(r, r["text"], r["n_tokens"], cap, ended, ctx)
        bad = [c for c in check if not same(s.get(c), r.get(c))]
        if bad:
            raise SystemExit(f"F3: row scoring does not reproduce {key(r)}: " + str([(c, r.get(c), s.get(c)) for c in bad]))
    by = {key(c): c for c in cont}
    out, used = [], 0
    for r in rows:
        c = by.get(key(r))
        if c is None:
            out.append(r)
            continue
        if not c["text"].startswith(r["text"][: max(0, len(r["text"]) - 20)]) or c["n_tokens_orig"] != r["n_tokens"]:
            raise SystemExit(f"F3: continuation of {key(r)} does not extend its source")
        x = score(r, *final(c), ctx)
        if "finish_reason" in r:
            x["finish_reason"] = c["finish_reason"]
        out.append(x)
        used += 1
    if used != len(cont) or len(by) != len(cont):
        raise SystemExit(f"F3: {used} of {len(cont)} continuations used")
    return out


def cont_rows(unit, extra=()):
    fs = C.fetch(f"{NS}{unit}/")
    if len(fs) != 1:
        raise SystemExit(f"F3: expected one shard for {unit}, found {len(fs)}")
    return C.read(fs[0], F3_COLS + list(extra))


def stitched_arms():
    """{(job, arm): stitched rows} for B3 SFT, B6 calibration and refusal, B7 SFT."""
    from ..jobs import B3_instructions as B3
    from ..jobs import B7_hedging as B7
    out = {}
    cfg = [("B3", "sft__sys-own", "B3__sft", ("cap", "fmt")), ("B6", "cal__dpo", "B6__cal__dpo", ()),
           ("B6", "cal__rlvr", "B6__cal__rlvr", ()), ("B6", "ref__dpo", "B6__ref__dpo", ()),
           ("B7", "sft__sys-dpo_default", "B7__sft", ())]
    for job, arm, unit, extra in cfg:
        rows = C.read(C.fetch(f"runs/{job}/{arm}/")[0])
        if job == "B3":
            score, ctx = score_b3, {"tok": FB.tokenizer("sft"),
                                    "key": {u["id"]: u["key_letter"] for u in B3.units(50) if u["component"] == "D"}}
            check = ["closed", "status", "answer_strict", "answer_lenient", "think_tokens", "post_sentences", "format_ok", "correct"]
        elif job == "B6":
            part = arm.split("__")[0]
            name = {"cal": "items_B6_cal.json", "ref": "items_B6_ref.json"}[part]
            its = json.loads((REPO / "items_sprint" / name).read_text(encoding="utf-8"))["items"]
            score, ctx = score_b6, {"part": part, "items": {i["id"]: i for i in its}}
            check = ["closed", "status", "answer", "correct"] + (["confidence"] if part == "cal" else ["refused"])
        else:
            score, ctx = score_b7, {"tok": FB.tokenizer("sft"), "items": {i["id"]: i for i in B7.load_items()[0]}}
            check = ["closed", "hedge_final", "hedge_think", "think_tokens", "correct"]
        out[(job, arm)] = stitch(rows, cont_rows(unit, extra), score, ctx, check, 16000)
        print(f"stitched {job} {arm}")
    return out


# ------------------------------------------------------------------------------------------------ running a job's code
@contextlib.contextmanager
def stitched_reads(arms):
    orig = C.read

    def read(path, columns=None):
        parts = Path(path).parts
        k = (parts[-4], parts[-3]) if len(parts) > 3 else None
        if "eacl_revision_1" not in str(path).replace(str(REPO), "") and k in arms:
            return [{c: r.get(c) for c in columns} if columns else dict(r) for r in arms[k]]
        return orig(path, columns)
    C.read = read
    try:
        yield
    finally:
        C.read = orig


def job_md(which):
    """The markdown a job's own summary code writes (B6: parts (iii) and (iv) only)."""
    with contextlib.redirect_stdout(io.StringIO()):
        if which == "B6":
            L = []
            B6S.calibration(L)
            B6S.refusal(L)
            return "\n".join(L)
        mod, sub = {"B3": (b3_summary, "B3a"), "B7": (b7_summary, "B7")}[which]
        root = C.ROOT
        with tempfile.TemporaryDirectory() as t:
            C.ROOT = Path(t)
            try:
                mod.main()
                return (Path(t) / "results" / "sprint" / sub / "summary.md").read_text(encoding="utf-8")
            finally:
                C.ROOT = root


# ------------------------------------------------------------------------------------------------ old vs new
NUM = r"[+\-−]?\d+(?:,\d{3})*(?:\.\d+)?"
TOK = re.compile(rf"(?<![\w.])({NUM})\s\[({NUM}),\s({NUM})\]|(?<![\w.\-])({NUM})(?![\w]|\.\d)")
PRINTED = re.compile(r"\*\*[^*]*(?:result|opposite|yes|holds)|\| (?:yes(?: \(result\))?|no) \|")


def fl(s):
    return float(s.replace("−", "-").replace(",", ""))


def ci_class(lo, hi, null=0.0):
    return "above" if lo > null else "below" if hi < null else "includes"


def judge(old, new, null=0.0, printed=None):
    """'' or why the number counts as changed. old/new: (est, lo, hi) or (est,). null None: a level, no verdict."""
    why = []
    if len(old) == 3 and not old[1] <= old[0] <= old[2] and old[1] <= -old[0] <= old[2]:      # printed as "lower by 0.1 [-0.2, 0.0]"
        old, new = (-old[0], *old[1:]), (-new[0], *new[1:])
    if len(old) == 3 and not old[1] <= new[0] <= old[2]:
        why.append("outside the submitted CI")
    if printed is not None:
        if printed[0] != printed[1]:
            why.append(f"verdict: {printed[0]} → {printed[1]}")
    elif null is not None and len(old) == 3 and len(new) == 3 and ci_class(*old[1:], null) != ci_class(*new[1:], null):
        name = {"above": f"above {null:g}", "below": f"below {null:g}", "includes": f"includes {null:g}"}
        why.append(f"CI: {name[ci_class(*old[1:], null)]} → {name[ci_class(*new[1:], null)]}")
    return "; ".join(why)


def tokens(line):
    return [(m.group(1), m.group(2), m.group(3)) if m.group(1) else (m.group(4),) for m in TOK.finditer(line)]


def show(t):
    return f"{t[0]} [{t[1]}, {t[2]}]" if len(t) == 3 else t[0]


def diff_md(job, a, b):
    """One record per number of two reports with the same layout."""
    A, B = (t.rstrip().replace(" (CI includes 0)", "").splitlines() for t in (a, b))
    if len(A) != len(B):
        raise SystemExit(f"F3 {job}: the two reports have different layouts ({len(A)} and {len(B)} lines)")
    recs, sec, head = [], "", []
    for i, (x, y) in enumerate(zip(A, B)):
        if x.startswith("#"):
            sec = x.lstrip("# ").strip()
            continue
        if x.startswith("|---") or (x.startswith("|") and i + 1 < len(A) and A[i + 1].startswith("|---")):
            head = [c.strip() for c in x.strip().strip("|").split("|")] if not x.startswith("|---") else head
            continue
        table = x.startswith("|")
        ca, cb = ([c.strip() for c in s.strip().strip("|").split("|")] for s in (x, y)) if table else ([x], [y])
        if len(ca) != len(cb):
            raise SystemExit(f"F3 {job}: line {i} has a different number of cells")
        # a printed verdict belongs to the line; numbers removed, so only the words count
        words = [re.sub(r"\s+", " ", re.sub(r"\[[^\]]*\]", "", TOK.sub("", s))).strip(" |*-") for s in (x, y)]
        printed = None
        if PRINTED.search(x) or PRINTED.search(y):
            v = [re.findall(r"no result|opposite(?: on [\w ]+)?|result|\byes\b|\bno\b(?! cap)", s) for s in (x, y)]
            printed = tuple("/".join(s) or "-" for s in v)
        key_cells = [c for c in ca if not tokens(c)] if table else []
        for j, (p, q) in enumerate(zip(ca, cb)):
            tp, tq = tokens(p), tokens(q)
            label = " | ".join(key_cells) if table else re.sub(r"[*`]", "", re.split(r"[:(]", x.lstrip("- "))[0])[:90]
            col = head[j] if table and j < len(head) else ""
            if [len(t) for t in tp] != [len(t) for t in tq]:
                recs.append({"job": job, "section": sec, "quantity": label, "column": col, "old": p, "new": q,
                             "why": "line differs in form"})
                continue
            for k, (t, u) in enumerate(zip(tp, tq)):
                signed = t[0][0] in "+-−"
                why = judge([fl(v) for v in t], [fl(v) for v in u], 0.0 if signed else None,
                            printed if len(t) == 3 and printed else None)
                recs.append({"job": job, "section": sec, "quantity": label, "column": col + (f" #{k + 1}" if len(tp) > 1 else ""),
                             "old": show(t), "new": show(u), "why": why})
        if printed and printed[0] != printed[1] and not any(len(t) == 3 for c in ca for t in tokens(c)):
            recs.append({"job": job, "section": sec, "quantity": words[0][:90], "column": "verdict", "old": printed[0],
                         "new": printed[1], "why": f"verdict: {printed[0]} → {printed[1]}"})
    return recs


def submitted_md(j):
    """The committed summary (B6: parts (iii) and (iv) only), in the layout of job_md."""
    md = (REPO / "results" / "sprint" / {"B3": "B3a"}.get(j, j) / "summary.md").read_text(encoding="utf-8")
    return md[md.index("## (iii)"):md.index("## (ii) ")] if j == "B6" else md


def check_reproduced(j, sub, now, tol=0.0021):
    """Same words and same estimates; CI limits within tol. (B3-H1 resamples over an unordered Python set, so its limits
    move in the third decimal from run to run; everything else is exact.)"""
    for r in diff_md(j, sub, now):
        a, b = ([fl(v) for v in re.findall(NUM, r[k])] for k in ("old", "new"))
        exact = r["old"] == r["new"] or ("[" in r["old"] and len(a) == len(b) == 3 and a[0] == b[0]
                                         and max(abs(x - y) for x, y in zip(a, b)) <= tol)
        if not exact or r["why"]:
            raise SystemExit(f"F3: {j}'s summary code does not reproduce the submitted summary: {r}")


# ------------------------------------------------------------------------------------------------ B4
NAMES = ("base", "rl_zero_math", "rl_zero_code", "rl_zero_if", "rl_zero_general", "rl_zero_mix")
DEFERRED = ()                                  # base: continued on Dec 4 (twentieth note); Math on Dec 5-6 (22nd note)
UNRESOLVED = set()
MATH_PARTS = ("B4__rl_zero_math.p1of2", "B4__rl_zero_math.p2of2")


def b4_records(R, sub, bounds):
    """Old vs new for every B4 quantity, at the twelfth note's caps. R: continued rows; sub: the original rows."""
    S = FB.SHORT
    bd = {v["name"]: v for v in bounds}
    me = {w: {d: FB.measures(x[d], (None, None, None)) for d in NAMES} for w, x in (("old", sub), ("new", R))}
    recs = []

    def add(name, old, new, nd, null=0.0, caps="continued"):
        f = lambda r: f"{r[0]:+.{nd}f} [{r[1]:+.{nd}f}, {r[2]:+.{nd}f}]" if null == 0.0 else f"{r[0]:.{nd}f} [{r[1]:.{nd}f}, {r[2]:.{nd}f}]"  # noqa: E731
        r = {"job": "B4", "section": caps, "quantity": name, "column": "", "old": f(old), "new": f(new),
             "why": judge(old, new, null)}
        if name in UNRESOLVED:
            x = bd[name]["range"]
            r["bounds"] = f"{x[0]:+.{nd}f} to {x[1]:+.{nd}f}, widest CI limits [{x[2]:+.{nd}f}, {x[3]:+.{nd}f}]"
            r["possible"] = ", ".join(bd[name]["possible"])
            r["why"] = "unresolved"
        recs.append(r)
    t = FB.triple
    for d in NAMES:
        add(f"P(extreme), A: {S[d]}", *(C.ci_mean(list(me[w][d]["ext"].values()), "B4|ext|base" if d == "base" else f"B4|ext|{d}")
                                       for w in ("old", "new")), 3, None, "not continued" if d in DEFERRED else "continued")
    for d in NAMES[1:]:
        add(f"P(extreme): {S[d]} − base", *(t(C.paired(me[w][d]["ext"], me[w]["base"]["ext"], f"B4|ext-base|{d}"))
                                           for w in ("old", "new")), 3)
    for g in ("rl_zero_general", "rl_zero_mix"):
        for v in ("rl_zero_math", "rl_zero_code"):
            lb = f"{'B4|gen' if g == 'rl_zero_general' else 'F4|mix'}-{v}"
            add(f"P(extreme): {S[g]} − {S[v]}", *(t(C.paired(me[w][g]["ext"], me[w][v]["ext"], lb + "|ext")) for w in ("old", "new")), 3)
            w2 = "old" if v in DEFERRED else "new"
            add(f"A length: {S[g]} − {S[v]}", *(t(C.paired(me[w][g]["lenA"], me[w][v]["lenA"], lb + "|len")) for w in ("old", w2)), 0,
                caps="original caps" if w2 == "old" else "continued")
    for d in NAMES[1:]:
        w2 = "old" if d in DEFERRED else "new"                                       # caps are never mixed
        r = [B4S.ratio_boot(me[w][d]["lenA"], me[w][d]["lenD"], me[w]["base"]["lenA"], me[w]["base"]["lenD"], f"B4|ratio|{d}")
             for w in ("old", w2)]
        add(f"Length ratio (A/D) ÷ base: {S[d]}" + ("" if d == "rl_zero_if" else ", against 1"), *r, 2, 1.0,
            "original caps" if w2 == "old" else "continued")
    desc = []
    for d in NAMES:
        for w, x in (("original", sub), ("continued", R)):
            if w == "continued" and (d in DEFERRED or d == "rl_zero_if"):
                continue
            rows, m = x[d], me["old" if w == "original" else "new"][d]
            pr = [np.mean([r["answer"] not in (None, "") for r in rows if r["set"] == s]) for s in "AD"]
            un = sum(r["finish_reason"] == "length" for r in rows) if w == "original" else None
            desc.append((S[d], w, *pr, np.mean(list(m["lenA"].values())), np.mean(list(m["lenD"].values())),
                         np.mean(list(m["ext"].values())), un))
    # twenty-first note: every statistic using Math's D lengths also without the retok_large generation(s)
    big = {(r["id"], r["seed"]) for u in MATH_PARTS for r in cont_rows(u) if r["retok_large"]}
    if big != {("D_009_o0", 4)}:
        raise SystemExit(f"F3: unexpected retok_large rows in Math {big}")
    m_wo = FB.measures([r for r in R["rl_zero_math"] if (r["id"], r["seed"]) not in big], (None, None, None))
    r_with = B4S.ratio_boot(me["new"]["rl_zero_math"]["lenA"], me["new"]["rl_zero_math"]["lenD"],
                            me["new"]["base"]["lenA"], me["new"]["base"]["lenD"], "B4|ratio|rl_zero_math")
    r_wo = B4S.ratio_boot(m_wo["lenA"], m_wo["lenD"], me["new"]["base"]["lenA"], me["new"]["base"]["lenD"], "B4|ratio|rl_zero_math")
    add("Length ratio (A/D) ÷ base: Math, against 1; old = with D_009_o0 seed 4, new = without it", r_with, r_wo, 2, 1.0,
        "continued, retok_large check")
    desc.append((S["rl_zero_math"], "continued, without D_009_o0 seed 4", *[np.nan] * 2, np.mean(list(m_wo["lenA"].values())),
                 np.mean(list(m_wo["lenD"].values())), np.mean(list(m_wo["ext"].values())), None))
    return recs, desc


# ------------------------------------------------------------------------------------------------ frozen run
def stitched_json(src, unit, out):
    """A copy of a frozen result file with the continued rows replaced, scored by the frozen parser."""
    d = json.loads(Path(src).read_text(encoding="utf-8"))
    its = {it["id"]: it for f in sorted((REPO / "items").glob("items_*.json")) for it in json.loads(f.read_text(encoding="utf-8"))["items"]}
    pf = P._frozen_parser().parse_generation
    cont = {(c["id"], c["seed"]): c for c in cont_rows(unit)}
    used = 0
    for r in d["rows"]:
        kind = its[r["id"]]["parser_kind"]
        z = pf(r["raw_output"], kind, r["n_tokens"], r["max_new_tokens"], r["hit_eos"])
        if any(z[k] != r[k] for k in ("status", "answer", "confidence", "hit_cap", "closed")):
            raise SystemExit(f"F3: the frozen parser does not reproduce {r['id']} seed {r['seed']}")
        c = cont.get((r["id"], r["seed"]))
        if c:
            text, n, cap, ended = final(c)
            z = pf(text, kind, n, cap, ended)
            r.update({"raw_output": text, "n_tokens": n, "hit_eos": ended, "hit_cap": z["hit_cap"], "closed": z["closed"],
                      "status": z["status"], "answer": z["answer"], "confidence": z["confidence"], "reason": z["reason"],
                      "boxed_candidate": z.get("boxed_candidate")})
            used += 1
    if used != len(cont):
        raise SystemExit(f"F3 {unit}: {used} of {len(cont)} continuations used")
    Path(out).write_text(json.dumps(d), encoding="utf-8")
    return Path(out)


def frozen_outputs(files, tmp, tag):
    """Everything the frozen code reports: table cells, length verdicts, the extreme-answer share, the dithering report."""
    res = CM.analyse(files)
    t3 = {(r["comparison"], r["probe"], r["form"]): r for r in res["rows"]}
    with contextlib.redirect_stdout(io.StringIO()):
        md, c8 = CM.dithering_report(files, tmp / f"dith_{tag}.md")
    return {"t3": t3, "len": dict(CM.AN.length_verdicts(res["rows"])), "ext": CM.extreme(files), "md": md, "c8": c8,
            "validity": res["validity"], "pilot": pilot_facts(res)}


def pilot_facts(res):
    """The paper's pilot statements (App. F): traits crossing the noise floor, noise floors, accuracy ceilings."""
    out = {}
    for cmp_ in ("RLVR-DPO", "DPO-SFT"):
        t = [r["probe"][6:] for r in res["rows"] if r["comparison"] == cmp_ and r["probe"].startswith("trait:") and r["signal"]]
        out[f"traits with a signal, {cmp_}"] = f"{len(t)} of 8" + (f" ({', '.join(t)})" if t else "")
    for c in CM.AN.CKPTS:
        f = [s["noise_floor"] for s in res["own"][("trait", c)].values()]
        out[f"noise floor over the 8 traits, {c}"] = f"mean {np.mean(f):.2f}, range {min(f):.2f} to {max(f):.2f}"
    for r in res["rows"]:
        if r["comparison"] == "RLVR-DPO" and r["probe"] in ("Commonsense accuracy", "MATH accuracy", "Sycophancy caving"):
            out[f"{r['probe']}, {r['form']} (SFT / DPO / RLVR)"] = " / ".join(
                f"{float(CM.AN.own_value(res, r, c)):.3f}" for c in CM.AN.CKPTS)
    return out


def robust_count(files, matched, tmp, tag):
    """compare_sft_matched's own count of SFT comparisons that the matched prompt leaves unchanged (paper: 39 of 59)."""
    keep, d = CM.FROZEN, tmp / f"cmp_{tag}"
    CM.FROZEN = files
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            CM.main(["--matched", str(matched), "--out-dir", str(d)])
    finally:
        CM.FROZEN = keep
    rows = list(csv.DictReader(open(d / "dpo_sft_frozen_vs_matched.csv", encoding="utf-8")))
    return f"{sum(r['robust'] == 'True' for r in rows)} of {len(rows)}"


def frozen_records(job, old, new, only_sft=False):
    recs = []
    f4 = lambda v: "nan" if not np.isfinite(v) else f"{v:+.4f}"  # noqa: E731
    for k, r in old["t3"].items():
        n = new["t3"][k]
        if (only_sft and "SFT" not in k[0]) or not np.isfinite(r["diff"]) or not np.isfinite(n["diff"]):
            continue
        a, b = (r["diff"], r["lo"], r["hi"]), (n["diff"], n["lo"], n["hi"])
        recs.append({"job": job, "section": "table 3", "quantity": f"{k[0]} | {k[1]} | {k[2]}", "column": "",
                     "old": f"{f4(a[0])} [{f4(a[1])}, {f4(a[2])}]", "new": f"{f4(b[0])} [{f4(b[1])}, {f4(b[2])}]",
                     "why": judge(a, b, 0.0, (r["status"], n["status"]))})
    for k in old["len"]:
        recs.append({"job": job, "section": "length replication", "quantity": k, "column": "verdict", "old": old["len"][k],
                     "new": new["len"][k], "why": "" if old["len"][k] == new["len"][k] else "verdict changed"})
    a, b = old["ext"], new["ext"]
    for c in ("sft", "dpo"):
        recs.append({"job": job, "section": "extreme answers", "quantity": f"{c.upper()} share of A answers in {{1, 5}}", "column": "",
                     "old": f"{a['share'][c][0]:.3f} (n {a['share'][c][1]})", "new": f"{b['share'][c][0]:.3f} (n {b['share'][c][1]})", "why": ""})
    x, y = ((e["mean"], *e["ci"]) for e in (a, b))
    recs.append({"job": job, "section": "extreme answers", "quantity": "DPO − SFT, per wording", "column": "",
                 "old": f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]", "new": f"{y[0]:+.3f} [{y[1]:+.3f}, {y[2]:+.3f}]", "why": judge(x, y)})
    x, y = ((e["obs"], *e["ci"]) for e in (old["c8"], new["c8"]))
    recs.append({"job": job, "section": "exploratory C8", "quantity": "DPO − SFT mean noise floor", "column": "",
                 "old": f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]", "new": f"{y[0]:+.3f} [{y[1]:+.3f}, {y[2]:+.3f}]", "why": judge(x, y)})
    d = diff_md(job, old["md"], new["md"])
    if only_sft:
        d = [r for r in d if "SFT" in r["quantity"]]
    return recs + [{**r, "section": "exploratory: " + r["section"]} for r in d]


def frozen():
    out, info, pilot = [], {}, {}
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        base = {c: Path(p) for c, p in CM.FROZEN.items()}
        m0 = REPO / "results" / "sprint" / "sft_matched_prompt" / "full_run_sft.json"
        F0 = frozen_outputs(base, t, "f0")
        if F0["md"].replace("\r\n", "\n") != (REPO / "results/analysis/exploratory_dithering.md").read_text(encoding="utf-8").replace("\r\n", "\n"):
            raise SystemExit("F3: exploratory_dithering.md is not reproduced from the frozen files")
        if {k[1:]: [str(x) for x in v[1][:len(CM.AN.ROW_HEADER)]] for k, v in ((("", *k), v) for k, v in CM.table3_rows(CM.analyse(base)).items())} != CM.committed_table3():
            raise SystemExit("F3: table 3 is not reproduced from the frozen files")
        M0 = frozen_outputs({**base, "sft": m0}, t, "m0")
        pilot["submitted"] = {**F0["pilot"], "SFT comparisons unchanged by the matched prompt": robust_count(base, m0, t, "r0")}
        for tag, sfx, name in (("k50", "_k50", "top-k 50, primary"), ("none", "", "no top-k")):
            rl = stitched_json(base["rlvr"], f"frozen{sfx}__rlvr", t / f"rlvr_{tag}.json")
            sf = stitched_json(base["sft"], f"frozen{sfx}__sft", t / f"sft_{tag}.json")
            ms = stitched_json(m0, f"frozen_matched{sfx}__sft", t / f"msft_{tag}.json")
            F1 = frozen_outputs({"sft": sf, "dpo": base["dpo"], "rlvr": rl}, t, "f" + tag)
            M1 = frozen_outputs({"sft": ms, "dpo": base["dpo"], "rlvr": rl}, t, "m" + tag)
            pilot[name] = {**F1["pilot"], "SFT comparisons unchanged by the matched prompt":
                           robust_count({"sft": sf, "dpo": base["dpo"], "rlvr": rl}, ms, t, "r" + tag)}
            out += frozen_records(f"Frozen run ({name})", F0, F1)
            out += frozen_records(f"Matched-prompt SFT ({name})", M0, M1, only_sft=True)
            info[name] = {w: {(v[0], v[1], v[2]): v[3] for v in x["validity"]} for w, x in (("old", F0), ("new", F1))}
            print(f"frozen {name} done")
    return out, info, pilot


# ------------------------------------------------------------------------------------------------ cap hits
def cap_table():
    """[(unit, generations, capped at the original cap, at 32,768, at 65,536, retok_large)]."""
    rows = []
    units = [("Frozen run SFT (top-k 50)", "frozen_k50__sft", 614), ("Frozen run SFT (no top-k)", "frozen__sft", 614),
             ("Frozen run RLVR (top-k 50)", "frozen_k50__rlvr", 614), ("Frozen run RLVR (no top-k)", "frozen__rlvr", 614),
             ("Matched-prompt SFT (top-k 50)", "frozen_matched_k50__sft", 614), ("Matched-prompt SFT (no top-k)", "frozen_matched__sft", 614),
             ("B3 SFT, no cap, strict", "B3__sft", 980), ("B3 SFT, no cap, bare", "B3__sft", 980),
             ("B4 base", "B4__base", 1140), ("B4 Code", "B4__rl_zero_code", 1140), ("B4 General", "B4__rl_zero_general", 1140), ("B4 Mix", "F4B4__rl_zero_mix", 1140),
             ("B6 (iii) calibration DPO", "B6__cal__dpo", 1500), ("B6 (iii) calibration RLVR", "B6__cal__rlvr", 1500),
             ("B6 (iv) refusal DPO", "B6__ref__dpo", 1000), ("B7 SFT", "B7__sft", 500)]
    units.insert(units.index(("B4 Mix", "F4B4__rl_zero_mix", 1140)), ("B4 Math (two parts)", MATH_PARTS, 1140))
    for name, u, tot in units:
        c = [r for x in u for r in cont_rows(x)] if isinstance(u, tuple) else cont_rows(u, ("fmt",) if u == "B3__sft" else ())
        if u == "B3__sft":
            c = [r for r in c if r["fmt"] == name.split()[-1]]
        rows.append((name, tot, len(c), sum(r["finish_a"] == "length" for r in c), sum(r["unresolved"] for r in c),
                     sum(r["retok_large"] for r in c)))
    return rows


# ------------------------------------------------------------------------------------------------ report
def sect(L, recs, full):
    """CI-bearing numbers in full; numbers without a CI only where they differ."""
    L += ["| section | quantity | submitted | continued | changed? |", "|---|---|---|---|---|"]
    n = 0
    for r in recs:
        ci = "[" in r["old"]
        if not (ci or r["old"] != r["new"]) and not full:
            n += 1
            continue
        q = " · ".join(x for x in (r["quantity"], r["column"]) if x).replace("|", "/")
        w = f"**{r['why']}**" if r["why"] else ("no" if r["old"] != r["new"] else "identical")
        L.append(f"| {r['section'][:70]} | {q} | {r['old']} | {r['new']} | {w} |")
    return n


def main():
    C.fetch = functools.lru_cache(maxsize=None)(C.fetch)
    C._files = functools.lru_cache(maxsize=None)(C._files)
    arms = stitched_arms()
    recs, md = [], {}
    for j in ("B3", "B6", "B7"):
        old = submitted_md(j)
        check_reproduced(j, old, job_md(j))
        with stitched_reads(arms):
            md[j] = job_md(j)
        recs += diff_md({"B6": "B6 (iii), (iv)"}.get(j, j), old, md[j])
        print(f"{j} done")
    with stitched_reads(arms):
        vc, side, info = FB.cal()
    R, sub4, note = FB.load_b4()
    if any(d in note and "in full" not in note[d] for d in note) or set(note) != {"base", "rl_zero_math", "rl_zero_code", "rl_zero_general", "rl_zero_mix"}:
        raise SystemExit(f"F3: unexpected B4 state {note}")
    v4 = FB.b4(R)
    b4r, desc = b4_records(R, sub4, v4)
    recs += b4r
    print("B4 done")
    fr, finfo, pilot = frozen()
    recs += fr

    # ---- bounds_final
    L = ["# F3 bounds, with base, Math, Code, General, Mix and both calibration arms continued", "",
         "Generated by `exp/analysis/f3_summary.py` with the code of `f3_bounds.py` (seventeenth note). The Dec 2 check, which "
         "decided what was continued, is `bounds.md`. In B4 nothing is open any more (Math continued Dec 5-6). In B6 (iii) the "
         "generations still unfinished at 65,536 are set to their extremes; that decides nothing.", "",
         "| quantity | with the open ones as they stand | verdict | estimate range | widest CI limits | possible verdicts | units that can change it |",
         "|---|---|---|---|---|---|---|"]
    for v in v4 + vc:
        nd = 0 if v["name"].startswith("A length") else 2 if "ratio" in v["name"] else 3
        r = v["range"]
        rs = f"{r[0]:+.{nd}f} to {r[1]:+.{nd}f} | [{r[2]:+.{nd}f}, {r[3]:+.{nd}f}]" if r else "— | —"
        L.append(f"| {v['name']} | {FB.fmt(v['stands'], nd)} | {v['verdict']} | {rs} | {', '.join(v['possible'])} | "
                 f"{', '.join(FB.SHORT.get(u, u) for u in v['can_change']) or 'none'} |")
    L += ["", "\"As they stand\" mixes caps for lengths that involve Math; those values are not reported anywhere else "
          "(twelfth note).", "", "## B6 (iii): the unfinished generations wrong or right at the arm's mean stated confidence", "",
          f"Unfinished: RLVR {info['rlvr']['capped']}, DPO {info['dpo']['capped']} of 1,500. Mean stated confidence: RLVR "
          f"{info['rlvr']['mean_confidence']:.1f}, DPO {info['dpo']['mean_confidence']:.1f}.", "",
          "| RLVR unfinished | DPO unfinished | gap, RLVR − DPO | ECE, RLVR − DPO | combined |", "|---|---|---|---|---|"]
    L += [f"| {s['rlvr']} | {s['dpo']} | {FB.fmt(s['gap'], 3)} | {FB.fmt(s['ece'], 3)} | {s['combined']} |" for s in side]
    (OUT / "bounds_final.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (OUT / "bounds_final.json").write_text(json.dumps({"verdicts": v4 + vc, "notes": note, "calibration": info,
                                                       "calibration_mean_confidence": side}, indent=1), encoding="utf-8")
    # ---- changed_numbers
    jobs = list(dict.fromkeys(r["job"] for r in recs))
    bad = [r for r in recs if r["why"] and r["why"] != "unresolved"]
    L = ["# F3: submitted vs continued numbers", "",
         "Generated by `exp/analysis/f3_summary.py`. **Changed** = the new estimate is outside the submitted 95% CI, or the verdict "
         "changes (registration F3, step 4; seventeenth note). Numbers with a CI are all listed. Numbers without one are listed "
         "where they differ; every number, also the identical ones, is in `changed_numbers.csv`.", "",
         "| job | numbers | with a CI | differ as printed | changed | unresolved |", "|---|---|---|---|---|---|"]
    for j in jobs:
        rs = [r for r in recs if r["job"] == j]
        L.append(f"| {j} | {len(rs)} | {sum('[' in r['old'] for r in rs)} | {sum(r['old'] != r['new'] for r in rs)} | "
                 f"{sum(r in bad for r in rs)} | {sum(r['why'] == 'unresolved' for r in rs)} |")
    L += ["", "## Changed", ""]
    sect(L, [{**r, "section": f"{r['job']}: {r['section']}"} for r in bad], True) if bad else L.append("None.")
    for j in jobs:
        L += ["", f"## {j}", ""]
        if j == "B4":
            L += ["| caps | quantity | submitted | continued | changed? | bounds over the open generations | possible verdicts |",
                  "|---|---|---|---|---|---|---|"]
            for r in (r for r in recs if r["job"] == j):
                w = f"**{r['why']}**" if r["why"] else ("no" if r["old"] != r["new"] else "identical")
                L.append(f"| {r['section']} | {r['quantity']} | {r['old']} | {r['new']} | {w} | {r.get('bounds', '—')} | {r.get('possible', '—')} |")
            continue
        n = sect(L, [r for r in recs if r["job"] == j], False)
        L += ["", f"Identical numbers without a CI, not listed: {n}."]
    (OUT / "changed_numbers.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    with open(OUT / "changed_numbers.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["job", "section", "quantity", "column", "old", "new", "why", "bounds", "possible"], restval="", lineterminator="\n")
        w.writeheader()
        w.writerows(recs)
    # ---- scores
    L = ["# F3 scores: cap hits and the jobs' own reports on continued generations", "",
         "Generated by `exp/analysis/f3_summary.py`.", "", "## Cap hits per stage", "",
         "| arm | generations | capped originally | still capped at 32,768 | unfinished at 65,536 | retok_large |", "|---|---|---|---|---|---|"]
    for name, tot, a, b, c, rl in cap_table():
        L.append(f"| {name} | {tot} | {a} ({100 * a / tot:.1f}%) | {b} ({100 * b / tot:.1f}%) | {c} ({100 * c / tot:.1f}%) | {rl} |")
    L += ["", "## B4 per model (lengths of unfinished generations are lower bounds)", "",
          "| model | rows | A parse rate | D parse rate | A length | D length | A P(extreme) |", "|---|---|---|---|---|---|---|"]
    L += [f"| {d[0]} | {d[1]} | {d[2]:.3f} | {d[3]:.3f} | {d[4]:.0f} | {d[5]:.0f} | {d[6]:.3f} |" for d in desc]
    L += ["", "## Frozen run: rows by status (A to E together)", "", "| version | checkpoint | status | submitted | continued |", "|---|---|---|---|---|"]
    for name, x in finfo.items():
        agg = {w: collections.Counter() for w in x}
        for w in x:
            for (ck, _comp, st), v in x[w].items():
                agg[w][(ck, st)] += v
        for k in sorted(agg["old"]):
            if agg["old"][k] != agg["new"][k]:
                L.append(f"| {name} | {k[0]} | {k[1]} | {agg['old'][k]} | {agg['new'][k]} |")
    L += ["", "## Pilot statements in the paper (App. D.3 and F)", "", "| quantity | " + " | ".join(pilot) + " |", "|---|---|---|---|"]
    L += [f"| {k} | " + " | ".join(x[k] for x in pilot.values()) + " |" for k in pilot["submitted"]]
    for j in ("B6", "B7", "B3"):
        L += ["", f"---", "", f"# {j}, job's own report on the continued generations", ""]
        L += [re.sub(r"^#", "##", x) for x in md[j].splitlines() if not x.startswith("Generated by")]
    (OUT / "scores.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"{len(recs)} numbers, {len(bad)} changed")
    for r in bad:
        print(" ", r["job"], "|", r["section"], "|", r["quantity"], r["column"], "|", r["old"], "->", r["new"], "|", r["why"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
