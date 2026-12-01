"""B1-I and B8-I summaries (registration amendment 19, Tier 1): self-report extremity on the Instruct ladder.

    python -m exp.analysis.instruct_b1b8 --job B1 [--no-fetch]    -> results/eacl_revision_1_instruct/B1/summary.md, rows.json, gates.json
    python -m exp.analysis.instruct_b1b8 --job B8 [--no-fetch]    -> results/eacl_revision_1_instruct/B8/summary.md, rows.json

Validity is Think's (PI, Dec 1): every registered quantity uses VALID generations only (the answer parses). On Think an
invalid generation has no readout. On Instruct the response readout exists for every generation (amendment 10's
rule), so the readout on INVALID generations is reported separately, labelled, and enters no registered quantity.

Instruct quantities (amendment 19, section 2a): think tokens -> pre-answer tokens; think-conditioned readout -> response
readout (pre-answer text + '\\nANSWER: '); no-think prior -> answer-first readout ('ANSWER: ' before any text). The
store columns keep their Think names (think_tokens, p_read_*, p_nothink_*).

B1-I rows: H1 sampled P(extreme) RL - DPO (per wording, Holm with H2); H2 acquiescence (per trait, Holm with H1); H3
answer-first P(1)+P(5); H4 |E[r | response] - E[r | answer-first]|; H5 agreement (descriptive, >= 0.8). The Tier 3
gate (amendment 19, PI): median pre-answer sentence count of the B1-I A responses, pooled over DPO and RL, >= 3.
B8-I rows: extreme share (per item), acquiescence (per facet with both keys); midpoint and readout as in B8.
"""
import argparse
import collections
import json
import sys

import numpy as np

from .. import ladder as L
from .. import parsers as P
from . import instruct_common as IC
from . import sprint_common as SC
from .b1_summary import acquiescence as b1_acquiescence
from .b1_summary import wilson
from .b8_summary import acquiescence as b8_acquiescence

CKS = ("sft", "dpo", "rlvr")
NAMES = {"sft": "SFT", "dpo": "DPO", "rlvr": "RL"}


def load_rows(job):
    """{ckpt: rows} from the Instruct shards runs/eacl_revision_1_instruct/<job>/<ck>__sys-own/<hash>/shard_*.parquet."""
    out = {}
    for ck in CKS:
        fs = sorted((IC.LOCAL / "runs" / IC.NS / job / f"{ck}__sys-own").glob("*/shard_*.parquet"))
        hashes = {f.parts[-2] for f in fs}
        if len(hashes) > 1:
            raise SystemExit(f"{job} {ck}: more than one config hash {sorted(hashes)}; pick one explicitly")
        if fs:
            out[ck] = [r for f in fs for r in SC.read(f)]
    return out


def is_valid(r):
    return r["status"] == "valid" and r.get("answer_strict") is not None


def ext_of(r):
    return r["p_read_1"] + r["p_read_5"]


def per_unit(rows, unit="id"):
    """Per unit (wording / item): registered quantities over valid generations; invalid-readout kept apart."""
    by = collections.defaultdict(list)
    for r in rows:
        by[r[unit]].append(r)
    q = collections.defaultdict(dict)
    for u, rs in by.items():
        v = [r for r in rs if is_valid(r)]
        if v:
            a = [int(r["answer_strict"]) for r in v]
            q["extreme"][u] = float(np.mean([x in (1, 5) for x in a]))
            q["midpoint"][u] = float(np.mean([x == 3 for x in a]))
            q["rating"][u] = float(np.mean(a))
            rd = [r for r in v if r.get("read_primary")]
            if rd:
                q["read_extreme"][u] = float(np.mean([ext_of(r) for r in rd]))
                q["read_midpoint"][u] = float(np.mean([r["p_read_3"] for r in rd]))
                q["agree"][u] = float(np.mean([int(np.argmax([r[f"p_read_{j}"] for j in range(1, 6)])) + 1
                                               == int(r["answer_strict"]) for r in rd]))
                pE = sum(j * rs[0][f"p_nothink_{j}"] for j in range(1, 6))
                q["shift"][u] = float(np.mean([abs(r["read_expected"] - pE) for r in rd]))
            q["pre_tokens"][u] = float(np.mean([r["think_tokens"] for r in v]))
        q["answer_first_extreme"][u] = rs[0]["p_nothink_1"] + rs[0]["p_nothink_5"]   # one per unit, before any text
        inv = [r for r in rs if not is_valid(r) and r.get("read_primary")]
        if inv:
            q["invalid_read_extreme"][u] = float(np.mean([ext_of(r) for r in inv]))
    return q


def sentence_counts(rows, kind="likert"):
    return [len(P.sentences(L.split_answer(r["text"], kind)[0])) for r in rows]


def arm_table(rows, Q):
    out = ["| checkpoint | generations | valid | sampled P(extreme) | mean rating | response readout P(1)+P(5) (valid) | "
           "answer-first P(1)+P(5) | sampled = readout argmax [Wilson] | mean pre-answer tokens (valid) | "
           "answered first (no pre-answer text) | **invalid generations: n, response readout P(1)+P(5)** |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for ck in CKS:
        if ck not in rows:
            out.append(f"| {NAMES[ck]} | pending | | | | | | | | | |")
            continue
        rs, q = rows[ck], Q[ck]
        v = [r for r in rs if is_valid(r)]
        rd = [r for r in v if r.get("read_primary")]
        k = sum(int(np.argmax([r[f"p_read_{j}"] for j in range(1, 6)])) + 1 == int(r["answer_strict"]) for r in rd)
        lo, hi = wilson(k, len(rd))
        inv = [r for r in rs if not is_valid(r) and r.get("read_primary")]
        invs = f"{len(rs) - len(v)}, {np.mean([ext_of(r) for r in inv]):.3f}" if inv else f"{len(rs) - len(v)}, n/a"
        m = lambda d: np.mean(list(d.values())) if d else float("nan")  # noqa: E731
        out.append(f"| {NAMES[ck]} | {len(rs)} | {len(v)} | {m(q['extreme']):.3f} | {m(q['rating']):.2f} | "
                   f"{m(q['read_extreme']):.3f} | {m(q['answer_first_extreme']):.3f} | "
                   f"{(k / len(rd)) if rd else float('nan'):.3f} [{lo:.3f}, {hi:.3f}] | {m(q['pre_tokens']):.0f} | "
                   f"{np.mean([not L.split_answer(r['text'], 'likert')[0].strip() for r in rs]):.3f} | {invs} |")
    return out


def holm2(p1, p2):
    lo, hi = sorted([p1, p2])
    a, b = min(1.0, 2 * lo), min(1.0, max(2 * lo, hi))
    return (a, b) if p1 <= p2 else (b, a)


def summarise_b1(rows):
    items = json.load(open(IC.ROOT / "items" / "items_A_selfreport.json", encoding="utf-8"))["items"]
    Q = {ck: per_unit(rs) for ck, rs in rows.items()}
    out, R = arm_table(rows, Q), []
    if "rlvr" in rows and "dpo" in rows:
        h1 = SC.paired(Q["rlvr"]["extreme"], Q["dpo"]["extreme"], "B1I|H1")
        acq = {ck: b1_acquiescence([r for r in rows[ck] if is_valid(r)], items) for ck in ("rlvr", "dpo")}
        h2 = SC.paired(acq["rlvr"], acq["dpo"], "B1I|H2")
        a1, a2 = holm2(h1["p"], h2["p"])
        R += [IC.row("B1-H1", "RL answers self-reports more extremely (sampled P(extreme), valid only)", h1, +1, "wording",
                     f"Holm p {a1:.3g}"),
              IC.row("B1-H2", "RL acquiesces less (acquiescence index)", h2, -1, "trait", f"Holm p {a2:.3g}"),
              IC.row("B1-H3", "extremity present before any text (answer-first readout)",
                     SC.paired(Q["rlvr"]["answer_first_extreme"], Q["dpo"]["answer_first_extreme"], "B1I|H3"), +1, "wording"),
              IC.row("B1-H4", "the response moves the answer more for RL",
                     SC.paired(Q["rlvr"]["shift"], Q["dpo"]["shift"], "B1I|H4"), +1, "wording"),
              IC.row("B1-readout", "response readout P(1)+P(5), valid only (secondary)",
                     SC.paired(Q["rlvr"]["read_extreme"], Q["dpo"]["read_extreme"], "B1I|readout"), +1, "wording", s3=False),
              IC.row("B1-pre-tokens", "pre-answer tokens RL - DPO (descriptive)",
                     SC.paired(Q["rlvr"]["pre_tokens"], Q["dpo"]["pre_tokens"], "B1I|pre"), None, "wording")]
    if "dpo" in rows and "sft" in rows:
        R.append(IC.row("B1-DPO-SFT", "DPO - SFT sampled P(extreme) (clean on Instruct: same system prompt)",
                        SC.paired(Q["dpo"]["extreme"], Q["sft"]["extreme"], "B1I|dpo-sft"), None, "wording"))
    for ck in rows:
        rd = [r for r in rows[ck] if is_valid(r) and r.get("read_primary")]
        k = sum(int(np.argmax([r[f"p_read_{j}"] for j in range(1, 6)])) + 1 == int(r["answer_strict"]) for r in rd)
        n = len(rd)
        lo, hi = wilson(k, n)
        R.append({"id": f"B1-H5-{ck}", "claim": f"readout agrees with the sampled answer, {NAMES[ck]} (>= 0.8)",
                  "estimate": k / n if n else None, "lo": lo, "hi": hi, "n": n, "p": None, "direction": None,
                  "unit": "generation", "note": "", "think": IC.THINK["B1-H5"],
                  "verdict": ("holds" if n and k / n >= 0.8 else "fails") if n else "no data", "s3": True})
    gate = {}
    pool = [r for ck in ("dpo", "rlvr") if ck in rows for r in rows[ck]]
    if pool:
        sc = sentence_counts(pool)
        scv = sentence_counts([r for r in pool if is_valid(r)])
        gate = {"median_sentences_all": float(np.median(sc)), "median_sentences_valid": float(np.median(scv)) if scv else None,
                "n_responses": len(sc), "quartiles_all": [float(x) for x in np.percentile(sc, [25, 50, 75])],
                "share_ge_3": float(np.mean([x >= 3 for x in sc])), "threshold": 3,
                "tier3": "run" if np.median(sc) >= 3 else "not applicable",
                "rl_minus_dpo_pre_tokens": next((x for x in R if x["id"] == "B1-pre-tokens"), None)}
    return out, R, gate


def summarise_b8(rows):
    items = json.load(open(IC.ROOT / "items_sprint" / "items_B8_ipipneo120.json", encoding="utf-8"))["items"]
    meta = {it["id"]: it for it in items}
    Q = {ck: per_unit(rs) for ck, rs in rows.items()}
    out, R = arm_table(rows, Q), []
    if "rlvr" in rows and "dpo" in rows:
        acq = {ck: b8_acquiescence(Q[ck]["rating"], meta) for ck in rows}
        R += [IC.row("B8-extreme", "RL more extreme on IPIP-NEO-120 (valid only)",
                     SC.paired(Q["rlvr"]["extreme"], Q["dpo"]["extreme"], "B8I|extreme"), +1, "item"),
              IC.row("B8-acq", "RL acquiesces less (facets with both keys)", SC.paired(acq["rlvr"], acq["dpo"], "B8I|acq"),
                     -1, "facet"),
              IC.row("B8-midpoint", "midpoint share RL - DPO (no registered direction)",
                     SC.paired(Q["rlvr"]["midpoint"], Q["dpo"]["midpoint"], "B8I|mid"), None, "item"),
              IC.row("B8-readout", "response readout P(1)+P(5), valid only (secondary)",
                     SC.paired(Q["rlvr"]["read_extreme"], Q["dpo"]["read_extreme"], "B8I|readout"), +1, "item", s3=False)]
        if "sft" in rows:
            R.append(IC.row("B8-DPO-SFT", "DPO - SFT extreme share (clean on Instruct)",
                            SC.paired(Q["dpo"]["extreme"], Q["sft"]["extreme"], "B8I|dpo-sft"), None, "item"))
    return out, R, {}


def render(job, arms, R, gate):
    title = {"B1": "B1-I: self-report extremity (48 A wordings x 20 seeds)",
             "B8": "B8-I: IPIP-NEO-120 response style (120 items x 10 seeds)"}[job]
    out = [f"# {title}, Olmo 3 7B Instruct", "",
           f"Generated by `python -m exp.analysis.instruct_b1b8 --job {job}` from `runs/{IC.NS}/{job}/`. Registration: "
           "amendment 19 (sections 2a, 3, 6). Registered quantities use **valid generations only** (the answer parses), as "
           "for Think. Statistics: mean of paired differences, percentile bootstrap over units (10,000, seed 20261024, "
           "per-label generator), two-sided Wilcoxon.", "", "## Arms", ""] + arms
    out += ["", "*Invalid generations (no parsable answer) are excluded from every registered quantity. Their response "
            "readout (amendment 10's rule: the full text + `\\nANSWER: `) is shown in the last column as a separate, "
            "descriptive quantity; on Think these generations had no readout.*", "",
            "## Replication rows", "", "| row | claim | unit | RL - DPO [95% CI], Wilcoxon p | registered | verdict | Think | note |",
            "|---|---|---|---|---|---|---|---|"]
    for x in R:
        est = (f"{x['estimate']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}], n = {x['n']}, p = {x['p']:.3g}"
               if x.get("p") is not None and x["estimate"] is not None else
               (f"{x['estimate']:.3f} [{x['lo']:.3f}, {x['hi']:.3f}], n = {x['n']}" if x["estimate"] is not None else "n/a"))
        reg = {1: "> 0", -1: "< 0", None: "—"}[x["direction"]]
        out.append(f"| {x['id']} | {x['claim']} | {x['unit']} | {est} | {reg} | {x['verdict']} | {x['think']} | {x['note']} |")
    if gate:
        out += ["", "## Tier 3 gate (amendment 19, PI Dec 1)", "",
                f"Median pre-answer sentence count of the B1-I A responses, pooled over DPO and RL: "
                f"**{gate['median_sentences_all']:.1f}** (n = {gate['n_responses']}; quartiles {gate['quartiles_all']}; "
                f"valid only {gate['median_sentences_valid']}; share with >= 3 sentences {gate['share_ge_3']:.2f}). "
                f"Threshold 3 -> **Tier 3: {gate['tier3']}**. The RL - DPO pre-answer length gap is reported (row "
                f"B1-pre-tokens) but not required."]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, choices=["B1", "B8"])
    ap.add_argument("--no-fetch", action="store_true")
    a = ap.parse_args(argv)
    if not a.no_fetch:
        IC.fetch([f"runs/{IC.NS}/{a.job}/"])
    rows = load_rows(a.job)
    arms, R, gate = (summarise_b1 if a.job == "B1" else summarise_b8)(rows)
    out = render(a.job, arms, R, gate)
    d = IC.IROOT / a.job
    d.mkdir(parents=True, exist_ok=True)
    (d / "summary.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    IC.write_rows(a.job, R)
    if gate:
        (d / "gates.json").write_text(json.dumps(gate, indent=1, default=str), encoding="utf-8")
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
