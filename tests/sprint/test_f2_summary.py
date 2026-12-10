"""exp.analysis.f2_summary: pairing, unequal-seed answer change, specificity and the claim rules (CPU)."""
import numpy as np

from exp.analysis import f2_summary as S
from exp.jobs import F2_interventions as F2


def row(c, i, comp, seed, tok=100, ext=0.5, ans="3", model="rlvr", layer=19, **k):
    return {"condition": c, "model": model, "layer": layer, "id": i, "component": comp, "seed": seed, "think_tok": tok,
            "closed": True, "read_ext": ext if comp == "A" else None, "status": "valid", "answer": ans,
            "capped_32k": False, "unresolved": False, **k}


def test_reparse_drops_the_end_token():
    k = {"a": "likert"}
    r = {"id": "a", "text": "<think>x</think>\nANSWER: 3<|endoftext|>", "n_new": 9, "unresolved": False}
    assert S.reparse(r, k) == ("valid", "3")
    assert S.reparse({**r, "text": "<think>x", "unresolved": True}, k)[0] == "truncated"
    assert S.reparse({**r, "text": "<think>x<|endoftext|>"}, k)[0] == "early_stop"


def test_item_means_skip_undefined():
    rs = [row("c", "a", "A", 0, ext=0.2), row("c", "a", "A", 1, ext=None), row("c", "b", "A", 0, ext=None),
          row("c", "d", "D", 0)]
    assert S.item_means(rs, "rext", "A") == {"a": 0.2}
    assert set(S.item_means(rs, "lenA", "A")) == {"a", "b"}
    assert S.item_means([row("c", "a", "A", 0, ans="5"), row("c", "a", "A", 1, ans="2"),
                         row("c", "a", "A", 2, ans="1", status="no_answer")], "sext", "A") == {"a": 0.5}


def test_change_rate_uses_unequal_seeds_only():
    a = {"x": {0: "1", 1: "2"}}
    assert S.change_rate(a, {"x": {0: "2", 1: "1"}}, False) == {"x": 0.0}      # equal seeds differ, unequal agree
    assert S.change_rate(a, a, True) == {"x": 1.0}
    assert S.change_rate({"x": {0: "1"}}, {"x": {0: "2"}}, False) == {}
    assert S.change_rate({"x": {0: "1", 1: "1", 2: "2"}}, {"x": {0: "1", 1: "1", 2: "2"}}, True) == {"x": 2 / 3}


def test_claim_rules():
    r = lambda lo, hi: {"mean": (lo + hi) / 2, "lo": lo, "hi": hi, "n": 48}  # noqa: E731
    assert S.contradicted(r(-.3, -.1), r(-.2, -.05))
    assert not S.contradicted(r(-.3, -.1), r(-.2, .05)) and not S.contradicted(r(-.3, .1), r(-.2, -.05))
    assert "no evidence" in S.words(r(-.1, .2), "an increase") and "+0.200" in S.words(r(-.1, .2), "an increase")
    assert "-0.100" in S.words(r(-.1, .2), "a reduction", up=False)
    assert "opposite" in S.words(r(.1, .2), "a reduction", up=False)
    assert S.ratio_verdict(r(1.1, 1.4), True) == "result" and S.ratio_verdict(r(1.1, 1.4), False) == "opposite"


def test_section4_comparators():
    r = lambda m, lo, hi: {"mean": m, "lo": lo, "hi": hi, "n": 48}  # noqa: E731
    ab = r(-.05, -.15, .05)
    assert S.section4(ab, r(.20, .1, .3)) == {"own_gap": "holds", "b1_gap": "holds", "differ": False}
    assert S.section4(ab, r(.10, .05, .15)) == {"own_gap": "does not hold", "b1_gap": "holds", "differ": True}
    assert S.section4(ab, r(.10, -.05, .25))["own_gap"] == "no gap to remove"


def test_alpha2_bounds():
    its = [f"i{n}" for n in range(20)]
    mk = lambda c, x: [row(c, i, "A", s, ext=x, tok=1000) for i in its for s in range(5)]  # noqa: E731
    real, rands = mk("r", 0.6), [mk(f"x{j}", 0.5) for j in range(5)]
    b = S.bounds(real, rands, "rext", "A", "t")
    assert b["verdict"] == "above random" and b["unfinished"] == 0 and abs(b["low"]["mean"] - b["high"]["mean"]) < 1e-9
    for rs in rands:                                             # 2 of 5 seeds unfinished everywhere
        for r in rs:
            if r["seed"] < 2:
                r.update(unresolved=True, closed=False, read_ext=None, status="truncated", answer=None, think_tok=32768)
    b = S.bounds(real, rands, "rext", "A", "t")
    assert abs(b["low"]["mean"] - (0.6 - 0.7)) < 1e-9 and abs(b["high"]["mean"] - 0.3) < 1e-9 and b["verdict"] == "unresolved"
    b = S.bounds(real, rands, "lenA", "A", "t")
    assert abs(b["low"]["mean"] - (1000 - (2 * 65536 + 3000) / 5)) < 1e-6 and b["verdict"] == "below random"


def test_full_analysis_recovers_planted_effects():
    g = np.random.default_rng(0)
    its = F2.items()
    lev = {i["id"]: g.uniform(0.2, 0.6) for i in its}
    rows = []
    for u in ("rlvr_L19", "dpo_L19"):
        m = u.split("_")[0]
        for c, kind, al, j in F2.conditions(u):
            for it in its:
                for s in range(5):
                    x = lev[it["id"]] + g.normal(0, 0.02)
                    t = 1000 + g.normal(0, 20)
                    if c == "rlvr_ablate_backtrack":
                        x, t = x - 0.10, t * 0.5
                    if c == "rlvr_ablate_rand0":
                        x -= 0.05                                  # mean over five random directions: -0.01
                    if c == "dpo_plus_offset_1.0" and it["component"] == "A":
                        t *= 1.5
                    rows.append(row(c, it["id"], it["component"], s, tok=t, ext=x, ans=str(1 + s % 2), model=m))
    J = S.analyse(rows, [19])
    e = J["effects"]["rlvr_ablate_backtrack|L19|rext"]
    assert abs(e["mean"] + 0.10) < 0.01 and e["hi"] < 0 and e["n"] == 48 and e["dz"] < -3 and e["dz_lo"] < e["dz"] < e["dz_hi"]
    assert abs(J["specificity"]["rlvr_ablate_backtrack|L19|rext"]["mean"] + 0.09) < 0.01
    assert J["claims"]["section4_contradicted"] and J["claims"]["section4"]["b1_gap"] == "holds"
    q = J["ratio"]["dpo_plus_offset_1.0|L19"]
    assert abs(q["mean"] - 1.5) < 0.03 and S.ratio_verdict(q, True) == "result"
    t = J["change"]["rlvr_ablate_backtrack|L19|AD"]
    assert abs(t["cond"]["mean"] - 0.6) < 1e-9 and abs(t["seed"]["mean"] - 0.6) < 1e-9 and t["verdict"] == "not met"
    txt = S.report(J, {"folds": {"1|19": {"removed_norm_real": 2.8, "removed_norm_rand": [1, 2, 3, 4, 5.0]}}})
    assert "not resolved" not in txt and "**contradicted**" in txt


def test_non_results_carry_the_bound_they_cant_rule_out():
    from exp.analysis import f2_summary as S2
    assert S2.ratio_verdict({"lo": 0.8, "hi": 1.4}, True) == "no evidence (CI includes 1); can't rule out up to 1.400"
    assert S2.ratio_verdict({"lo": 0.8, "hi": 1.4}, False) == "no evidence (CI includes 1); can't rule out up to 0.800"
    assert S2.ratio_verdict({"lo": 1.1, "hi": 1.4}, True) == "result"
    assert S2.above_seed({"lo": -0.02, "hi": 0.03}) == "no evidence; can't rule out up to +0.030"
    assert S2.above_seed({"lo": 0.01, "hi": 0.03}) == "yes"
    assert S2.above_seed({"lo": -0.05, "hi": -0.01}) == "no (below)"
