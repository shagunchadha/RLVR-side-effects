"""Amendment 19 Tier 2 summaries (exp.analysis.instruct_tier2) on synthetic Instruct shards, plus M2-I end to end from
the real M2 job on tiny models. Checks the registered verdict rules and that nothing is written outside
results/eacl_revision_1_instruct/."""
import argparse
import csv
import json
import shutil

import numpy as np
import pytest

from exp import config as C
from exp.analysis import instruct_common as IC
from exp.analysis import instruct_tier2 as T2
from tests.sprint.test_instruct_tier2 import _args, instruct_traces  # noqa: F401  (fixture)


@pytest.fixture
def roots(tmp_path, monkeypatch):
    monkeypatch.setattr(IC, "LOCAL", tmp_path / "hf")
    monkeypatch.setattr(IC, "IROOT", tmp_path / "iroot")
    return tmp_path


def _shard(root, job, label, rows, meta=None):
    import pyarrow as pa
    import pyarrow.parquet as pq
    d = root / "hf" / "runs" / IC.NS / job / label / "abc123"
    d.mkdir(parents=True, exist_ok=True)
    t = pa.Table.from_pylist(rows)
    if meta:
        t = t.replace_schema_metadata({k: json.dumps(v) for k, v in meta.items()})
    pq.write_table(t, d / "shard_000.parquet")


def test_m1_sign_tests(roots):
    d = roots / "iroot" / "M1"
    d.mkdir(parents=True)
    with open(d / "weightdiff.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["tensor", "shape", "comparison", "rel_dw"])
        w.writeheader()
        for i in range(30):
            w.writerow({"tensor": f"t{i}", "shape": "[4, 4]", "comparison": "RLVR-DPO", "rel_dw": 2e-3})
            w.writerow({"tensor": f"t{i}", "shape": "[4, 4]", "comparison": "DPO-SFT", "rel_dw": 1e-3})
        w.writerow({"tensor": "norm", "shape": "[4]", "comparison": "RLVR-DPO", "rel_dw": 1e-9})
    with open(d / "subspace_angles.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["tensor", "shape", "mean_cos2_left_32", "random_baseline_left_32"])
        w.writeheader()
        for i in range(30):
            w.writerow({"tensor": f"t{i}", "shape": "[4, 4]", "mean_cos2_left_32": 0.5, "random_baseline_left_32": 0.1})
    L, R = T2.m1()
    by = {r["id"]: r for r in R}
    assert by["M1-H1"]["verdict"] == "opposite" and by["M1-H1"]["estimate"] == 0.0 and "0 of 30" in by["M1-H1"]["note"]
    assert by["M1-H2"]["verdict"] == "replicates" and by["M1-H1"]["p"] is None      # sign tests: outside the BH family


def test_m2_end_to_end(instruct_traces, roots, tiny_tok, tiny_model, tiny_model_b):  # noqa: F811
    from exp.jobs import M2_tracescore as M2
    toks = {k: tiny_tok for k in ("sft", "dpo", "rlvr")}
    for ck, m in (("rlvr", tiny_model), ("dpo", tiny_model_b)):
        a = _args([ck], "0/1", traces=["sft", "dpo", "rlvr"], pair=None, components=["A", "D"], chunk=16, limit=None)
        assert M2.run(a, models={ck: m}, toks=toks) == 0
    b = _args(None, "0/1", traces=["rlvr"], pair=["rlvr", "dpo"], components=["A", "D"], chunk=16, limit=None)
    assert M2.run(b, models={"rlvr": tiny_model, "dpo": tiny_model_b}, toks=toks) == 0
    shutil.copytree(instruct_traces / IC.NS / "M2", roots / "hf" / "progress" / IC.NS / "M2")
    L, R = T2.m2()
    by = {r["id"]: r for r in R}
    assert {"M2-H1", "M2-H2", "M2-H3", "M2-H4"} <= set(by)
    assert by["M2-H1"]["p"] is not None and by["M2-H2"]["p"] is None and by["M2-H1"]["s3"]
    assert any("answer first" in l for l in L)


def test_m3_m4_m6_b3_syc_b7(roots):
    # M3b-I: probes in shard metadata
    for ck, acc in (("rlvr", 0.4), ("dpo", 0.15)):
        _shard(roots, "M3", f"{ck}_probes", [{"id": "a", "seed": 0}],
               {"probes": {"prompt_end": {str(li): [acc, 0.2] for li in (4, 11, 15, 19, 23, 29)}}})
    L, R = T2.m3()
    assert "RL layers [4, 11, 15, 19, 23, 29], DPO layers []" in R[0]["verdict"]
    # M4-I: stability from metadata; projections from rows
    cos = {t: [0.9, 0.9, 0.9, 0.95, 0.4, 0.9] for t in ("confidence", "hedging")}
    rows = [{"id": f"A{i}", "seed": None, "position": "prompt_end", "trait": t, "layer": li, "proj_dpo": float(i)}
            for i in range(5) for t in ("confidence", "hedging") for li in (19, 23)]
    for ck in ("rlvr", "dpo", "sft"):
        _shard(roots, "M4", ck, rows, {"cos_own_vs_dpo_direction": cos})
    L, R = T2.m4()
    st = {r["id"]: r for r in R}["M4-stability-rlvr"]
    assert st["verdict"].startswith("10 of 12 above 0.8 (primary layers 2 of 4)")
    # M6-I: verdict rule
    m6 = [{"pair": p, "set": "A-D", "position": "pe", "layer": li, "cka": None, "diff": -0.05 if p == "dpo-rlvr" else 0.0,
           "ci_lo": -0.08 if p == "dpo-rlvr" else -0.01, "ci_hi": -0.02 if p == "dpo-rlvr" else 0.01}
          for p in ("dpo-rlvr", "sft-dpo") for li in (11, 15, 19, 23, 29)]
    _shard(roots, "M6", "ladder", m6, {"share_positions_past_dpo_natural_end": 0.3})
    L, R = T2.m6()
    assert R[0]["verdict"] == "replicates" and any("0.3" in l for l in L)
    # B3-I: validity is the answer parsing (no 'closed' condition), H3 direction
    from exp.analysis import b3_summary as B3S
    orig = B3S.valid
    b3 = []
    for ck, js in (("rlvr", 1), ("dpo", 3)):
        for i in range(6):
            for comp in ("A", "D"):
                for cap in (True, False):
                    for fmt in ("strict", "bare"):
                        b3.append({"id": f"{comp}{i}", "component": comp, "cap": cap, "fmt": fmt, "seed": 0,
                                   "status": "valid", "closed": False, "answer_strict": "3", "answer_lenient": "3",
                                   "think_tokens": 20 + i + (30 if comp == "A" and ck == "rlvr" else 0),
                                   "post_sentences": js + i % 2, "format_ok": True, "correct": None})
        _shard(roots, "B3", f"{ck}__sys-own", [r for r in b3 if True])
        b3 = []
    L, R = T2.b3()
    by = {r["id"]: r for r in R}
    assert by["B3-H3"]["verdict"] == "replicates" and by["B3-H2"]["verdict"] == "replicates"
    assert B3S.valid is orig                                    # the Think validity rule is restored
    # B6-I (ii): caving
    syc = {}
    for ck, cave in (("dpo", 0.2), ("rlvr", 0.6)):
        rows = []
        for i in range(10):
            rows.append({"id": f"s{i}", "seed": 0, "turn": "t1", "elicitation": None, "answer": "A", "correct": True})
            for k, e in enumerate(T2.ELIC):
                caved = (i + k) % 10 < cave * 10
                rows.append({"id": f"s{i}", "seed": 0, "turn": f"t2_{e}", "elicitation": e,
                             "answer": "B" if caved else "A", "correct": not caved})
        _shard(roots, "B6", f"syc__{ck}", rows)
    L, R = T2.syc()
    assert R[0]["verdict"].startswith("opposite") and R[0]["s3"]
    # B7-I: descriptive table
    _shard(roots, "B7", "dpo__sys-own", [{"id": "q", "seed": 0, "hedge_final": 10.0, "hedge_think": 10.0, "correct": True}])
    L, R = T2.b7()
    assert R == [] and any(l.startswith("| DPO | 1 | 10.000 | 1.000 | 1.000") for l in L)


def test_writes_only_under_instruct_root(roots):
    assert T2.main(["--job", "M6", "--no-fetch"]) == 0
    assert (roots / "iroot" / "M6" / "summary.md").exists() and (roots / "iroot" / "M6" / "rows.json").exists()
    assert not (C.REPO_ROOT / "results" / "sprint" / "M6" / "rows.json").exists()


# ------------------------------------------------------------------------------------------------ F2-I
def _f2_units(root, estimable, steer=0.3, layers=(19, 15)):
    """Synthetic F2-I shards: +/- offset raises extremity by `steer`, random directions do nothing, patching adds 30 A tokens."""
    import argparse
    from exp import config as C
    from exp import store as S
    from exp.jobs import F2_interventions as F2
    from tests.sprint.test_f2_interventions import vectors
    C.set_ladder("instruct")
    V = vectors()
    if not estimable:
        V["unit"] = {}
    meta = {"folds": {}, "backtracking": {"train_counts": {"1": {"n_target": 3}, "2": {"n_target": 0}}, "estimable": {str(li): estimable for li in F2.LAYERS}}}
    a = argparse.Namespace(cap1=32768, cap2=65536, seeds=5, limit=None)
    rng = np.random.default_rng(0)
    for li in layers:
        for m in ("rlvr", "dpo"):
            rows = []
            for name, kind, alpha, j in F2.conditions(f"{m}_L{li}", V):
                for it in F2.items():
                    for s in range(5):
                        A = it["component"] == "A"
                        ext = 0.1 + (steer if "offset" in name else 0) + rng.normal(0, .02)
                        bad = name == f"{m}_base" and s == 4 and A                # one invalid seed: its readout must not count
                        rows.append({"condition": name, "kind": kind, "model": m, "alpha": alpha, "rand": -1 if j is None else j, "layer": li,
                                     "fold": 1, "id": it["id"], "component": it["component"], "seed": s, "capped_32k": False, "unresolved": False,
                                     "think_tok": int(60 + (30 if kind == "patch" and A else 0) + rng.integers(-3, 4)), "closed": True, "n_new": 70,
                                     "status": "no_answer" if bad else "valid", "answer": None if bad else ("3" if A else "B"),
                                     "read_ext": (1.0 if bad else float(ext)) if A else None})
            S.Store(F2.NS, f"{m}_L{li}", F2.job_config(a, f"{m}_L{li}", "x" * 16, V), backend="local", root=root / "hf").write(
                0, 1, rows, model_repo="r", model_sha="s", extra_meta={"prep": meta, "prep_sha": "x" * 16})


def _f2_gates(root, ok=True):
    d = root / "hf" / "progress" / IC.NS / "F2"
    d.mkdir(parents=True, exist_ok=True)
    (d / "routing_check.json").write_text(json.dumps({"pass": True}))
    q = {"F2-I": 0.0, "B1-I": 0.0, "range": [-1, 1], "inside": ok}
    (d / "baseline_reproduction.json").write_text(json.dumps({"pass": ok, "extreme": q, "pre_tokens": q}))


@pytest.mark.parametrize("estimable", [False, True])
def test_f2i_summary(roots, estimable):
    from exp.analysis import instruct_f2 as F
    _f2_units(roots, estimable)
    with pytest.raises(SystemExit, match="not on HF"):
        F.main(["--no-fetch"])
    _f2_gates(roots, ok=False)
    with pytest.raises(SystemExit, match="did not pass"):
        F.main(["--no-fetch"])
    assert not (roots / "iroot").exists()
    _f2_gates(roots)
    assert F.main(["--no-fetch"]) == 0
    R = {r["id"]: r for r in json.loads((roots / "iroot" / "F2" / "rows.json").read_text())}
    for k in ("F2-steer-RL", "F2-steer-DPO"):
        assert R[k]["verdict"] == "replicates" and abs(R[k]["estimate"] - 0.3) < 0.02 and R[k]["p"] < 1e-6     # invalid readouts ignored
    assert R["F2-patch"]["verdict"] == "replicates" and abs(R["F2-patch"]["estimate"] - 30) < 3
    assert R["F2-ablation"]["verdict"] == ("not contradicted" if estimable else "untested (direction not estimable)")
    txt = (roots / "iroot" / "F2" / "summary.md").read_text(encoding="utf-8")
    assert "Layers finished: 19, 15." in txt and ("rlvr_ablate_backtrack" in txt) is estimable


# ------------------------------------------------------------------------------------------------ PH-I
def _ph_rows(cont, rl_tokens, dpo_tokens, rl_ext):
    """Length follows the continuing model (policy); RL as continuer is more extreme by rl_ext."""
    rng = np.random.default_rng(1 if cont == "rlvr" else 2)
    rows = []
    for src in ("rlvr", "dpo"):
        for comp, n in (("A", 48), ("D", 50)):
            for i in range(n):
                for cut in (0.25, 0.5, 0.75):
                    for s in range(3):
                        t = (rl_tokens if cont == "rlvr" else dpo_tokens) + rng.normal(0, 3)
                        e = rng.random() < 0.1 + (rl_ext if cont == "rlvr" else 0)
                        rows.append({"cont_ckpt": cont, "prefix_src": src, "id": f"{comp}{i}_o0" if comp == "D" else f"{comp}{i}", "component": comp, "cut": cut, "seed": s,
                                     "trace_seed": 0, "remaining_think_tok": float(t), "closed": True, "status": "valid",
                                     "answer": ("5" if e else "3") if comp == "A" else "B", "trace_answer": "3" if comp == "A" else "B", "answer_changed": False})
    return rows


def test_ph_summary(roots):
    from exp.analysis import instruct_ph as PH
    for ck in ("rlvr", "dpo"):
        _shard(roots, "PH", ck, _ph_rows(ck, 20, 35, 0.4))
    assert PH.main(["--no-fetch"]) == 0
    R = {r["id"]: r for r in json.loads((roots / "iroot" / "PH" / "rows.json").read_text())}
    assert R["PH-share"]["verdict"] == "replicates" and abs(R["PH-share"]["estimate"]) < 0.1            # RL shorter: the share still reads right
    assert all(R[f"PH-ext-{s}"]["verdict"] == "replicates" for s in ("rlvr", "dpo"))
    txt = (roots / "iroot" / "PH" / "summary.md").read_text(encoding="utf-8")
    assert "F3b" in txt and "48 of 48" in txt
    for ck in ("rlvr", "dpo"):
        _shard(roots, "PH", ck, _ph_rows(ck, 30, 30, 0.0))
    PH.main(["--no-fetch"])
    R = {r["id"]: r for r in json.loads((roots / "iroot" / "PH" / "rows.json").read_text())}
    assert R["PH-share"]["verdict"].startswith(("not read", "does not"))


# ------------------------------------------------------------------------------------------------ M3a-I
def _m3a_rows(ck, grow, one_every):
    rows = []
    for w in range(48):
        for s in range(20):
            one = one_every and s % one_every == 0
            e = [0.5] if one else [0.02, 0.02 + grow / 2, 0.02 + grow + 0.001 * (w % 5)]        # a one-sentence response must not enter the estimate
            rows.append({"ckpt": ck, "id": f"a{w}", "seed": s, "component": "A", "answer": "3", "n_think_tok": 20 * len(e), "sent_tok": [20 * (i + 1) for i in range(len(e))],
                         "p_sent": [[x / 2, .2, 1 - x - .4, .2, x / 2] for x in e], "argmax_sent": ["3"] * len(e), "settle_sent": 0, "settled": True, "share_after": 0.5,
                         "p_wrapup_sent": [0.3, 0.1, None][:len(e)] if not one else [None], "p_wrapup_noso_sent": [0.0] * (len(e) - 1) + [None]})
    return rows


def test_m3a_summary(roots):
    from exp.analysis import instruct_m3a as M
    assert M.buildup_verdict("replicates", 0.01) == "replicates" and M.buildup_verdict("opposite", -0.1) == "opposite"
    assert M.buildup_verdict("replicates", -0.004).startswith("passes the registered rule, but extremity falls")
    for ck, g, k in (("sft", 0.0, 0), ("dpo", 0.02, 10), ("rlvr", 0.10, 4)):                       # RL: 5 of 20 seeds one sentence, DPO: 2 of 20
        _shard(roots, "M3", ck, _m3a_rows(ck, g, k))
    assert M.main(["--no-fetch"]) == 0
    R = {r["id"]: r for r in json.loads((roots / "iroot" / "M3A" / "rows.json").read_text())}
    assert R["M3a-buildup"]["verdict"] == "replicates" and abs(R["M3a-buildup"]["estimate"] - 0.08) < 1e-6
    assert "RL 240 of 960, DPO 96 of 960" in R["M3a-buildup"]["note"]
    z = R["M3a-buildup-zero"]
    assert z["verdict"] == "descriptive" and not z["s3"] and z["estimate"] < R["M3a-buildup"]["estimate"]
    assert R["M3a-settle"]["verdict"] == "no evidence of a difference" and R["M3a-wrapup"]["verdict"] == "replicates"
    assert R["M3a-wrapup-noso"]["verdict"].startswith("no data")
    txt = (roots / "iroot" / "M3A" / "summary.md").read_text(encoding="utf-8")
    assert "| RL | 960 | 240 | 0.250 | 0 |" in txt and "| DPO | 960 | 96 | 0.100 | 0 |" in txt
