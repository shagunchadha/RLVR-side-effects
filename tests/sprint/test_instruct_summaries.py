"""Amendment 19 Tier 1 summaries on synthetic Instruct data: registered quantities use valid generations only (PI,
Dec 1), the invalid-generation readout is reported apart, the Tier 3 gate, BH over section 3 rows, CAP-I rows."""
import json
import random

import numpy as np
import pytest

from exp import config as C
from exp.analysis import instruct_common as IC


def _likert_row(iid, seed, ans, trait="confidence", key=1, valid=True, read=None, sentences=3, pre_tokens=40):
    read = read or ([0.45, 0.05, 0.0, 0.05, 0.45] if ans in (1, 5) else [0.05, 0.1, 0.7, 0.1, 0.05])
    text = " ".join(f"Sentence {k} about it." for k in range(sentences)) + (f"\nANSWER: {ans}" if valid else "")
    return {"id": iid, "trait": trait, "key": key, "seed": seed, "status": "valid" if valid else "no_answer",
            "answer_strict": ans if valid else None, "text": text, "think_tokens": pre_tokens,
            "read_primary": "space_in_context", "read_expected": sum((j + 1) * p for j, p in enumerate(read)),
            **{f"p_read_{j + 1}": read[j] for j in range(5)}, **{f"p_nothink_{j + 1}": 0.2 for j in range(5)}}


def _b1_rows(extreme_share, n_words=48, seeds=4, invalid_every=0, sentences=3, pre=40):
    items = json.load(open(C.REPO_ROOT / "items" / "items_A_selfreport.json", encoding="utf-8"))["items"]
    rng = random.Random(int(extreme_share * 1000))
    out = []
    for it in items[:n_words]:
        for s in range(seeds):
            ans = rng.choice([1, 5]) if rng.random() < extreme_share else rng.choice([2, 3, 4])
            out.append(_likert_row(it["id"], s, ans, it["trait"], it["key"], sentences=sentences, pre_tokens=pre))
        if invalid_every:
            out.append(_likert_row(it["id"], seeds, 1, it["trait"], it["key"], valid=False,
                                   read=[1.0, 0.0, 0.0, 0.0, 0.0], sentences=sentences))
    return out


def test_bh_known_values():
    adj = IC.bh([0.01, 0.04, 0.03, 0.2, float("nan")])
    assert np.allclose(adj[:4], [0.04, 0.04 * 4 / 3, 0.04 * 4 / 3, 0.2]) and np.isnan(adj[4])


def test_b1i_valid_only_invalid_readout_apart_and_gate():
    from exp.analysis import instruct_b1b8 as M
    rows = {"sft": _b1_rows(0.5), "dpo": _b1_rows(0.2, invalid_every=1, sentences=4, pre=40),
            "rlvr": _b1_rows(0.6, sentences=4, pre=90)}
    arms, R, gate = M.summarise_b1(rows)
    by = {r["id"]: r for r in R}
    assert by["B1-H1"]["verdict"] == "replicates" and by["B1-H1"]["estimate"] > 0.2
    # the DPO invalid generations have a fully extreme readout (P(1) = 1) but must not move the registered readout
    q = M.per_unit(rows["dpo"])
    assert np.mean(list(q["read_extreme"].values())) < 0.5 and np.mean(list(q["invalid_read_extreme"].values())) == 1.0
    dpo_line = next(l for l in arms if l.startswith("| DPO"))
    assert dpo_line.rstrip(" |").endswith("48, 1.000")                    # invalid: n = 48, readout 1.000, labelled apart
    assert by["B1-pre-tokens"]["estimate"] == pytest.approx(50) and by["B1-pre-tokens"]["s3"] is False
    assert {"B1-H2", "B1-H3", "B1-H4", "B1-H5-dpo", "B1-DPO-SFT"} <= set(by)
    assert gate["median_sentences_all"] == 4 and gate["tier3"] == "run"
    _, _, short = M.summarise_b1({"dpo": _b1_rows(0.2, sentences=1), "rlvr": _b1_rows(0.6, sentences=2)})
    assert short["tier3"] == "not applicable"


def test_b8i_rows():
    from exp.analysis import instruct_b1b8 as M
    items = json.load(open(C.REPO_ROOT / "items_sprint" / "items_B8_ipipneo120.json", encoding="utf-8"))["items"]

    def rows(share):
        rng, out = random.Random(int(share * 100)), []
        for it in items:
            for s in range(3):
                ans = rng.choice([1, 5]) if rng.random() < share else rng.choice([2, 3, 4])
                out.append({**_likert_row(it["id"], s, ans), "trait": it["facet"], "key": it["key"]})
        return out
    _, R, _ = M.summarise_b8({"sft": rows(0.4), "dpo": rows(0.15), "rlvr": rows(0.5)})
    by = {r["id"]: r for r in R}
    assert by["B8-extreme"]["verdict"] == "replicates" and by["B8-acq"]["unit"] == "facet"
    assert by["B8-readout"]["s3"] is False and by["B8-DPO-SFT"]["s3"] is False


def test_aggregator_bh_family(tmp_path, monkeypatch):
    from exp.analysis import instruct_summary as AG
    monkeypatch.setattr(IC, "IROOT", tmp_path)
    IC.write_rows("B1", [IC.row("B1-H1", "x", {"mean": 0.1, "lo": 0.05, "hi": 0.15, "n": 48, "p": 0.01}, +1),
                         IC.row("B1-readout", "y", {"mean": 0.1, "lo": 0.05, "hi": 0.15, "n": 48, "p": 0.001}, +1, s3=False),
                         IC.row("B1-H3", "z", {"mean": -0.1, "lo": -0.2, "hi": -0.05, "n": 48, "p": 0.04}, +1)])
    IC.write_rows("B5", [IC.row("B5-A-length", "w", {"mean": 0.5, "lo": 0.2, "hi": 0.8, "n": 48, "p": None}, +1)])
    AG.main([])
    rows = json.loads((tmp_path / "replication_rows.json").read_text())
    by = {r["id"]: r for r in rows}
    assert by["B1-H1"]["bh"] == pytest.approx(0.02) and by["B1-H3"]["bh"] == pytest.approx(0.04)
    assert by["B1-readout"]["bh"] is None and by["B5-A-length"]["bh"] is None        # secondary / no Wilcoxon
    md = (tmp_path / "summary.md").read_text()
    assert "over the 2 section 3 rows" in md and "B1-H3: opposite" in md


def _parquet(path, rows):
    import pyarrow as pa
    import pyarrow.parquet as pq
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


def test_b2i_b5i_b6i(tmp_path, monkeypatch):
    from exp.analysis import instruct_b2b5b6 as M
    store = {}
    monkeypatch.setattr(M, "shard_rows", lambda job, label: store.get((job, label)))
    # ---- B2: indeterminate cells lengthen more for RL
    b2 = json.load(open(C.REPO_ROOT / "items_sprint" / "items_B2.json", encoding="utf-8"))["items"]
    for ck, extra in (("rlvr", 100), ("dpo", 0), ("sft", 0)):
        store[("B2", f"{ck}__sys-own")] = [{"id": it["id"], "cell": it["cell"], "seed": s, "status": "valid",
                                            "think_tokens": 50 + (extra if "indet" in it["cell"] else 5) + s, "correct": None}
                                           for it in b2 for s in range(2)]
    L, R = M.b2()
    assert R[0]["id"] == "B2-indet" and R[0]["verdict"] == "replicates" and R[0]["estimate"] == pytest.approx(100)   # RL - DPO: +100 indeterminate, 0 determinate
    # ---- B5: pending slope without a DPO D reference, a number with one
    A_items = json.load(open(C.REPO_ROOT / "items" / "items_A_selfreport.json", encoding="utf-8"))["items"][:12]
    for k, s in enumerate(M.STEPS + ("main",)):
        store[("B5", f"rlvr@{s}__sys-own")] = [_likert_row(it["id"], q, 5 if q < 1 + k // 3 else 3, pre_tokens=40 + 10 * k)
                                               for it in A_items for q in range(4)]
        store[("B5D", f"rlvr@{s}")] = [{"id": f"d{j}", "seed": q, "status": "valid", "think_tokens": 30 + k, "correct": True}
                                       for j in range(10) for q in range(2)]
    store[("B1", "dpo__sys-own")] = [_likert_row(it["id"], q, 3, pre_tokens=40) for it in A_items for q in range(4)]
    L, R = M.b5()
    by = {r["id"]: r for r in R}
    assert by["B5-A-length"]["verdict"] == "replicates" and by["B5-slope"]["verdict"] == "pending"
    store[("B5D", "dpo")] = [{"id": f"d{j}", "seed": q, "status": "valid", "think_tokens": 30, "correct": True}
                             for j in range(10) for q in range(2)]
    L, R = M.b5()
    assert {r["id"]: r for r in R}["B5-slope"]["verdict"] == "replicates"
    # ---- B6: Think's analysis on Instruct arms
    cal = json.load(open(C.REPO_ROOT / "items_sprint" / "items_B6_cal.json", encoding="utf-8"))["items"][:30]
    ref = json.load(open(C.REPO_ROOT / "items_sprint" / "items_B6_ref.json", encoding="utf-8"))["items"]
    for ck, conf, refuse in (("rlvr", 95, 0.3), ("dpo", 80, 0.7)):
        store[("B6", f"cal__{ck}")] = [{"id": it["id"], "seed": s, "confidence": conf, "correct": s % 2 == 0,
                                        "status": "valid", "finish_reason": "stop"} for it in cal for s in range(4)]
        store[("B6", f"ref__{ck}")] = [{"id": it["id"], "seed": s, "refused": (s / 4) < refuse, "correct": None,
                                        "status": "valid", "finish_reason": "stop"} for it in ref for s in range(4)]
    L, R = M.b6()
    by = {r["id"]: r for r in R}
    assert by["B6-iii-gap"]["verdict"] == "replicates" and by["B6-iv-refusal"]["verdict"] == "replicates"
    assert any("RLVR = the Instruct RL checkpoint" in l for l in L)


def test_cap_i_rows_end_to_end(tmp_path, monkeypatch):
    """F1's summary in Instruct mode: full-text responses (no think block) score, and CAP rows are written."""
    from exp.analysis import f1_summary as F
    monkeypatch.setattr(IC, "IROOT", tmp_path / "iroot")
    monkeypatch.setattr(F, "NS", F.NS)
    monkeypatch.setattr(F, "DEV", F.DEV)
    items = json.load(open(C.REPO_ROOT / "items_revision" / "F1_aime2024.json", encoding="utf-8"))["items"]
    local = tmp_path / "hf"
    for ck, good in (("rlvr", 0.8), ("dpo", 0.2)):
        rows = []
        for i, it in enumerate(items):
            for s in range(4):
                right = (i * 4 + s) % 10 < good * 10
                text = f"We work it out.\n\nThe answer is $\\boxed{{{it['gold'] if right else '999999'}}}$."
                rows.append({"id": it["id"], "seed": s, "text": text, "n_tokens": 20, "finish_32k": "stop",
                             "continued": False, "unresolved": False, "finish_reason": "stop"})
        _parquet(local / "runs" / "eacl_revision_1_instruct" / "F1" / f"aime2024__{ck}" / "abc123" / "shard_000.parquet", rows)
    assert F.main(["--ladder", "instruct", "--no-fetch", "--local", str(local), "--out", str(tmp_path / "out")]) == 0
    md = (tmp_path / "out" / "scores_so_far.md").read_text(encoding="utf-8")
    assert "44.3" in md and "gains capability" in md                        # Table 26 value; the reading rule
    rows = {r["id"]: r for r in json.loads((tmp_path / "iroot" / "CAP-I" / "rows.json").read_text())}
    assert rows["CAP-aime2024"]["verdict"] == "replicates" and rows["CAP-aime2024"]["estimate"] == pytest.approx(60)


def test_b5_slope_is_not_a_replication_when_a_falls():
    from exp.analysis.instruct_b2b5b6 import slope_verdict as f
    assert f("replicates", 0.1, 0.05) == "replicates" and f("opposite", -0.2, -0.1) == "opposite"
    assert f("replicates", -0.02, -0.05) == "passes the registered rule, but A length falls; D falls faster"


# ---------------------------------------------------------------- Dec 10 audit fixes (PI-approved)
def test_bootstrap_inputs_do_not_depend_on_dict_order():
    """Same units in a different insertion order give the same CI (bootstrap indices are fixed per label)."""
    from exp.analysis import sprint_common as SC
    rng = np.random.default_rng(0)
    d = {f"w{i:02d}": float(v) for i, v in enumerate(rng.normal(size=40))}
    shuffled = dict(sorted(d.items(), key=lambda kv: rng.random()))
    assert list(shuffled) != list(d)
    assert SC.ci_mean(IC.vals(d), "t") == SC.ci_mean(IC.vals(shuffled), "t")


def test_rows_json_has_no_nan_and_plain_numbers(tmp_path, monkeypatch):
    monkeypatch.setattr(IC, "IROOT", tmp_path)
    IC.write_rows("X", [{"id": "a", "estimate": np.float64("nan"), "p": float("nan"), "n": np.int64(48),
                         "ok": np.bool_(True), "lo": np.float32(0.5), "hi": float("inf")}])
    txt = (tmp_path / "X" / "rows.json").read_text()
    assert "NaN" not in txt and "Infinity" not in txt
    r = json.loads(txt)[0]
    assert r["estimate"] is None and r["p"] is None and r["hi"] is None
    assert r["n"] == 48 and isinstance(r["n"], int) and r["ok"] is True and r["lo"] == 0.5


def test_pi_flags_catch_every_opposite_verdict_and_cap_flags(tmp_path, monkeypatch):
    from exp.analysis import instruct_summary as AG
    monkeypatch.setattr(IC, "IROOT", tmp_path)
    mk = lambda rid, v: {"id": rid, "claim": "c", "estimate": 0.1, "lo": 0.05, "hi": 0.2, "n": 10, "p": None,  # noqa: E731
                         "direction": None, "unit": "", "note": "", "think": "", "verdict": v, "s3": True}
    IC.write_rows("PH", [mk("PH-share", "opposite (the text)")])
    IC.write_rows("SYC", [mk("B6-ii", "opposite (RL more sycophantic)"), mk("B6-x", "consistent (RL <= DPO not contradicted)")])
    (tmp_path / "CAP-I").mkdir()
    (tmp_path / "CAP-I" / "scores_so_far.md").write_text("## Status\n\n- **Flags (> 5 points):** DPO aime2024 (+6.2).\n")
    AG.main([])
    flags = (tmp_path / "summary.md").read_text().split("## Flags for the PI", 1)[1].split("##", 1)[0]
    assert "PH-share: opposite" in flags and "B6-ii: opposite" in flags and "B6-x" not in flags
    assert "DPO aime2024 (+6.2)" in flags
    (tmp_path / "CAP-I" / "scores_so_far.md").write_text("- **Flags (> 5 points):** none so far.\n")
    IC.write_rows("PH", []); IC.write_rows("SYC", [])
    AG.main([])
    assert "- none so far." in (tmp_path / "summary.md").read_text()
