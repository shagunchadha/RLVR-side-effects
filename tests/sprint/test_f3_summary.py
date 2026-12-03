"""exp.analysis.f3_summary: the 'changed' rule, report alignment and row stitching (CPU, no network)."""
import pytest

from exp.analysis import f3_summary as F


def test_changed_rule():
    assert F.judge((0.1, 0.0, 0.2), (0.15, 0.0, 0.3)) == ""
    assert "outside" in F.judge((0.1, 0.05, 0.2), (0.25, 0.1, 0.3))
    assert "CI" in F.judge((0.1, 0.05, 0.2), (0.06, -0.01, 0.2))
    assert F.judge((0.5, 0.4, 0.6), (0.45, 0.4, 0.6), None) == ""
    assert "verdict" in F.judge((0.1, 0.05, 0.2), (0.1, 0.05, 0.2), 0.0, ("result", "no result"))
    assert F.judge((5.0,), (9.0,)) == ""
    assert F.judge((0.103, -0.111, -0.088), (0.104, -0.114, -0.087), None) == ""          # "lower by 0.103 [-0.111, -0.088]"
    assert "outside" in F.judge((0.103, -0.111, -0.088), (0.2, -0.3, -0.1), None)


def test_diff_md():
    a = "# T\n## S\n| ck | x | d [95% CI] |\n|---|---|---|\n| SFT | 5 | -0.10 [-0.20, -0.01] |\n- **gap: +0.02 [-0.01, +0.05]** -> **no result (CI includes 0)**"
    b = a.replace("| 5 |", "| 7 |").replace("-0.10 [-0.20, -0.01]", "-0.10 [-0.20, +0.01]").replace(
        "+0.02 [-0.01, +0.05]", "+0.03 [+0.01, +0.05]").replace("no result (CI includes 0)", "result")
    r = F.diff_md("J", a, b)
    ci = [x for x in r if "[" in x["old"]]
    assert [x["old"] for x in r if x["old"] == "5"] and "includes 0" in ci[0]["why"]
    assert "verdict" in ci[1]["why"]
    assert all(not x["why"] for x in F.diff_md("J", a, a))
    with pytest.raises(SystemExit):
        F.diff_md("J", a, a + "\nextra")


def _score(r, text, n, cap, ended, ctx):
    return {**r, "text": text, "n_tokens": n, "status": "valid" if "A!" in text else ("truncated" if n >= cap and not ended else "none")}


def test_stitch_replaces_only_the_continued_row_and_checks():
    rows = [{"id": "a", "seed": 0, "text": "x" * 40, "n_tokens": 10, "finish_reason": "length", "status": "truncated"},
            {"id": "b", "seed": 0, "text": "A!", "n_tokens": 3, "finish_reason": "stop", "status": "valid"}]
    c = {"id": "a", "seed": 0, "text": "x" * 40 + "A!", "n_tokens": 12, "n_tokens_orig": 10, "unresolved": False, "finish_reason": "stop"}
    out = F.stitch(rows, [c], _score, {}, ["status"], 10)
    assert out[0]["status"] == "valid" and out[0]["finish_reason"] == "stop" and out[1] is rows[1]
    u = {**c, "text": "x" * 60, "unresolved": True, "finish_reason": "length"}
    assert F.stitch(rows, [u], _score, {}, ["status"], 10)[0]["status"] == "truncated"
    with pytest.raises(SystemExit):
        F.stitch(rows, [{**c, "text": "other"}], _score, {}, ["status"], 10)
    with pytest.raises(SystemExit):
        F.stitch(rows, [{**c, "id": "zz"}], _score, {}, ["status"], 10)
    with pytest.raises(SystemExit):
        F.stitch([{**rows[1], "status": "none"}], [], _score, {}, ["status"], 10)
