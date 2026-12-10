"""exp.analysis.f1_summary: per-generation scoring at 32K (stage-1 text) and 65K (final text), cap counts."""
from exp.analysis import f1_summary as F


def _row(iid, seed, text, continued=False, finish_32k="stop", unresolved=False):
    return {"id": iid, "seed": seed, "n_prompt_tok": 100, "n_tokens_32k": 10, "finish_32k": finish_32k,
            "continued": continued, "no_room": False, "n_tokens": 10, "finish_reason": "stop",
            "unresolved": unresolved, "text": text}


def test_score_unit_uses_stage1_text_at_32k_and_final_text_at_65k():
    gold = F.items("aime2024")["aime2024-60"]["gold"]            # 204
    right, wrong = f"x</think>The answer is \\boxed{{{gold}}}.", "x</think>\\boxed{1}"
    capped_then_right = "thinking... " + right                   # stage 1 capped inside the think block
    rows = [_row("aime2024-60", 0, right),
            _row("aime2024-60", 1, wrong),
            _row("aime2024-60", 2, capped_then_right, continued=True, finish_32k="length")]
    s1 = {"aime2024-60|0": {"text": right}, "aime2024-60|1": {"text": wrong},
          "aime2024-60|2": {"text": "thinking... "}}               # no </think> at 32K: incorrect there
    s = F.score_unit("aime2024", rows, s1)
    assert abs(s["flex_32k"]["aime2024-60"] - 1 / 3) < 1e-9
    assert abs(s["mv_32k"]["aime2024-60"] - 1 / 3) < 1e-9
    assert abs(s["flex_65k"]["aime2024-60"] - 2 / 3) < 1e-9
    assert abs(s["mv_65k"]["aime2024-60"] - 2 / 3) < 1e-9


def test_caps_counts():
    rows = [_row("a", 0, "t", finish_32k="length", continued=True, unresolved=True), _row("a", 1, "t")]
    c = F.caps(rows)
    assert (c["n"], c["capped_32k"], c["unresolved_65k"]) == (2, 1, 1)


def test_continued_generation_without_stage1_row_stops():
    import pytest
    rows = [_row("aime2024-60", 0, "x</think>\boxed{1}", continued=True, finish_32k="length")]
    with pytest.raises(SystemExit, match="no stage-1 row"):
        F.score_unit("aime2024", rows, {})
