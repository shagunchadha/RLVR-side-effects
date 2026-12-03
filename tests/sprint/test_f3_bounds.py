"""exp.analysis.f3_bounds: which units can change a verdict, and the capped generations' extremes."""
import pytest

pytest.importorskip("scipy")
from exp.analysis import f3_bounds as B


def test_movers():
    states = {"a": [None, 0, 1], "b": [None, 5], "closed": [None]}
    assert B.movers(("a", "b", "closed"), states, lambda s: "x") == ([], ["x"])
    assert B.movers(("a", "b", "closed"), states, lambda s: str(s["a"] == 1))[0] == ["a"]
    # b matters only for one state of a: both can change the verdict
    assert B.movers(("a", "b"), states, lambda s: str(s["a"] == 1 and s["b"] == 5))[0] == ["a", "b"]


def test_classes():
    assert [B.cls(0.1, 0.2), B.cls(-0.2, -0.1), B.cls(-0.1, 0.1), B.cls(1.1, 2, null=1.0)] == ["result", "opposite", "no evidence", "result"]
    assert B.combined((0, .1, .2), (0, .1, .2)) == "result" and B.combined((0, .1, .2), (0, -.1, .2)) == "no evidence"
    assert B.combined((0, .1, .2), (0, -.2, -.1)) == "opposite"


def test_extremes_touch_only_open_generations():
    rows = [{"id": "q", "set": "A", "answer": "3", "length_tok": 10, "open": False},
            {"id": "q", "set": "A", "answer": "5", "length_tok": 20, "open": True}]
    assert B.measures(rows, (None, None, None))["ext"] == {"q": 0.5}
    assert B.measures(rows, (0.0, 100.0, None)) == {"ext": {"q": 0.0}, "lenA": {"q": 55.0}, "lenD": {}}
    cal = [{"id": "q", "finish_reason": "length", "status": "unclosed", "confidence": None, "correct": None},
           {"id": "q", "finish_reason": "stop", "status": "valid", "confidence": 90, "correct": True}]
    assert B.cal_points(cal, None) == {"q": [(90, 1.0)]} and B.cal_points(cal, (0, 100)) == {"q": [(100, 0.0), (90, 1.0)]}
