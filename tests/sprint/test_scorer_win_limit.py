"""Windows-only time limit for the maths scorers (Dec 5, 2026): a check that runs out counts as not correct."""
import time

import pytest

from exp.revision import scorers as SCO


def _slow(x):
    time.sleep(x)
    return True


@pytest.mark.skipif(SCO._POSIX_ALARM, reason="Linux keeps lm_eval's and math-verify's own 5 s limits")
def test_limit_counts_as_wrong_and_recovers(monkeypatch):
    monkeypatch.setattr(SCO, "WIN_LIMIT_S", 2)
    assert SCO._limited(_slow, 0.1) is True
    t0 = time.time()
    assert SCO._limited(_slow, 30) is False and time.time() - t0 < 10
    assert SCO.TIMEOUTS.get("_slow") == 1
    assert SCO._limited(_slow, 0.1) is True                    # a fresh worker after the timeout
    monkeypatch.setattr(SCO, "WIN_LIMIT_S", 15)
    ok, wrong = r"</think> so \boxed{4}", r"</think> \boxed{5}"
    assert SCO.math_verify_correct(ok, "4") is True and SCO.math_verify_correct(wrong, "4") is False
    assert SCO.minerva_flex_correct(ok, "4", "math") is True


@pytest.mark.skipif(SCO._POSIX_ALARM, reason="Windows worker only")
def test_worker_scores_on_the_callers_ladder():
    from exp import config as C
    text = r"We work it out. The answer is \boxed{4}"                  # Instruct: no think block
    assert SCO.math_verify_correct(text, "4") is False                   # Think: no response without </think>
    C.set_ladder("instruct")
    try:
        assert SCO.math_verify_correct(text, "4") is True and SCO.minerva_flex_correct(text, "4", "math") is True
    finally:
        C.set_ladder("think")
