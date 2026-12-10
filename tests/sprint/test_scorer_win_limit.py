"""Windows-only time limit for the maths scorers (Dec 5, 2026; retry rule Dec 10): a check that runs out of the first
limit is retried once with a longer one, and counts as not correct only if it runs out again."""
import os
import time

import pytest

from exp.revision import scorers as SCO


def _slow(x):
    time.sleep(x)
    return True


@pytest.mark.skipif(SCO._POSIX_ALARM, reason="Linux keeps lm_eval's and math-verify's own 5 s limits")
def test_limit_counts_as_wrong_and_recovers(monkeypatch):
    monkeypatch.setattr(SCO, "WIN_LIMIT_S", 2)
    monkeypatch.setattr(SCO, "WIN_RETRY_S", 3)
    monkeypatch.setattr(SCO, "TIMEOUTS", {})
    monkeypatch.setattr(SCO, "RETRIED", {})
    assert SCO._limited(_slow, 0.1) is True
    t0 = time.time()
    # out at 2 s, retried, out again at 3 s; the bound leaves room for a new worker's warm-up under load
    assert SCO._limited(_slow, 300) is False and time.time() - t0 < 120
    assert SCO.TIMEOUTS.get("_slow") == 1 and SCO.RETRIED.get("_slow") == 1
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


@pytest.mark.skipif(SCO._POSIX_ALARM, reason="Windows worker only")
def test_retry_rescues_a_check_that_only_needed_more_time(monkeypatch):
    monkeypatch.setattr(SCO, "WIN_LIMIT_S", 1)
    monkeypatch.setattr(SCO, "WIN_RETRY_S", 20)
    monkeypatch.setattr(SCO, "TIMEOUTS", {})
    monkeypatch.setattr(SCO, "RETRIED", {})
    assert SCO._limited(_slow, 3) is True                      # out at 1 s, done within the 20 s retry
    assert SCO.RETRIED.get("_slow") == 1 and "_slow" not in SCO.TIMEOUTS


def _die():
    os._exit(1)


@pytest.mark.skipif(SCO._POSIX_ALARM, reason="Windows worker only")
def test_a_dead_worker_is_replaced_and_counted(monkeypatch):
    monkeypatch.setattr(SCO, "TIMEOUTS", {})
    monkeypatch.setattr(SCO, "RETRIED", {})
    assert SCO._limited(_die) is False                         # dies twice: not correct, counted, no exception
    assert SCO.TIMEOUTS.get("_die") == 1 and SCO.RETRIED.get("_die") == 1
    assert SCO._limited(_slow, 0.1) is True                    # scoring goes on with a fresh worker
