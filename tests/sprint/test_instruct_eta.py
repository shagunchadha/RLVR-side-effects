"""Queue-end prediction (PI, Dec 1): from measured job durations, stops at the first job without a launcher, flags an
end between 00:00 and 08:00 IST; and the queue runner writes the events it reads."""
from datetime import datetime, timedelta, timezone

from exp.analysis import instruct_eta as E

T0 = datetime(2026, 12, 4, 6, 30, tzinfo=timezone.utc)          # 12:00 IST
JOBS = ["CHECK", "B1", "B8", "CAP", "F2"]
PRIOR = {"CHECK": 0.1, "B1": 4.0, "B8": 3.0, "CAP": 16.0, "F2": 15.0}
NO_F2 = lambda j: j != "F2"  # noqa: E731


def ev(job, event, h):
    return {"t": T0 + timedelta(hours=h), "queue": "first", "lane": "N6", "job": job, "event": event}


def test_prior_only_at_handover():
    r = E.predict(JOBS, [ev("-", "lane_start", 0)], T0, NO_F2, PRIOR)
    assert r["remaining_jobs"] == ["CHECK", "B1", "B8", "CAP"] and r["ends_because"] == "next job F2 has no launcher"
    assert r["end_utc"] == T0 + timedelta(hours=23.1)                                   # 0.1 + 4 + 3 + 16
    assert r["speed_ratio"] == 1.0 and r["range_ist"][0] < r["end_ist"] < r["range_ist"][1]


def test_measured_speed_scales_the_rest_and_running_job():
    evs = [ev("-", "lane_start", 0), ev("CHECK", "start", 0), ev("CHECK", "done", 0.1), ev("B1", "start", 0.1),
           ev("B1", "done", 2.1), ev("B8", "start", 2.1)]                       # B1 took 2 h of a 4 h prior: x0.5
    now = T0 + timedelta(hours=2.6)
    r = E.predict(JOBS, evs, now, NO_F2, PRIOR)
    assert r["speed_ratio"] == 0.5 and r["running"] == "B8"
    assert r["end_utc"] == now + timedelta(hours=(3 * 0.5 - 0.5) + 16 * 0.5)       # B8 remaining 1 h, CAP 8 h
    assert r["measured_h"] == {"CHECK": 0.1, "B1": 2.0}


def test_night_flag_ist():
    evs = [ev("-", "lane_start", 0)]
    late = T0 + timedelta(hours=10)                                        # 22:00 IST; + 4 h of work -> 02:00 IST
    r = E.predict(["B1"], evs, late, NO_F2, {"B1": 4.0})
    assert r["end_ist"].hour == 2 and r["night"] and "tell the PI now" in E.describe("first", r)
    r2 = E.predict(["B1"], evs, T0, NO_F2, {"B1": 4.0})                    # 16:00 IST
    assert not r2["night"] and not r2["night_possible"]


def test_ended_queue():
    evs = [ev("-", "lane_start", 0), ev("F2", "queue_end_no_launcher", 5)]
    r = E.predict(JOBS, evs, T0 + timedelta(hours=6), NO_F2, PRIOR)
    assert r["status"] == "ended" and "ENDED" in E.describe("first", r)


def test_job_resumed_after_a_sandbox_restart_is_timed_from_its_first_start():
    evs = [ev("-", "lane_start", 0), ev("B1", "start", 0), ev("-", "lane_start", 5), ev("B1", "start", 5), ev("B1", "done", 6)]
    r = E.predict(["B1", "B8"], evs, T0 + timedelta(hours=6), NO_F2, PRIOR)
    assert r["measured_h"] == {"B1": 6.0} and r["speed_ratio"] == 1.5
