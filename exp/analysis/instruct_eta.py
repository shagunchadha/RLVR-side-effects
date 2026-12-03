"""Predicted end of an Instruct lane queue, from measured job durations (PI, Dec 1).

    python -m exp.analysis.instruct_eta --queue first [--no-fetch] [--events FILE] [--now 2026-12-04T06:30:00Z]

When it runs: at handover and after every finished job. It reads the queue's events
(progress/eacl_revision_1_instruct/_queue/<queue>/events.csv, written by exp/launch/instruct/queue.sh), the queue file
and which launchers exist at the checked-out commit.

The prediction:
  - Each job has a prior duration on one lane (PRIOR_H, from the amendment 19 GPU-hour estimates).
  - Once jobs have finished, the remaining priors are scaled by the measured speed: sum(measured) / sum(prior) over
    finished jobs. The range uses the smallest and largest per-job ratio; before any job finishes, prior x 0.75-1.25.
  - A job cut by a sandbox restart is timed from its first start, downtime included (so slightly pessimistic).
  - M6's 5.5 h: Think's M6 took 2.8 h, nearly all CPU bootstrap, and M6-I adds the between-pairs bootstrap.
  - The running job contributes its scaled prior minus its elapsed time (at least 15 min).
  - The queue ends at the first pending job without a launcher (e.g. F2-I), or when nothing is left.

The PI must hear at once when the predicted end falls between 00:00 and 08:00 IST (UTC+5:30); `night` flags the point
estimate, and `night_possible` flags any overlap of the range.
"""
import argparse
import csv
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import instruct_common as IC

IST = timezone(timedelta(hours=5, minutes=30))
# one-lane hours per job (amendment 19 estimates: Tier 1 about 28-36 h, Tier 2 without F2-I about 13-16 h)
PRIOR_H = {"CHECK": 0.1, "B1": 4.0, "B8": 3.0, "CAP": 16.0, "B5": 6.0, "B2": 2.5, "B6": 2.5,
           "M2": 3.0, "M1": 1.0, "M4": 2.5, "M6": 5.5, "M3P": 0.5, "B3": 3.5, "SYC": 3.0, "B7": 1.0, "F2": 15.0,
           "M3A": 1.0, "PH": 1.0, "M4R": 0.4}
MIN_REMAIN_H = 0.25
LAUNCH = IC.ROOT / "exp" / "launch"


def _t(s):
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def read_events(path):
    if not Path(path).exists():
        return []
    return [{"t": _t(r[0]), "queue": r[1], "lane": r[2], "job": r[3], "event": r[4]}
            for r in csv.reader(open(path, encoding="utf-8")) if len(r) == 5]


def queue_jobs(queue):
    f = LAUNCH / "queues" / f"instruct_{queue}.txt"
    return [l.strip() for l in f.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]


def has_launcher(job):
    return (LAUNCH / "instruct" / f"{job.split(':')[0]}.sh").exists()


def predict(jobs, events, now, launcher=has_launcher, prior=PRIOR_H):
    started, measured, finished = {}, {}, set()
    for e in events:
        if e["event"] == "start":
            started.setdefault(e["job"], e["t"])        # a job resumed after a sandbox restart counts from its first start
        elif e["event"] in ("done", "skipped"):
            finished.add(e["job"])
            if e["event"] == "done" and e["job"] in started:
                measured[e["job"]] = (e["t"] - started[e["job"]]).total_seconds() / 3600
    if any(e["event"].startswith("queue_end") for e in events[-1:]):
        return {"status": "ended", "ended_at": events[-1]["t"], "reason": events[-1]["event"]}
    rated = {j: measured[j] / prior[j] for j in measured if prior.get(j, 0) >= 0.5}   # CHECK etc. too short to rate
    ratio = sum(measured[j] for j in rated) / sum(prior[j] for j in rated) if rated else 1.0
    lo_r, hi_r = (min(rated.values()), max(rated.values())) if len(rated) >= 2 else (0.75 * ratio, 1.25 * ratio)
    pend = [j for j in jobs if j not in finished]
    running = next((j for j in pend if j in started), None)
    rem = {"mid": 0.0, "lo": 0.0, "hi": 0.0}
    plan, end_reason = [], "queue empty"
    for j in pend:
        if not launcher(j):
            end_reason = f"next job {j} has no launcher"
            break
        p = prior.get(j, 1.0)
        el = (now - started[j]).total_seconds() / 3600 if j == running else 0.0
        for k, r in (("mid", ratio), ("lo", lo_r), ("hi", hi_r)):
            rem[k] += max(p * r - el, MIN_REMAIN_H if j == running else p * r)
        plan.append(j)
    end = {k: now + timedelta(hours=v) for k, v in rem.items()}
    night = lambda t: t.astimezone(IST).hour < 8  # noqa: E731
    span = [end["lo"] + timedelta(hours=h) for h in range(int((end["hi"] - end["lo"]).total_seconds() // 3600) + 1)] + [end["hi"]]
    return {"status": "running" if running else "waiting", "running": running, "remaining_jobs": plan,
            "ends_because": end_reason, "speed_ratio": round(ratio, 3), "ratio_range": [round(lo_r, 3), round(hi_r, 3)],
            "measured_h": {j: round(v, 2) for j, v in measured.items()},
            "end_utc": end["mid"], "end_ist": end["mid"].astimezone(IST),
            "range_ist": [end["lo"].astimezone(IST), end["hi"].astimezone(IST)],
            "night": night(end["mid"]), "night_possible": any(night(t) for t in span)}


def describe(queue, r):
    if r["status"] == "ended":
        return f"queue {queue}: ENDED at {r['ended_at'].astimezone(IST):%a %d %b %H:%M} IST ({r['reason']})"
    f = lambda t: f"{t:%a %d %b %H:%M}"  # noqa: E731
    s = (f"queue {queue}: predicted end {f(r['end_ist'])} IST (range {f(r['range_ist'][0])} - {f(r['range_ist'][1])}); "
         f"{'running ' + r['running'] if r['running'] else 'no job running'}; then {', '.join(r['remaining_jobs'][1:] if r['running'] else r['remaining_jobs']) or 'nothing'}; "
         f"ends because {r['ends_because']}; speed vs prior x{r['speed_ratio']} (from {len(r['measured_h'])} finished jobs)")
    if r["night"]:
        s += " ** PREDICTED END 00:00-08:00 IST: tell the PI now **"
    elif r["night_possible"]:
        s += " * the range reaches into 00:00-08:00 IST: tell the PI *"
    return s


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", required=True, choices=["first", "second"])
    ap.add_argument("--events", default=None)
    ap.add_argument("--no-fetch", action="store_true")
    ap.add_argument("--now", default=None, help="UTC, e.g. 2026-12-04T06:30:00Z (default: the current time)")
    a = ap.parse_args(argv)
    rel = f"progress/{IC.NS}/_queue/{a.queue}/events.csv"
    if not a.events and not a.no_fetch:
        IC.fetch([rel], suffixes=(".csv",))
    ev = read_events(a.events or IC.LOCAL / rel)
    now = _t(a.now) if a.now else datetime.now(timezone.utc).replace(microsecond=0)
    r = predict(queue_jobs(a.queue), ev, now)
    print(describe(a.queue, r))
    print(json.dumps(r, default=str, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
