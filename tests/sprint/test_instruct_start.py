"""exp/launch/instruct/start.sh (the lane cell's one command) and M4-I's sampling (amendment 19 note, Dec 3)."""
import os
import subprocess
from pathlib import Path

import pytest

from exp import config as C
from exp.jobs import M4_persona as M4

ROOT = Path(__file__).resolve().parents[2]
BRANCH = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def _bash():
    for b in (r"C:\Program Files\Git\bin\bash.exe", "/bin/bash"):
        if Path(b).exists():
            return b
    pytest.skip("no bash")


def _start(tmp_path, *argv, **env):
    e = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "HF_REPO", "STORE", "RESULTS_DIR")}
    e.update(INSTRUCT_PY="echo", INSTRUCT_LOGS=(tmp_path / "logs").as_posix(), RESULTS_DIR=(tmp_path / "out").as_posix(), **env)
    return subprocess.run([_bash(), "exp/launch/instruct/start.sh", *argv], cwd=ROOT, env=e, capture_output=True, text=True)


def test_start_refuses_without_settings(tmp_path):
    assert "HF_TOKEN is not set" in _start(tmp_path, "first", "N6").stdout
    assert "HF_REPO is not set" in _start(tmp_path, "first", "N6", HF_TOKEN="x").stdout
    r = _start(tmp_path, "N6", "first", HF_TOKEN="x", HF_REPO="o/r")
    assert r.returncode == 2 and "queue must be" in r.stdout


@pytest.mark.skipif(BRANCH != "eacl_revision_1_instruct", reason="start.sh refuses other branches")
def test_start_runs_the_queue_under_hfsync(tmp_path):
    r = _start(tmp_path, "first", "N6", HF_TOKEN="x", HF_REPO="o/r")
    assert r.returncode == 0, r.stdout + r.stderr
    out = r.stdout.strip().splitlines()[-1]
    assert "-m exp.hfsync run --root" in out and "--jobs eacl_revision_1_instruct --lane instruct_N6" in out
    assert out.endswith("-- bash exp/launch/instruct/queue.sh first N6")
    assert (tmp_path / "logs").is_dir() and (tmp_path / "out").is_dir()       # hfsync opens the log before queue.sh runs


def test_m4_top_k_off_only_on_instruct():
    assert M4.hf_top_k() == {}
    C.set_ladder("instruct")
    assert M4.hf_top_k() == {"top_k": 0}
