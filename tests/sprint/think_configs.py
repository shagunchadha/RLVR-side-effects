"""Every Think-ladder job configuration, as the jobs themselves build it (amendment 19: "submitted and Think configs
and hashes must not change").

capture(job, ckpts, argv) runs the job's own argument parser and run() and stops it at the first S.Store(...) it
constructs, before anything is loaded. It returns (store job, ckpt label, config, hash). Configs built inline in
run() are covered too. Jobs whose run() needs models or network before its Store are captured through their
job_config() with parsed default arguments.

The golden file tests/sprint/fixtures/think_config_hashes.json was written by `python -m tests.sprint.think_configs`
at commit af1a9e9, before the ladder switch was written. Do not regenerate it to make a test pass: a difference
means a Think config moved.
"""
import argparse
import importlib
import json
import os
from pathlib import Path

from exp import store as S

GOLDEN = Path(__file__).resolve().parent / "fixtures" / "think_config_hashes.json"
FLASHINFER = "0"   # the launchers set VLLM_USE_FLASHINFER_SAMPLER=0; fixed so the snapshot does not depend on the shell

THINK = ("sft", "dpo", "rlvr")
RLZ = ("base", "rl_zero_math", "rl_zero_code", "rl_zero_if", "rl_zero_general", "rl_zero_mix")
B5_STEPS = ("rlvr@step_0025", "rlvr@step_0050", "rlvr@step_0075", "rlvr@step_0150", "rlvr@step_0250",
            "rlvr@step_0425", "rlvr@step_0775", "rlvr@step_1375", "rlvr@main")
F1_BENCH = ("aime2024", "aime2025", "math500", "ifeval", "ifbench")

# (job, ckpts, argv) for every arm that ran or is registered to run (amendments 1-18)
RUN_CASES = (
    [("B1", [c], []) for c in THINK]
    + [("B1", ["sft"], ["--system", "dpo_default"])]
    + [("B1", [c], ["--seeds", "5", "--temperature", "0.7", "--top-p", "0.9"]) for c in THINK]
    + [("B1", [c], ["--engine", "fast"]) for c in ("dpo", "rlvr")]
    + [("B8", [c], []) for c in ("dpo", "rlvr")] + [("B8", ["sft"], ["--system", "dpo_default"])]
    + [("B2", [c], []) for c in THINK]
    + [("B3", [c], []) for c in THINK]
    + [("B4", [c], []) for c in RLZ] + [("B4", ["rl_zero_mix"], ["--ns", "eacl_revision_1/F4"])]
    + [("B5", [s], []) for s in B5_STEPS] + [("B5", [s], ["--part", "D"]) for s in B5_STEPS]
    + [("B6", [c], ["--part", p]) for c in ("dpo", "rlvr") for p in ("pos", "cal", "ref")]
    + [("B6", ["dpo"], ["--part", "sycpre", "--ns", "eacl_revision_1/F4"])]
    + [("B7", [c], []) for c in ("dpo", "rlvr")] + [("B7", ["sft"], ["--system", "dpo_default"])]
    + [("F1", [c], ["--bench", b]) for c in THINK for b in F1_BENCH]
)


class _Captured(Exception):
    def __init__(self, st):
        self.st = st


def _parse(job, argv):
    from exp.run import JOBS
    mod = importlib.import_module(JOBS[job][0])
    p = argparse.ArgumentParser()
    if hasattr(mod, "add_args"):
        mod.add_args(p)
    return mod, p.parse_args(argv)


def capture(job, ckpts, argv):
    """(store job, ckpt label, cfg, hash) of the first Store the job builds."""
    mod, ja = _parse(job, argv)
    args = argparse.Namespace(ckpt=ckpts, shard=None, env_report=None, job_args=ja)
    orig = S.Store

    class Capture(orig):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            raise _Captured(self)

    S.Store = Capture
    old = os.environ.get("VLLM_USE_FLASHINFER_SAMPLER")
    old_lane = os.environ.get("B6_LANE")
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = FLASHINFER
    from exp.jobs import B6_controls          # amendments 16-17: an RLVR part builds its Store only on its own lane
    if job == "B6" and (ckpts[0], ja.part) in B6_controls.PART_LANE:
        os.environ["B6_LANE"] = B6_controls.PART_LANE[(ckpts[0], ja.part)]
    try:
        code = mod.run.__code__
        takes = "generate_fn" in code.co_varnames or bool(code.co_flags & 0x08)   # B5/B8 pass **kw on to B1.run
        kw = {"generate_fn": (lambda *a, **k: [])} if takes else {}               # test sampling: no Hub lookup
        mod.run(args, **kw)
    except _Captured as e:
        return e.st.job, e.st.ckpt, e.st.cfg, e.st.hash
    finally:
        S.Store = orig
        if old_lane is None:
            os.environ.pop("B6_LANE", None)
        else:
            os.environ["B6_LANE"] = old_lane
        if old is None:
            os.environ.pop("VLLM_USE_FLASHINFER_SAMPLER", None)
        else:
            os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = old
    raise AssertionError(f"{job} {ckpts} {argv}: no Store was built")


def direct_cases():
    """Jobs whose run() loads models or traces before its Store: their job_config with default arguments."""
    from exp.jobs import M1_weightdiff as M1, M1b_bf16 as M1b, M2_tracescore as M2, M3_settle as M3
    from exp.jobs import M4_persona as M4, M5_causal as M5, M6_cka as M6, PH_handoff as PH
    smp = {"temperature": 0.6, "top_p": 0.95, "top_k": -1, "source": "generation_config.json"}
    out = [("M1", "sft-dpo-rlvr", M1.job_config())]
    out.append(("M1b", "sft-dpo-rlvr", M1b.job_config(_parse("M1b", [])[1])))
    for argv, label in (([], "single"), (["--pair", "rlvr", "dpo"], "pair_rlvr_dpo"),
                        (["--pair", "rlvr", "dpo", "--kl-detail"], "pair_kl"), (["--wrapup"], "wrapup")):
        out.append(("M2", label, M2.job_config(_parse("M2", argv)[1], "scorer")))
    for c in THINK:
        out.append(("M3", c, M3.job_config(c, _parse("M3", [])[1])))
        out.append(("M3", f"{c}_d", M3.job_config(c, _parse("M3", ["--d-traces"])[1])))
        out.append(("M4", c, M4.job_config(c, _parse("M4", [])[1], "mat")))
    out.append(("M5", "dpo_rlvr", M5.job_config(_parse("M5", [])[1], smp)))
    out.append(("M6", "ladder", M6.job_config(_parse("M6", [])[1])))
    for c in ("dpo", "rlvr"):
        out.append(("PH", c, PH.job_config(c, _parse("PH", [])[1], smp)))
    return [(job, label, cfg, S.Store(job, label, cfg).hash) for job, label, cfg in out]


def snapshot():
    rows = []
    for job, ckpts, argv in RUN_CASES:
        sj, label, cfg, h = capture(job, ckpts, argv)
        rows.append({"case": [job, ckpts, argv], "store_job": sj, "ckpt": label, "hash": h, "config": cfg})
    for job, label, cfg, h in direct_cases():
        rows.append({"case": [job, label, "job_config"], "store_job": job, "ckpt": label, "hash": h, "config": cfg})
    return rows


if __name__ == "__main__":
    rows = snapshot()
    GOLDEN.write_text(json.dumps(rows, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")
    print(f"wrote {GOLDEN}: {len(rows)} Think configs")
