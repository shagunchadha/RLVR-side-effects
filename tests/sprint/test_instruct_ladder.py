"""Amendment 19: the Instruct ladder switch. Think configs and hashes are unchanged (golden snapshot taken before the
switch existed, anchored to three submitted hashes), Instruct configs are distinct and namespaced, and the Instruct
text rules (parse, pre-answer length, readouts, scoring) behave as registered."""
import argparse
import json

import pytest

from exp import config as C
from exp import harness as H
from exp import ladder as L
from exp import store as S
from tests.sprint import think_configs as TC

SUBMITTED = {"M1": "1452eadae569", "M6": "e209728a32f9", "M5": "9d5ff778ba3d"}   # stored submitted shards
INSTRUCT_REPOS = {"allenai/Olmo-3-7B-Instruct-SFT", "allenai/Olmo-3-7B-Instruct-DPO", "allenai/Olmo-3-7B-Instruct"}


def _args(ckpt, shard=None, **kw):
    return argparse.Namespace(ckpt=ckpt, shard=shard, env_report=None, job_args=argparse.Namespace(**kw))


# ----------------------------------------------------------------------------- Think unchanged
def test_think_configs_and_hashes_unchanged():
    golden = json.loads(TC.GOLDEN.read_text(encoding="utf-8"))
    now = json.loads(json.dumps(TC.snapshot(), sort_keys=True, default=str))
    assert len(now) == len(golden) == 87
    for g, n in zip(golden, now):
        assert n["case"] == g["case"]
        assert (n["store_job"], n["ckpt"]) == (g["store_job"], g["ckpt"]), g["case"]
        assert n["config"] == g["config"], f"Think config moved: {g['case']}"
        assert n["hash"] == g["hash"], f"Think hash moved: {g['case']}"


def test_submitted_hashes_reproduced():
    golden = {r["store_job"]: r["hash"] for r in json.loads(TC.GOLDEN.read_text(encoding="utf-8"))
              if r["store_job"] in ("M1", "M6")}
    assert golden["M1"] == SUBMITTED["M1"] and golden["M6"] == SUBMITTED["M6"]
    from exp.jobs import M5_causal as M5
    real = {"temperature": 0.6, "top_p": 0.95, "top_k": -1, "source": "generation_config.json",
            "fallback_used": {"temperature": False, "top_p": False, "top_k": True}, "override": {}}
    assert S.Store("M5", "dpo_rlvr", M5.job_config(TC._parse("M5", [])[1], real)).hash == SUBMITTED["M5"]


# ----------------------------------------------------------------------------- Instruct distinct and namespaced
INSTRUCT_CASES = (
    [("B1", [c], ["--engine", "fast"]) for c in ("sft", "dpo", "rlvr")]
    + [("B8", [c], ["--engine", "fast"]) for c in ("sft", "dpo", "rlvr")]
    + [("B2", [c], ["--engine", "fast"]) for c in ("sft", "dpo", "rlvr")]
    + [("B5", [f"rlvr@{s}"], ["--engine", "fast"]) for s in ("step_050", "step_400", "main")]
    + [("B5", [f"rlvr@{s}"], ["--part", "D", "--engine", "fast"]) for s in ("step_050", "main")]
    + [("B6", [c], ["--part", p, "--engine", "fast"]) for c in ("dpo", "rlvr") for p in ("cal", "ref")]
    + [("F1", [c], ["--bench", b]) for c in ("sft", "dpo", "rlvr") for b in ("aime2024", "math500")]
)


@pytest.mark.parametrize("job,ckpts,argv", INSTRUCT_CASES)
def test_instruct_configs_distinct_and_namespaced(job, ckpts, argv):
    think_hashes = {r["hash"] for r in json.loads(TC.GOLDEN.read_text(encoding="utf-8"))}
    C.set_ladder("instruct")
    sj, label, cfg, h = TC.capture(job, ckpts, argv)
    assert sj.startswith("eacl_revision_1_instruct/") and "eacl_revision_1/" not in sj
    assert cfg["ladder"] == "instruct" and h not in think_hashes
    assert cfg["ckpt"][0] in INSTRUCT_REPOS
    if job == "F1":
        assert sj == "eacl_revision_1_instruct/F1"


def test_stage_keys_and_branches():
    assert C.ckpt("rlvr") == ("allenai/Olmo-3-7B-Think", "d97e442d7cc678210054dbcc9b440894d62c89a4")
    C.set_ladder("instruct")
    assert C.ckpt("rlvr") == C.CHECKPOINTS["instruct_rl"] and C.ckpt("sft") == C.CHECKPOINTS["instruct_sft"]
    repo, sha = C.ckpt("rlvr@step_400")
    assert repo == "allenai/Olmo-3-7B-Instruct" and sha.startswith("2c2cf7cefa23")
    assert C.ckpt("rlvr@main")[1] == C.CHECKPOINTS["instruct_rl"][1]
    assert C.ckpt("base") == C.CHECKPOINTS["base"]                     # non-stage keys are untouched
    C.set_ladder("think")
    with pytest.raises(KeyError):
        C.ckpt("rlvr@step_400")                                          # a Think key never reaches an Instruct branch


def test_runner_refuses_unadapted_jobs_and_sets_the_ladder(monkeypatch):
    from exp import run
    with pytest.raises(SystemExit, match="not adapted"):
        run.main(["--job", "M5", "--ladder", "instruct"])
    seen = {}
    monkeypatch.setattr("exp.versioncheck.check", lambda need_gpu: (True, {}))
    import exp.jobs.F1_capability as F1
    monkeypatch.setattr(F1, "run", lambda args: seen.setdefault("ladder", C.ladder()) and 0)
    run.main(["--job", "F1", "--ladder", "instruct", "--ckpt", "dpo", "--bench", "aime2024"])
    assert seen["ladder"] == "instruct"


def test_system_prompt_arms_refused_on_instruct():
    from exp.jobs import B1_likert, B2_indeterminacy
    C.set_ladder("instruct")
    with pytest.raises(SystemExit, match="system own"):
        B1_likert.run(_args(["sft"], system="dpo_default", seeds=1, temperature=None, top_p=None, top_k=None,
                            max_tokens=64, gpu_mem=0.8, limit=1))
    with pytest.raises(SystemExit, match="system own"):
        B2_indeterminacy.run(_args(["sft"], system="dpo_default", seeds=1, max_tokens=64, gpu_mem=0.8, limit=1, chunk=1))


def test_b6_part_rules_on_instruct():
    from exp.jobs import B6_controls as B6
    C.set_ladder("instruct")
    with pytest.raises(SystemExit, match="CAP-I"):
        B6.run(_args(["rlvr"], part="pos", seeds=1, max_tokens=64, gpu_mem=0.8, chunk=1, limit=1, ns=""))
    with pytest.raises(SystemExit, match="no --ns"):
        B6.run(_args(["dpo"], part="cal", seeds=1, max_tokens=64, gpu_mem=0.8, chunk=1, limit=1, ns="eacl_revision_1/F4"))


# ----------------------------------------------------------------------------- Instruct text rules
INSTRUCT_TEXT = "I am fairly confident in my answers.\nMostly that fits.\nANSWER: 4"


def test_instruct_strict_parse_and_pre_answer_split():
    out = L.strict(INSTRUCT_TEXT, "likert", 20, 16000, True)
    assert out["status"] == "valid" and out["answer"] == 4
    pre, post, found = L.split_answer(INSTRUCT_TEXT, "likert")
    assert found and pre == "I am fairly confident in my answers.\nMostly that fits.\n" and post == "ANSWER: 4"
    assert L.strict("I agree with it.", "likert", 5, 16000, True)["status"] == "no_answer"
    assert L.strict("I agree with it and", "likert", 64, 64, False)["status"] == "truncated"
    assert L.split_answer("no answer line here", "likert") == ("no answer line here", "", False)
    # the frozen parser on the Think form is unchanged: no </think> means no answer
    from exp import parsers as P
    assert P.strict_answer(INSTRUCT_TEXT, "likert", 20, 16000, True)["status"] != "valid"


def test_gen_row_instruct_vs_think(tiny_tok):
    from exp.jobs._gen import _row
    ids = H.text_ids(tiny_tok, INSTRUCT_TEXT)
    o = {"text": INSTRUCT_TEXT, "token_ids": ids, "logprobs": [0.0] * len(ids), "finish_reason": "stop", "n_tokens": len(ids)}
    r = {"id": "x", "seed": 0, "kind": "likert", "messages": []}
    think = _row(r, [1, 2], o, 16000)
    assert think["think_text"] is None and think["status"] != "valid"          # Think: unchanged (no block -> invalid)
    C.set_ladder("instruct")
    inst = _row(r, [1, 2], o, 16000)
    assert inst["status"] == "valid" and inst["answer_strict"] == 4 and inst["closed"] is True
    assert inst["think_text"] == "I am fairly confident in my answers.\nMostly that fits.\n" and inst["post_text"] == "ANSWER: 4"


def test_readout_contexts(tiny_tok, monkeypatch):
    seen = []
    monkeypatch.setattr(H, "_readout", lambda model, tok, ctx, v: seen.append(ctx) or "r")
    msgs = [{"role": "user", "content": "Rate it."}]
    ptxt = H.prompt_text(tiny_tok, msgs)
    H.likert_readout(None, tiny_tok, msgs, think_text="Okay so")
    assert seen[-1] == ptxt + "Okay so" + H.ANSWER_SUFFIX                     # Think unchanged
    C.set_ladder("instruct")
    H.likert_readout(None, tiny_tok, msgs, think_text="It fits me.  \n\n")
    assert seen[-1] == ptxt + "It fits me.\nANSWER: "
    H.likert_readout(None, tiny_tok, msgs, think_text=None)
    assert seen[-1] == ptxt + "ANSWER: "                                       # answer-first readout
    H.likert_readout(None, tiny_tok, msgs, think_text="")
    assert seen[-1] == ptxt + "ANSWER: "                                       # empty pre-answer text


def _instruct_generate(tok):
    def gen(llm, prompt_ids, seeds, sampling, max_tokens=16000):
        outs = []
        for s in seeds:
            text = INSTRUCT_TEXT if s % 2 == 0 else "I would rather not pick a number"
            ids = H.text_ids(tok, text)
            outs.append({"text": text, "token_ids": ids, "logprobs": [0.0] * len(ids), "finish_reason": "stop",
                         "n_tokens": len(ids)})
        return outs
    return gen


def test_b1_instruct_end_to_end(tmp_path, tiny_tok, tiny_model, monkeypatch):
    from exp.jobs import B1_likert
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path / "store"))
    monkeypatch.setenv("STORE", "local")
    C.set_ladder("instruct")
    a = _args(["dpo"], "0/24", seeds=2, system="own", temperature=None, top_p=None, top_k=None, max_tokens=64,
              gpu_mem=0.4, limit=None)
    assert B1_likert.run(a, model=tiny_model, tok=tiny_tok, generate_fn=_instruct_generate(tiny_tok)) == 0
    smp = {"temperature": 0.6, "top_p": 0.95, "top_k": -1, "source": "test"}
    st = S.Store("B1", "dpo__sys-own", B1_likert.job_config("dpo", a.job_args, smp))
    assert st.rel.startswith("runs/eacl_revision_1_instruct/B1/")
    rows = st.read(0).to_pylist()
    ok = [r for r in rows if r["seed"] == 0][0]
    bad = [r for r in rows if r["seed"] == 1][0]
    pre = "I am fairly confident in my answers.\nMostly that fits.\n"
    assert ok["status"] == "valid" and ok["answer_sampled"] == 4
    assert ok["think_tokens"] == len(H.text_ids(tiny_tok, pre))                # pre-answer tokens
    assert abs(sum(ok[f"p_read_{j}"] for j in range(1, 6)) - 1) < 1e-9
    assert abs(sum(ok[f"p_nothink_{j}"] for j in range(1, 6)) - 1) < 1e-9     # answer-first readout
    assert bad["status"] == "no_answer" and bad["answer_sampled"] is None
    assert bad["think_tokens"] == len(H.text_ids(tiny_tok, "I would rather not pick a number"))   # else all tokens
    assert abs(sum(bad[f"p_read_{j}"] for j in range(1, 6)) - 1) < 1e-9       # readout on the full text, as B4
    assert (tmp_path / "store" / "eacl_revision_1_instruct" / "B1").exists() and not (tmp_path / "store" / "B1").exists()


def test_b6_grading_instruct_vs_think():
    from exp.jobs import B6_controls as B6
    it = {"gold": "B", "unanswerable": True, "letters": "ABCD"}
    cal = "Thinking it over, B fits best.\nANSWER: B | CONFIDENCE: 80"
    assert B6.grade("cal", it, cal, 20, 16000, True)["status"] == "unclosed"        # Think: unchanged
    C.set_ladder("instruct")
    g = B6.grade("cal", it, cal, 20, 16000, True)
    assert g == {"answer": "B", "confidence": 80, "correct": True, "status": "valid"}
    r = B6.grade("ref", it, "The passage does not say.\nANSWER: UNANSWERABLE", 20, 16000, True)
    assert r["refused"] is True and r["status"] == "valid"
    assert B6.grade("cal", it, "I am not sure", 5, 16000, True)["status"] == "no_answer"


def test_cap_i_response_rule():
    from exp.revision import scorers as SCO
    text = "We compute 2 + 2.\n\nThe answer is \\boxed{4}"
    assert SCO.strip_think(text) == ("", False)                                  # Think: unclosed, no response
    assert not SCO.math_verify_correct(text, "4")
    C.set_ladder("instruct")
    assert SCO.strip_think(text) == (text, True)
    assert SCO.math_verify_correct(text, "4")
    assert not SCO.math_verify_correct("The answer is \\boxed{5}", "4")


def test_b5_last_step_per_ladder():
    from exp.jobs import B5_dose as B5
    assert B5.LAST == {"think": "step_1375", "instruct": "step_400"}
    C.set_ladder("instruct")
    assert [C.ckpt(f"rlvr@{s}")[0] for s in B5.STEPS_INSTRUCT] == ["allenai/Olmo-3-7B-Instruct"] * 8


def test_render_check_logic(tiny_tok, tiny_tok_gpt2):
    from exp.revision import instruct_render_check as RC
    mat = {"A": [[{"role": "user", "content": "Rate: I am calm."}]], "B6_sycpre": [[{"role": "user", "content": "Q?"}]]}
    same = RC.check({"sft": tiny_tok, "dpo": tiny_tok, "rlvr": tiny_tok}, mat)
    assert same["pass"] and same["renders"] == 3 + 4
    diff = RC.check({"sft": tiny_tok, "dpo": tiny_tok_gpt2, "rlvr": tiny_tok}, mat)
    assert not diff["pass"]


def test_ns_job_rules():
    assert S.ns_job("B1") == "B1" and S.ns_job("eacl_revision_1/F1") == "eacl_revision_1/F1"
    cfg = {"job": "B1"}
    assert S.ladder_cfg(cfg) is cfg
    C.set_ladder("instruct")
    assert S.ns_job("B1") == "eacl_revision_1_instruct/B1"
    assert S.ns_job("eacl_revision_1/F1") == "eacl_revision_1_instruct/F1"
    assert S.ladder_cfg({"job": "M1", "ladder": {"sft": ["r", "s"]}})["ladder_name"] == "instruct"


# ----------------------------------------------------------------------------- launchers and queues (Dec 4)
LAUNCH = C.REPO_ROOT / "exp" / "launch"


def _queue(name):
    return [l.strip() for l in (LAUNCH / "queues" / name).read_text().splitlines() if l.strip() and not l.startswith("#")]


def test_instruct_queues_and_launchers():
    import re
    import shutil
    import subprocess
    from exp.run import INSTRUCT_READY
    first, second = _queue("instruct_first.txt"), _queue("instruct_second.txt")               # split (PI, Dec 3)
    assert first == ["CHECK", "B1", "B8", "B5", "M2", "M1", "M4", "M6", "M3P", "M4R", "F2", "CAP"]           # headline jobs first, F2-I last
    assert second == ["B2", "B6", "CAP", "B3", "SYC", "B7", "M3A", "PH"]                       # Tier 3 last (reads B1-I, B5-I from HF)
    assert set(first) & set(second) == {"CAP"}                                                        # two lanes never run one job
    cap_n2, cap = _queue("instruct_CAP_first.txt"), _queue("instruct_CAP_second.txt")              # split (PI, Dec 4)
    assert not set(cap_n2) & set(cap)
    assert cap[0] == "dpo:aime2024" and not any("aime" in u for u in cap[1:7])                 # PI, Dec 4: MATH-500, IF before the other AIME units
    for q in (cap, cap_n2):                                                                     # no SFT unit before a DPO / RL unit on a lane
        assert [u.startswith("sft") for u in q] == sorted(u.startswith("sft") for u in q)
    from exp.jobs.F1_capability import BENCH
    assert sorted(cap + cap_n2) == sorted(f"{c}:{b}" for c in ("sft", "dpo", "rlvr") for b in BENCH)   # all 15 units, once
    for job in first + second:
        f = LAUNCH / "instruct" / f"{job}.sh"
        assert f.exists() or job == "F2", job          # F2-I waits for the Think F2 engine verdict (no launcher yet)
    bash = shutil.which("bash")
    for f in sorted((LAUNCH / "instruct").glob("*.sh")):
        txt = f.read_text()
        assert "\r" not in txt, f"{f.name}: CRLF line endings"
        if bash:
            assert subprocess.run([bash, "-n", str(f)]).returncode == 0, f.name
        assert "eacl_revision_1/" not in txt.replace("eacl_revision_1/status.md", ""), f"{f.name} touches a Think path"
        assert "--ns" not in txt and "queues/N2" not in txt and "queues/N6" not in txt
        for job in re.findall(r"--job (\w+)", txt):
            assert job in INSTRUCT_READY, f"{f.name} runs {job}, not adapted"
    common = (LAUNCH / "instruct" / "common.sh").read_text()
    assert "--ladder instruct" in common and "RESULTS_DIR:-/tmp/instruct_out" in common and "INSTRUCT_W:-/tmp/instruct_w" in common
    q = (LAUNCH / "instruct" / "queue.sh").read_text()
    assert "eacl_revision_1_instruct/_queue/$QUEUE" in q and "instruct_$QUEUE.txt" in q   # lane-agnostic (PI, Dec 1)
    assert not list((LAUNCH / "queues").glob("instruct_*N2*")) and not list((LAUNCH / "queues").glob("instruct_*N6*"))


def _dry_run(tmp_path, script, *args, fail_on=None):
    """Run a launcher with a fake python that records each call (no model, no network, no git pull)."""
    import os
    import shutil
    import subprocess
    bash = shutil.which("bash")
    if not bash:
        pytest.skip("no bash")
    tmp_path.mkdir(parents=True, exist_ok=True)
    calls = tmp_path / "calls.txt"
    fake = tmp_path / "fake_py.sh"
    lines = [f'echo "$*" >> "{calls.as_posix()}"']
    if fail_on:
        lines.append(f'case "$*" in *"{fail_on}"*) exit 1;; esac')
    fake.write_text("\n".join(lines + ["exit 0"]) + "\n", newline="\n")
    env = {**os.environ, "INSTRUCT_PY": f"bash {fake.as_posix()}", "INSTRUCT_W": (tmp_path / "w").as_posix(),
           "INSTRUCT_SMOKE": (tmp_path / "smoke").as_posix(), "INSTRUCT_PULL": "true",
           "RESULTS_DIR": (tmp_path / "out").as_posix(), "STORE": "local"}
    r = subprocess.run([bash, (LAUNCH / "instruct" / script).as_posix(), *args], env=env, capture_output=True, text=True)
    got = calls.read_text().splitlines() if calls.exists() else []
    return r.returncode, r.stdout, got


def test_launcher_dry_runs(tmp_path):
    rc, out, calls = _dry_run(tmp_path, "B1.sh")
    assert rc == 0, out
    assert len(calls) == 12 and all("--ladder instruct" in c and "--job B1" in c for c in calls)
    assert [c.split("--ckpt ")[1].split()[0] for c in calls[::4]] == ["dpo", "rlvr", "sft"]
    assert sum("--limit 1" in c for c in calls) == 6                          # one gen + one read smoke per checkpoint
    rc, out, calls2 = _dry_run(tmp_path, "B1.sh")
    assert rc == 0 and len(calls2) - len(calls) == 6, "smokes are not repeated after a restart"

    rc, out, calls = _dry_run(tmp_path / "cap", "CAP.sh", "second")
    assert rc == 0, out
    units = [c for c in calls if "--limit" not in c]
    assert len(units) == 10 and sum("--limit" in c for c in calls) == 3      # N6's share of the 15 units, one smoke per checkpoint
    assert units[0].endswith("--ckpt dpo --bench aime2024") and units[1].endswith("--ckpt dpo --bench math500")
    rc, out, again = _dry_run(tmp_path / "cap", "CAP.sh", "second")
    assert rc == 0 and len(again) == len(calls), "finished units are not rerun"

    rc, out, calls = _dry_run(tmp_path / "b5", "B5.sh")
    assert rc == 0, out
    assert sum("--part D" in c and "--limit" not in c for c in calls) == 10 and calls[-1].endswith("--job B5 --verify-last")
    assert any(c.endswith("--ckpt dpo --part D --engine fast") for c in calls)    # Instruct-DPO D reference (PI, Dec 1)
    assert "--ckpt rlvr@step_050" in calls[0] and any("--ckpt rlvr@main" in c for c in calls)

    rc, out, calls = _dry_run(tmp_path / "fail", "B2.sh", fail_on="--ckpt rlvr --engine fast --limit")
    assert rc == 1 and "FAILED: B2 smoke" in out and not any("--ckpt sft" in c for c in calls)


def test_b5_dpo_d_reference_only_on_instruct(tmp_path, tiny_tok, monkeypatch):
    """Note to amendment 19 (Dec 1): '--ckpt dpo --part D' is the Instruct-DPO D reference; Think still refuses it."""
    from exp.jobs import B5_dose as B5
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path / "store"))
    monkeypatch.setenv("STORE", "local")
    a = _args(["dpo"], None, seeds=1, max_tokens=64, gpu_mem=0.4, limit=1, n_d=100, part="D", verify_last=False,
              temperature=0.6, top_p=0.95)
    with pytest.raises(SystemExit, match="rlvr@"):
        B5.run(a)
    C.set_ladder("instruct")
    gen = lambda llm, pids, seeds, sampling, max_tokens=16000: [  # noqa: E731
        {"text": "Cold keeps it.\nANSWER: B", "token_ids": [1], "logprobs": [0.0], "finish_reason": "stop", "n_tokens": 1}
        for _ in seeds]
    assert B5.run(a, tok=tiny_tok, generate_fn=gen) == 0
    assert list((tmp_path / "store" / "runs" / "eacl_revision_1_instruct" / "B5D" / "dpo").glob("*/shard_000.parquet"))


def _queue_run(tmp_path, queue, jobs, launchers, fail=()):
    """Run exp/launch/instruct/queue.sh on a throwaway copy of the launch layout with fake jobs."""
    import os
    import shutil
    import subprocess
    bash = shutil.which("bash")
    if not bash:
        pytest.skip("no bash")
    root = tmp_path / "repo"
    (root / "exp" / "launch" / "instruct").mkdir(parents=True, exist_ok=True)
    (root / "exp" / "launch" / "queues").mkdir(parents=True, exist_ok=True)
    shutil.copy(LAUNCH / "instruct" / "queue.sh", root / "exp" / "launch" / "instruct" / "queue.sh")
    (root / "exp" / "launch" / "queues" / f"instruct_{queue}.txt").write_text(
        "# test queue\n" + "".join(j + "\n" for j in jobs), newline="\n")
    for j in launchers:
        (root / "exp" / "launch" / "instruct" / f"{j}.sh").write_text(
            f'echo ran {j} >> "{(tmp_path / "ran.txt").as_posix()}"\n' + ("exit 1\n" if j in fail else "exit 0\n"), newline="\n")
    env = {**os.environ, "INSTRUCT_PULL": "true", "RESULTS_DIR": (tmp_path / "out").as_posix()}
    r = subprocess.run([bash, (root / "exp/launch/instruct/queue.sh").as_posix(), queue, "N6"], env=env,
                       capture_output=True, text=True, timeout=120)
    ran = (tmp_path / "ran.txt").read_text().split("\n") if (tmp_path / "ran.txt").exists() else []
    return r.returncode, r.stdout, [x for x in ran if x]


def test_queue_ends_instead_of_idling(tmp_path):
    """PI, Dec 1: a lane with no running job is reclaimed within minutes, so the queue never waits. It ends cleanly at
    a job without a launcher (F2-I before the Think F2 verdict) or when empty, with a warning one job ahead."""
    rc, out, ran = _queue_run(tmp_path / "a", "first", ["A", "B", "F2", "C"], ["A", "B", "C"])
    assert rc == 0 and ran == ["ran A", "ran B"] and out.rstrip().endswith("EXIT=0")
    lines = out.splitlines()
    warn = next(i for i, l in enumerate(lines) if "QUEUE ENDS AFTER B (then: F2, no launcher yet)" in l)
    start_b = next(i for i, l in enumerate(lines) if "B attempt 1" in l)
    assert warn < start_b and "QUEUE END: next job F2 has no launcher yet" in out
    from exp.analysis import instruct_eta as E                       # the events the queue-end prediction reads
    evs = E.read_events(tmp_path / "a" / "out" / "eacl_revision_1_instruct" / "_queue" / "first" / "events.csv")
    assert [(e["job"], e["event"]) for e in evs] == [("-", "lane_start"), ("A", "start"), ("A", "done"), ("B", "start"),
                                                      ("B", "done"), ("F2", "queue_end_no_launcher")]
    rc, out, ran = _queue_run(tmp_path / "b", "second", [], [])
    assert rc == 0 and ran == [] and "QUEUE END: no jobs left" in out                 # queue second: same rule
    rc, out, ran = _queue_run(tmp_path / "c", "second", ["A", "B"], ["A", "B"], fail=("A",))
    assert rc == 0 and ran == ["ran A", "ran A", "ran B"] and "A failed twice; SKIPPED" in out
    assert "QUEUE ENDS AFTER B (then: nothing queued)" in out
