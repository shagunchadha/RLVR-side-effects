"""exp.jobs.F3_continue: the unit list follows the F3 audit; two-stage continuation from the stored tokens."""
import argparse
import csv
import json

import pyarrow as pa
import pyarrow.parquet as pq

from exp import config as C
from exp import harness as H
from exp.jobs import F3_continue as F3


def test_units_match_the_audit():
    rows = list(csv.DictReader(open(C.REPO_ROOT / "results/eacl_revision_1/F3/audit.csv", encoding="utf-8")))
    over = {(r["job"], r["arm"]) for r in rows if r["over_1pct"] == "True"}
    expected = set()
    for job, arm in over:
        if job == "M5" or (job == "B6" and arm.startswith("pos__")):
            continue                                            # covered by F2 / superseded by F1
        if job.startswith("frozen"):
            expected.add(("frozen_matched:" if "matched" in job else "frozen:") + arm.split()[0])
        elif job == "B3":
            expected.add("B3:" + arm.split("__")[0])
        elif job == "B7":
            expected.add("B7:" + arm.split("__")[0])
        else:
            expected.add(f"{job}:{arm}")
    expected.add("F4B4:rl_zero_mix")                             # F4's Mix (2.5% capped), audited after it ran
    expected |= {"frozen_k50:sft", "frozen_k50:rlvr", "frozen_matched_k50:sft"}   # top_k 50 reruns (Dec 2, item 9)
    assert expected == set(F3.UNITS)
    b3 = {(r["arm"].split("cap=")[1].split()[0] == "True", r["arm"].split("fmt=")[1]) for r in rows
          if r["job"] == "B3" and r["arm"].startswith("sft") and r["over_1pct"] == "True"}
    assert b3 == F3.B3_ARMS


def test_two_stage_continuation_from_stored_tokens(tmp_path, tiny_tok, monkeypatch):
    from exp.jobs import B7_hedging as B7
    items = B7.load_items()[0][:2]
    src = tmp_path / "src" / "runs" / "B7" / "sft__sys-dpo_default" / "abc123"
    src.mkdir(parents=True)
    cfg = {"max_tokens": 16000, "system": "dpo_default", "sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": -1}}
    rows = [{"id": it["id"], "seed": s, "n_tokens": n, "text": "Let me think about this", "closed": False}
            for it, (s, n) in zip(items, [(0, 16000), (1, 16000)])] + \
           [{"id": items[0]["id"], "seed": 2, "n_tokens": 50, "text": "done</think>ok", "closed": True}]   # not capped
    t = pa.Table.from_pylist(rows).replace_schema_metadata({b"config": json.dumps(cfg).encode()})
    pq.write_table(t, src / "shard_000.parquet")
    monkeypatch.setenv("F3_SOURCE_DIR", str(tmp_path / "src"))
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("STORE", "local")
    calls = []

    def fake(llm, pids, seeds, sampling, max_tokens=None):
        calls.append({"seeds": list(seeds), "max_tokens": list(max_tokens), "plen": [len(p) for p in pids]})
        stage_a = len(calls) == 1
        out = []
        for s in seeds:
            capped = stage_a and s == F3.SEED_A + 0             # seed 0 still capped after stage a
            ids = H.text_ids(tiny_tok, " more" if capped else " so</think>ANSWER: x")
            out.append({"text": "", "token_ids": ids, "logprobs": [0.0] * len(ids),
                        "finish_reason": "length" if capped else "stop", "n_tokens": len(ids)})
        return out
    a = argparse.Namespace(ckpt=None, shard=None, env_report=None,
                           job_args=argparse.Namespace(unit="B7:sft", cap1=F3.CAP1, cap2=F3.CAP_TOTAL, limit=None,
                                                       gpu_mem=0.9, engine="fast"))
    assert F3.run(a, tok=tiny_tok, generate_fn=fake) == 0
    assert calls[0]["seeds"] == [F3.SEED_A, F3.SEED_A + 1]
    gids = len(H.text_ids(tiny_tok, "Let me think about this"))
    assert calls[0]["max_tokens"] == [F3.CAP1 - 16000] * 2              # to 32,768 generated tokens in total (source count)
    assert calls[1]["seeds"] == [F3.SEED_B]                              # only the still-capped one goes to stage b
    assert calls[1]["plen"][0] == calls[0]["plen"][0] + len(H.text_ids(tiny_tok, " more"))
    assert calls[1]["max_tokens"][0] == F3.CAP_TOTAL - calls[1]["plen"][0]
    from exp import store as S
    st = list((tmp_path / "out" / "runs" / "eacl_revision_1" / "F3" / "B7__sft").glob("*/shard_000.parquet"))
    out = pq.read_table(st[0]).to_pylist()
    assert len(out) == 2 and {r["seed"] for r in out} == {0, 1}
    r0 = next(r for r in out if r["seed"] == 0)
    assert r0["continued_b"] and not r0["unresolved"] and r0["finish_a"] == "length"
    assert r0["retok_large"] is True                                     # stored 16000, re-encoded far shorter
    assert r0["retok_delta"] == gids - 16000 and "ANSWER: x" in r0["text"] and r0["text"].startswith("Let me think")
    # the rebuilt prompt is the B7 prompt with the arm's system mode
    from exp import prompts_sprint as PS
    assert r0["n_prompt_tok"] == len(H.prompt_ids(tiny_tok, PS.with_system(items[0]["messages"], "dpo_default")))


def test_parts_split_a_unit_into_disjoint_halves():
    for part, (unit, i, n) in F3.PARTS.items():
        assert unit in F3.UNITS and 0 <= i < n
    for unit in {u for u, _, _ in F3.PARTS.values()}:
        ps = sorted((i, n) for u, i, n in F3.PARTS.values() if u == unit)
        assert ps == [(i, ps[0][1]) for i in range(ps[0][1])]          # every offset once, same n
    reqs = list(range(246))
    halves = [reqs[i::n] for _, i, n in sorted(F3.PARTS.values())]
    assert sorted(halves[0] + halves[1]) == reqs and not set(halves[0]) & set(halves[1])
