"""exp.jobs.F3M2_rescore and exp.analysis.f3_m2 (nineteenth note to amendment 18)."""
import argparse
import json

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
from exp import config as C
from exp import harness as H
from exp import store as S
from exp.jobs import F3M2_rescore as J
from exp.jobs import M2_tracescore as M2

HEAD = "Okay, so I need to rate this. Maybe 3. Wait, 4?\n\nHmm. But maybe 2. "
FULL = HEAD + "So the answer is 4.</think>\nIt fits me.\nANSWER: 4"


def data(tok):
    item = C.load_items("A")[0]
    n0, n1 = len(H.text_ids(tok, HEAD)), len(H.text_ids(tok, FULL)) + 1
    frozen = [{"id": item["id"], "component": "A", "seed": 0, "status": "truncated", "raw_output": HEAD, "n_tokens": n0,
               "prompt_tokens": len(H.prompt_ids(tok, item["messages"])), "hit_eos": False, "hit_cap": True}]
    cont = [{"id": item["id"], "component": "A", "seed": 0, "n_tokens": n1, "unresolved": False, "text": FULL},
            {"id": "E_46", "component": "E", "seed": 0, "n_tokens": 9, "unresolved": True, "text": "x"}]
    return cont, frozen, {item["id"]: item}


def args(step):
    return argparse.Namespace(env_report=None, job_args=argparse.Namespace(step=step, chunk=16, limit=None))


def test_traces_take_the_continued_text(tiny_tok):
    cont, frozen, items = data(tiny_tok)
    t, = J.traces(cont, frozen, items)                                  # E is not scored
    assert t["raw_output"] == FULL and t["hit_eos"] and t["status"] == "valid" and t["n_tokens"] == cont[0]["n_tokens"]
    with pytest.raises(SystemExit):
        J.traces([{**cont[0], "text": "another text that does not start the same way"}], frozen, items)


def test_steps_equal_m2(tmp_path, tiny_tok, tiny_model, tiny_model_b, monkeypatch):
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("STORE", "local")
    ts = J.traces(*data(tiny_tok))
    rows = {}
    for step, models in (("rlvr", [tiny_model]), ("sft", [tiny_model]), ("pair", [tiny_model, tiny_model_b])):
        assert J.run(args(step), models=models, tok=tiny_tok, data=(ts, "h")) == 0
        rows[step], = S.Store(J.NS, step, J.job_config(args(step).job_args, "h")).read(0).to_pylist()
    assert rows["rlvr"]["gen_tok_match"] and rows["rlvr"]["p_wrapup_at_sent"] and "p_wrapup_at_sent" not in rows["sft"]
    # the same trace through M2 itself
    p = tmp_path / "rlvr.json"
    p.write_text(json.dumps({"rows": ts}))
    monkeypatch.setitem(C.FULL_RUN, "rlvr", p)
    monkeypatch.setattr(C, "REPO_ROOT", tmp_path)
    toks = {k: tiny_tok for k in M2.LADDER}
    for ck, pair, wrap, kld, models, mine in (
            ("rlvr", None, False, False, {"rlvr": tiny_model}, "rlvr"), ("rlvr", None, True, False, {"rlvr": tiny_model}, "rlvr"),
            (None, ["rlvr", "dpo"], False, True, {"rlvr": tiny_model, "dpo": tiny_model_b}, "pair")):
        a = argparse.Namespace(ckpt=[ck] if ck else None, shard=None, env_report=None,
                               job_args=argparse.Namespace(traces=["rlvr"], pair=pair, components=["A"], chunk=16, limit=None,
                                                           wrapup=wrap, kl_detail=kld))
        assert M2.run(a, models=models, toks=toks) == 0
        label = "pair_rlvr_dpo_kldetail" if pair else ck + ("_wrapup" if wrap else "")
        ref, = S.Store("M2", label, M2.job_config(a.job_args, label)).read(0).to_pylist()
        for k, v in ref.items():
            assert rows[mine][k] == (pytest.approx(v) if isinstance(v, float) else v), k


def test_analysis_helpers():
    from exp.analysis import f3_m2 as A
    assert A.plain("-8.424e-05 [-0.0001933, +1.2e-03]") == "-0.00008424 [-0.0001933, +0.0012]"
    ks = list(range(0, 4100, 100))
    old = {"id": "x", "status": "truncated", "sent_next_tok": ks[:40], "p_switch_at_sent": [0.1] * 40}
    new = {"id": "x", "status": "valid", "sent_next_tok": ks, "p_switch_at_sent": [0.1005] * 41}
    sub = {"rlvr": {"k": old}, "rlvr_wrapup": {"k": old}}
    assert A.check_shared(sub, {"rlvr": {"k": new}})[0][2] == 40
    with pytest.raises(SystemExit):
        A.check_shared(sub, {"rlvr": {"k": {**new, "p_switch_at_sent": [0.11] * 41}}})
    rows = {str(i): new for i in range(A.N)}
    S0 = {x: {str(i): old for i in range(A.N)} for x in ("rlvr", "rlvr_wrapup")}
    assert A.merge(S0, {"rlvr": rows})["rlvr_wrapup"]["3"]["status"] == "valid" and S0["rlvr"]["3"]["status"] == "truncated"
    with pytest.raises(SystemExit):
        A.merge({x: rows for x in S0}, {"rlvr": rows})                   # a valid trace must never be replaced
