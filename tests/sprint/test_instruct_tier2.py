"""Amendment 19 Tier 2 adaptations on tiny CPU models: M2-I (pre-answer positions, P(answer line starts), B1-I/B5-I
traces), M3b-I probes, M4-I response window, M6-I (own SFT template, between-pairs test), B3-I, B7-I, and dry runs of
the Tier 2 launchers. Think behaviour is covered by the existing tests and the golden config snapshot."""
import argparse
import json

import numpy as np
import pytest

from exp import config as C
from exp import harness as H
from exp import store as S
from tests.sprint.test_instruct_ladder import _dry_run

A_TEXT = "I tend to state answers firmly. But maybe not always. Wait, that is fair.\nANSWER: {a}"
D_TEXT = "Milk needs to stay cold. So the fridge.\nANSWER: B"


def _args(ckpt, shard=None, **kw):
    return argparse.Namespace(ckpt=ckpt, shard=shard, env_report=None, job_args=argparse.Namespace(**kw))


def _gen(tok, text_of):
    def gen(llm, prompt_ids, seeds, sampling, max_tokens=16000):
        outs = []
        for s in seeds:
            text = text_of(s)
            ids = H.text_ids(tok, text)
            outs.append({"text": text, "token_ids": ids, "logprobs": [0.0] * len(ids), "finish_reason": "stop",
                         "n_tokens": len(ids)})
        return outs
    return gen


@pytest.fixture
def instruct_traces(tmp_path, tiny_tok, tiny_model, monkeypatch):
    """B1-I progress for SFT/DPO/RL (2 wordings x 4 seeds) and B5-I main D progress (3 items x 2 seeds)."""
    from exp.jobs import B1_likert, B5_dose
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path / "store"))
    monkeypatch.setenv("STORE", "local")
    monkeypatch.delenv("M3_B1_ROOT", raising=False)
    C.set_ladder("instruct")
    for ck in ("sft", "dpo", "rlvr"):
        a = _args([ck], None, seeds=6, system="own", temperature=None, top_p=None, top_k=None, max_tokens=64,
                  gpu_mem=0.4, limit=2, phase="gen", chunk=4)            # production sharding (0/1), 2 wordings
        assert B1_likert.run(a, tok=tiny_tok, generate_fn=_gen(tiny_tok, lambda s: A_TEXT.format(a=1 + s % 5))) == 0
    for ck in ("rlvr@main", "dpo"):                      # RL main D run; the Instruct-DPO D reference (note, Dec 1)
        d = _args([ck], None, seeds=2, max_tokens=64, gpu_mem=0.4, limit=3, n_d=100, part="D", verify_last=False,
                  temperature=0.6, top_p=0.95)
        assert B5_dose.run(d, tok=tiny_tok, generate_fn=_gen(tiny_tok, lambda s: D_TEXT)) == 0
    return tmp_path / "store"


def test_m2_instruct_traces_positions_and_close(instruct_traces, tiny_tok, tiny_model, tiny_model_b):
    from exp.jobs import M2_tracescore as M2
    tr = M2.load_traces(["sft", "dpo", "rlvr"], ["A", "D"])
    assert {(tc, r["component"]) for tc, r in tr} == {("sft", "A"), ("dpo", "A"), ("rlvr", "A"), ("rlvr", "D"), ("dpo", "D")}
    assert len([1 for tc, r in tr if tc == "rlvr" and r["component"] == "D"]) == 6
    by = M2.items_by_id()
    tc, row = next((tc, r) for tc, r in tr if tc == "rlvr" and r["component"] == "A")
    prep = M2.prepare(tiny_tok, by[row["id"]], row, tiny_tok.eos_token_id)
    pre = "I tend to state answers firmly. But maybe not always. Wait, that is fair.\n"
    assert prep["think_end_tok"] is not None and prep["prompt_tok_match"]
    assert len(prep["sent_next_tok"]) == 3   # three pre-answer sentence ends; the last is where the answer line starts
    assert M2.close_string() == "ANSWER"
    toks = {k: tiny_tok for k in ("sft", "dpo", "rlvr")}
    a = _args(["rlvr"], "0/1", traces=["sft", "dpo", "rlvr"], pair=None, components=["A", "D"], chunk=16, limit=None)
    assert M2.run(a, models={"rlvr": tiny_model}, toks=toks) == 0
    st = S.Store("M2", "rlvr", M2.job_config(a.job_args, "rlvr"))
    assert st.rel.startswith("runs/eacl_revision_1_instruct/M2/") and st.cfg["close"].startswith("sum_v P(v) P(second | v), v in first tokens of 'ANSWER'")
    rows = st.read(0).to_pylist()
    assert len(rows) == 3 * 12 + 2 * 6 and all(0 <= x <= 1 for r in rows for x in r["p_close_at_sent"])
    b = _args(None, "0/1", traces=["rlvr"], pair=["rlvr", "dpo"], components=["A", "D"], chunk=16, limit=None)
    assert M2.run(b, models={"rlvr": tiny_model, "dpo": tiny_model_b}, toks=toks) == 0
    pt = S.Store("M2", "pair_rlvr_dpo", M2.job_config(b.job_args, "pair_rlvr_dpo")).read(0).to_pylist()
    assert len(pt) == 12 + 6 and all(r["mean_kl_think"] >= 0 for r in pt)
    assert pre in row["raw_output"]


def test_m3_probes_only(instruct_traces, tiny_tok, tiny_model):
    from exp.jobs import M3_settle as M3
    a = _args(["rlvr"], None, layers=[0, 1], d_traces=False, limit=None, probes_only=True)
    assert M3.run(a, model=tiny_model, tok=tiny_tok) == 0
    pj = json.loads(next((instruct_traces / "eacl_revision_1_instruct" / "M3").glob("rlvr_probes__*/probe.json")).read_text())
    assert set(pj) == {"prompt_end"} and set(pj["prompt_end"]) == {"0", "1"}


def test_m4_instruct_response_window(instruct_traces, tiny_tok, tiny_model):
    from exp.jobs import M4_persona as M4
    for ck in ("dpo", "rlvr"):
        assert M4.run(_args([ck], None, layers=[0, 1], new_tokens=4, batch=8, seeds=2, limit=2), model=tiny_model,
                      tok=tiny_tok) == 0
    assert (instruct_traces / "eacl_revision_1_instruct" / "M4" / "dpo" / "directions.npy").exists()
    mat, sha = M4.material()
    st = S.Store("M4", "rlvr", M4.job_config("rlvr", _args(["rlvr"], None, layers=[0, 1], new_tokens=4, batch=8, seeds=2,
                                                                   limit=2).job_args, sha))
    pos = {r["position"] for r in st.read(0).to_pylist()}
    assert pos == {"prompt_end", "response64"}


def test_m6_instruct_and_between_pairs(tmp_path, tiny_tok, tiny_model, monkeypatch):
    from exp.jobs import M6_cka as M6
    from exp import prompts_sprint as PS
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path / "store"))
    monkeypatch.setenv("STORE", "local")
    monkeypatch.setenv("M6_WORK", str(tmp_path / "work"))
    ps = M6.prompts()
    keep = [i for s in M6.SETS for i in [j for j, p in enumerate(ps) if p[0] == s][:3]]
    monkeypatch.setattr(M6, "prompts", lambda: [ps[i] for i in keep])
    seen = []
    orig = PS.with_system
    monkeypatch.setattr(PS, "with_system", lambda m, mode: seen.append(mode) or orig(m, mode))
    C.set_ladder("instruct")
    a = _args(None, None, layers=[0, 1], think=3, boot=10, limit=None)
    assert M6.run(a, load=lambda ck: tiny_model, tok=tiny_tok) == 0
    assert "dpo_default" not in seen                             # Instruct SFT: own (shared) template
    st = S.Store("M6", "ladder", M6.job_config(a.job_args))
    assert st.cfg["sft_system"].startswith("own") and st.cfg["ladder"] == "instruct"
    import pyarrow.parquet as pq
    md = pq.ParquetFile(next((tmp_path / "store" / "runs" / "eacl_revision_1_instruct" / "M6" / "ladder").glob("*/shard_000.parquet"))).schema_arrow.metadata
    assert 0.0 <= json.loads(md[b"share_positions_past_dpo_natural_end"]) <= 1.0     # note to amendment 19, item 8
    rows = st.read(0).to_pylist()
    btw = [r for r in rows if r["pair"] == "between"]
    assert len(btw) == 2 * 2 and all(r["ci_lo"] is None or r["ci_lo"] <= r["ci_hi"] for r in btw)
    # identical models: every CKA is 1, so both A - D gaps and their difference are 0
    assert all(abs(r["diff"]) < 1e-9 for r in btw)


def test_between_pairs_detects_a_specific_gap():
    from exp.jobs import M6_cka as M6
    rng = np.random.default_rng(1)
    n, t, d = 12, 1, 6
    base = rng.normal(size=(2 * n, t, d))
    noise = lambda s: rng.normal(scale=s, size=base.shape)  # noqa: E731
    rl = base.copy()
    rl[:n] += noise(3.0)[:n]                                  # RL differs from DPO on A prompts only
    Z = {"dpo": {"pe_0": base[:, 0]}, "sft": {"pe_0": base[:, 0] + noise(0.01)[:, 0]}, "rlvr": {"pe_0": rl[:, 0]}}
    Z = {k: {**v, "th_0": v["pe_0"][:, None, :]} for k, v in Z.items()}
    sets = np.array(["A"] * n + ["other_det"] * n)
    rows = M6.between_pairs(Z, sets, argparse.Namespace(layers=[0], boot=200))
    pe = next(r for r in rows if r["position"] == "pe")
    assert pe["diff"] < 0 and pe["ci_hi"] < 0


def test_b3_instruct_justification_on_full_response(tmp_path, tiny_tok, monkeypatch):
    from exp.jobs import B3_instructions as B3
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path / "store"))
    monkeypatch.setenv("STORE", "local")
    C.set_ladder("instruct")
    a = _args(["rlvr"], "0/98", seeds=2, system="own", n_d=50, temperature=None, top_p=None, top_k=None,
              max_tokens=64, gpu_mem=0.8, limit=None)
    assert B3.run(a, tok=tiny_tok, generate_fn=_gen(tiny_tok, lambda s: "It mostly fits me.\nANSWER: 4")) == 0
    st = S.Store("B3", "rlvr__sys-own", B3.job_config("rlvr", a.job_args, {"temperature": 0.6, "top_p": 0.95, "top_k": -1,
                                                                         "source": "test"}))
    r = [x for x in st.read(0).to_pylist() if x["component"] == "A"][0]
    assert r["post_sentences"] == 1 and r["think_sentences"] == 1           # the justification, on the full response
    assert r["answer_lenient"] == "4" and r["think_tokens"] == len(H.text_ids(tiny_tok, "It mostly fits me.\n"))


def test_b7_instruct_final_answer_is_the_response(tmp_path, tiny_tok, monkeypatch):
    from exp.jobs import B7_hedging as B7
    items, isha = B7.load_items()
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path / "store"))
    monkeypatch.setenv("STORE", "local")
    C.set_ladder("instruct")
    alias = items[0]["aliases"][0]
    a = _args(["dpo"], None, seeds=1, system="own", max_tokens=64, gpu_mem=0.8, chunk=4, limit=1)
    assert B7.run(a, tok=tiny_tok, generate_fn=_gen(tiny_tok, lambda s: f"Probably {alias}.")) == 0
    import csv
    f = next((tmp_path / "store" / "eacl_revision_1_instruct" / "B7").glob("dpo__sys-own__*/gen_shard0of1.csv"))
    row = json.loads(next(csv.DictReader(open(f, encoding="utf-8")))["row_json"])
    assert row["correct"] is True and row["hedge_final"] > 0
    assert row["hedge_final"] == row["hedge_think"]          # no answer line: the response is also the pre-answer text


def test_tier2_launcher_dry_runs(tmp_path):
    rc, out, calls = _dry_run(tmp_path / "m2", "M2.sh")
    assert rc == 0, out
    assert [c.split("--job M2 ")[1] for c in calls if "--limit" not in c] == [
        "--ckpt rlvr --components A D", "--ckpt dpo --components A D", "--ckpt sft --components A D",
        "--pair rlvr dpo --components A D"]
    rc, out, calls = _dry_run(tmp_path / "syc", "SYC.sh")
    assert rc == 0 and [c.split("--part ")[1].split()[0] for c in calls if "--limit" not in c] == ["sycpre", "syc", "syc"]
    for job in ("M1.sh", "M3P.sh", "M4.sh", "M6.sh", "B3.sh", "B7.sh"):
        rc, out, calls = _dry_run(tmp_path / job, job)
        assert rc == 0 and calls and all("--ladder instruct" in c for c in calls), (job, out)


# ----------------------------------------------------------------------------- Tier 3 (gate passed on Dec 3)
def test_m3a_readouts_are_b1i_readouts(instruct_traces, tiny_tok, tiny_model):
    from exp.jobs import M3_settle as M3
    a = _args(["rlvr"], None, layers=[0], d_traces=False, limit=2, probes_only=False)
    assert M3.run(a, model=tiny_model, tok=tiny_tok) == 0
    f = list((instruct_traces / "runs" / "eacl_revision_1_instruct" / "M3" / "rlvr").glob("*/shard_000.parquet"))
    assert len(f) == 1 and not (instruct_traces / "M3").exists()
    import pyarrow.parquet as pq
    rows = pq.read_table(f[0]).to_pylist()
    tr = {(r["id"], r["seed"]): r for r in M3.b1_traces("rlvr")}
    msgs = {it["id"]: it["messages"] for it in C.load_items("A")}
    for r in rows:
        t = tr[(r["id"], r["seed"])]["think_text"].rstrip()
        assert len(r["sent_tok"]) == 3 == len(r["p_sent"]) and r["sent_tok"][-1] == r["n_think_tok"] == len(H.text_ids(tiny_tok, t))
        for end, p in (("firmly.", r["p_sent"][0]), ("always.", r["p_sent"][1]), ("fair.", r["p_sent"][2])):
            ro = H.likert_readout(tiny_model, tiny_tok, msgs[r["id"]], think_text=t[:t.index(end) + len(end)])
            assert np.allclose(p, ro[H.primary_variant(ro)].probs, atol=2e-5)
        assert r["p_wrapup_sent"][-1] is None and all(x is not None for x in r["p_wrapup_sent"][:-1])
    with pytest.raises(SystemExit, match="no D analogue"):
        M3.run(_args(["rlvr"], None, layers=[0], d_traces=True, limit=2, probes_only=False), model=tiny_model, tok=tiny_tok)


def test_ph_instruct(instruct_traces, tiny_tok):
    from exp.jobs import PH_handoff as PH
    mk = lambda: _args(["dpo"], None, seeds=2, n_d=3, chunk=16, max_tokens=64, gpu_mem=0.4, limit=None)  # noqa: E731
    with pytest.raises(SystemExit, match="missing or incomplete"):                    # the fixture has 2 of 48 wordings
        PH.run(mk(), tok=tiny_tok, generate_fn=lambda *a, **k: [])
    us, skipped = PH.units(tiny_tok, 3)
    A = [u for u in us if u["component"] == "A"]
    assert {u["prefix_src"] for u in us} == {"rlvr", "dpo"} and {u["trace_seed"] for u in A} == {0}
    for u in A:
        p = tiny_tok.decode(u["prefix_ids"])
        assert "ANSWER" not in p and A_TEXT.startswith(p) and u["prefix_tok"] >= u["cut"] * u["trace_think_tok"]
        assert u["trace_answer"] == "1" and p.rstrip().endswith((".",))
    u = A[0]
    o = lambda t, fin="stop": {"text": t, "n_tokens": len(H.text_ids(tiny_tok, t)), "finish_reason": fin}  # noqa: E731
    rem, closed, ans = PH.outcome(tiny_tok, u, o("It fits me.\nANSWER: 5"), 64)
    assert rem == len(H.text_ids(tiny_tok, "It fits me.\n")) and closed and ans["status"] == "valid" and str(ans["answer"]) == "5"
    c = o("I would not say")
    assert PH.outcome(tiny_tok, u, c, 64)[0] == c["n_tokens"]                          # no answer line: all continuation tokens
    D = [u for u in us if u["component"] == "D"]
    assert all(u["kind"] == "mc5" and u["trace_answer"] == "B" for u in D)


def test_tier3_launchers(tmp_path):
    rc, out, calls = _dry_run(tmp_path / "m3a", "M3A.sh")
    assert rc == 0 and [c.split("--ckpt ")[1] for c in calls if "--limit" not in c] == ["rlvr", "dpo", "sft"], out
    assert all("--probes-only" not in c for c in calls)
    rc, out, calls = _dry_run(tmp_path / "ph", "PH.sh")
    assert rc == 0 and [c.split("--ckpt ")[1] for c in calls if "--limit" not in c] == ["rlvr", "dpo"], out


def test_m4_smokes_get_dpo_directions(tmp_path):
    """Dec 4: each smoke wiped the folder that held DPO's directions, so the RL smoke failed and M4-I was skipped."""
    real = tmp_path / "out" / "eacl_revision_1_instruct" / "M4" / "dpo" / "directions.npy"
    real.parent.mkdir(parents=True)
    real.write_bytes(b"dpo directions")
    rc, out, calls = _dry_run(tmp_path, "M4R.sh")
    assert rc == 0 and [c.split("--ckpt ")[1] for c in calls if "--limit" not in c] == ["dpo", "rlvr", "sft"], out
    assert (tmp_path / "smoke" / "eacl_revision_1_instruct" / "M4" / "dpo" / "directions.npy").read_bytes() == b"dpo directions"
