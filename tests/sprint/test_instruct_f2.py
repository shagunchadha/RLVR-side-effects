"""F2-I (amendment 19, sections 4 and 5): the Think F2 job on the Instruct ladder. Estimability of the backtracking
direction, conditions without it, null-intervention check, pre-answer measures, prep end to end; Think unchanged."""
import argparse
import types

import numpy as np
import pytest

from exp import config as C
from exp import harness as H
from exp import store as S
from exp.jobs import F2_interventions as F2
from exp.jobs import M5_causal as M5
from tests.sprint.test_f2_interventions import vectors
from tests.sprint.test_instruct_ladder import INSTRUCT_TEXT, _dry_run

A_ = argparse.Namespace(cap1=32768, cap2=65536, seeds=5, limit=None)
# hashes of the Think F2 units at prep sha f143749ffb4fb7a9, computed at e95f9f8 before this job knew the Instruct ladder
THINK_HASHES = {"rlvr_L19": "3e9923e98461", "dpo_L19": "c2d23c5dee76", "rlvr_L15": "3775b6787fa6", "dpo_L15": "cf09f1bc8973",
                "rlvr_L23": "1290051e0df0", "dpo_L23": "e678b67ee0d7", "dpo_L4": "2518886f856e", "dpo_L11": "f37ce52b31fd"}


def no_unit(*layers):
    V = vectors()
    for li in layers:
        for f in (1, 2):
            V["unit"].pop((f, li))
    return V


def test_think_f2_hashes_unchanged():
    for u, h in THINK_HASHES.items():
        for V in (None, vectors()):
            st = S.Store(F2.NS, u, F2.job_config(A_, u, "f143749ffb4fb7a9", V))
            assert (st.job, st.hash) == ("eacl_revision_1/F2", h), u
    C.set_ladder("instruct")
    for u in F2.UNITS:
        st = S.Store(F2.NS, u, F2.job_config(A_, u, "f143749ffb4fb7a9", vectors()))
        assert st.job == "eacl_revision_1_instruct/F2" and st.hash not in THINK_HASHES.values()
        assert all("Instruct" in x for x in [st.cfg["ckpt"][0]])


def test_no_direction_drops_only_that_layers_ablations():
    V = no_unit(15)
    full, cut = [c[0] for c in F2.conditions("rlvr_L15")], [c[0] for c in F2.conditions("rlvr_L15", V)]
    assert set(full) - set(cut) == {"rlvr_ablate_backtrack"} | {f"rlvr_ablate_rand{j}" for j in range(5)}
    assert F2.conditions("rlvr_L19", V) == F2.conditions("rlvr_L19") and F2.conditions("dpo_L15", V) == F2.conditions("dpo_L15")
    assert F2.conditions("rlvr_L19", vectors()) == F2.conditions("rlvr_L19")


def test_target_counts_match_the_direction_code(tiny_tok, tiny_model):
    its = [i for i in F2.items() if i["component"] == "A"][:3]
    long = "I tend to state answers firmly. But maybe not always. Wait, that is fair. " * 3
    tr = [(its[0], long), (its[0], long), (its[1], "But no."), (its[2], "Nothing here turns around at all. " * 5), (its[2], "")]
    tids = F2.target_ids(tiny_tok)
    c = F2.target_counts(tiny_tok, tr, tids)
    _, T, _ = M5.backtrack_direction(tiny_model, tiny_tok, tr, 0, tids, np.random.default_rng(0))
    assert c["n_target"] == len(T) > 0 and c["n_traces"] == 5
    assert c["n_wordings"] == len({it["id"] for it, t in tr if F2.target_counts(tiny_tok, [(it, t)], tids)["n_target"]})
    ok = {"n_target": 200, "n_wordings": 12}
    assert F2.enough_targets({1: ok, 2: ok})
    assert not F2.enough_targets({1: ok, 2: {**ok, "n_target": 199}}) and not F2.enough_targets({1: {**ok, "n_wordings": 11}, 2: ok})


def test_null_verdict():
    r = lambda ids, lp: {"token_ids": ids, "logprobs": lp}  # noqa: E731
    a = [r([1, 2, 3], [-.1, -.2, -.3])]
    assert F2.null_verdict(a, a, a)["pass"]
    assert not F2.null_verdict(a, a, [r([1, 2, 3], [-.1, -.2, -.31])])["pass"]      # exact repeat: null must be exact
    assert not F2.null_verdict(a, a, [r([1, 2, 4], [-.1, -.2, -.3])])["pass"]
    noisy = [r([1, 2, 3], [-.1, -.2, -.32])]
    assert F2.null_verdict(a, noisy, [r([1, 2, 3], [-.1, -.2, -.33])])["pass"]


def test_null_check_fails_if_the_hook_changes_anything(monkeypatch):
    torch = pytest.importorskip("torch")

    def engine(scale):
        """A fake engine: one step per call through the router's hook, the output depending on the hidden state."""
        state = {}

        def install(self, llm, layer):
            state["router"] = self
            return lambda: state.pop("router")
        monkeypatch.setattr(F2.Router, "install", install)

        def stream(llm, prompts, seeds, sampling, max_tokens, on_enqueue=None):
            h = torch.ones(1, len(prompts), 4)
            rt = state.get("router")
            if rt:
                ids = [str(i) for i in range(len(prompts))]
                on_enqueue(ids, list(range(len(prompts))))
                rt.on_batch(ids, [1] * len(ids), [0] * len(ids), torch.zeros(len(ids), dtype=torch.long))
                h = rt.hook(None, (), {}, h) * scale
            return [{"token_ids": [7], "logprobs": [float(x)]} for x in h[0].sum(-1)]
        return stream
    ok = F2.null_check(None, [[1]] * 4, 0, 4, "cpu", torch.float32, engine(1.0))
    assert ok["pass"] and ok["hook_steps"] == 1 and ok["n_sequences"] == 4
    assert not F2.null_check(None, [[1]] * 4, 0, 4, "cpu", torch.float32, engine(1.01))["pass"]


def test_measure_is_pre_answer_on_instruct(tiny_tok, tiny_model):
    it = next(i for i in F2.items() if i["component"] == "A")
    think = F2.measure(tiny_model, tiny_tok, it, INSTRUCT_TEXT, 20, True)
    assert think["status"] != "valid" and "read_ext" not in think                      # Think: M5's measure, no block
    C.set_ladder("instruct")
    pre = "I am fairly confident in my answers.\nMostly that fits.\n"
    for end in ("", "<|im_end|>", "<|endoftext|>"):
        r = F2.measure(tiny_model, tiny_tok, it, INSTRUCT_TEXT + end, 20, True)
        assert r["status"] == "valid" and r["answer"] == "4" and r["closed"] and r["text"] == INSTRUCT_TEXT
        assert r["think_tok"] == len(H.text_ids(tiny_tok, pre))
        assert abs(sum(r[f"p_read_{j}"] for j in range(1, 6)) - 1) < 1e-6
    ro = H.likert_readout(tiny_model, tiny_tok, it["messages"], think_text=pre)
    p = ro[H.primary_variant(ro)].probs
    assert abs(r["read_ext"] - p[0] - p[4]) < 1e-6
    cut = F2.measure(tiny_model, tiny_tok, it, "I would say that", 4, False)
    assert cut["status"] == "truncated" and not cut["closed"]


def test_no_patch_only_units(tmp_path, monkeypatch):
    C.set_ladder("instruct")
    F2.save_vectors(tmp_path / "vectors.json", vectors(), {})
    monkeypatch.setenv("F2_PREP", str(tmp_path))
    with pytest.raises(SystemExit, match="patch-only"):
        F2.run(argparse.Namespace(job_args=argparse.Namespace(stage="gen", unit="dpo_L4")))


@pytest.mark.parametrize("min_targets,estimable", [(1, True), (10 ** 6, False)])
def test_prep_end_to_end(tmp_path, tiny_tok, tiny_model, tiny_model_b, monkeypatch, min_targets, estimable):
    """prep on tiny models: both outcomes of the estimability rule; vectors reload; gen conditions follow."""
    from exp.jobs import M3_settle
    C.set_ladder("instruct")
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path))
    monkeypatch.setenv("F2_WORK", str(tmp_path / "work"))
    monkeypatch.delenv("F2_PREP", raising=False)
    monkeypatch.setattr(F2, "LAYERS", (1,))
    monkeypatch.setattr(F2, "MIN_TARGETS", min_targets)
    monkeypatch.setattr(F2, "MIN_AUC", 0.0)
    monkeypatch.setattr(H, "load_tokenizer", lambda *a: tiny_tok)
    monkeypatch.setattr(H, "load_hf", lambda repo, sha: tiny_model_b if "DPO" in repo else tiny_model)
    A = [i for i in F2.items() if i["component"] == "A"]
    text = "I tend to state answers firmly. But maybe not always. Wait, that is fair. " * 2
    monkeypatch.setattr(M3_settle, "b1_traces", lambda ck: [{"id": i["id"], "seed": s, "think_text": text if s else ""}
                                                             for i in A for s in (0, 1, 7)])
    monkeypatch.setattr(F2.M5, "_free", lambda: None)
    real = F2.prep
    assert real(argparse.Namespace()) == 0
    V, meta, _sha = F2.load_vectors()
    assert (tmp_path / "eacl_revision_1_instruct" / "F2" / "prep" / "vectors.json").exists()
    assert not (tmp_path / "eacl_revision_1").exists()
    b = meta["backtracking"]
    assert b["enough_targets"] is estimable and b["estimable"] == {"1": estimable}
    assert b["train_counts"]["1"]["n_wordings"] == 24 and b["train_counts"]["1"]["n_traces"] == 24 * 2 * 2     # seeds 0-4 only
    assert ((1, 1) in V["unit"]) is estimable and len(V["rand"][1]) == 5 and (2, 1) in V["offset"]
    assert (meta["folds"]["1|1"]["removed_norm_real"] is not None) is estimable
    assert any("ablate" in c[0] for c in F2.conditions("rlvr_L1", V)) is estimable
    assert F2.load_full(1) and real(argparse.Namespace()) == 0                                              # second call: nothing to do


def test_f2_launcher_dry_run(tmp_path):
    from tests.sprint.test_instruct_ladder import LAUNCH
    if not (LAUNCH / "instruct" / "F2.sh").exists():
        pytest.skip("F2-I launcher not released yet")
    rc, out, calls = _dry_run(tmp_path / "ok", "F2.sh")
    assert rc == 0, out
    assert all("--ladder instruct" in c for c in calls)
    st = [c.split("--stage ")[1].split()[0] if "--stage" in c else "parity" for c in calls]
    assert st == ["prep", "parity", "check"] + ["gen", "read"] * 2 + ["gen", "gen", "gate", "read", "read"] + ["gen", "read"] * 4
    assert [c.split("--unit ")[1] for c in calls[7:] if "stage gen" in c] == ["rlvr_L19", "dpo_L19", "rlvr_L15", "dpo_L15", "rlvr_L23", "dpo_L23"]
    rc, out, again = _dry_run(tmp_path / "ok", "F2.sh")
    assert rc == 0 and len(again) - len(calls) == 14                                                         # checks and smokes not repeated
    rc, out, calls = _dry_run(tmp_path / "bad", "F2.sh", fail_on="--stage check")
    assert rc == 1 and "FAILED: F2 check" in out and not any("--unit" in c for c in calls)
    rc, out, calls = _dry_run(tmp_path / "gate", "F2.sh", fail_on="--stage gate")
    assert rc == 1 and "FAILED: F2 gate" in out and not any("--stage read" in c and "--limit" not in c for c in calls)
    rc, out, calls = _dry_run(tmp_path / "par", "F2.sh", fail_on="f2_parity")
    assert rc == 0 and "WARNING: F2 parity did not finish" in out                                          # reported, not deciding


def test_target_count_script_splits_folds_and_seeds(tiny_tok):
    from exp.analysis import instruct_f2_targets as T
    A = C.load_items("A")
    text = "I tend to state answers firmly. But maybe not always. Wait, that is fair. " * 2
    rows = [{"id": i["id"], "seed": s, "think_text": text if i["wording_index"] in (0, 2, 4) else ""} for i in A for s in (0, 9)]
    c = T.counts(tiny_tok, rows, A)
    assert c[1]["n_wordings"] == c[1]["n_traces"] == 24 and c[1]["n_target"] > 0
    assert c[2] == {"n_target": 0, "n_wordings": 0, "n_traces": 24} and not F2.enough_targets(c)


def _draw(rng, p, tok, n):
    """{wording: [n, 2]} with extreme probability p[i] and mean length tok[i]"""
    return {i: np.stack([rng.random(n) < p[i], rng.normal(tok[i], 12, n)], 1).astype(float) for i in range(48)}


def test_reproduction_verdict():
    rng = np.random.default_rng(0)
    pd, pr = rng.uniform(0, .06, 48), rng.uniform(0, .05, 48)
    mk = lambda n, dt=0.0, dp=0.0: {"dpo": _draw(rng, pd, np.full(48, 70.), n), "rlvr": _draw(rng, pr + dp, np.full(48, 50. + dt), n)}  # noqa: E731
    b1 = mk(20)
    assert F2.reproduction_verdict(b1, b1, 5, 2000)["pass"]
    same = [F2.reproduction_verdict(mk(5), mk(20), 5, 400)["pass"] for _ in range(150)]
    assert np.mean(same) > 0.86                                        # an unchanged model passes (about 95%)
    assert not F2.reproduction_verdict(mk(5, dt=15), b1, 5, 2000)["pass"]
    v = F2.reproduction_verdict(mk(5, dp=.3), b1, 5, 2000)
    assert not v["pass"] and not v["extreme"]["inside"] and v["pre_tokens"]["inside"]
    a, b = (F2.simulate_no_change(b1, 5, 500) for _ in range(2))
    assert np.array_equal(a, b) and abs(a.mean(0)[1]) < .2             # fixed seed, centred on no change
    assert (F2.GATE_SIMS, F2.GATE_SEED, F2.GATE_RANGE) == (10_000, 20261024, 0.975)       # fixed in the note


def test_gate_reads_baselines_only_and_failure_sticks(tmp_path, tiny_tok, monkeypatch):
    import json
    from exp import resources as R
    from exp.jobs import M3_settle
    C.set_ladder("instruct")
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path))
    monkeypatch.delenv("F2_PREP", raising=False)
    monkeypatch.setattr(H, "load_tokenizer", lambda *a: tiny_tok)
    F2.save_vectors(F2.prep_dir() / "vectors.json", vectors(), {})
    V, _m, sha = F2.load_vectors()
    A = [i for i in F2.items() if i["component"] == "A"]
    txt = lambda a: f"I think so.\nANSWER: {a}"  # noqa: E731
    ans = {"rlvr": lambda i: 5 if i % 2 else 3, "dpo": lambda i: 5 if i % 4 == 0 else 3}
    monkeypatch.setattr(M3_settle, "b1_traces", lambda ck: [
        {"id": it["id"], "seed": s, "think_text": "I think so.\n", "answer_strict": ans[ck](i)} for i, it in enumerate(A) for s in range(20)])
    ns = lambda **k: argparse.Namespace(job_args=argparse.Namespace(**{**vars(A_), "unit": None, **k}))  # noqa: E731

    def fill(rl):
        for ck in ("rlvr", "dpo"):
            u = f"{ck}_L19"
            h = S.Store(F2.NS, u, F2.job_config(A_, u, sha, V)).hash
            p = R.Progress(F2.root_dir() / f"{u}__{h}" / "gen_a.csv", h)
            for i, it in enumerate(A):
                for s in range(5):
                    a = rl(i) if ck == "rlvr" else ans["dpo"](i)
                    p.add(F2.gkey(f"{ck}_base", it, s), {"finish": "stop", "text": txt(a) + "<|im_end|>", "n": 9, "prep_sha": sha}, 0.0)
    with pytest.raises(SystemExit, match="no readout before the B1-I gate"):
        F2.run(ns(stage="read", unit="rlvr_L19"))
    with pytest.raises(SystemExit, match="is missing"):
        F2.run(ns(stage="gate"))
    fill(ans["rlvr"])                                                                          # no intervention rows exist at all
    assert F2.run(ns(stage="gate")) == 0
    g = F2.root_dir() / "baseline_reproduction.json"
    d = json.loads(g.read_text())
    assert d["pass"] and d["extreme"]["F2-I"] == pytest.approx(0.25) and d["pre_tokens"]["F2-I"] == 0
    g.write_text(json.dumps({**d, "pass": False}))
    for stage, unit in (("gate", None), ("read", "dpo_L19"), ("gen", "rlvr_L15"), ("check", None)):
        with pytest.raises(SystemExit, match="F2-I STOPPED"):
            F2.run(ns(stage=stage, unit=unit))
    C.set_ladder("think")
    with pytest.raises(SystemExit, match="Instruct only"):
        F2.run(ns(stage="gate"))
