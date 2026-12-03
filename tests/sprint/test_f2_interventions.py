"""exp.jobs.F2_interventions: design counts, cross-fitting, random directions and the per-request routed hook (CPU)."""
import argparse
import types

import numpy as np
import pytest

from exp.jobs import F2_interventions as F2

D = 8


def vectors(d=D, seed=0):
    r = np.random.default_rng(seed)
    u = lambda: (lambda v: v / np.linalg.norm(v))(r.standard_normal(d)).astype(np.float32)  # noqa: E731
    return {"offset": {(f, li): r.standard_normal(d).astype(np.float32) * 3 for f in (1, 2) for li in F2.LAYERS},
            "unit": {(f, li): u() for f in (1, 2) for li in F2.LAYERS},
            "rand": {li: [u() for _ in range(F2.N_RAND)] for li in F2.LAYERS}}


def test_design_counts():
    assert sum(len(F2.conditions(u)) for u in F2.UNITS) == 86
    its = F2.items()
    assert len(its) == 98 and len({i["id"] for i in its}) == 98
    assert sum(i["component"] == "A" for i in its) == 48
    for it in its:                                      # no A wording is ever evaluated by vectors fitted on it
        if it["component"] == "A":
            assert it["wording_index"] not in F2.train_wordings(F2.fold_of(it))
        else:
            assert F2.fold_of(it) == 1
    names = [c[0] for u in F2.UNITS for c in F2.conditions(u)]
    assert names.count("rlvr_base") == names.count("dpo_base") == 1


def test_resolve_norms_and_signs():
    V = vectors()
    for f in (1, 2):
        off = V["offset"][(f, 19)]
        k, v = F2.resolve(("x", "steer", -1.0, None), f, 19, V)
        assert k == "steer" and np.allclose(v, -off)
        _, r = F2.resolve(("x", "steer", 2.0, 3), f, 19, V)
        assert np.isclose(np.linalg.norm(r), 2 * np.linalg.norm(off), rtol=1e-5)
        assert np.allclose(r / np.linalg.norm(r), V["rand"][19][3], atol=1e-6)
        assert np.allclose(F2.resolve(("x", "ablate", 0.0, 2), f, 19, V)[1], V["rand"][19][2])


def test_random_directions_follow_the_covariance():
    torch = pytest.importorskip("torch")
    cov = torch.diag(torch.tensor([100.0, 1.0, 1e-4, 1e-4], dtype=torch.float64))
    x = np.stack(F2.random_directions(cov, 19, n=200))
    assert np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-5)
    assert (x[:, 0] ** 2).mean() > 0.8 and (x[:, 2:] ** 2).mean() < 1e-3
    g = np.random.default_rng(20261024 + 19).standard_normal((200, 4)) * np.sqrt([100, 1, 1e-4, 1e-4])
    assert np.allclose(x, g / np.linalg.norm(g, axis=1, keepdims=True), atol=1e-5)
    assert np.allclose(np.stack(F2.random_directions(cov, 19, n=200)), x)      # reproducible


def test_vectors_round_trip(tmp_path):
    V = vectors()
    F2.save_vectors(tmp_path / "vectors.json", V, {"a": 1})
    W, meta, sha = F2.load_vectors(tmp_path / "vectors.json")
    assert meta == {"a": 1} and len(sha) == 16
    assert all(np.array_equal(V["offset"][k], W["offset"][k]) and np.array_equal(V["unit"][k], W["unit"][k]) for k in V["unit"])
    assert all(np.array_equal(a, b) for li in F2.LAYERS for a, b in zip(V["rand"][li], W["rand"][li]))


def test_router_matches_single_hook_per_request():
    """One mixed flat batch (decodes and prefill chunks of several kinds) = the cleared hook applied to each request."""
    torch = pytest.importorskip("torch")
    from exp.revision.f2_parity import hook_fn
    V = vectors()
    A = [i for i in F2.items() if i["component"] == "A"]
    its = [next(i for i in A if F2.fold_of(i) == f) for f in (1, 2)]
    full = {i["id"]: {19: np.random.default_rng(n).standard_normal((6, D)).astype(np.float16)} for n, i in enumerate(its)}
    conds = [("base", "none", 0.0, None), ("s", "steer", 1.0, None), ("sr", "steer", 2.0, 1), ("a", "ablate", 0.0, None),
             ("ar", "ablate", 0.0, 4), ("p", "patch", 0.0, None)]
    for dtype in (torch.float32, torch.bfloat16):
        rt, specs = F2.build_router(conds, its, 19, V, full, "cpu", dtype)
        reqs = [(c, it) for it in its for c in conds]
        ids = [f"r{i}" for i in range(len(reqs))]
        for i, (c, it) in zip(ids, reqs):
            rt.assign(i, specs[(c[0], it["id"])])
        rng = np.random.default_rng(1)
        done = {i: 0 for i in ids}
        for step in range(6):
            order = list(rng.permutation(ids))[: 12 if step < 2 else 9]
            cnt = [int(rng.integers(2, 5)) if done[i] < 9 else 1 for i in order]          # chunked prompt, then decode
            comp = [done[i] for i in order]
            n = sum(cnt)
            pos = torch.as_tensor(np.concatenate([np.arange(c0, c0 + k) for c0, k in zip(comp, cnt)]))
            h = torch.randn(n + 3, D).to(dtype)                                            # 3 padding tokens
            rt.on_batch(order, cnt, comp, torch.cat([pos, torch.zeros(3, dtype=pos.dtype)]))
            out = rt.hook(None, (), {}, (h[None], "x"))
            assert out[1] == "x"
            out = out[0][0]
            assert torch.equal(out[n:], h[n:])
            s = 0
            for i, k, c0 in zip(order, cnt, comp):
                c, it = reqs[ids.index(i)]
                kind, v = F2.resolve(c, F2.fold_of(it), 19, V)
                seg = h[s:s + k]
                if kind == "none":
                    exp = seg
                elif kind == "patch":
                    exp = hook_fn("patch", patch=torch.as_tensor(full[it["id"]][19].astype(np.float32)))(
                        None, (), {"position_ids": torch.arange(c0, c0 + k)}, seg)
                else:
                    exp = hook_fn(kind, **{"vec" if kind == "steer" else "unit": torch.as_tensor(v)})(None, (), {}, seg)
                assert torch.allclose(out[s:s + k].float(), exp.float(), atol=1e-6), (c[0], step)
                s += k
                done[i] += k
        for i in ids:                                                                      # finish every prompt
            if done[i] < 6:
                rt.on_batch([i], [6 - done[i]], [done[i]], torch.arange(done[i], 6))
                rt.hook(None, (), {}, torch.zeros(6 - done[i], D, dtype=dtype))
        rt.verify()


def test_router_fails_loudly():
    torch = pytest.importorskip("torch")
    V = vectors()
    it = next(i for i in F2.items() if i["component"] == "A")
    rt, specs = F2.build_router([("p", "patch", 0.0, None)], [it], 19, V, {it["id"]: {19: np.zeros((4, D), np.float16)}},
                                "cpu", torch.float32)
    with pytest.raises(KeyError):
        rt.on_batch(["unknown"], [1], [0])
    rt.assign("a", specs[("p", it["id"])])
    with pytest.raises(SystemExit):
        rt.assign("a", specs[("p", it["id"])])
    with pytest.raises(SystemExit):
        rt.on_batch(["a"], [2], [0], torch.tensor([5, 6]))                                 # positions disagree
    rt.cur, rt.patched = None, {}
    rt.on_batch(["a"], [2], [0], torch.tensor([0, 1]))
    with pytest.raises(SystemExit):
        rt.on_batch(["a"], [2], [2])                                                       # hook did not fire
    rt.hook(None, (), {}, torch.zeros(2, D))
    with pytest.raises(SystemExit):
        rt.verify()                                                                        # prompt half patched


def test_check_verdict():
    s = {k: np.full(10, 0.01) for k in ("none", "steer", "ablate", "patch")}
    n = {"none": s["none"], "steer": np.full(10, 1.0), "ablate": np.full(10, 0.1), "patch": np.full(10, 0.01)}
    assert F2.check_verdict(s, n)["pass"]
    assert not F2.check_verdict({**s, "patch": np.full(10, 0.05)}, n)["pass"]
    assert not F2.check_verdict(s, {**n, "ablate": np.full(10, 0.01)})["pass"]


class Tok:
    eos_token_id = 0

    def decode(self, ids, skip_special_tokens=False):
        return " ".join(map(str, ids))


def test_final_stitches_continuations():
    t = Tok()
    assert F2.final(t, {"finish": "stop", "text": "x", "n": 3}, None) == ("x", 3, True, False)
    assert F2.final(t, {"finish": "length", "ids": [1, 2]}, {"finish": "stop", "ids": [3, 0]}) == ("1 2 3 0", 4, True, True)
    assert F2.final(t, {"finish": "length", "ids": [1]}, {"finish": "length", "ids": []}) == ("1", 1, False, True)
    with pytest.raises(SystemExit):
        F2.final(t, {"finish": "length", "ids": [1]}, None)
    assert F2.final(t, {"finish": "length", "ids": [1, 2]}, None, cont=False) == ("1 2", 2, False, True)
    assert F2.final(t, {"finish": "length", "ids": [1]}, {"finish": "length", "ids": [2]}, cont=False) == ("1 2", 2, False, True)


def test_only_alpha2_random_controls_are_not_continued():
    off = {c[0] for u in F2.UNITS for c in F2.conditions(u) if not F2.is_continued(c)}
    assert off == {f"dpo_plus_rand{j}_2.0" for j in range(F2.N_RAND)}


def test_patch_units_are_one_condition_and_use_their_own_residuals(tmp_path, monkeypatch):
    """Sixteenth note: dpo_L4 and dpo_L11 hold only the patching condition; every prompt gets its own layer's residuals."""
    pytest.importorskip("torch")
    assert F2.PATCH_UNITS == ("dpo_L4", "dpo_L11") and not set(F2.PATCH_UNITS) & set(F2.UNITS)
    assert all(F2.conditions(u) == [("dpo_patch", "patch", 0.0, None)] for u in F2.PATCH_UNITS)
    monkeypatch.setenv("F2_WORK", str(tmp_path))
    ids = [i["id"] for i in F2.items()]
    mk = lambda ls: np.array({i: {li: np.full((5, D), li, np.float16) for li in ls} for i in ids}, dtype=object)  # noqa: E731
    np.savez(tmp_path / "full.npz", full=mk(F2.LAYERS))
    np.savez(tmp_path / "full_patch.npz", full=mk(F2.PATCH_LAYERS))
    monkeypatch.setattr(F2.H, "load_tokenizer", lambda *a: Tok())
    monkeypatch.setattr(F2.H, "prompt_ids", lambda tok, m: [7] * 5)
    monkeypatch.setattr(F2.Router, "verify", lambda self: None)
    seen = []
    monkeypatch.setattr(F2.Router, "install", lambda self, llm, layer: seen.append((layer, self)) or (lambda: None))

    def stream(llm, prompts, seeds, sampling, max_tokens, on_done, on_enqueue, on_step):
        on_enqueue([f"q{i}" for i in range(len(prompts))], list(range(len(prompts))))
        for i in range(len(prompts)):
            on_done(i, {"token_ids": [3, 0], "finish_reason": "stop"})
    a = argparse.Namespace(limit=None, seeds=5, cap1=20, cap2=40, gpu_mem=0.9)
    for li in F2.PATCH_LAYERS:
        F2.gen(a, f"dpo_L{li}", tmp_path / str(li), "h", vectors(), "sha", llm=types.SimpleNamespace(), stream=stream)
        layer, r = seen[-1]
        assert layer == li and len(r.spec) == 490 and all(k == "patch" for k, _x in r.spec.values())
        assert r.P.shape == (98 * 5, D) and bool((r.P == li).all())


def test_gen_leaves_alpha2_random_capped(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setattr(F2.H, "load_tokenizer", lambda *a: Tok())
    monkeypatch.setattr(F2.H, "prompt_ids", lambda tok, m: [7] * 5)
    monkeypatch.setattr(F2.Router, "install", lambda self, llm, layer: (lambda: None))
    monkeypatch.setattr(F2.Router, "verify", lambda self: None)
    monkeypatch.setattr(F2, "load_full", lambda layer: {i["id"]: {19: np.zeros((5, D), np.float16)} for i in F2.items()})
    calls = []

    def stream(llm, prompts, seeds, sampling, max_tokens, on_done, on_enqueue, on_step):
        calls.append(len(prompts))
        on_enqueue([f"q{i}" for i in range(len(prompts))], list(range(len(prompts))))
        for i in range(len(prompts)):
            on_done(i, {"token_ids": [1, 2], "finish_reason": "length"})
    a = argparse.Namespace(limit=2, seeds=1, cap1=20, cap2=40, gpu_mem=0.9)
    F2.gen(a, "dpo_L19", tmp_path, "h", vectors(), "sha", llm=types.SimpleNamespace(), stream=stream)
    assert calls == [15 * 6, 10 * 6]


def test_gen_resumes_and_continues(tmp_path, monkeypatch):
    """gen with a fake engine: every request gets its spec before it runs, capped ones are continued from their own
    tokens with the remaining room, and a second call has nothing left to do."""
    pytest.importorskip("torch")
    monkeypatch.setattr(F2.H, "load_tokenizer", lambda *a: Tok())
    monkeypatch.setattr(F2.H, "prompt_ids", lambda tok, m: [7] * 5)
    monkeypatch.setattr(F2.Router, "install", lambda self, llm, layer: (lambda: None))
    monkeypatch.setattr(F2.Router, "verify", lambda self: None)
    calls = []

    def stream(llm, prompts, seeds, sampling, max_tokens, on_done, on_enqueue, on_step):
        calls.append((len(prompts), seeds, max_tokens, prompts))
        on_enqueue([f"q{i}" for i in range(len(prompts))], list(range(len(prompts))))
        for i in range(len(prompts)):
            cap = len(prompts[i]) == 5 and i % 10 == 0
            on_done(i, {"token_ids": [1, 2] if cap else [3, 0], "finish_reason": "length" if cap else "stop"})
    a = argparse.Namespace(limit=2, seeds=2, cap1=20, cap2=40, gpu_mem=0.9)
    args = (a, "rlvr_L19", tmp_path, "h", vectors(), "sha")
    F2.gen(*args, llm=types.SimpleNamespace(), stream=stream)
    n = 15 * 6 * 2
    assert calls[0][0] == n and len(set(zip(calls[0][1], range(n)))) == n
    assert calls[1][0] == n // 10 and all(p == [7] * 5 + [1, 2] for p in calls[1][3])
    assert set(calls[1][2]) == {40 - 7} and min(calls[1][1]) >= F2.SEED_B
    F2.gen(*args, llm=types.SimpleNamespace(), stream=stream)
    assert len(calls) == 2
