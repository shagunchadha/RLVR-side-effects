"""exp.revision.f2_parity: the kwargs hooks equal the sprint M5 hooks on an HF Olmo 3 model, and patch reads positions."""
import pytest

from exp.revision import f2_parity as F


def _final(model, ids, hook=None, layer=0):
    import torch
    cap = {}
    layers = F.find_layers(model)
    h1 = F.find_norm(model, layers).register_forward_hook(lambda _m, _i, o: cap.__setitem__("h", o))
    h2 = layers[layer].register_forward_hook(hook, with_kwargs=True) if hook else None
    with torch.no_grad():
        model(input_ids=torch.tensor([ids]), use_cache=False)
    h1.remove()
    h2 and h2.remove()
    return cap["h"][0]


def test_hooks_match_m5_and_patch_uses_positions(tiny_model):
    torch = pytest.importorskip("torch")
    from exp.jobs.M5_causal import Intervene
    ids = list(range(5, 17))
    d = tiny_model.config.hidden_size
    g = torch.Generator().manual_seed(0)
    vec, unit = torch.randn(d, generator=g), torch.randn(d, generator=g)
    unit = unit / unit.norm()
    for kind, kw, m5 in (("steer", {"vec": vec}, lambda iv: iv.steer(0, vec.numpy())),
                         ("ablate", {"unit": unit}, lambda iv: iv.ablate(0, unit.numpy()))):
        iv = Intervene(tiny_model)
        m5(iv)
        ref = _final(tiny_model, ids)
        iv.clear()
        got = _final(tiny_model, ids, F.hook_fn(kind, **kw))
        assert torch.allclose(ref, got, atol=1e-5), kind
    base = _final(tiny_model, ids)
    patch = torch.zeros(4, d)                                   # replace the first 4 positions only
    got = _final(tiny_model, ids, F.hook_fn("patch", patch=patch))
    assert not torch.allclose(base[:4], got[:4])
    # positions >= 4 still change (they attend to the patched positions) but a patch longer than the input is harmless
    _final(tiny_model, ids, F.hook_fn("patch", patch=torch.zeros(len(ids) + 5, d)))


def test_hook_counters(tiny_model):
    torch = pytest.importorskip("torch")
    layers = F.find_layers(tiny_model)
    counts = {}
    hs = F.counting(layers, F.find_norm(tiny_model, layers), counts)
    d = tiny_model.config.hidden_size
    hs.append(layers[1].register_forward_hook(F.counted(F.hook_fn("steer", vec=torch.ones(d)), counts), with_kwargs=True))
    with torch.no_grad():
        tiny_model(input_ids=torch.tensor([[5, 6, 7]]), use_cache=False)
    for h in hs:
        h.remove()
    assert F.hooks_fired(counts, len(layers), "steer")
    assert not F.hooks_fired({"steps": 1, 0: 1}, len(layers), "none")              # layer 1 never ran
    assert not F.hooks_fired({"steps": 1, 0: 1, 1: 1}, len(layers), "steer")        # intervention never ran


def test_v2_metrics_and_verdict():
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(1)
    T, V = 50, 300
    lr0 = torch.randn(T, V, generator=g) * 3
    lv0 = lr0 + torch.randn(T, V, generator=g) * 0.01                   # engine noise
    shift = torch.randn(T, V, generator=g)
    lrk, lvk = lr0 + shift, lv0 + shift                                   # identical effect in both engines
    base = F.position_metrics(lr0, lv0)
    eff = F.position_metrics(lr0, lv0, lrk, lvk)
    assert base["gap"].shape == (T,) and float(eff["gap"].max()) < 0.05
    assert F.v2_verdict(base, eff)["logit_pass"]
    bad = F.position_metrics(lr0, lv0, lrk, lvk + torch.randn(T, V, generator=g) * 2)   # vLLM effect differs
    r = F.v2_verdict(base, bad)
    assert not r["logit_pass"] and not r["kl_pass"] and not r["pass"]
    # only the top-20 HF tokens count: a huge gap on a tail token does not move the readout
    lv_tail = lv0.clone()
    tail = lr0.argmin(-1)
    lv_tail[torch.arange(T), tail] += 50
    assert float(F.position_metrics(lr0, lv_tail)["gap"].max()) < 0.05
