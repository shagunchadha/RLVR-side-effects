"""F2 generation-path check (registration amendment 18, F2 "Generation", and its note of Dec 1): may the vLLM in-process
hook path replace HF generate with hooks?

    python -m exp.revision.f2_parity [--ckpt rlvr] [--layer 19] [--n 20] [--think-tokens 512]

Engine: exactly F2's production configuration: vLLM in-process (VLLM_ENABLE_V1_MULTIPROCESSING=0), enforce_eager,
compilation_config 0 (no torch.compile, no CUDA graphs, so Python hooks run), prefix caching off, bf16.
Inputs: 20 A prompts (wording_index 1, 3, 5 first, then 0, 2, 4), each followed by the first --think-tokens tokens of a
stored B1 RLVR main-arm think trace (teacher forcing). Interventions at --layer, on every position:
  none    no hook;
  steer   h + v, v a fixed random vector (seed 20261024) whose norm is the median residual norm at the layer;
  ablate  h - (h.u)u, u a fixed random unit vector;
  patch   prompt positions (position < prompt length) replaced by a fixed array (the model's own HF residuals at the
          layer for that prompt + Gaussian noise of 0.5 x their RMS), as F2 patching replaces DPO's prompt residuals.
Hooks must fire: counting hooks on every decoder layer (calls per layer per step; one final-norm call = one step) in
both engines; every layer is called once per step and the intervention hook once per step; a 20x steering vector
must move the logits by > 1.0 in both engines. Any failure stops the check.
Tolerance rule (written before running): baseline gap B = max |logit_vLLM - logit_HF| with no intervention; for each
intervention k the effect E_k = logits(k) - logits(none) within each engine; pass for k iff max |E_k,vLLM - E_k,HF| <=
B. The registered absolute rule (max |logit_vLLM - logit_HF| <= 0.05 under every intervention) is reported too.
Logits: lm_head(final norm) at every position from the captured final-norm hidden states, HF's lm_head weights, bf16
matmul, compared in fp32. Then throughput is re-timed in the production configuration (128 sampled generations up
to 2,048 tokens, without and with a steering hook).
Writes $RESULTS_DIR/eacl_revision_1/F2/parity.json.
"""
import argparse
import json
import os
import time
from pathlib import Path

from .. import config as C
from .. import harness as H

THRESH = 0.05
PRODUCTION_ENGINE = {**H.ENGINES["fast_nopc"], "enforce_eager": True, "compilation_config": 0}


def find_layers(model):
    """The decoder-layer ModuleList of an HF or vLLM (Transformers backend) model."""
    import torch
    best = None
    for _n, m in model.named_modules():
        if isinstance(m, torch.nn.ModuleList) and len(m) and type(m[0]).__name__.endswith("DecoderLayer"):
            best = m
    if best is None:
        raise RuntimeError("no decoder-layer ModuleList found")
    return best


def find_norm(model, layers):
    """The final norm module: the norm that is a sibling of the decoder layers."""
    for _n, m in model.named_modules():
        if hasattr(m, "layers") and m.layers is layers and hasattr(m, "norm"):
            return m.norm
    raise RuntimeError("no final norm found")


def hook_fn(kind, vec=None, unit=None, patch=None):
    """A forward hook (with kwargs) implementing one intervention on a decoder layer's output."""
    import torch

    def f(_m, _args, kwargs, out):
        h = out[0] if isinstance(out, tuple) else out
        if kind == "steer":
            h2 = h + vec.to(h.device, h.dtype)
        elif kind == "ablate":
            u = unit.to(h.device, torch.float32)
            hf = h.float()
            h2 = (hf - (hf @ u)[..., None] * u).to(h.dtype)
        elif kind == "patch":
            pos = kwargs.get("position_ids")
            if pos is None:
                pos = kwargs.get("positions")
            pos = pos.reshape(-1)[-h.shape[-2]:].to(h.device)
            sel = pos < patch.shape[0]
            if not bool(sel.any()):
                return out
            h2 = h.clone()
            flat = h2.reshape(-1, h2.shape[-1])
            flat[sel] = patch.to(h.device, h.dtype)[pos[sel]]
            h2 = flat.reshape(h.shape)
        else:
            return out
        return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2
    return f


def counting(layers, norm, counts):
    """Counting hooks: calls per decoder layer, and steps (one final-norm call = one forward step)."""
    hs = [m.register_forward_hook(lambda _m, _i, _o, li=li: counts.__setitem__(li, counts.get(li, 0) + 1))
          for li, m in enumerate(layers)]
    hs.append(norm.register_forward_hook(lambda _m, _i, _o: counts.__setitem__("steps", counts.get("steps", 0) + 1)))
    return hs


def counted(f, counts):
    def g(m, args, kwargs, out):
        counts["intervention"] = counts.get("intervention", 0) + 1
        return f(m, args, kwargs, out)
    return g


def hooks_fired(counts, n_layers, kind):
    steps = counts.get("steps", 0)
    return steps >= 1 and all(counts.get(li, 0) == steps for li in range(n_layers)) and \
        (kind == "none" or counts.get("intervention", 0) == steps)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="rlvr")
    p.add_argument("--layer", type=int, default=19)
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--think-tokens", type=int, default=512)
    p.add_argument("--gpu-mem", type=float, default=0.45)
    a = p.parse_args(argv)
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    import torch
    from ..jobs.M3_settle import b1_traces
    repo, sha = C.ckpt(a.ckpt)
    tok = H.load_tokenizer(repo, sha)
    A = C.load_items("A")
    order = sorted(A, key=lambda it: (it["wording_index"] % 2 == 0, it["wording_index"], it["id"]))[: a.n]
    trace = {}
    for r in b1_traces("rlvr"):
        trace.setdefault(r["id"], r["think_text"])
    seqs = []
    for it in order:
        pids = H.prompt_ids(tok, it["messages"])
        seqs.append((it["id"], pids, pids + H.text_ids(tok, trace[it["id"]])[: a.think_tokens]))

    # ------------------------------------------------------------------ HF reference
    hf = H.load_hf(repo, sha)
    hl = find_layers(hf)
    hn = find_norm(hf, hl)
    nl = len(hl)
    g = torch.Generator().manual_seed(20261024)
    d = hf.config.hidden_size

    def hf_final(ids, kind, **kw):
        cap, counts = {}, {}
        hs = [hn.register_forward_hook(lambda _m, _i, o: cap.__setitem__("h", o.detach()))] + counting(hl, hn, counts)
        if kind != "none":
            hs.append(hl[a.layer].register_forward_hook(counted(hook_fn(kind, **kw), counts), with_kwargs=True))
        try:
            with torch.no_grad():
                hf(input_ids=torch.tensor([ids], device=hf.device), use_cache=False)
        finally:
            for h in hs:
                h.remove()
        if not hooks_fired(counts, nl, kind):
            raise SystemExit(f"F2 parity: hooks did not all fire (HF, {kind}): {counts}")
        return cap["h"][0].float().cpu()

    with torch.no_grad():
        o = hf(input_ids=torch.tensor([seqs[0][2]], device=hf.device), output_hidden_states=True, use_cache=False)
    med = float(o.hidden_states[a.layer + 1][0].float().norm(dim=-1).median())
    vec = torch.randn(d, generator=g)
    vec = vec / vec.norm() * med
    unit = torch.randn(d, generator=g)
    unit = unit / unit.norm()
    patches = {}
    for iid, pids, _ids in seqs:
        with torch.no_grad():
            r = hf(input_ids=torch.tensor([pids], device=hf.device), output_hidden_states=True, use_cache=False)
        res = r.hidden_states[a.layer + 1][0].float().cpu()
        patches[iid] = res + torch.randn(res.shape, generator=g) * 0.5 * float(res.pow(2).mean().sqrt())
    kinds = {"none": ("none", {}), "steer": ("steer", {"vec": vec}), "ablate": ("ablate", {"unit": unit}),
             "big": ("steer", {"vec": 20 * vec})}

    def spec(k, iid):
        return ("patch", {"patch": patches[iid]}) if k == "patch" else kinds[k]

    KINDS = ("none", "steer", "ablate", "patch")
    i0 = seqs[0][0]
    ref = {k: {iid: hf_final(ids, spec(k, iid)[0], **spec(k, iid)[1]) for iid, _p, ids in seqs} for k in KINDS}
    ref["big"] = {i0: hf_final(seqs[0][2], "steer", **kinds["big"][1])}
    W = hf.lm_head.weight.detach().to(torch.bfloat16).cpu()
    del hf, o, r
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------ vLLM, production configuration
    from vllm import SamplingParams
    llm = H.load_vllm(repo, sha, max_model_len=4096, gpu_memory_utilization=a.gpu_mem, engine=PRODUCTION_ENGINE)
    store = {}

    def setup(model):
        vl_ = find_layers(model)
        store["layers"], store["norm"] = vl_, find_norm(model, vl_)
        return type(model).__name__, type(vl_[0]).__name__, len(vl_)
    info = llm.apply_model(setup)
    sp = SamplingParams(max_tokens=1, temperature=0.0)

    def vllm_final(ids, kind, **kw):
        def run(_model):
            cap, counts = [], {}
            hs = [store["norm"].register_forward_hook(lambda _m, _i, o: cap.append(o.detach().clone()))]
            hs += counting(store["layers"], store["norm"], counts)
            if kind != "none":
                hs.append(store["layers"][a.layer].register_forward_hook(counted(hook_fn(kind, **kw), counts),
                                                                         with_kwargs=True))
            store["cap"], store["hs"], store["counts"] = cap, hs, counts
        llm.apply_model(run)
        try:
            llm.generate([{"prompt_token_ids": ids}], sp, use_tqdm=False)
        finally:
            for h in store["hs"]:
                h.remove()
        if not hooks_fired(store["counts"], len(store["layers"]), kind):
            raise SystemExit(f"F2 parity: hooks did not all fire (vLLM, {kind}): {store['counts']}")
        return torch.cat([c.reshape(-1, c.shape[-1]) for c in store["cap"]])[: len(ids)].float().cpu()

    def logits(h):
        return (h.to(torch.bfloat16) @ W.T).float()

    vl = {k: {iid: vllm_final(ids, spec(k, iid)[0], **spec(k, iid)[1]) for iid, _p, ids in seqs} for k in KINDS}
    vl["big"] = {i0: vllm_final(seqs[0][2], "steer", **kinds["big"][1])}
    out = {"ckpt": a.ckpt, "layer": a.layer, "n": len(seqs), "think_tokens": a.think_tokens,
           "engine": {k: v for k, v in PRODUCTION_ENGINE.items()}, "vllm_model": info,
           "rule": "pass iff every intervention effect agrees within the no-intervention baseline gap B (amendment 18 "
                   "note, Dec 1); the registered absolute rule (<= 0.05) is reported", "per_kind": {}}
    big = {"HF": float((logits(ref["big"][i0]) - logits(ref["none"][i0])).abs().max()),
           "vLLM": float((logits(vl["big"][i0]) - logits(vl["none"][i0])).abs().max())}
    out["large_steer_max_dlogit"] = big
    if min(big.values()) <= 1.0:
        raise SystemExit(f"F2 parity: a 20x steering vector did not move the logits by > 1.0: {big}")
    B = max(float((logits(vl["none"][i]) - logits(ref["none"][i])).abs().max()) for i, _p, _s in seqs)
    out["baseline_gap"] = B
    print(f"baseline gap B = {B:.4f}; 20x steering moves the logits by {big}")
    for k in ("steer", "ablate", "patch"):
        eff = absd = 0.0
        for iid, _p, _ids in seqs:
            lv0, lr0, lv, lr = logits(vl["none"][iid]), logits(ref["none"][iid]), logits(vl[k][iid]), logits(ref[k][iid])
            eff = max(eff, float(((lv - lv0) - (lr - lr0)).abs().max()))
            absd = max(absd, float((lv - lr).abs().max()))
        out["per_kind"][k] = {"max_effect_diff": eff, "pass": eff <= B, "max_abs_dlogit": absd,
                              "registered_abs_rule_pass": absd <= THRESH}
        print(f"{k:7s} effect diff {eff:.4f} vs B {B:.4f}: {'PASS' if eff <= B else 'FAIL'}; "
              f"absolute {absd:.4f} (<= {THRESH}: {'yes' if absd <= THRESH else 'no'})")
    out["pass"] = all(v["pass"] for v in out["per_kind"].values())
    out["registered_abs_rule_pass"] = all(v["registered_abs_rule_pass"] for v in out["per_kind"].values())

    # ------------------------------------------------------------------ re-time in the production configuration
    prompts = ([{"prompt_token_ids": s[1]} for s in seqs] * 7)[:128]
    spg = [SamplingParams(temperature=0.6, top_p=0.95, max_tokens=2048, seed=i) for i in range(len(prompts))]
    timing = {}
    for k in ("none", "steer"):
        def run(_model, k=k):
            store["hs"] = [] if k == "none" else [store["layers"][a.layer].register_forward_hook(
                hook_fn("steer", vec=vec), with_kwargs=True)]
        llm.apply_model(run)
        t0 = time.time()
        outs = llm.generate(prompts, spg, use_tqdm=False)
        dt = time.time() - t0
        for h in store["hs"]:
            h.remove()
        ntok = sum(len(x.outputs[0].token_ids) for x in outs)
        timing[k] = {"tokens": ntok, "seconds": round(dt, 1), "tok_per_s": round(ntok / dt, 1)}
        print(f"timing {k}: {ntok} tokens in {dt:.0f}s = {ntok / dt:.0f} tok/s")
    out["timing_eager"] = timing
    dst = Path(os.environ.get("RESULTS_DIR", "sprint_out")) / "eacl_revision_1/F2/parity.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=1))
    print("F2 PARITY", "PASSED" if out["pass"] else "FAILED",
          "| registered absolute rule", "passed" if out["registered_abs_rule_pass"] else "FAILED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
