"""F2 generation-path check (registration amendment 18, F2, "Generation"): may the vLLM in-process hook path replace
HF generate with hooks? Only if it reproduces HF's hooked logits on 20 teacher-forced A prompts, max |delta logit|
<= 0.05 in bf16, for EVERY intervention type.

    python -m exp.revision.f2_parity [--ckpt rlvr] [--layer 19] [--n 20] [--think-tokens 512]

Inputs: 20 A prompts (wording_index 1, 3, 5 first, then 0, 2, 4), each followed by the first --think-tokens tokens of a
stored B1 RLVR main-arm think trace (teacher forcing). Interventions at --layer, applied on every position:
  none    no hook;
  steer   h + v, v a fixed random vector (seed 20261024) with norm 1.0 x the median residual norm at the layer;
  ablate  h - (h.u)u, u a fixed random unit vector;
  patch   prompt positions (position < prompt length) replaced by a fixed array (the model's own HF residuals at the
          layer for that prompt + Gaussian noise of 0.5 x their RMS), as F2 patching replaces DPO's prompt residuals.
HF: the sprint hooks (exp.jobs.M5_causal.Intervene) on transformers' Olmo3 decoder layers. vLLM: the same functions
registered in-process (VLLM_ENABLE_V1_MULTIPROCESSING=0) on the decoder layers of vLLM's model, with prefix caching
off; patch reads token positions from the layer's position_ids. Logits: lm_head(final norm) at every position, both
from the captured final-norm hidden states with HF's lm_head weights, in bf16, compared in fp32.
Writes $RESULTS_DIR/eacl_revision_1/F2/parity.json; prints PASS / FAIL per intervention.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from .. import config as C
from .. import harness as H

THRESH = 0.05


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
    from .. jobs.M3_settle import b1_traces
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

    hf = H.load_hf(repo, sha)
    lh = hf.lm_head.weight
    hl = find_layers(hf)
    hn = find_norm(hf, hl)
    g = torch.Generator().manual_seed(20261024)
    d = hf.config.hidden_size

    def hf_final(ids, kind, **kw):
        cap = {}
        h1 = hn.register_forward_hook(lambda _m, _i, o: cap.__setitem__("h", o.detach()))
        h2 = hl[a.layer].register_forward_hook(hook_fn(kind, **kw), with_kwargs=True) if kind != "none" else None
        try:
            with torch.no_grad():
                hf(input_ids=torch.tensor([ids], device=hf.device), use_cache=False)
        finally:
            h1.remove()
            h2 and h2.remove()
        return cap["h"][0]

    # the intervention vectors (fixed); the patch arrays per prompt from HF's own residuals + noise
    with torch.no_grad():
        o = hf(input_ids=torch.tensor([seqs[0][2]], device=hf.device), output_hidden_states=True, use_cache=False)
    med = float(o.hidden_states[a.layer + 1][0].float().norm(dim=-1).median())
    vec = torch.randn(d, generator=g) * (med / d ** 0.5)
    unit = torch.randn(d, generator=g)
    unit = unit / unit.norm()
    patches = {}
    for iid, pids, ids in seqs:
        with torch.no_grad():
            r = hf(input_ids=torch.tensor([pids], device=hf.device), output_hidden_states=True, use_cache=False)
        res = r.hidden_states[a.layer + 1][0].float().cpu()
        patches[iid] = res + torch.randn(res.shape, generator=g) * 0.5 * float(res.pow(2).mean().sqrt())
    kinds = {"none": {}, "steer": {"vec": vec}, "ablate": {"unit": unit}}
    ref = {k: {iid: hf_final(ids, k, **kw).float().cpu() for iid, _p, ids in seqs} for k, kw in kinds.items()}
    ref["patch"] = {iid: hf_final(ids, "patch", patch=patches[iid]).float().cpu() for iid, _p, ids in seqs}
    lh_cpu = lh.detach()
    del hf, o, r
    torch.cuda.empty_cache()

    from vllm import SamplingParams
    llm = H.load_vllm(repo, sha, max_model_len=max(len(s[2]) for s in seqs) + 8, gpu_memory_utilization=a.gpu_mem,
                      engine={**H.ENGINES["fast_nopc"], "enforce_eager": True, "compilation_config": 0})   # eager: Python hooks run
    store = {}

    def setup(model):
        vl = find_layers(model)
        vn = find_norm(model, vl)
        store["layers"], store["norm"] = vl, vn
        return type(model).__name__, type(vl[0]).__name__, len(vl)
    info = llm.apply_model(setup)
    sp = SamplingParams(max_tokens=1, temperature=0.0)

    def vllm_final(ids, kind, **kw):
        def run(model):
            cap = []
            hs = [store["norm"].register_forward_hook(lambda _m, _i, o: cap.append(o.detach().clone()))]
            if kind != "none":
                hs.append(store["layers"][a.layer].register_forward_hook(hook_fn(kind, **kw), with_kwargs=True))
            store["cap"], store["hs"] = cap, hs
        llm.apply_model(run)
        try:
            llm.generate([{"prompt_token_ids": ids}], sp, use_tqdm=False)
        finally:
            for h in store["hs"]:
                h.remove()
        h = torch.cat([c.reshape(-1, c.shape[-1]) for c in store["cap"]])[: len(ids)]
        return h.float().cpu()

    out = {"ckpt": a.ckpt, "layer": a.layer, "n": len(seqs), "think_tokens": a.think_tokens, "threshold": THRESH,
           "vllm_model": info, "per_kind": {}}
    W = lh_cpu.float().cpu()
    for k in ("none", "steer", "ablate", "patch"):
        kw = kinds.get(k, {})
        worst = 0.0
        for iid, _p, ids in seqs:
            hv = vllm_final(ids, k, **(kw if k != "patch" else {"patch": patches[iid]}))
            lv = (hv.to(torch.bfloat16) @ W.to(torch.bfloat16).T).float()
            lr = (ref[k][iid].to(torch.bfloat16) @ W.to(torch.bfloat16).T).float()
            worst = max(worst, float((lv - lr).abs().max()))
        out["per_kind"][k] = {"max_abs_dlogit": worst, "pass": worst <= THRESH}
        print(f"{k:7s} max |d logit| = {worst:.4f}  {'PASS' if worst <= THRESH else 'FAIL'}")
    out["pass"] = all(v["pass"] for v in out["per_kind"].values())
    dst = Path(os.environ.get("RESULTS_DIR", "sprint_out")) / "eacl_revision_1/F2/parity.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=1))
    print("F2 PARITY", "PASSED" if out["pass"] else "FAILED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
