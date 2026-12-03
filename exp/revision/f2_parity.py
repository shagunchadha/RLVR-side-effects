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

Version 2 (--v2; amendment 18 note of Dec 1, second parity note, PI): the max-based rule above passed on Dec 1 but is
set aside as uninformative (its baseline gap B = 9.38 logits is set by bf16 noise on one tail token; the absolute rule
fails with no intervention). Readouts per position, then pooled over all positions of the 20 sequences:
  logit gap  max over the position's top-20 HF tokens (baseline: HF no-intervention top-20; effects: the union of HF
             top-20 without and with the intervention) of |vLLM - HF| (baseline) or |E_k,vLLM - E_k,HF| (effects);
             summarised by its 99th percentile.  Pass for k: P99(effect gap) <= P99(baseline gap) = B99.
  top-1      share of positions where the vLLM and HF argmax tokens differ: d_0 without, d_k with intervention k.
             Pass for k: d_k - d_0 <= d_0 (the intervention adds no more disagreement than the baseline has).
  KL         KL(HF || vLLM) over the full vocabulary (fp32 softmax); K_0, K_k their 99th percentiles.
             Pass for k: K_k - K_0 <= K_0.
k passes iff all three pass; the check passes iff steer, ablate and patch pass. The raw material is saved: the
final-norm hidden states of every sequence (bf16, exactly the input of the logit matmul, so all logits are
recomputable) and each position's top-100 logits, per engine and intervention, under F2/parity_v2/.
Writes $RESULTS_DIR/eacl_revision_1/F2/parity_v2.json (parity.json, version 1, is kept).
"""
import argparse
import json
import os
import time
from pathlib import Path

from .. import config as C
from .. import harness as H
from .. import store as S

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


TOPK, Q = 20, 0.99


def position_metrics(lr0, lv0, lrk=None, lvk=None, topk=TOPK):
    """Per-position readouts for one sequence ([T, V] fp32 logits, HF r / vLLM v, without 0 / with k).
    Without k: baseline (gap over HF top-k, argmax disagreement, KL(HF||vLLM)). With k: the effect gap over the union
    of the HF top-k without and with k, and the disagreement and KL under k."""
    import torch
    if lrk is None:
        idx = lr0.topk(topk, dim=-1).indices
        gap = (lv0 - lr0).gather(-1, idx).abs().amax(-1)
        lr, lv = lr0, lv0
    else:
        idx = torch.cat([lr0.topk(topk, dim=-1).indices, lrk.topk(topk, dim=-1).indices], -1)
        gap = ((lvk - lv0) - (lrk - lr0)).gather(-1, idx).abs().amax(-1)
        lr, lv = lrk, lvk
    dis = (lr.argmax(-1) != lv.argmax(-1)).float()
    pr = torch.log_softmax(lr, -1)
    kl = (pr.exp() * (pr - torch.log_softmax(lv, -1))).sum(-1).clamp_min(0)
    return {"gap": gap, "dis": dis, "kl": kl}


def v2_verdict(base, eff):
    """base / eff: {"gap","dis","kl"} 1-d tensors pooled over all positions (eff for one intervention)."""
    import torch
    B99 = float(torch.quantile(base["gap"], Q))
    E99 = float(torch.quantile(eff["gap"], Q))
    d0, dk = float(base["dis"].mean()), float(eff["dis"].mean())
    K0, Kk = float(torch.quantile(base["kl"], Q)), float(torch.quantile(eff["kl"], Q))
    r = {"B99": B99, "effect_gap_p99": E99, "logit_pass": E99 <= B99,
         "top1_disagree_base": d0, "top1_disagree": dk, "top1_pass": dk - d0 <= d0,
         "kl_p99_base": K0, "kl_p99": Kk, "kl_pass": Kk - K0 <= K0}
    r["pass"] = r["logit_pass"] and r["top1_pass"] and r["kl_pass"]
    return r


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="rlvr")
    p.add_argument("--layer", type=int, default=19)
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--think-tokens", type=int, default=512)
    p.add_argument("--gpu-mem", type=float, default=0.45)
    p.add_argument("--v2", action="store_true", help="the Dec 1 second-note readouts; saves the raw material")
    p.add_argument("--no-timing", action="store_true")
    p.add_argument("--ladder", default="think", choices=("think", "instruct"),
                   help="instruct (amendment 19, F2-I): B1-I RL responses as the teacher-forced text; output under its namespace")
    a = p.parse_args(argv)
    C.set_ladder(a.ladder)
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    import torch
    from ..jobs.M3_settle import b1_traces
    repo, sha = C.ckpt(a.ckpt)
    tok = H.load_tokenizer(repo, sha)
    A = C.load_items("A")
    trace = {}
    for r in b1_traces("rlvr"):
        trace.setdefault(r["id"], r["text"] if C.is_instruct() else r["think_text"])    # Instruct: the whole response
    if C.is_instruct():
        A = [it for it in A if it["id"] in trace]
    order = sorted(A, key=lambda it: (it["wording_index"] % 2 == 0, it["wording_index"], it["id"]))[: a.n]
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

    out_dir = Path(os.environ.get("RESULTS_DIR", "sprint_out")) / S.ns_job("eacl_revision_1/F2")
    if a.v2:
        raw = out_dir / "parity_v2"
        raw.mkdir(parents=True, exist_ok=True)
        for eng, D in (("hf", ref), ("vllm", vl)):
            for k, per in D.items():
                torch.save({iid: h.to(torch.bfloat16) for iid, h in per.items()}, raw / f"hidden_{eng}_{k}.pt")
                tk = {iid: logits(h).topk(100, dim=-1) for iid, h in per.items()}
                torch.save({iid: {"values": t.values, "indices": t.indices.to(torch.int32)} for iid, t in tk.items()},
                           raw / f"top100_{eng}_{k}.pt")
        pool = lambda ms: {m: torch.cat([x[m] for x in ms]) for m in ("gap", "dis", "kl")}  # noqa: E731
        base = pool([position_metrics(logits(ref["none"][i]), logits(vl["none"][i])) for i, _p, _s in seqs])
        out["v2"] = {"rule": "per kind: P99 top-20 effect gap <= P99 top-20 baseline gap; top-1 disagreement d_k - d_0 "
                             "<= d_0; P99 KL(HF||vLLM) K_k - K_0 <= K_0 (amendment 18, second parity note, Dec 1)",
                     "n_positions": int(base["gap"].numel()), "per_kind": {}}
        for k in ("steer", "ablate", "patch"):
            eff = pool([position_metrics(logits(ref["none"][i]), logits(vl["none"][i]), logits(ref[k][i]),
                                         logits(vl[k][i])) for i, _p, _s in seqs])
            r = v2_verdict(base, eff)
            out["v2"]["per_kind"][k] = r
            print(f"v2 {k:7s} effect gap P99 {r['effect_gap_p99']:.4f} vs B99 {r['B99']:.4f}; top-1 disagree "
                  f"{r['top1_disagree']:.4f} vs base {r['top1_disagree_base']:.4f}; KL P99 {r['kl_p99']:.2e} vs base "
                  f"{r['kl_p99_base']:.2e}: {'PASS' if r['pass'] else 'FAIL'}")
        out["v2"]["pass"] = all(r["pass"] for r in out["v2"]["per_kind"].values())
        print("F2 PARITY v2", "PASSED" if out["v2"]["pass"] else "FAILED")

    # ------------------------------------------------------------------ re-time in the production configuration
    prompts = [] if a.no_timing else ([{"prompt_token_ids": s[1]} for s in seqs] * 7)[:128]
    spg = [SamplingParams(temperature=0.6, top_p=0.95, max_tokens=2048, seed=i) for i in range(len(prompts))]
    timing = {}
    for k in (() if a.no_timing else ("none", "steer")):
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
    if timing:
        out["timing_eager"] = timing
    dst = out_dir / ("parity_v2.json" if a.v2 else "parity.json")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=1))
    print("F2 PARITY", "PASSED" if out["pass"] else "FAILED",
          "| registered absolute rule", "passed" if out["registered_abs_rule_pass"] else "FAILED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
