"""F2 step 0: the submitted M5 design rerun on F2's vLLM eager generation path (registration amendment 18, F2, and its
two Dec 1 parity notes). vLLM is cleared for F2 only if this reproduces the submitted HF-generated M5 numbers (Table 8
and Figure 3b) within their CIs; the comparison is exp/analysis/f2_m5repro.py.

    python -m exp.run --job F2R --phase rlvr --stage gen    prep (DPO + RLVR prompt residuals, offset, backtracking
                                                            direction; HF, M5's code) + the six RLVR conditions (vLLM)
    python -m exp.run --job F2R --phase rlvr --stage read   their readouts and measures (HF; a separate process)
    python -m exp.run --job F2R --phase dpo --stage gen|read   the ten DPO conditions; read writes the shard

Identical to M5 (exp/jobs/M5_causal.py): items (24 EVAL A wordings + 25 D items), layer 19, patch layers 4 11 15 19 23
29, alphas 0.5 1 2, conditions and their seeds (one per condition; RLVR baseline also seed 1), model-default sampling
(0.6 / 0.95), cap 3,000 new tokens, the offset / direction / patch arrays (recomputed here in HF by M5's own
functions; their metadata is compared with the submitted shard's), the think-length and answer measures, and the B1
readout on the generated think text under the same intervention (HF + M5's Intervene, as submitted).
Different from M5 (the point of the check): generation runs in vLLM 0.31.0 in-process, enforce_eager,
compilation_config 0, prefix caching off (exp.revision.f2_parity.PRODUCTION_ENGINE), with the intervention as a
forward hook on the decoder layer (exp.revision.f2_parity.hook_fn). Sampling streams differ from HF's: per request
seed = condition seed x 1000 + item index, so the reproduction is statistical, not token-exact.
Patching in vLLM: requests are batched into one flat token stream, so the hook finds each prompt's tokens by their
token ids (an embedding pre-hook records them) and positions, and replaces positions < prompt length with that
prompt's RLVR residuals. Every prompt must be patched a whole number of times (>= 1; a preempted request is
re-prefilled and re-patched, as HF would) or the job stops.
Text is stored as M5 stored it (end-of-text token appended when generation stopped on it), so m5_summary's re-parse
applies unchanged.
"""
import os
import time
from pathlib import Path

import numpy as np

from .. import config as C
from .. import harness as H
from .. import resources as R
from .. import store as S
from . import M5_causal as M5


def add_args(p):
    M5.add_args(p)
    p.add_argument("--phase", choices=("rlvr", "dpo"), required=True)
    p.add_argument("--stage", choices=("gen", "read"), required=True)
    p.add_argument("--gpu-mem", type=float, default=0.55)


def job_config(a, sampling):
    from ..revision.f2_parity import PRODUCTION_ENGINE
    cfg = M5.job_config(a, sampling)
    cfg.update(job="F2R", generation="vLLM in-process hooks", engine=dict(PRODUCTION_ENGINE),
               request_seed="condition seed x 1000 + item index", version=2)
    return cfg


# ------------------------------------------------------------------ vLLM hooks
class VHooks:
    """Hooks on the vLLM model (registered through llm.apply_model, which runs in-process)."""

    def __init__(self, llm):
        from ..revision import f2_parity as F
        self.llm, self.F, self.st = llm, F, {}

        def setup(model):
            L = F.find_layers(model)
            emb = next(m for n, m in model.named_modules() if n.endswith("embed_tokens"))
            self.st.update(layers=L, emb=emb, handles=[])
            return len(L)
        self.n_layers = llm.apply_model(setup)[0]

    def set(self, kind, layer, **kw):
        F, st = self.F, self.st

        def run(_model):
            if kind in ("steer", "ablate"):
                import torch
                key = "vec" if kind == "steer" else "unit"
                kw2 = {key: torch.as_tensor(np.asarray(kw[key]), dtype=torch.float32)}
                st["handles"].append(st["layers"][layer].register_forward_hook(F.hook_fn(kind, **kw2), with_kwargs=True))
            elif kind == "patch":
                st["handles"].append(st["emb"].register_forward_pre_hook(_record_ids(st)))
                st["handles"].append(st["layers"][layer].register_forward_hook(_patch_multi(st, kw["prompts"]),
                                                                               with_kwargs=True))
                st["patched"] = {}
        self.llm.apply_model(run)

    def clear(self):
        def run(_model):
            for h in self.st.get("handles", []):
                h.remove()
            self.st["handles"] = []
        self.llm.apply_model(run)

    def patched(self):
        return dict(self.llm.apply_model(lambda _m: self.st.get("patched", {}))[0])


def _record_ids(st):
    def f(_m, args):
        st["ids"] = args[0].reshape(-1)
    return f


def segments(pos):
    """Contiguous runs of a flat position list: a new run where the position does not continue the previous one or
    is 0. [(start index, end index)]."""
    out, s = [], 0
    for i in range(1, len(pos) + 1):
        if i == len(pos) or pos[i] != pos[i - 1] + 1 or pos[i] == 0:
            out.append((s, i))
            s = i
    return out


def match_prompt(seg_ids, p0, prompts):
    """The prompt key whose token ids at positions p0.. equal seg_ids (only the part below its length counts), or None.
    prompts: {key: (token id tuple, residual array [plen, d])}."""
    hit = []
    for k, (ids, _arr) in prompts.items():
        n = min(len(seg_ids), len(ids) - p0)
        if n > 0 and tuple(ids[p0:p0 + n]) == tuple(seg_ids[:n]):
            hit.append(k)
    if len(hit) > 1:
        raise SystemExit(f"F2R patch: segment at position {p0} matches several prompts {hit}")
    return hit[0] if hit else None


def _patch_multi(st, prompts):
    def f(_m, _args, kwargs, out):
        import torch
        h = out[0] if isinstance(out, tuple) else out
        pos = kwargs.get("position_ids")
        if pos is None:
            pos = kwargs.get("positions")
        pos = pos.reshape(-1)[-h.shape[-2]:].tolist()
        ids = st["ids"].reshape(-1)[-len(pos):].tolist()
        flat = None
        for s, e in segments(pos):
            p0 = pos[s]
            # a run of one token at a position > 0 is a decode step (prefill chunks are long): never patched; any
            # other false match breaks the whole-number-of-patches check and stops the job
            prefill = p0 == 0 or e - s >= 2
            k = match_prompt(ids[s:e], p0, prompts) if prefill and p0 < max(len(v[0]) for v in prompts.values()) else None
            if k is None:
                continue
            plen = len(prompts[k][0])
            n = min(e - s, plen - p0)
            if flat is None:
                h = h.clone()
                flat = h.reshape(-1, h.shape[-1])
            flat[s:s + n] = torch.as_tensor(prompts[k][1][p0:p0 + n], device=h.device, dtype=h.dtype)
            st["patched"][k] = st["patched"].get(k, 0) + n
        if flat is None:
            return out
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
    return f


# ------------------------------------------------------------------ generation and measurement
def vgenerate(llm, tok, items, sampling, cap, seed):
    from vllm import SamplingParams
    reqs = [{"prompt_token_ids": H.prompt_ids(tok, it["messages"])} for it in items]
    sps = [SamplingParams(temperature=sampling["temperature"], top_p=sampling["top_p"], top_k=int(sampling["top_k"]),
                          max_tokens=cap, seed=seed * 1000 + i) for i in range(len(items))]
    outs = llm.generate(reqs, sps, use_tqdm=False)
    rows = []
    for it, o in zip(items, outs):
        c = o.outputs[0]
        ids = list(c.token_ids)
        if tok.eos_token_id in ids:                         # as M5: cut after the first EOS, decoded with it kept
            ids = ids[:ids.index(tok.eos_token_id) + 1]
        rows.append((it, tok.decode(ids, skip_special_tokens=False), len(ids)))
    return rows


def run(args, load=None):
    a = args.job_args
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    sampling = H.resolve_sampling(*C.ckpt("dpo"), {"temperature": None, "top_p": None, "top_k": None})
    # version 2 (Dec 2): the submitted M5 sampled with HF generate's global default top_k = 50 (neither checkpoint's
    # generation_config sets top_k, and M5 did not pass one); the reproduction samples as the submitted run did
    sampling = {**sampling, "top_k": 50, "top_k_source": "transformers GenerationConfig global default, as in the submitted M5"}
    st = S.Store("eacl_revision_1/F2/M5repro", "dpo_rlvr", job_config(a, sampling))
    if st.done(0):
        print("F2R exists; skipping")
        return 0
    tok = H.load_tokenizer(*C.ckpt("dpo"))
    train, eval_a, eval_d = M5.split_items()
    ev = (eval_a + eval_d)[: a.limit]
    layers = sorted(set(a.patch_layers) | {a.layer})
    root = Path(os.environ.get("RESULTS_DIR", "sprint_out")) / "eacl_revision_1/F2/M5repro" / f"dpo_rlvr__{st.hash}"
    prog = R.Progress(root / "progress_shard0of1.csv", st.hash)
    # prep arrays do not depend on --cap / --limit, so the smoke and the main run share them ($F2R_WORK); .npz files
    # are never pushed (hfsync IGNORE) and are recomputed if lost
    work = Path(os.environ.get("F2R_WORK") or root / "work")
    work.mkdir(parents=True, exist_ok=True)
    cache = os.environ.get("HF_HUB_CACHE") or os.environ.get("HF_HOME") or "."
    key = lambda cond, it: f"{cond}|{it['id']}"  # noqa: E731

    # ---- prep (HF, M5's own code): DPO last-token residuals, then RLVR residuals / offset / direction
    p1, p2 = work / "dpo_last.npz", work / "rlvr.npz"
    if not p1.exists():
        m = H.load_hf(*C.ckpt("dpo"))
        last, _ = M5.prompt_resids(m, tok, train + eval_a + eval_d, layers)
        np.savez(p1, last=np.array(last, dtype=object))
        del m
        M5._free()
    dpo_last = np.load(p1, allow_pickle=True)["last"].item()
    if not p2.exists():
        m = H.load_hf(*C.ckpt("rlvr"))
        last, full = M5.prompt_resids(m, tok, train + eval_a + eval_d, layers, full=True)
        from .M3_settle import b1_traces
        tr_ids = {it["id"] for it in train}
        ev_ids = {it["id"] for it in eval_a}
        items = {it["id"]: it for it in C.load_items("A")}
        tr, te = [], []
        for ck in ("rlvr", "dpo"):
            for r in b1_traces(ck):
                if r["seed"] < 5:
                    (tr if r["id"] in tr_ids else te if r["id"] in ev_ids else []).append((items[r["id"]], r["think_text"]))
        tids = {t for w in M5.TARGETS for t in H.first_token_ids(tok, [w])[w]}
        rng = np.random.default_rng(20261024)
        d, _, _ = M5.backtrack_direction(m, tok, tr, a.layer, tids, rng)
        unit = d / np.linalg.norm(d)
        _, T, Cc = M5.backtrack_direction(m, tok, te, a.layer, tids, rng)
        offset = {li: np.mean([last[i][li] - dpo_last[i][li] for i in tr_ids], axis=0) for li in layers}
        np.savez(p2, full=np.array(full, dtype=object), unit=unit, offset=np.array(offset, dtype=object),
                 meta=np.array({"backtrack_auc_eval": M5.auc(T @ unit, Cc @ unit), "n_target_eval": len(T),
                                "offset_norm": {li: float(np.linalg.norm(v)) for li, v in offset.items()},
                                "cos_offset_backtrack": float(offset[a.layer] @ unit / np.linalg.norm(offset[a.layer]))},
                               dtype=object))
        del m
        M5._free()
    z = np.load(p2, allow_pickle=True)
    full, unit, offset, meta = z["full"].item(), z["unit"], z["offset"].item(), z["meta"].item()
    R.log(f"F2R prep: backtracking eval AUC {meta['backtrack_auc_eval']:.4f}; cos(offset, direction) "
          f"{meta['cos_offset_backtrack']:.4f}; offset norm L{a.layer} {meta['offset_norm'][a.layer]:.3f}")

    if a.phase == "rlvr":
        ck = "rlvr"
        conds = [("rlvr_base_s0", "none", 0.0, None, 0, {}), ("rlvr_base_s1", "none", 0.0, None, 1, {})]
        conds += [(f"rlvr_minus_offset_{al}", "steer", -al, a.layer, 0, {"vec": -al * offset[a.layer]}) for al in M5.ALPHAS]
        conds += [("rlvr_ablate_backtrack", "ablate", 0.0, a.layer, 0, {"unit": unit})]
    else:
        ck = "dpo"
        conds = [("dpo_base_s0", "none", 0.0, None, 0, {})]
        conds += [(f"dpo_plus_offset_{al}", "steer", al, a.layer, 0, {"vec": al * offset[a.layer]}) for al in M5.ALPHAS]
        conds += [(f"dpo_patch_L{li}", "patch", 0.0, li, 0, {}) for li in a.patch_layers]
    # Two processes per phase (Dec 1): loading vLLM's Transformers backend patches the HF model class in place (its
    # compile decorator), after which an HF model in the same process cannot run a forward. So --stage gen generates
    # in vLLM and stores the raw generations; --stage read (no vLLM import) measures them in HF, as M5 did.
    gprog = R.Progress(root / "gen_progress_shard0of1.csv", st.hash)
    if a.stage == "gen":
        todo_c = [c for c in conds if any(key(c[0], it) not in gprog.done for it in ev)]
        if todo_c:
            from ..revision.f2_parity import PRODUCTION_ENGINE
            R.preflight(2 * 15, dirs=[cache])
            maxlen = max(len(H.prompt_ids(tok, it["messages"])) for it in ev) + a.cap + 16
            llm = H.load_vllm(*C.ckpt(ck), max_model_len=maxlen, gpu_memory_utilization=a.gpu_mem,
                              engine=PRODUCTION_ENGINE)
            vh = VHooks(llm)
            for cond, kind, _alpha, layer, seed, kw in todo_c:
                todo = [it for it in ev if key(cond, it) not in gprog.done]
                if kind == "patch":
                    prompts = {it["id"]: (tuple(H.prompt_ids(tok, it["messages"])),
                                          full[it["id"]][layer].astype(np.float32)) for it in todo}
                    vh.set("patch", layer, prompts=prompts)
                elif kind != "none":
                    vh.set(kind, layer, **kw)
                t0 = time.time()
                try:
                    gen = vgenerate(llm, tok, todo, sampling, a.cap, seed)
                finally:
                    got = vh.patched() if kind == "patch" else None
                    vh.clear()
                if kind == "patch":
                    bad = {i: (got.get(i, 0), len(prompts[i][0])) for i in prompts
                           if got.get(i, 0) < len(prompts[i][0]) or got.get(i, 0) % len(prompts[i][0])}
                    if bad:
                        raise SystemExit(f"F2R {cond}: prompts not patched a whole number of times: {bad}")
                for it, text, n_new in gen:
                    gprog.add(key(cond, it), {"cond": cond, "id": it["id"], "text": text, "n_new": n_new},
                              (time.time() - t0) / len(todo))
                R.log(f"F2R gen {cond}: {len(todo)} generations in {time.time() - t0:.0f}s"
                      + (f"; patched positions per prompt {sorted(set(got.values()))[:5]}" if kind == "patch" else ""))
            del llm
        return 0

    todo_c = [c for c in conds if any(key(c[0], it) not in prog.done for it in ev)]
    if todo_c:
        missing = [key(c[0], it) for c in todo_c for it in ev if key(c[0], it) not in gprog.done]
        if missing:
            raise SystemExit(f"F2R read: {len(missing)} generations not yet generated (run --stage gen first)")
        hf = H.load_hf(*C.ckpt(ck))                         # readouts, as submitted
        iv = M5.Intervene(hf)
        for cond, kind, alpha, layer, seed, kw in todo_c:
            t0 = time.time()
            ps, pfull = None, None
            if kind == "steer":
                iv.steer(layer, kw["vec"])
            elif kind == "ablate":
                iv.ablate(layer, kw["unit"])
            elif kind == "patch":
                pfull = {i: v[layer] for i, v in full.items()}
                ps = M5.PatchRows()
                iv.patch(layer, ps)
            todo = [it for it in ev if key(cond, it) not in prog.done]
            for it in todo:
                g = gprog.done[key(cond, it)]
                row = {"condition": cond, "model": ck, "alpha": alpha, "layer": layer, "id": it["id"],
                       "component": it["component"], "seed": seed,
                       **M5.measure(hf, tok, it, g["text"], int(g["n_new"]), a.cap, ps, pfull)}
                prog.add(key(cond, it), row, (time.time() - t0) / len(todo))
            iv.clear()
            R.log(f"F2R read {cond}: {len(todo)} readouts in {time.time() - t0:.0f}s")
        del hf, iv
        M5._free()

    allc = M5.rlvr_conditions() + ["dpo_base_s0"] + [f"dpo_plus_offset_{al}" for al in M5.ALPHAS] + \
        [f"dpo_patch_L{li}" for li in a.patch_layers]
    if a.phase == "dpo" and a.stage == "read" and all(key(c, it) in prog.done for c in allc for it in ev):
        rows = [prog.done[key(c, it)] for c in allc for it in ev]
        loc = st.write(0, 1, rows, model_repo=";".join(C.ckpt(k)[0] for k in ("dpo", "rlvr")),
                       model_sha=";".join(C.ckpt(k)[1] for k in ("dpo", "rlvr")),
                       extra_meta={"env_report": args.env_report or {}, **meta})
        print(f"wrote {loc}: {len(rows)} rows")
    return 0
