"""F2: the registered intervention rerun (registration amendment 18, F2, and its notes of Dec 1-2).

    python -m exp.run --job F2 --stage prep                      offsets, directions, random directions, prompt residuals (HF)
    python -m exp.run --job F2 --stage check                     software check of the per-request routing (vLLM, DPO, L19)
    python -m exp.run --job F2 --stage gen  --unit rlvr_L19      generations (vLLM eager hook path)
    python -m exp.run --job F2 --stage read --unit rlvr_L19      readouts under the same intervention (HF) + the shard

Units: {rlvr, dpo} x {L15, L19, L23}; the L19 units also hold that model's baseline, so the six units are the 86
registered conditions x 98 items (48 A wordings, the first 50 D base items o0) x 5 seeds.
  RLVR per layer: -alpha*offset (0.5, 1, 2); backtracking ablation; 5 random ablations; 5 random steerings (-, alpha 1)
  DPO per layer:  +alpha*offset (0.5, 1, 2); patching of RLVR prompt residuals; 5 random steerings (+) at alpha 1 and 2
Cross-fitting: fold 1 fits on wordings 0, 2, 4 and is applied to wordings 1, 3, 5 and to D; fold 2 is the reverse.
Random directions (ninth note): 5 per layer, S^(1/2) g / |S^(1/2) g|, g ~ N(0, I) from default_rng(20261024 + layer), S =
covariance of the RLVR-model residual over all think-token positions of the fold-1 TRAIN traces; the steering controls
use the same directions scaled to alpha*|offset| (the item's fold's offset norm).
Sampling: 0.6 / 0.95, no top-k (sixth note). Request seed = seed x 1000 + item index, the same in every condition (as the
submitted M5 and the engine check did), so a comparison of answers between conditions must not pair equal seeds
(analysis). Cap 32,768 new tokens, then cap-hits continue from their own tokens to 65,536 total context under the same
intervention (other seeds: + 5,000,000).

Added Dec 3 (sixteenth note): units dpo_L4 and dpo_L11 hold one condition each, DPO patched with RLVR's prompt residuals
(prompt residuals from --stage prep_patch; launcher exp/launch/F2PATCH_N2.sh). The six registered units are unchanged.

Routing: the cleared engine check (F2_m5repro) hooked one intervention at a time, so every condition waited for its
longest generation. Here all conditions of a unit share one running batch: vLLM's V2 model runner returns, per step, the
request order, token counts and positions of the flat token stream (`prepare_inputs`), and one hook on the unit's layer
applies each request's own vector to its own tokens, with the arithmetic of exp.revision.f2_parity.hook_fn. Engine
arguments are unchanged (PRODUCTION_ENGINE). `--stage check` compares the routed path with the cleared single-hook path.

Instruct ladder (F2-I, registration amendment 19, sections 4 and 5; `--ladder instruct`): the same design on B1-I traces.
  - length = pre-answer tokens, extremity = the Instruct response readout, answers by the Instruct strict parse (exp/ladder.py);
  - the backtracking direction is estimated per layer only if each fold has >= 200 target positions from >= 12 of its 24
    TRAIN wordings and a held-out AUC >= 0.70; otherwise that layer has no entry in V["unit"] and its ablation and the 5
    random ablations are not run ("not estimable"). Steering, random steering and patching do not depend on it;
  - the submitted-array check does not apply (there is no submitted Instruct M5); `--stage check` adds the registered
    null-intervention check; `--stage gate` (after both layer-19 generations, before any readout) tests whether the
    baselines reproduce B1-I, reading baseline rows only. A failed check or gate is written down and stops every later
    stage, retries included, until the PI decides (note of Dec 3 to amendment 19); the patch-only units (Think's sixteenth note) are not part of F2-I.
"""
import base64
import hashlib
import json
import os
import re
import time
from pathlib import Path

import numpy as np

from .. import config as C
from .. import harness as H
from .. import ladder as L
from .. import resources as R
from .. import store as S
from . import M5_causal as M5

LAYERS = (15, 19, 23)
BASE_LAYER = 19                       # the unit that also carries the model's baseline
N_RAND = 5
UNITS = tuple(f"{ck}_L{li}" for li in (19, 15, 23) for ck in ("rlvr", "dpo"))
PATCH_LAYERS = (4, 11)                # sixteenth note: patching only, baseline from the layer-19 unit
PATCH_UNITS = tuple(f"dpo_L{li}" for li in PATCH_LAYERS)
NS = "eacl_revision_1/F2"
SEED_B = 5_000_000
SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": -1, "source": "registered (amendment 18, sixth note)"}
# submitted M5 shard metadata at layer 19 (= fold 1): the prep must land on it
SUBMITTED_L19 = {"offset_norm": (7.205, 0.02), "auc": (0.8470, 0.003), "cos": (0.0323, 0.003)}
# Instruct: when the backtracking direction is estimable (amendment 19, section 5)
MIN_TARGETS, MIN_WORDINGS, MIN_AUC = 200, 12, 0.70
GATE_FILES = ("routing_check.json", "baseline_reproduction.json")
END = re.compile(r"(?:<\|(?:endoftext|im_end)\|>)+$")


def add_args(p):
    p.add_argument("--stage", choices=("prep", "prep_patch", "check", "gen", "gate", "read"), required=True)
    p.add_argument("--unit", choices=UNITS + PATCH_UNITS, default=None)
    p.add_argument("--cap1", type=int, default=32768, help="new tokens, first stage")
    p.add_argument("--cap2", type=int, default=65536, help="total context, continuation")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--limit", type=int, default=None, help="debug: first N wordings of each fold and first N D items")
    p.add_argument("--gpu-mem", type=float, default=0.90)


# ---------------------------------------------------------------------------------------------------- design
def fold_of(it):
    """The fold whose vectors are applied to this item (fitted without it)."""
    return 1 if it["component"] == "D" or it["wording_index"] in (1, 3, 5) else 2


def train_wordings(fold):
    return (0, 2, 4) if fold == 1 else (1, 3, 5)


def items(limit=None):
    A = C.load_items("A")
    f1, f2 = [x for x in A if fold_of(x) == 1], [x for x in A if fold_of(x) == 2]
    D = sorted((x for x in C.load_items("D") if x["order"] == 0), key=lambda x: x["draw_index"])[:50]
    return f1[:limit] + f2[:limit] + D[:limit]


def conditions(unit, V=None):
    """[(name, kind, alpha (signed), random index or None)] of a unit. With V (the prep vectors), a layer without a
    backtracking direction (Instruct only: not estimable) has no ablation conditions, real or random."""
    ck, li = unit.split("_L")
    if unit in PATCH_UNITS:
        return [("dpo_patch", "patch", 0.0, None)]
    out = [(f"{ck}_base", "none", 0.0, None)] if int(li) == BASE_LAYER else []
    if ck == "rlvr":
        out += [(f"rlvr_minus_offset_{al}", "steer", -al, None) for al in M5.ALPHAS]
        if V is None or (1, int(li)) in V["unit"]:
            out += [("rlvr_ablate_backtrack", "ablate", 0.0, None)]
            out += [(f"rlvr_ablate_rand{j}", "ablate", 0.0, j) for j in range(N_RAND)]
        out += [(f"rlvr_minus_rand{j}_1.0", "steer", -1.0, j) for j in range(N_RAND)]
    else:
        out += [(f"dpo_plus_offset_{al}", "steer", al, None) for al in M5.ALPHAS]
        out += [("dpo_patch", "patch", 0.0, None)]
        out += [(f"dpo_plus_rand{j}_{al}", "steer", al, j) for al in (1.0, 2.0) for j in range(N_RAND)]
    return out


def is_continued(cond):
    """False for the alpha = 2 random-direction controls: their cap-hits are not continued past cap1 (fifteenth note)."""
    _name, kind, alpha, j = cond
    return not (kind == "steer" and j is not None and abs(alpha) == 2)


def resolve(cond, fold, layer, V):
    """(kind, vector or None) applied to an item of `fold`. V: {'offset': {(fold, layer)}, 'unit': ..., 'rand': {layer}}."""
    _name, kind, alpha, j = cond
    if kind == "steer":
        off = V["offset"][(fold, layer)]
        return kind, (alpha * off if j is None else alpha * float(np.linalg.norm(off)) * V["rand"][layer][j])
    if kind == "ablate":
        return kind, (V["unit"][(fold, layer)] if j is None else V["rand"][layer][j])
    return kind, None


def job_config(a, unit, prep_sha, V=None):
    from ..revision.f2_parity import PRODUCTION_ENGINE
    ck, li = unit.split("_L")
    return {"job": "F2", "unit": unit, "ckpt": list(C.ckpt(ck)), "layer": int(li), "sampling": SAMPLING, "cap1": a.cap1,
            "cap2": a.cap2, "seeds": a.seeds, "limit": a.limit, "conditions": [c[0] for c in conditions(unit, V)],
            "engine": dict(PRODUCTION_ENGINE), "generation": "vLLM in-process, per-request routed hook",
            "request_seed": f"seed x 1000 + item index; continuation + {SEED_B}", "prep_sha": prep_sha, "version": 1,
            **({"length": "pre-answer tokens (amendment 10 rule)", "traces": "B1-I"} if C.is_instruct() else {})}


# ---------------------------------------------------------------------------------------------------- prep (HF)
def root_dir():
    return Path(os.environ.get("RESULTS_DIR", "sprint_out")) / S.ns_job(NS)


def prep_dir():
    return Path(os.environ.get("F2_PREP") or root_dir() / "prep")


def target_ids(tok):
    return {t for w in M5.TARGETS for t in H.first_token_ids(tok, [w])[w]}


def target_counts(tok, traces, tids):
    """Target positions as M5.backtrack_direction finds them (same 20-token minimum), and the wordings they come from."""
    n, ids = 0, set()
    for it, text in traces:
        t = H.text_ids(tok, text)
        k = sum(x in tids for x in t[1:]) if len(t) >= 20 else 0
        n += k
        if k:
            ids.add(it["id"])
    return {"n_target": n, "n_wordings": len(ids), "n_traces": len(traces)}


def enough_targets(counts):
    """counts: {fold: target_counts}. Both folds must pass (amendment 19, section 5, conditions 1 and 2)."""
    return all(c["n_target"] >= MIN_TARGETS and c["n_wordings"] >= MIN_WORDINGS for c in counts.values())


def save_vectors(path, V, meta):
    enc = lambda v: base64.b64encode(np.asarray(v, dtype="<f4").tobytes()).decode()  # noqa: E731
    d = {"offset": {f"{f}|{li}": enc(v) for (f, li), v in V["offset"].items()},
         "unit": {f"{f}|{li}": enc(v) for (f, li), v in V["unit"].items()},
         "rand": {str(li): [enc(v) for v in vs] for li, vs in V["rand"].items()}, "meta": meta}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(d), encoding="utf-8")
    os.replace(tmp, path)


def load_vectors(path=None):
    """(vectors, metadata, sha of the vectors)"""
    d = json.loads((path or prep_dir() / "vectors.json").read_text(encoding="utf-8"))
    dec = lambda s: np.frombuffer(base64.b64decode(s), dtype="<f4").astype(np.float32)  # noqa: E731
    k2 = lambda k: tuple(int(x) for x in k.split("|"))  # noqa: E731
    V = {"offset": {k2(k): dec(v) for k, v in d["offset"].items()}, "unit": {k2(k): dec(v) for k, v in d["unit"].items()},
         "rand": {int(k): [dec(v) for v in vs] for k, vs in d["rand"].items()}}
    sha = hashlib.sha256(json.dumps({k: d[k] for k in ("offset", "unit", "rand")}, sort_keys=True).encode()).hexdigest()[:16]
    return V, d["meta"], sha


def random_directions(cov, layer, n=N_RAND):
    """n unit vectors S^(1/2) g / |S^(1/2) g|, g ~ N(0, I) from default_rng(20261024 + layer). cov: torch float64."""
    import torch
    w, Q = torch.linalg.eigh(cov)
    g = torch.as_tensor(np.random.default_rng(20261024 + layer).standard_normal((n, cov.shape[0])), dtype=cov.dtype,
                        device=cov.device)
    x = ((g @ Q) * w.clamp_min(0).sqrt()) @ Q.T
    return [v.astype(np.float32) for v in (x / x.norm(dim=1, keepdim=True)).cpu().numpy()]


def full_path(layer):
    """Local file with RLVR's prompt residuals at this layer (the patch-only layers have their own file)."""
    return Path(os.environ.get("F2_WORK", "/tmp/f2_work")) / ("full_patch.npz" if layer in PATCH_LAYERS else "full.npz")


def prep_patch(a):
    """full_patch.npz: RLVR prompt residuals at layers 4 and 11, as prep makes them for 15, 19 and 23 (sixteenth note)."""
    p = full_path(PATCH_LAYERS[0])
    if p.exists():
        R.log("F2 prep_patch exists; skipping")
        return 0
    p.parent.mkdir(parents=True, exist_ok=True)
    tok = H.load_tokenizer(*C.ckpt("dpo"))
    _last, full = M5.prompt_resids(H.load_hf(*C.ckpt("rlvr")), tok, items(), PATCH_LAYERS, full=True)
    tmp = p.with_name("tmp_full_patch.npz")
    np.savez(tmp, full=np.array(full, dtype=object))
    os.replace(tmp, p)
    R.log(f"F2 prep_patch done: {len(full)} prompts, layers {PATCH_LAYERS}")
    return 0


def think_resids(model, tok, it, think, layers):
    """{layer: float32 tensor [think tokens, d] on the model's device}: residual after the layer at think positions."""
    import torch
    pids, tids = H.prompt_ids(tok, it["messages"]), H.text_ids(tok, think)
    if not tids:
        return None
    with torch.no_grad():
        o = model.model(input_ids=torch.tensor([pids + tids], device=model.device), output_hidden_states=True)
    return {li: o.hidden_states[li + 1][0, len(pids):].float() for li in layers}


def prep(a):
    """vectors.json (synced, shared by the lanes) and full.npz (RLVR prompt residuals for patching; local, recomputed
    when lost)."""
    import torch
    from .M3_settle import b1_traces
    out = prep_dir()
    fullp = Path(os.environ.get("F2_WORK", "/tmp/f2_work")) / "full.npz"
    fullp.parent.mkdir(parents=True, exist_ok=True)
    vec_done = (out / "vectors.json").exists()
    if vec_done and fullp.exists():
        R.log("F2 prep exists; skipping")
        return 0
    tok = H.load_tokenizer(*C.ckpt("dpo"))
    ev = items()
    A = [it for it in ev if it["component"] == "A"]
    if not vec_done:
        m = H.load_hf(*C.ckpt("dpo"))
        dpo_last, _ = M5.prompt_resids(m, tok, A, LAYERS)
        del m
        M5._free()
    m = H.load_hf(*C.ckpt("rlvr"))
    last, full = M5.prompt_resids(m, tok, ev, LAYERS, full=True)
    tmp = fullp.with_name("tmp_full.npz")
    np.savez(tmp, full=np.array(full, dtype=object))
    os.replace(tmp, fullp)
    if vec_done:
        return 0
    byid = {it["id"]: it for it in A}
    traces = {w: [] for w in range(6)}
    for ck in ("rlvr", "dpo"):                                      # M5's trace order: RLVR then DPO, by item and seed
        for r in b1_traces(ck):
            if r["seed"] < 5:
                traces[byid[r["id"]]["wording_index"]].append((ck, byid[r["id"]], r["think_text"]))
    order = {"rlvr": 0, "dpo": 1}

    def sel(ws):
        return [(it, t) for _c, it, t in sorted((x for w in ws for x in traces[w]), key=lambda x: (order[x[0]], x[1]["id"]))]
    tids = target_ids(tok)
    V, meta = {"offset": {}, "unit": {}, "rand": {}}, {"n_traces": {str(w): len(v) for w, v in traces.items()}, "folds": {}}
    enough = True
    if C.is_instruct():
        counts = {f: target_counts(tok, sel(train_wordings(f)), tids) for f in (1, 2)}
        enough = enough_targets(counts)
        meta["backtracking"] = {"train_counts": {str(f): c for f, c in counts.items()}, "enough_targets": enough}
        R.log(f"F2-I backtracking targets per fold: {counts}; enough: {enough}")
    for fold in (1, 2):
        ws = train_wordings(fold)
        tr_ids = [it["id"] for it in A if it["wording_index"] in ws]
        tr, te = sel(ws), sel(train_wordings(3 - fold))
        for li in LAYERS:
            off = np.mean([last[i][li] - dpo_last[i][li] for i in tr_ids], axis=0)
            if not enough:
                V["offset"][(fold, li)] = off.astype(np.float32)
                meta["folds"][f"{fold}|{li}"] = {"offset_norm": float(np.linalg.norm(off))}
                continue
            rng = np.random.default_rng(20261024)
            d, _, _ = M5.backtrack_direction(m, tok, tr, li, tids, rng)
            unit = d / np.linalg.norm(d)
            _, T, Cc = M5.backtrack_direction(m, tok, te, li, tids, rng)
            V["offset"][(fold, li)], V["unit"][(fold, li)] = off.astype(np.float32), unit.astype(np.float32)
            mm = {"offset_norm": float(np.linalg.norm(off)), "auc": M5.auc(T @ unit, Cc @ unit),
                  "cos": float(off @ unit / np.linalg.norm(off)), "n_target_eval": len(T)}
            meta["folds"][f"{fold}|{li}"] = mm
            R.log(f"F2 prep fold {fold} L{li}: {mm}")
    if C.is_instruct():
        est = {li: enough and all(meta["folds"][f"{f}|{li}"]["auc"] >= MIN_AUC for f in (1, 2)) for li in LAYERS}
        meta["backtracking"]["estimable"] = {str(li): bool(v) for li, v in est.items()}
        for li in (li for li, ok in est.items() if not ok):
            for f in (1, 2):
                V["unit"].pop((f, li), None)
        R.log(f"F2-I backtracking direction estimable per layer: {est}")
    got = {} if C.is_instruct() else meta["folds"]["1|19"]            # no submitted Instruct M5 to land on
    bad = {k: (got[k], v) for k, (v, tol) in SUBMITTED_L19.items() if got and abs(got[k] - v) > tol}
    if bad:
        raise SystemExit(f"F2 prep: fold 1, layer 19 does not match the submitted M5 arrays (got, submitted): {bad}")
    # covariance over the think positions of the fold-1 TRAIN traces (ninth note)
    dim = m.config.hidden_size
    n, mu = 0, {li: torch.zeros(dim, dtype=torch.float64, device=m.device) for li in LAYERS}
    XX = {li: torch.zeros(dim, dim, dtype=torch.float64, device=m.device) for li in LAYERS}
    for it, t in sel(train_wordings(1)):
        r = think_resids(m, tok, it, t, LAYERS)
        if r is None:
            continue
        n += next(iter(r.values())).shape[0]
        for li, x in r.items():
            x = x.double()
            mu[li] += x.sum(0)
            XX[li] += x.T @ x
    if not n:
        raise SystemExit("F2 prep: no trace tokens to estimate the residual covariance from")
    meta["cov_positions"] = n
    for li in LAYERS:
        c = mu[li] / n
        V["rand"][li] = random_directions(XX[li] / n - torch.outer(c, c), li)
    del XX
    # mean removed norm per token |h.u| on the traces each fold's direction was not fitted on
    for fold in (1, 2):
        tot, n = {li: torch.zeros(1 + N_RAND, dtype=torch.float64, device=m.device) for li in LAYERS}, 0
        real = lambda li: V["unit"].get((fold, li), np.zeros(dim, np.float32))  # noqa: E731, B023  (zeros: not estimable)
        U = {li: torch.as_tensor(np.stack([real(li)] + V["rand"][li]), device=m.device) for li in LAYERS}
        for it, t in sel(train_wordings(3 - fold)):
            r = think_resids(m, tok, it, t, LAYERS)
            if r is None:
                continue
            n += next(iter(r.values())).shape[0]
            for li, x in r.items():
                tot[li] += (x @ U[li].T).abs().double().sum(0)
        for li in LAYERS:
            q = (tot[li] / n).cpu().tolist()
            meta["folds"][f"{fold}|{li}"].update(removed_norm_real=q[0] if (fold, li) in V["unit"] else None,
                                                 removed_norm_rand=q[1:])
    save_vectors(out / "vectors.json", V, meta)
    R.log(f"F2 prep done: {n} held-out positions; sha {load_vectors()[2]}; {json.dumps(meta['folds'])}")
    return 0


# ---------------------------------------------------------------------------------------------------- routed hook
class Router:
    """Applies each request's own intervention to its own tokens in vLLM's flat stream, at one layer.

    vecs: list of steering vectors / ablation units; a request's spec is ("none", None), ("steer", index),
    ("ablate", index) or ("patch", item id). patches: {item id: array [prompt length, d]}."""

    def __init__(self, steer, ablate, patches, device, dtype, check_every=1000):
        import torch
        z = lambda vs, dt: torch.as_tensor(np.stack([np.zeros_like(vs[0])] + list(vs)), dtype=torch.float32).to(  # noqa: E731
            device=device, dtype=dt) if vs else None
        self.S, self.U = z(steer, dtype), z(ablate, torch.float32)       # row 0 = no intervention
        self.off, self.P, o = {}, None, 0
        for k, arr in patches.items():
            self.off[k] = (o, arr.shape[0])
            o += arr.shape[0]
        if patches:
            self.P = torch.as_tensor(np.concatenate(list(patches.values())).astype(np.float32)).to(device=device, dtype=dtype)
        self.spec, self.patched, self.cur = {}, {}, None
        self.prepared = self.fired = self.checked = 0
        self.device, self.check_every = device, check_every

    def assign(self, rid, spec):
        if rid in self.spec:
            raise SystemExit(f"F2 router: request {rid} assigned twice")
        self.spec[rid] = spec

    def on_batch(self, req_ids, counts, computed, positions=None):
        """One scheduled step: requests in stream order, tokens each, and tokens already computed of each."""
        import torch
        if self.cur is not None:
            raise SystemExit("F2 router: a step was prepared but the layer hook did not fire")
        counts = np.asarray(counts, dtype=np.int64)[:len(req_ids)]
        computed = np.asarray(computed, dtype=np.int64)[:len(req_ids)]
        n = int(counts.sum())
        s, u, ptok, prow = np.zeros(len(req_ids), np.int64), np.zeros(len(req_ids), np.int64), [], []
        starts = np.concatenate([[0], np.cumsum(counts)])
        for i, r in enumerate(req_ids):
            kind, x = self.spec[r]                                         # an unassigned request is an error
            if kind == "steer":
                s[i] = x + 1
            elif kind == "ablate":
                u[i] = x + 1
            elif kind == "patch":
                o, plen = self.off[x]
                k = min(int(counts[i]), plen - int(computed[i]))
                if k > 0:
                    ptok.append(np.arange(starts[i], starts[i] + k))
                    prow.append(np.arange(o + computed[i], o + computed[i] + k))
                    self.patched[r] = self.patched.get(r, 0) + k
        g = lambda x: torch.as_tensor(x, device=self.device)  # noqa: E731
        us = np.repeat(u, counts)
        ui = np.flatnonzero(us)
        self.cur = {"n": n, "s": g(np.repeat(s, counts)) if s.any() else None,
                    "u": (g(ui), g(us[ui])) if len(ui) else None,
                    "p": (g(np.concatenate(ptok)), g(np.concatenate(prow))) if ptok else None}
        if positions is not None and (self.prepared < 50 or self.prepared % self.check_every == 0):
            q = np.arange(n) - np.repeat(starts[:-1], counts) + np.repeat(computed, counts)
            if not np.array_equal(q, positions.reshape(-1)[:n].cpu().numpy()):
                raise SystemExit(f"F2 router: token positions differ from the model runner's at step {self.prepared}")
            self.checked += 1
        self.prepared += 1

    def hook(self, _m, _args, _kwargs, out):
        cur, self.cur = self.cur, None
        if cur is None:                                                    # vLLM warm-up / profiling forward
            return out
        self.fired += 1
        h = out[0] if isinstance(out, tuple) else out
        if cur["s"] is None and cur["u"] is None and cur["p"] is None:
            return out
        n = cur["n"]
        h2 = h.clone()
        f = h2.reshape(-1, h2.shape[-1])
        if f.shape[0] < n:
            raise SystemExit(f"F2 router: the layer saw {f.shape[0]} tokens, {n} were scheduled")
        if cur["s"] is not None:
            f[:n] = f[:n] + self.S[cur["s"]]
        if cur["u"] is not None:
            i, k = cur["u"]
            x, u = f[i].float(), self.U[k]
            f[i] = (x - (x * u).sum(-1, keepdim=True) * u).to(f.dtype)
        if cur["p"] is not None:
            i, k = cur["p"]
            f[i] = self.P[k]
        h2 = f.reshape(h.shape)
        return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2

    def install(self, llm, layer):
        from ..revision import f2_parity as F
        runner = llm.llm_engine.model_executor.driver_worker.worker.model_runner
        if "vllm.v1.worker.gpu.model_runner" not in {c.__module__ for c in type(runner).__mro__}:
            raise SystemExit(f"F2 router: expected vLLM's V2 model runner, got {type(runner).__module__}")
        orig = runner.prepare_inputs

        def prepare_inputs(*args, **kw):
            ib = orig(*args, **kw)
            self.on_batch(ib.req_ids, ib.num_scheduled_tokens, ib.num_computed_tokens_np, ib.positions)
            return ib
        runner.prepare_inputs = prepare_inputs
        handles = []
        llm.apply_model(lambda model: handles.append(
            F.find_layers(model)[layer].register_forward_hook(self.hook, with_kwargs=True)))

        def remove():
            runner.prepare_inputs = orig
            for h in handles:
                h.remove()
        return remove

    def verify(self):
        if self.prepared != self.fired or not self.checked:
            raise SystemExit(f"F2 router: {self.prepared} steps prepared, {self.fired} hooks fired, {self.checked} checked")
        short = {r: self.patched.get(r, 0) for r, (k, x) in self.spec.items()
                 if k == "patch" and self.patched.get(r, 0) < self.off[x][1]}
        if short:
            raise SystemExit(f"F2 router: prompts not fully patched: {dict(list(short.items())[:5])}")


def build_router(conds, its, layer, V, full, device, dtype):
    """(router, {(condition name, item id): spec})"""
    steer, ablate, seen, specs = [], [], {}, {}
    for c in conds:
        for it in its:
            f = fold_of(it)
            if c[1] in ("none", "patch"):
                specs[(c[0], it["id"])] = (c[1], it["id"] if c[1] == "patch" else None)
                continue
            if (c[0], f) not in seen:
                kind, v = resolve(c, f, layer, V)
                tab = steer if kind == "steer" else ablate
                tab.append(np.asarray(v, dtype=np.float32))
                seen[(c[0], f)] = (kind, len(tab) - 1)
            specs[(c[0], it["id"])] = seen[(c[0], f)]
    pat = {it["id"]: full[it["id"]][layer] for it in its} if any(c[1] == "patch" for c in conds) else {}
    return Router(steer, ablate, pat, device, dtype), specs


def load_full(layer=BASE_LAYER):
    return np.load(full_path(layer), allow_pickle=True)["full"].item()


def load_engine(ck, a, maxlen):
    from ..revision.f2_parity import PRODUCTION_ENGINE
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    return H.load_vllm(*C.ckpt(ck), max_model_len=maxlen, gpu_memory_utilization=a.gpu_mem, engine=PRODUCTION_ENGINE)


# ---------------------------------------------------------------------------------------------------- software check
def check_verdict(d_same, d_none):
    """d_same[k]: |log p (routed decode) - log p (single-hook scoring)| of the generated tokens under kind k;
    d_none[k]: the same against scoring WITHOUT the intervention. Rule (tenth note to amendment 18): for every kind the
    mean of d_same is at most twice that of the no-intervention kind; for steer and ablate, scoring without the
    intervention is at least 3 times further away (the check can see a missing intervention)."""
    m = lambda x: float(np.mean(x))  # noqa: E731
    b = m(d_same["none"])
    r = {"mean_abs_dlogp": {k: m(v) for k, v in d_same.items()},
         "mean_abs_dlogp_without_intervention": {k: m(v) for k, v in d_none.items()}}
    r["pass"] = all(m(v) <= 2 * b for v in d_same.values()) and \
        all(m(d_none[k]) >= 3 * m(d_same[k]) for k in ("steer", "ablate") if k in d_same)
    return r


def null_verdict(plain, again, null):
    """Registered null-intervention check (amendment 19, section 4). Greedy rows of one batch: unhooked, unhooked again,
    and with zero-vector hooks. The null run may differ from the unhooked run by at most twice what the unhooked repeat
    does, so it must be identical when the engine repeats itself exactly."""
    def cmp(x, y):
        dlp, diff = 0.0, 0
        for p, q in zip(x, y, strict=True):
            n = next((i for i, (s, t) in enumerate(zip(p["token_ids"], q["token_ids"])) if s != t),
                     min(len(p["token_ids"]), len(q["token_ids"])))
            diff += p["token_ids"] != q["token_ids"]
            dlp = max([dlp] + [abs(s - t) for s, t in zip(p["logprobs"][:n], q["logprobs"][:n])])
        return {"sequences_differing": diff, "max_abs_dlogp": dlp}
    r = {"repeat": cmp(plain, again), "null": cmp(plain, null), "n_sequences": len(plain)}
    r["pass"] = all(r["null"][k] <= 2 * r["repeat"][k] for k in ("sequences_differing", "max_abs_dlogp"))
    return r


def null_check(llm, prompts, layer, dim, device, dtype, stream=None):
    """Half of the batch gets a zero steering vector, half a zero ablation direction, through the routed hook."""
    stream = stream or H.generate_stream
    greedy = {"temperature": 0.0, "top_p": 1.0, "top_k": -1}
    go = lambda **kw: stream(llm, prompts, [0] * len(prompts), greedy, max_tokens=128, **kw)  # noqa: E731
    plain, again = go(), go()
    z = np.zeros(dim, np.float32)
    router = Router([z], [z], {}, device, dtype)
    remove = router.install(llm, layer)
    try:
        null = go(on_enqueue=lambda rids, idx: [router.assign(r, (("steer", "ablate")[i % 2], 0)) for r, i in zip(rids, idx)])
        router.verify()
    finally:
        remove()
    return {**null_verdict(plain, again, null), "hook_steps": router.fired}


def check(a):
    from vllm import SamplingParams
    from . import F2_m5repro as J
    layer = 19
    V, _meta, sha = load_vectors()
    full = load_full()
    tok = H.load_tokenizer(*C.ckpt("dpo"))
    its = [it for it in items() if fold_of(it) == 1]
    its = [x for x in its if x["component"] == "A"][:8] + [x for x in its if x["component"] == "D"][:8]
    conds = [("none", "none", 0.0, None), ("steer", "steer", 2.0, None), ("ablate", "ablate", 0.0, None),
             ("patch", "patch", 0.0, None)]
    if not V["unit"]:                                                       # Instruct: no ablation will run at any layer
        conds = [c for c in conds if c[1] != "ablate"]
    elif (1, layer) not in V["unit"]:                                       # none at this layer: check with a random direction
        conds = [c if c[1] != "ablate" else ("ablate", "ablate", 0.0, 0) for c in conds]
    llm = load_engine("dpo", a, 4096)
    import torch
    router, specs = build_router(conds, its, layer, V, full, "cuda", torch.bfloat16)
    remove = router.install(llm, layer)
    todo = [(c[0], it) for it in its for c in conds]                        # kinds interleaved in the batch
    pids = {it["id"]: H.prompt_ids(tok, it["messages"]) for it in its}
    null = None
    if C.is_instruct():
        remove()
        null = null_check(llm, [pids[it["id"]] for it in its for _ in range(2)], layer, V["offset"][(1, layer)].shape[0],
                          "cuda", torch.bfloat16)
        remove = router.install(llm, layer)
    rows = H.generate_stream(llm, [pids[it["id"]] for _k, it in todo], [0] * len(todo),
                             {"temperature": 0.0, "top_p": 1.0, "top_k": -1}, max_tokens=128,
                             on_enqueue=lambda rids, idx: [router.assign(r, specs[(todo[i][0], todo[i][1]["id"])])
                                                           for r, i in zip(rids, idx)])
    router.verify()
    remove()
    vh = J.VHooks(llm)

    def score(kind, sel):
        """log p of the generated tokens, teacher-forced under the cleared single-hook path."""
        if kind == "patch":
            vh.set("patch", layer, prompts={it["id"]: (tuple(pids[it["id"]]), full[it["id"]][layer].astype(np.float32))
                                            for it in its})
        elif kind != "none":
            v = resolve(next(c for c in conds if c[0] == kind), 1, layer, V)[1]
            vh.set(kind, layer, **{"vec" if kind == "steer" else "unit": v})
        try:
            outs = llm.generate([{"prompt_token_ids": pids[todo[i][1]["id"]] + rows[i]["token_ids"]} for i in sel],
                                SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=0), use_tqdm=False)
        finally:
            vh.clear()
        res = []
        for i, o in zip(sel, outs):
            n0, g = len(pids[todo[i][1]["id"]]), rows[i]["token_ids"]
            res += [o.prompt_logprobs[n0 + j][t].logprob for j, t in enumerate(g)]
        return np.array(res)
    same, none = {}, {}
    for k in [c[0] for c in conds]:
        sel = [i for i, (kk, _it) in enumerate(todo) if kk == k]
        lp = np.array([x for i in sel for x in rows[i]["logprobs"]])
        same[k] = np.abs(lp - score(k, sel))
        none[k] = np.abs(lp - score("none", sel))
    out = {**check_verdict(same, none), "prep_sha": sha, "n_tokens": {k: len(v) for k, v in same.items()},
           "router_steps": router.prepared, "positions_checked_steps": router.checked}
    if null is not None:
        out["null_intervention"], out["pass"] = null, out["pass"] and null["pass"]
    p = root_dir() / "routing_check.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")
    R.log(f"F2 routing check: {json.dumps(out)}")
    if not out["pass"]:
        raise SystemExit("F2 routing check did not pass")
    return 0


# ---------------------------------------------------------------------------------------------------- gen / read
def gkey(cond, it, seed):
    return f"{cond}|{it['id']}|{seed}"


def stitch(tok, ids):
    """As M5: cut after the first EOS, decoded with special tokens kept. (text, number of tokens)"""
    if tok.eos_token_id in ids:
        ids = ids[:ids.index(tok.eos_token_id) + 1]
    return tok.decode(ids, skip_special_tokens=False), len(ids)


def gen(a, unit, root, h, V, sha, llm=None, stream=None):
    ck, layer = unit.split("_L")[0], int(unit.split("_L")[1])
    tok = H.load_tokenizer(*C.ckpt(ck))
    its, conds = items(a.limit), conditions(unit, V)
    index = {it["id"]: i for i, it in enumerate(items())}                 # seeds do not depend on --limit
    ga, gb = R.Progress(root / "gen_a.csv", h), R.Progress(root / "gen_b.csv", h)
    pids = {it["id"]: H.prompt_ids(tok, it["messages"]) for it in its}
    # seed by seed: if the job is cut short, every condition has the same seeds
    reqs = [(c, it, s) for s in range(a.seeds) for c in conds for it in its]
    todo = [x for x in reqs if gkey(x[0][0], x[1], x[2]) not in ga.done]
    capped = lambda: [x for x in reqs if is_continued(x[0]) and ga.done.get(gkey(x[0][0], x[1], x[2]), {}).get("finish") == "length"  # noqa: E731
                      and gkey(x[0][0], x[1], x[2]) not in gb.done]
    R.log(f"F2 {unit}: {len(reqs)} generations ({len(conds)} conditions x {len(its)} items x {a.seeds} seeds); "
          f"done {len(ga.done)}, continued {len(gb.done)}; prep {sha}")
    if not todo and not capped():
        return
    cache = os.environ.get("HF_HUB_CACHE") or os.environ.get("HF_HOME") or "."
    res = R.ResLog(180, dirs=[cache])
    full = load_full(layer) if any(c[1] == "patch" for c in conds) else {}
    if llm is None:
        R.preflight(2 * 15, dirs=[cache])
        llm = load_engine(ck, a, a.cap2)
        res.now(f"vLLM loaded (max_model_len {a.cap2})")
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    stream = stream or H.generate_stream
    t0, ntok = time.time(), [0]

    def pool(sel, prompts, seeds, caps, prog, name):
        router, specs = build_router(conds, its, layer, V, full, dev, torch.bfloat16)
        remove = router.install(llm, layer)

        def done(i, o):
            c, it, s = sel[i]
            ids = list(o["token_ids"])
            ntok[0] += len(ids)
            row = {"finish": o["finish_reason"], "n": len(ids), "prep_sha": sha}
            if name == "a" and o["finish_reason"] != "length":
                row["text"], row["n"] = stitch(tok, ids)
            else:
                row["ids"] = ids                                          # kept for the continuation / the stitch
            prog.add(gkey(c[0], it, s), row, time.time() - t0)
        try:
            stream(llm, prompts, seeds, SAMPLING, max_tokens=caps, on_done=done,
                   on_enqueue=lambda rids, idx: [router.assign(r, specs[(sel[i][0][0], sel[i][1]["id"])])
                                                 for r, i in zip(rids, idx)],
                   on_step=lambda: res.maybe(f"{unit} stage_{name} {len(prog.done)}/{len(reqs)} "
                                             f"{ntok[0] / max(time.time() - t0, 1):.0f} tok/s (finished)"))
            router.verify()
        finally:
            remove()
    if todo:
        pool(todo, [pids[it["id"]] for _c, it, _s in todo], [s * 1000 + index[it["id"]] for _c, it, s in todo],
             [min(a.cap1, a.cap2 - len(pids[it["id"]])) for _c, it, _s in todo], ga, "a")
    R.log(f"F2 {unit}: stage a done in {time.time() - t0:.0f}s; {len(capped())} capped generations to continue")
    cont, prompts, caps = [], [], []
    for c, it, s in capped():
        ids = ga.done[gkey(c[0], it, s)]["ids"]
        room = a.cap2 - len(pids[it["id"]]) - len(ids)
        if room <= 0:
            gb.add(gkey(c[0], it, s), {"finish": "length", "n": 0, "ids": [], "prep_sha": sha}, 0.0)
        else:
            cont.append((c, it, s))
            prompts.append(pids[it["id"]] + ids)
            caps.append(room)
    if cont:
        pool(cont, prompts, [SEED_B + s * 1000 + index[it["id"]] for _c, it, s in cont], caps, gb, "b")
    R.log(f"F2 {unit}: gen done in {time.time() - t0:.0f}s, {ntok[0]} tokens, {len(ga.done)} generations")


def final(tok, ra, rb, cont=True):
    """(text, n_new, finished, capped at stage a)"""
    if ra["finish"] != "length":
        return ra["text"], ra["n"], True, False
    if rb is None and not cont:                                          # unfinished at cap1 (fifteenth note)
        text, n = stitch(tok, ra["ids"])
        return text, n, False, True
    if rb is None:
        raise SystemExit("F2: a capped generation was not continued; rerun --stage gen")
    text, n = stitch(tok, ra["ids"] + rb["ids"])
    return text, n, rb["finish"] != "length", True


def measure(model, tok, it, text, n_new, fin, patch_store=None, patch_full=None, readout=True):
    """One generation's columns. Think: M5's measure. Instruct (amendment 19, section 2a): the same columns with the
    pre-answer text in the think block's place; 'closed' = the response ended on its own."""
    cap = n_new + 1 if fin else n_new                                    # the parser's cap: reached iff it never ended
    if not C.is_instruct():
        return M5.measure(model, tok, it, text, n_new, cap, patch_store, patch_full)
    text = END.sub("", text)
    pre, _post, _found = L.split_answer(text, it["parser_kind"])
    ans = L.strict(text, it["parser_kind"], n_new, cap, fin)
    row = {"think_tok": len(H.text_ids(tok, pre)), "closed": fin, "n_new": n_new, "status": ans["status"],
           "answer": None if ans["answer"] is None else str(ans["answer"]), "text": text}
    if it["component"] == "A" and readout:
        if patch_store is not None:
            patch_store.rows = [(0, patch_full[it["id"]])]
        ro = H.likert_readout(model, tok, it["messages"], think_text=pre)
        pr = ro[H.primary_variant(ro)].probs
        row.update({f"p_read_{j + 1}": float(pr[j]) for j in range(5)})
        row["read_ext"] = float(pr[0] + pr[4])
    return row


# ---------------------------------------------------------------------------------------------------- B1-I gate (Instruct)
GATE_SIMS, GATE_SEED, GATE_RANGE = 10_000, 20261024, 0.975
GATE_KEYS = ("extreme", "pre_tokens")


def baseline_values(rows):
    """{item: array [valid generations, 2]}: (answer is 1 or 5, pre-answer tokens), valid generations only (B1-I's rule).
    rows: (item id, valid, answer, pre-answer tokens)."""
    by = {}
    for iid, valid, ans, n in rows:
        if valid:
            by.setdefault(iid, []).append((float(int(ans) in (1, 5)), float(n)))
    return {i: np.array(v) for i, v in by.items()}


def rl_minus_dpo(x):
    """[extreme, pre_tokens]: mean over the shared wordings of (RL mean - DPO mean)."""
    ids = sorted(set(x["rlvr"]) & set(x["dpo"]))
    return np.mean([x["rlvr"][i].mean(0) - x["dpo"][i].mean(0) for i in ids], axis=0)


def simulate_no_change(b1, seeds, n_sims=GATE_SIMS, rng_seed=GATE_SEED):
    """[n_sims, 2]: (5-seed estimate) - (20-seed estimate) of RL - DPO when both are drawn from the same model, by
    resampling B1-I's generations per wording and checkpoint with replacement: `seeds` of them for the F2-I side and as
    many as B1-I has for the B1-I side, independently."""
    rng = np.random.default_rng(rng_seed)
    ids = sorted(set(b1["rlvr"]) & set(b1["dpo"]))
    tot = np.zeros((n_sims, 2))
    for ck, sign in (("rlvr", 1), ("dpo", -1)):
        for i in ids:
            v = b1[ck][i]
            for n, s in ((seeds, 1), (len(v), -1)):
                tot += sign * s * v[rng.integers(0, len(v), (n_sims, n))].mean(1)
    return tot / len(ids)


def reproduction_verdict(f2, b1, seeds=5, n_sims=GATE_SIMS):
    """f2, b1: {"rlvr": baseline_values, "dpo": baseline_values}. Pass iff, for sampled P(extreme) and for pre-answer tokens,
    F2-I's RL - DPO estimate lies inside B1-I's estimate + the central 97.5% range of simulate_no_change (second F2-I note
    of Dec 3). Per-checkpoint levels are reported."""
    est, ref = rl_minus_dpo(f2), rl_minus_dpo(b1)
    q = (1 - GATE_RANGE) / 2
    lo, hi = ref + np.quantile(simulate_no_change(b1, seeds, n_sims), [q, 1 - q], axis=0)
    out = {"rule": "RL - DPO baseline estimate inside the central 97.5% range expected from B1-I under no change, both quantities",
           "n_sims": n_sims, "seed": GATE_SEED, "seeds_f2": seeds}
    for k, key in enumerate(GATE_KEYS):
        out[key] = {"F2-I": float(est[k]), "B1-I": float(ref[k]), "range": [float(lo[k]), float(hi[k])],
                    "inside": bool(lo[k] - 1e-9 <= est[k] <= hi[k] + 1e-9),
                    "levels": {n: {ck: float(np.mean([v[:, k].mean() for v in x[ck].values()])) for ck in x}
                               for n, x in (("F2-I", f2), ("B1-I", b1))}}
    out["pass"] = all(out[key]["inside"] for key in GATE_KEYS)
    return out


def gate(a, V, sha):
    from .M3_settle import b1_traces
    tok = H.load_tokenizer(*C.ckpt("dpo"))
    A = [it for it in items() if it["component"] == "A"]
    f2, b1 = {}, {}
    for ck in ("rlvr", "dpo"):
        unit = f"{ck}_L{BASE_LAYER}"
        h = S.Store(NS, unit, job_config(a, unit, sha, V)).hash
        ga, gb = (R.Progress(root_dir() / f"{unit}__{h}" / f"gen_{x}.csv", h).done for x in "ab")
        rows = []
        for it in A:
            for s in range(a.seeds):                                         # the baseline condition only
                k = gkey(f"{ck}_base", it, s)
                if k not in ga:
                    raise SystemExit(f"F2-I gate: baseline generation {k} is missing (run --stage gen of {unit} first)")
                text, n, fin, _cap = final(tok, ga[k], gb.get(k))
                r = measure(None, tok, it, text, n, fin, readout=False)
                rows.append((it["id"], r["status"] == "valid" and r["answer"] is not None, r["answer"], r["think_tok"]))
        f2[ck] = baseline_values(rows)
        b1[ck] = baseline_values([(r["id"], True, r["answer_strict"], len(H.text_ids(tok, r["think_text"])))
                                  for r in b1_traces(ck)])
    out = {**reproduction_verdict(f2, b1, a.seeds), "prep_sha": sha}
    (root_dir() / GATE_FILES[1]).write_text(json.dumps(out, indent=1), encoding="utf-8")
    R.log(f"F2-I baseline reproduction of B1-I: {json.dumps(out)}")
    stop_if_failed()
    return 0


def stop_if_failed():
    """Instruct: a failed routing / null check or a failed B1-I gate stops F2-I until the PI decides (retries included)."""
    for f in GATE_FILES:
        p = root_dir() / f
        if p.exists() and not json.loads(p.read_text(encoding="utf-8"))["pass"]:
            raise SystemExit(f"F2-I STOPPED: {f} did not pass; no intervention outcome is read; goes to the PI")


def read(a, args, unit, root, h, st, V, meta, sha, hf=None):
    ck, layer = unit.split("_L")[0], int(unit.split("_L")[1])
    tok = H.load_tokenizer(*C.ckpt(ck))
    its, conds = items(a.limit), conditions(unit, V)
    ga, gb = R.Progress(root / "gen_a.csv", h), R.Progress(root / "gen_b.csv", h)
    prog = R.Progress(root / "read.csv", h)
    keys = [gkey(c[0], it, s) for c in conds for it in its for s in range(a.seeds)]
    missing = [k for k in keys if k not in ga.done]
    if missing:
        raise SystemExit(f"F2 {unit} read: {len(missing)} generations missing (run --stage gen first)")
    if any(r["prep_sha"] != sha for r in list(ga.done.values()) + list(gb.done.values())):
        raise SystemExit(f"F2 {unit} read: generations were made with other prep vectors than {sha}")
    if any(k not in prog.done for k in keys):
        full = load_full(layer) if any(c[1] == "patch" for c in conds) else None
        hf = hf or H.load_hf(*C.ckpt(ck))
        iv = M5.Intervene(hf)
        res = R.ResLog(180)
        for c in conds:
            t0, n = time.time(), 0
            for fold in (1, 2):
                todo = [(it, s) for it in its if fold_of(it) == fold for s in range(a.seeds)
                        if gkey(c[0], it, s) not in prog.done]
                if not todo:
                    continue
                kind, v = resolve(c, fold, layer, V)
                ps = pf = None
                if kind == "steer":
                    iv.steer(layer, v)
                elif kind == "ablate":
                    iv.ablate(layer, v)
                elif kind == "patch":
                    ps, pf = M5.PatchRows(), {i: x[layer] for i, x in full.items()}
                    iv.patch(layer, ps)
                for it, s in todo:
                    k = gkey(c[0], it, s)
                    text, n_new, fin, cap_a = final(tok, ga.done[k], gb.done.get(k), is_continued(c))
                    row = {"condition": c[0], "kind": c[1], "model": ck, "alpha": c[2], "rand": -1 if c[3] is None else c[3],
                           "layer": layer, "fold": fold, "id": it["id"], "component": it["component"], "seed": s,
                           "capped_32k": cap_a, "unresolved": not fin, "continued": k in gb.done,
                           **measure(hf, tok, it, text, n_new, fin, ps, pf)}
                    prog.add(k, row, time.time() - t0)
                    n += 1
                    res.maybe(f"{unit} read {len(prog.done)}/{len(keys)}")
                iv.clear()
            if n:
                R.log(f"F2 read {unit} {c[0]}: {n} in {time.time() - t0:.0f}s")
    rows = [prog.done[k] for k in keys]
    loc = st.write(0, 1, rows, model_repo=C.ckpt(ck)[0], model_sha=C.ckpt(ck)[1],
                   extra_meta={"env_report": args.env_report or {}, "prep": meta, "prep_sha": sha,
                               "capped_32k": sum(r["capped_32k"] for r in rows),
                               "not_continued": {"rule": "alpha = 2 random-direction controls, fifteenth note to amendment 18",
                                                 "n": sum(r["capped_32k"] and not r["continued"] for r in rows)},
                               "unresolved": sum(r["unresolved"] for r in rows)})
    print(f"wrote {loc}: {len(rows)} rows")


def run(args, load=None):
    a = args.job_args
    if C.is_instruct():
        stop_if_failed()
    if a.stage == "prep":
        return prep(a)
    if a.stage == "prep_patch":
        return prep_patch(a)
    if a.stage == "check":
        return check(a)
    if a.stage == "gate":
        if not C.is_instruct():
            raise SystemExit("F2: the B1-I gate is Instruct only (amendment 19)")
        V, _meta, sha = load_vectors()
        return gate(a, V, sha)
    if not a.unit:
        raise SystemExit("F2: --unit is required for gen / read")
    if C.is_instruct() and a.unit in PATCH_UNITS:
        raise SystemExit("F2-I has no patch-only units (amendment 19 registers layers 15, 19 and 23)")
    V, meta, sha = load_vectors()
    st = S.Store(NS, a.unit, job_config(a, a.unit, sha, V))
    if st.done(0):
        print(f"F2 {a.unit} exists; skipping")
        return 0
    root = root_dir() / f"{a.unit}__{st.hash}"
    if a.stage == "gen":
        gen(a, a.unit, root, st.hash, V, sha)
    else:
        if C.is_instruct() and a.limit is None and not (root_dir() / GATE_FILES[1]).exists():
            raise SystemExit("F2-I: no readout before the B1-I gate has passed (--stage gate)")
        read(a, args, a.unit, root, st.hash, st, V, meta, sha)
    return 0
