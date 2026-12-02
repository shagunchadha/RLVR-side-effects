"""F5: M6 (linear CKA) rerun so that its registered bootstrap intervals exist (registration amendment 18, F5; amendment 13).

    python -m exp.run --job F5 [M6's arguments]

Protocol, inputs, positions, layers and activations are M6's own code (exp/jobs/M6_cka.py). The submitted shard lost the
A - D intervals because store.write took its columns from the first row (fixed since). Three things are new:
  - the CKA arithmetic runs in torch float64 on the GPU (M6: numpy float64 on the CPU, about 2.7 h of bootstrap), with
    the same formula and M6's own random draws in M6's order;
  - added (exploratory, registered in F5): the difference of the A - D gaps, (DPO<->RLVR) - (SFT<->DPO), per position and
    layer (set 'A-D, pair difference'). Both pairs use the same resampled prompts: default_rng(20261024) per cell;
  - the written shard is read back, and the job fails if an interval is missing.
Columns: pair, set, position, layer, cka, diff, ci_lo, ci_hi.
"""
import numpy as np

from .. import config as C
from .. import harness as H
from .. import store as S
from . import M6_cka as M6

PAIRS = (("dpo", "rlvr"), ("sft", "dpo"))
DOD = "dpo-rlvr minus sft-dpo"


def add_args(p):
    M6.add_args(p)


def job_config(a):
    return {**M6.job_config(a), "job": "F5", "cka_backend": "torch float64", "pair_difference": "shared prompt resamples, "
            "default_rng(20261024) per position and layer", "version": 1}


def cka(K, L):
    """M6.cka_gram on torch tensors."""
    def c(M):
        return M - M.mean(0, keepdim=True) - M.mean(1, keepdim=True) + M.mean()
    Kc, Lc = c(K), c(L)
    return float((Kc * Lc).sum() / ((Kc * Kc).sum() * (Lc * Lc).sum()).sqrt())


def run(args, load=None, tok=None):
    import torch
    a = args.job_args
    st = S.Store("eacl_revision_1/F5", "ladder", job_config(a))
    if st.done(0):
        print("F5 exists; skipping")
        return 0
    load = load or (lambda ck: H.load_hf(*C.ckpt(ck)))
    tok = tok or H.load_tokenizer(*C.ckpt("dpo"))
    ps = M6.prompts()[: a.limit] if a.limit else M6.prompts()
    Z, res = M6.activations(a, ps, tok, load, st.hash)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sets = np.array([s for s, _, _ in ps])
    rng = np.random.default_rng(20261024)
    rows, grams = [], {}

    def ckas(pair, pos, li, s, pick=None):
        K, L, n, t = grams[(pair, pos, li, s)]
        if pick is None:
            return cka(K, L)
        rr = torch.as_tensor((pick[:, None] * t + np.arange(t)[None, :]).reshape(-1), device=dev)
        return cka(K[rr][:, rr], L[rr][:, rr])

    def interval(bs):
        return {"ci_lo": float(np.percentile(bs, 2.5)), "ci_hi": float(np.percentile(bs, 97.5))}
    for pair in PAIRS:
        for pos in ("pe", "th"):
            for li in a.layers:
                X, Y = (torch.as_tensor(Z[ck][f"{pos}_{li}"].astype(np.float64), device=dev) for ck in pair)
                t = 1 if pos == "pe" else X.shape[1]
                for s in M6.SETS:
                    idx = np.where(sets == s)[0]
                    if len(idx) < 3:
                        continue
                    i = torch.as_tensor(idx, device=dev)
                    Xs, Ys = X[i].reshape(-1, X.shape[-1]), Y[i].reshape(-1, Y.shape[-1])
                    grams[(pair, pos, li, s)] = (Xs @ Xs.T, Ys @ Ys.T, len(idx), t)
                    rows.append({"pair": "-".join(pair), "set": s, "position": pos, "layer": li, "cka": ckas(pair, pos, li, s)})
                if (pair, pos, li, "A") in grams and (pair, pos, li, "other_det") in grams:
                    nA, nD = (grams[(pair, pos, li, s)][2] for s in ("A", "other_det"))
                    bs = [ckas(pair, pos, li, "A", rng.integers(0, nA, nA)) -
                          ckas(pair, pos, li, "other_det", rng.integers(0, nD, nD)) for _ in range(a.boot)]
                    rows.append({"pair": "-".join(pair), "set": "A-D", "position": pos, "layer": li, "cka": None,
                                 "diff": ckas(pair, pos, li, "A") - ckas(pair, pos, li, "other_det"), **interval(bs)})
                for s in ("self_det", "other_indet"):                     # only A and D are resampled
                    grams.pop((pair, pos, li, s), None)
                res.maybe(f"cka {pair} {pos} L{li}")
    for pos in ("pe", "th"):
        for li in a.layers:
            if any((p, pos, li, s) not in grams for p in PAIRS for s in ("A", "other_det")):
                continue
            g = np.random.default_rng(20261024)
            nA, nD = (grams[(PAIRS[0], pos, li, s)][2] for s in ("A", "other_det"))

            def dod(pa=None, pd=None):
                x = [ckas(p, pos, li, "A", pa) - ckas(p, pos, li, "other_det", pd) for p in PAIRS]
                return x[0] - x[1]
            bs = [dod(g.integers(0, nA, nA), g.integers(0, nD, nD)) for _ in range(a.boot)]
            rows.append({"pair": DOD, "set": "A-D", "position": pos, "layer": li, "cka": None, "diff": dod(), **interval(bs)})
            res.maybe(f"pair difference {pos} L{li}")
    res.now("done")
    loc = st.write(0, 1, rows, model_repo=";".join(C.ckpt(k)[0] for k in C.THINK_LADDER),
                   model_sha=";".join(C.ckpt(k)[1] for k in C.THINK_LADDER), extra_meta={"env_report": args.env_report or {}})
    back = st.read(0)
    back = back.to_pylist() if hasattr(back, "to_pylist") else back
    bad = [r for r in back if r["set"] == "A-D" and any(r.get(k) is None for k in ("diff", "ci_lo", "ci_hi"))]
    if bad or len(back) != len(rows):
        raise SystemExit(f"F5: the written shard lost data ({len(back)} of {len(rows)} rows, {len(bad)} without intervals)")
    print(f"wrote {loc}: {len(rows)} rows, every A-D row with its interval")
    return 0
