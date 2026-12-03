"""exp.jobs.F5_cka: the GPU-arithmetic rerun of M6 gives M6's own values and intervals, and stores them (CPU, tiny models)."""
import argparse
import types

import numpy as np
import pytest

from exp.analysis import f5_summary as FS
from exp.jobs import F5_cka as F5
from exp.jobs import M6_cka as M6


def test_f5_equals_m6_and_keeps_intervals(tmp_path, tiny_tok, tiny_model, tiny_model_b, monkeypatch):
    pytest.importorskip("torch")
    import pyarrow.parquet as pq
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path / "store"))
    monkeypatch.setenv("STORE", "local")
    monkeypatch.setenv("M6_WORK", str(tmp_path / "work"))
    ps = M6.prompts()
    keep = [i for s in M6.SETS for i in [j for j, p in enumerate(ps) if p[0] == s][:10]]
    monkeypatch.setattr(M6, "prompts", lambda: [ps[i] for i in keep])
    ja = argparse.Namespace(layers=[0, 1], think=3, boot=12, limit=None)
    args = types.SimpleNamespace(job_args=ja, env_report=None)
    load = lambda ck: tiny_model_b if ck == "rlvr" else tiny_model  # noqa: E731
    assert M6.run(args, load=load, tok=tiny_tok) == 0 and F5.run(args, load=load, tok=tiny_tok) == 0
    sh = {p.parts[-4] if "F5" not in str(p) else "F5": pq.read_table(p).to_pylist() for p in (tmp_path / "store").rglob("shard_000.parquet")}
    m6, f5 = next(v for k, v in sh.items() if k != "F5"), sh["F5"]
    key = lambda r: (r["pair"], r["set"], r["position"], r["layer"])  # noqa: E731
    f = {key(r): r for r in f5}
    for r in m6:
        for c in ("cka", "diff", "ci_lo", "ci_hi"):
            assert (r[c] is None) == (f[key(r)][c] is None)
            assert r[c] is None or abs(r[c] - f[key(r)][c]) < 1e-9, (key(r), c)
    for pos in ("pe", "th"):
        for li in (0, 1):
            a, b, d = (f[(p, "A-D", pos, li)] for p in ("dpo-rlvr", "sft-dpo", F5.DOD))
            assert abs(d["diff"] - (a["diff"] - b["diff"])) < 1e-12 and d["ci_lo"] <= d["ci_hi"]
    assert len(f5) == len(m6) + 4


def test_verdict():
    neg, zero = {"ci_lo": -2, "ci_hi": -1}, {"ci_lo": -1, "ci_hi": 1}
    d = {(p, "pe", li): (neg if p == "dpo-rlvr" else zero) for p in ("dpo-rlvr", "sft-dpo") for li in FS.LATE}
    assert FS.verdict(d, "pe") == ("result", True, True)
    assert FS.verdict({**d, ("sft-dpo", "pe", 19): neg}, "pe")[0] == "not supported"
    assert FS.verdict({**d, ("dpo-rlvr", "pe", 29): zero}, "pe")[0] == "not supported"
    assert np.isfinite(FS.TOL)
