"""exp.analysis.f6_bh / f6_figures: BH values and the reproduction check (CPU, no network)."""
import numpy as np
import pytest

from exp.analysis import f6_bh, f6_figures


def test_bh_known_values():
    p = [0.01, 0.04, 0.03, 0.005]
    assert np.allclose(f6_bh.bh(p), [0.02, 0.04, 0.04, 0.02])
    assert f6_bh.bh([]) == [] and f6_bh.bh([0.3]) == [0.3] and f6_bh.bh([1.0, 1.0]) == [1.0, 1.0]
    from scipy.stats import false_discovery_control
    q = np.random.default_rng(0).uniform(size=20)
    assert np.allclose(f6_bh.bh(q), false_discovery_control(q))
    holm = f6_bh.CM.AN.S.holm(list(q))
    assert all(b <= h + 1e-12 for b, h in zip(f6_bh.bh(q), holm))


def test_reproduction_check_stops_on_a_mismatch():
    F = f6_figures
    md = {s: None for s in F.B5.STEPS}
    assert len(md) == 8
    f2 = {k: {"u": float(v)} for k, v in F.PAPER2.items()}
    f2[("A", "rlvr", "rlvr")] = {"u": 850.0}
    f1 = {"ext": [{"u": 0.0}] * 9, "lenA": [{"u": 0.0}] * 9, "lenD": [{"u": 0.0}] * 9, "dpo_ext": {"u": 0.0}, "dpo_lenA": {"u": 0.0}}
    f3a = {c: [{"u": 0.0}] * 10 for c in ("rlvr", "dpo")}
    f3b = {c: ({"u": float(F.PAPER3B[c])}, {"u": F.PAPER3C[c]}) for c in F.PAPER3B}
    with pytest.raises(SystemExit, match="fig2 .'A', 'rlvr', 'rlvr'.*850"):
        F.check(f1, f2, f3a, f3b)
