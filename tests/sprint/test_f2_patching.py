"""F2 patching table (sixteenth note to amendment 18): the fixed rule and the A - D difference."""
import numpy as np

from exp.analysis import f2_patching as P


def rows(dA, dD, ext=0.5, seed0=0):
    r = np.random.default_rng(seed0)
    out = []
    for comp, n, d in (("A", 48, dA), ("D", 50, dD)):
        for i in range(n):
            for s in range(5):
                out.append({"id": f"{comp}{i}", "component": comp, "seed": s, "think_tok": 500 + d + 20 * r.standard_normal(),
                            "closed": True, "read_ext": ext if comp == "A" else None, "status": "valid", "answer": "5",
                            "capped_32k": False, "unresolved": False})
    return out


def test_rule_and_report():
    base = rows(0, 0)
    J = {4: P.layer_row(rows(300, 50, 0.6, 1), base, 4), 11: P.layer_row(rows(100, 100, 0.5, 2), base, 11),
         15: P.layer_row(rows(0, -200, 0.5, 3), base, 15)}
    assert abs(J[4]["AmD"]["mean"] - 250) < 10 and abs(J[4]["rext"]["mean"] - 0.1) < 1e-9
    assert J[4]["lengthens"] and J[4]["more_than_commonsense"]
    assert J[11]["lengthens"] and J[11]["AmD"]["hi"] < 20
    assert J[15]["more_than_commonsense"] and J[15]["lenA"]["hi"] < 20
    t = P.report(J, [])
    assert "| 4 | +" in t and J[4]["counts"]["n"] == [240, 250]


def test_a_minus_d_interval_width():
    r = np.random.default_rng(0)
    a, d = {i: x for i, x in enumerate(r.normal(10, 5, 48))}, {i: x for i, x in enumerate(r.normal(0, 5, 50))}
    q = P.a_minus_d(a, d, "t")
    se = np.hypot(np.std(list(a.values())) / 48 ** 0.5, np.std(list(d.values())) / 50 ** 0.5)
    assert abs((q["hi"] - q["lo"]) / (2 * 1.96 * se) - 1) < 0.1
