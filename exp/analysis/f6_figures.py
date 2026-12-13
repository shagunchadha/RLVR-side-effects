"""F6: the paper's three figures rebuilt from stored data, with a 95% bootstrap CI on every point (registration
amendment 18, F6; eighteenth note).

    HF_REPO=<owner>/rlvr-se-runs python -m exp.analysis.f6_figures
        -> results/eacl_revision_1/figures/{fig1_dose,fig2_prefix_swap,fig3_trajectory_ablation}[_postfreeze].{pdf,png}
           and values.csv (every plotted value)

First every submitted point is checked against the paper's printed figure or the committed summary; a mismatch stops the
script before any interval is computed.
"""
import collections
import csv
import re

import numpy as np

from . import b5_summary as B5
from . import f2_summary as F2
from . import m3_summary as M3
from . import sprint_common as C
from .m2_summary import unit

OUT = C.ROOT / "results" / "eacl_revision_1" / "figures"
RLVR, DPO, GRAY, INK = "#d55e00", "#0072b2", "#7a7a7a", "#222222"          # the submitted figures' colours
SFT = "#009e73"                                                           # Okabe-Ito green, next to the two above
SFT_B1_ARM = "18e84e7e54cd"                                               # B1 sft__sys-dpo_default main arm
STEPS = [int(s.split("_")[1]) for s in B5.STEPS]
A_COLS = ["id", "seed", "status", "answer_strict", "think_tokens", "p_read_1", "p_read_5", "read_primary"]
D_COLS = ["id", "seed", "status", "think_tokens", "correct"]
# numbers printed on the submitted figures (PDF, checked by eye)
PAPER2 = {("A", "rlvr", "rlvr"): 849, ("A", "rlvr", "dpo"): 242, ("A", "dpo", "rlvr"): 916, ("A", "dpo", "dpo"): 291,
          ("D", "rlvr", "rlvr"): 260, ("D", "rlvr", "dpo"): 199, ("D", "dpo", "rlvr"): 301, ("D", "dpo", "dpo"): 250}
PAPER3B = {"rlvr_base_s0": 1175, "rlvr_base_s1": 1382, "rlvr_ablate_backtrack": 506, "dpo_base_s0": 523}
PAPER3C = {"rlvr_base_s0": 0.37, "rlvr_base_s1": 0.46, "rlvr_ablate_backtrack": 0.50, "dpo_base_s0": 0.14}


# ------------------------------------------------------------------------------------------------ data: {unit: value}
def fig1_data():
    A = {f.parts[-3].split("@")[1].split("__")[0]: B5.a_measures(C.read(f, A_COLS)) for f in C.fetch("runs/B5/")}
    D = {f.parts[-3].split("@")[1]: B5.d_measures(C.read(f, D_COLS)) for f in C.fetch("runs/B5D/")}
    dpo = B5.a_measures(C.read(C.fetch("runs/B1/dpo__sys-own/")[0], A_COLS))
    # SFT given DPO's system prompt, B1 main arm (0.6/0.95, 20 seeds); added for the review pass (PI, Dec 13)
    sft_f = [f for f in C.fetch("runs/B1/sft__sys-dpo_default/") if f.parts[-2] == SFT_B1_ARM]
    if len(sft_f) != 1:
        raise SystemExit(f"F6: expected one B1 SFT main-arm shard, found {len(sft_f)}")
    sft = B5.a_measures(C.read(sft_f[0], A_COLS))
    ref = B5.d_measures([r for f in C.fetch("runs/eacl_revision_1/B5D/") for r in C.read(f, D_COLS)])
    pts = B5.STEPS + ("main",)
    return {"ext": [A[s]["rext"] for s in pts], "lenA": [A[s]["len"] for s in pts], "lenD": [D[s]["len"] for s in pts],
            "dpo_ext": dpo["rext"], "sft_ext": sft["rext"], "dpo_lenA": dpo["len"], "dpo_lenD": ref["len"]}


def fig2_data():
    import pyarrow.parquet as pq
    rows = [r for f in C.fetch("runs/PH/") for r in pq.read_table(
        f, columns=["cont_ckpt", "prefix_src", "id", "component", "cut", "remaining_think_tok"]).to_pylist()]
    out = {}
    for comp in "AD":
        cell = collections.defaultdict(lambda: collections.defaultdict(list))
        for r in rows:
            if r["component"] == comp and abs(r["cut"] - 0.5) < 1e-9:
                cell[(r["prefix_src"], r["cont_ckpt"])][unit(r)].append(r["remaining_think_tok"])
        us = set.intersection(*[set(v) for v in cell.values()])
        if len(cell) != 4:
            raise SystemExit("F6: PH does not have all four cells")
        for k, v in cell.items():
            out[(comp, *k)] = {u: float(np.mean(v[u])) for u in us}
    return out


def fig3a_data():
    D = M3.load()
    T = {}
    for ck in ("rlvr", "dpo"):
        acc = collections.defaultdict(lambda: collections.defaultdict(list))
        for r in D[ck]["rows"]:
            if r["component"] == "A":
                for k, v in enumerate(M3.binned(r, M3.ext_seq(r))):
                    if v is not None:
                        acc[k][r["id"]].append(v)
        T[ck] = [{u: float(np.mean(v)) for u, v in acc[k].items()} for k in range(M3.NB)]
    return T


def fig3bc_submitted():
    rows = [r for r in C.read(C.fetch("runs/M5/")[0], ["condition", "id", "component", "think_tok", "read_ext"]) if r["component"] == "A"]
    return {c: ({r["id"]: float(r["think_tok"]) for r in rows if r["condition"] == c},
                {r["id"]: float(r["read_ext"]) for r in rows if r["condition"] == c and r["read_ext"] is not None}) for c in PAPER3B}


def fig3bc_f2():
    rows = F2.load_units([19])[0]
    by = collections.defaultdict(list)
    for r in rows:
        by[r["condition"]].append(r)
    val = {}
    for c in ("rlvr_base", "rlvr_ablate_backtrack", "dpo_base"):
        val[c] = tuple(F2.item_means(by[c], k, "A") for k in ("lenA", "rext"))
    rd = [tuple(F2.item_means(by[f"rlvr_ablate_rand{j}"], k, "A") for k in ("lenA", "rext")) for j in range(F2.N_RAND)]
    val["rlvr_ablate_random"] = tuple({u: float(np.mean([x[i][u] for x in rd])) for u in set.intersection(*[set(x[i]) for x in rd])}
                                      for i in (0, 1))
    return val


# ------------------------------------------------------------------------------------------------ reproduction check
def mean(d):
    return float(np.mean(list(d.values())))


def check(f1, f2, f3a, f3b):
    """Every submitted point against the paper's printed value or the committed summary. Returns the number checked."""
    bad, n = [], 0

    def eq(name, got, want, nd):
        nonlocal n
        n += 1
        if abs(got - want) > 0.5 * 10 ** -nd + 1e-9:                       # equal as printed; an exact tie may round either way
            bad.append((name, got, want))
    md = (C.ROOT / "results/sprint/B5/summary.md").read_text(encoding="utf-8")
    for i, s in enumerate(B5.STEPS + ("main",)):
        c = [x.strip() for x in re.search(rf"^\| {s} \|.*$", md, re.M).group(0).strip("| ").split("|")]
        eq(f"fig1 {s} A tokens", mean(f1["lenA"][i]), float(c[1]), 0)
        eq(f"fig1 {s} readout", mean(f1["ext"][i]), float(c[3]), 3)
        eq(f"fig1 {s} D tokens", mean(f1["lenD"][i]), float(c[4]), 0)
    c = [x.strip() for x in re.search(r"^\| DPO \(B1.*$", md, re.M).group(0).strip("| ").split("|")]
    eq("fig1 DPO A tokens", mean(f1["dpo_lenA"]), float(c[1]), 0)
    eq("fig1 DPO readout", mean(f1["dpo_ext"]), float(c[3]), 3)
    for k, v in PAPER2.items():
        eq(f"fig2 {k}", mean(f2[k]), v, 0)
    md = (C.ROOT / "results/sprint/M3/summary.md").read_text(encoding="utf-8")
    for k in range(M3.NB):
        c = [x.strip() for x in re.search(rf"^\| {k * 10}–{k * 10 + 10}% \|.*$", md, re.M).group(0).strip("| ").split("|")]
        eq(f"fig3a RLVR bin {k}", mean(f3a["rlvr"][k]), float(c[1]), 3)
        eq(f"fig3a DPO bin {k}", mean(f3a["dpo"][k]), float(c[2]), 3)
    for c_ in PAPER3B:
        eq(f"fig3b {c_}", mean(f3b[c_][0]), PAPER3B[c_], 0)
        eq(f"fig3c {c_}", mean(f3b[c_][1]), PAPER3C[c_], 2)
    if bad:
        raise SystemExit(f"F6: {len(bad)} of {n} rebuilt points do not reproduce the submitted figures: {bad}")
    return n


# ------------------------------------------------------------------------------------------------ drawing
VALUES = []


def ci(d, label, fig, panel, series, x):
    m, lo, hi = C.ci_mean([d[u] for u in sorted(d)], f"F6|{label}")
    VALUES.append({"figure": fig, "panel": panel, "series": series, "x": x, "mean": m, "lo": lo, "hi": hi, "units": len(d)})
    return m, lo, hi


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
                         "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                         "legend.fontsize": 7.5, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.edgecolor": INK,
                         "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                         "pdf.fonttype": 42, "hatch.linewidth": 1.0})
    return plt


def legend(a, **kw):
    """RLVR first, bands and reference lines after it."""
    h, lb = a.get_legend_handles_labels()
    o = sorted(range(len(lb)), key=lambda i: (not lb[i].startswith("RLVR") or "95%" in lb[i], "95%" in lb[i]))
    a.legend([h[i] for i in o], [lb[i] for i in o], frameon=False, loc="upper left", labelspacing=0.25, handlelength=2.2, **kw)


def save(fig, name):
    for a in fig.axes:
        for t in a.get_xticklabels():
            t.set_linespacing(0.85)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=300)


def err(v):
    v = np.array(v)
    return np.array([v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]])


def draw1(plt, d, post):
    name = "fig1_dose" + ("_postfreeze" if post else "")
    fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.35), gridspec_kw={"wspace": 0.3})
    xs, xf = np.array(STEPS, float), 2500.0

    def line(a, vals, key, color, marker, label, ls="-"):
        v = [ci(x, f"fig1|{key}|{i}", name, "ab"[a is ax[1]], label, (STEPS + ["final"])[i]) for i, x in enumerate(vals)]
        e = err(v)
        a.errorbar(xs, [x[0] for x in v[:-1]], yerr=e[:, :-1], color=color, marker=marker, ms=4, lw=1.5, elinewidth=0.9, capsize=1.8, ls=ls, label=label, zorder=3)
        a.errorbar([xf], [v[-1][0]], yerr=e[:, -1:], color=color, marker="D", ms=4.5, mfc="white", mew=1.3, elinewidth=0.9, capsize=1.8, ls="none", zorder=3)

    def ref(a, vals, key, color, label, ls):
        m, lo, hi = ci(vals, f"fig1|{key}", name, "ab"[a is ax[1]], label, "all")
        a.axhspan(lo, hi, color=color, alpha=0.13, lw=0, zorder=1)
        a.axhline(m, color=color, ls=ls, lw=1.3, label=label, zorder=2)
    line(ax[0], d["ext"], "ext", RLVR, "o", "RLVR")
    ref(ax[0], d["dpo_ext"], "dpo_ext", DPO, "DPO", "--")
    ref(ax[0], d["sft_ext"], "sft_ext", SFT, "SFT (DPO's prompt)", ":")
    line(ax[1], d["lenA"], "lenA", RLVR, "o", "RLVR, self-report")
    line(ax[1], d["lenD"], "lenD", GRAY, "s", "RLVR, commonsense")
    ref(ax[1], d["dpo_lenA"], "dpo_lenA", DPO, "DPO, self-report", "--")
    if post:
        ref(ax[1], d["dpo_lenD"], "dpo_lenD", GRAY, "DPO, commonsense", ":")
    for a in ax:
        a.set_xscale("log")
        a.set_xticks([25, 75, 250, 775, 1375, xf], ["25", "75", "250", "775", "1375", "final"])
        a.minorticks_off()
        a.set_xlabel("RL step (log scale)")
        a.set_xlim(20, 3150)
    ax[0].set_title("(a) Extremity")
    ax[0].set_ylabel("Extreme share on self-report\nP(1)+P(5)")
    ax[0].set_ylim(0.0, 0.66)
    ax[1].set_title("(b) Reasoning length")
    ax[1].set_ylabel("Mean reasoning tokens")
    ax[1].set_ylim(0, 1700)
    legend(ax[0], ncol=3, columnspacing=0.9)
    legend(ax[1])
    save(fig, name)
    plt.close(fig)


def bars(a, vals, labels, colors, styles, nd, pad):
    for i, (v, c, s) in enumerate(zip(vals, colors, styles)):
        kw = {"facecolor": c} if s == "solid" else {"facecolor": "white", "edgecolor": c, "hatch": "////", "lw": 1.1} if s == "hatch" else {"facecolor": c, "alpha": 0.5}
        a.bar(i, v[0], width=0.7, zorder=2, **kw)
        a.errorbar(i, v[0], yerr=[[v[0] - v[1]], [v[2] - v[0]]], color=INK, elinewidth=0.9, capsize=2, ls="none", zorder=4)
        a.text(i, v[2] + pad, f"{v[0]:.{nd}f}", ha="center", va="bottom", fontsize=7.5)
    a.set_xticks(range(len(labels)), labels, fontsize=6.2)
    a.grid(axis="x", visible=False)


def draw2(plt, d):
    name = "fig2_prefix_swap"
    fig, ax = plt.subplots(1, 2, figsize=(3.35, 2.35), sharey=True, gridspec_kw={"wspace": 0.06})
    for a, comp, title in zip(ax, "AD", ("Self-report", "Commonsense")):
        for i, src in enumerate(("rlvr", "dpo")):
            for j, (cont, col) in enumerate((("rlvr", RLVR), ("dpo", DPO))):
                v = ci(d[(comp, src, cont)], f"fig2|{comp}|{src}|{cont}", name, title, f"{cont.upper()} continues", f"{src.upper()}'s prefix")
                x = i + (j - 0.5) * 0.38
                a.bar(x, v[0], width=0.35, color=col, zorder=2, label=f"{cont.upper()} continues" if i == 0 else None)
                a.errorbar(x, v[0], yerr=[[v[0] - v[1]], [v[2] - v[0]]], color=INK, elinewidth=0.9, capsize=2, ls="none", zorder=4)
                a.text(x, v[2] + 15, f"{v[0]:.0f}", ha="center", va="bottom", fontsize=7)
        a.set_xticks([0, 1], ["RLVR's\nprefix", "DPO's\nprefix"])
        a.set_title(title)
        a.grid(axis="x", visible=False)
        a.set_ylim(0, 1250)
    ax[0].set_ylabel("Remaining reasoning tokens")
    h, lb = ax[0].get_legend_handles_labels()
    fig.legend(h, lb, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.52, 1.09), columnspacing=1.5, handlelength=1.1)
    save(fig, name)
    plt.close(fig)


def draw3(plt, T, bc, post):
    name = "fig3_trajectory_ablation" + ("_postfreeze" if post else "")
    fig, ax = plt.subplots(1, 3, figsize=(6.9, 2.45), gridspec_kw={"wspace": 0.42, "width_ratios": [1.35, 1, 1]})
    x = np.arange(M3.NB) * 10 + 5.0
    V = {}
    for ck, col, dx in (("rlvr", RLVR, 0.5), ("dpo", DPO, -0.5)):
        V[ck] = v = [ci(T[ck][k], f"fig3a|{ck}|{k}", name, "a", ck.upper(), f"{k * 10}-{k * 10 + 10}%") for k in range(M3.NB)]
        ax[0].errorbar(x + dx, [q[0] for q in v], yerr=err(v), color=col, marker="o", ms=3.6, lw=1.5, elinewidth=0.9, capsize=1.6, label=ck.upper(), zorder=3)
    band = [C.paired(T["rlvr"][k], T["dpo"][k], f"M3|traj|{k}") for k in range(M3.NB)]
    dm = np.array([q[0] for q in V["dpo"]])
    lo, hi = dm + [b["lo"] for b in band], dm + [b["hi"] for b in band]
    for k, b in enumerate(band):
        VALUES.append({"figure": name, "panel": "a", "series": "RLVR - DPO (band)", "x": f"{k * 10}-{k * 10 + 10}%", "mean": b["mean"], "lo": b["lo"], "hi": b["hi"], "units": b["n"]})
    ax[0].fill_between(x, lo, hi, color=RLVR, alpha=0.14, lw=0, label="RLVR − DPO, 95% CI", zorder=1)
    ax[0].set_xlim(0, 100)
    ax[0].set_ylim(0, 0.42)
    ax[0].set_xlabel("Position in reasoning trace (%)")
    ax[0].set_ylabel("Extreme share if stopped here")
    ax[0].set_title("(a) During reasoning")
    legend(ax[0])
    if post:
        cs = ["rlvr_base", "rlvr_ablate_backtrack", "rlvr_ablate_random", "dpo_base"]
        lb = ["RLVR", "RLVR\nablated", "RLVR\nrandom\nablated", "DPO"]
        co, st = [RLVR, RLVR, GRAY, DPO], ["solid", "hatch", "hatch", "solid"]
    else:
        cs = list(PAPER3B)
        lb, co, st = ["RLVR", "RLVR\nseed 2", "RLVR\nablated", "DPO"], [RLVR, RLVR, RLVR, DPO], ["solid", "light", "hatch", "solid"]
    for i, (title, yl, nd, pad, top) in enumerate((("(b) Length", "Self-report reasoning tokens", 0, 25, 2150), ("(c) Extremity", "Extreme share P(1)+P(5)", 2, 0.01, 0.8))):
        v = [ci(bc[c][i], f"fig3{'bc'[i]}|{'f2' if post else 'm5'}|{c}", name, "bc"[i], c, "") for c in cs]
        bars(ax[i + 1], v, lb, co, st, nd, pad)
        ax[i + 1].set_title(title)
        ax[i + 1].set_ylabel(yl)
        ax[i + 1].set_ylim(0, top)
    save(fig, name)
    plt.close(fig)


def main():
    f1, f2, f3a, f3b = fig1_data(), fig2_data(), fig3a_data(), fig3bc_submitted()
    n = check(f1, f2, f3a, f3b)
    print(f"reproduction check: all {n} submitted points match")
    plt = style()
    draw1(plt, f1, False)
    draw1(plt, f1, True)
    draw2(plt, f2)
    draw3(plt, f3a, f3b, False)
    draw3(plt, f3a, fig3bc_f2(), True)
    with open(OUT / "values.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(VALUES[0]), lineterminator="\n")
        w.writeheader()
        w.writerows({**v, **{k: f"{v[k]:.6g}" for k in ("mean", "lo", "hi")}} for v in VALUES)
    for v in VALUES:
        print(v["figure"], v["panel"], v["series"], v["x"], f"{v['mean']:.4g} [{v['lo']:.4g}, {v['hi']:.4g}] n={v['units']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
