"""Figure 4 of paper_v2: the main RL - DPO effects on Olmo 3 7B Think and Olmo 3 7B Instruct, with 95% CIs.

    python -m exp.analysis.fig4_instruct
        -> results/eacl_revision_1/figures/fig4_think_vs_instruct.{pdf,png}

Plotting only; no new statistic. Think values are the committed registered estimates (as printed in paper_v2).
Instruct values are read from the final Instruct table (replication_rows.json at commit INSTRUCT_COMMIT on the
Instruct branch), and the script stops if they differ from the values written in paper_v2's text.
"""
import json
import subprocess

from .f6_figures import INK, OUT, save, style

INSTRUCT_COMMIT = "d97fe99b003c28cecb015b0ed1e80749cb4dc76b"   # final Instruct audit fixes (Dec 11)
ROWS = "results/eacl_revision_1_instruct/replication_rows.json"
THINK_COL, INSTRUCT_COL = "#d55e00", "#7a5fa8"               # validated pair (dataviz validator, light, all checks pass)

# panel title, y label, Think estimate [lo, hi] (source), Instruct row id, value as printed in paper_v2, decimals
PANELS = [
    ("(a) Extreme, self-report", "RL $-$ DPO, share", (0.181, 0.131, 0.233), "B1-H1", -0.007, 3),   # B1
    ("(b) Extreme, IPIP-NEO-120", "RL $-$ DPO, share", (0.095, 0.055, 0.138), "B8-extreme", 0.001, 3),  # B8
    ("(c) Self-report excess", "tokens", (1149, 942, 1353), "B3-H2", -95, 0),           # B3 H2
    ("(d) No-fixed-answer effect", "tokens", (626, 500, 768), "B2-indet", 0.5, 1),           # B2
]


def instruct_rows():
    txt = subprocess.run(["git", "show", f"{INSTRUCT_COMMIT}:{ROWS}"], capture_output=True, text=True, check=True,
                         encoding="utf-8").stdout
    return {r["id"]: r for r in json.loads(txt)}


def main():
    rows = instruct_rows()
    vals = []
    for title, ylab, think, rid, printed, nd in PANELS:
        r = rows[rid]
        got = (r["estimate"], r["lo"], r["hi"])
        tol = 0.0005 if nd == 3 else 0.05 if nd == 1 else 0.5
        if abs(got[0] - printed) > tol:
            raise SystemExit(f"{rid}: Instruct table {got[0]:.4f} != paper {printed}")
        vals.append((title, ylab, think, got, nd))
        print(f"{title}: Think {think}, Instruct {got[0]:+.4f} [{got[1]:+.4f}, {got[2]:+.4f}]")

    plt = style()
    fig, ax = plt.subplots(2, 2, figsize=(3.35, 3.0), gridspec_kw={"wspace": 0.55, "hspace": 0.75})
    for a, (title, ylab, think, inst, nd) in zip(ax.flat, vals):
        for x, (m, lo, hi), col in ((0, think, THINK_COL), (1, inst, INSTRUCT_COL)):
            a.errorbar([x], [m], yerr=[[m - lo], [hi - m]], color=col, marker="o", ms=4.5, elinewidth=1.2, capsize=2.5,
                       ls="none", zorder=3)
            a.annotate(f"{m:+.{0 if abs(m) >= 10 else nd}f}".replace("-", "−"), (x, hi), xytext=(0, 2.5), textcoords="offset points", ha="center", va="bottom",
                       fontsize=7, color=INK)
        a.axhline(0, color=INK, lw=0.8, zorder=2)
        a.set_xlim(-0.6, 1.6)
        a.set_xticks([0, 1], ["Think", "Instruct"])
        a.set_title(title, fontsize=7.5, loc="left")
        a.set_ylabel(ylab, fontsize=7)
        top = max(think[2], inst[2])
        bot = min(0, think[1], inst[1])
        a.set_ylim(bot - 0.08 * (top - bot), top + 0.22 * (top - bot))
        a.grid(axis="x", visible=False)
    save(fig, "fig4_think_vs_instruct")
    print("wrote", OUT / "fig4_think_vs_instruct.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
