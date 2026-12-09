"""Slide-sized versions of the two main charts (deck colours, large type).

    python src/slide_figures.py   -> results/figures/slide_rq1.png, slide_rq2.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from load import ROOT, load_all

FIG = ROOT / "results" / "figures"
C = {"Friendly": "#FF6B4D", "Reserved": "#119BFE"}
plt.rcParams.update({"font.size": 17, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#555555", "xtick.color": "#333333", "ytick.color": "#333333"})
r, p = load_all()

by = r.groupby(["condition", "round"])["trust"].mean().unstack(0)
fig, ax = plt.subplots(figsize=(9, 5.06))
ax.axvspan(2.55, 3.45, color="#FFC600", alpha=0.25, lw=0)
ax.text(3, 6.85, "first rating\nafter the lie", ha="center", va="top", fontsize=14)
for c in ["Friendly", "Reserved"]:
    ax.plot(by.index, by[c], marker="o", lw=3.5, ms=9, color=C[c])
    ax.text(8.15, by[c].iloc[-1], c, va="center", fontsize=16, color="#141414")
ax.text(3, by.loc[3, "Friendly"] - 0.45, f"{by.loc[3,'Friendly']:.1f}", ha="center", fontsize=15)
ax.text(3, by.loc[3, "Reserved"] + 0.3, f"{by.loc[3,'Reserved']:.1f}", ha="center", fontsize=15)
ax.set(ylim=(1, 7), xlim=(0.7, 8.9), xticks=range(1, 9), ylabel="Mean trust (1–7)", xlabel="Round")
ax.grid(axis="y", color="#E7E7E7")
fig.tight_layout()
fig.savefig(FIG / "slide_rq1.png", dpi=180)
plt.close(fig)

d = r.dropna(subset=["trust", "coop"])
g = d.groupby(["condition", "trust"])["coop"].mean().unstack(0).reindex(range(1, 8))
fig, ax = plt.subplots(figsize=(9, 5.06))
w = 0.38
for i, c in enumerate(["Friendly", "Reserved"]):
    xs = np.arange(1, 8) + (i - 0.5) * w
    vals = g[c].values
    ax.bar(xs, np.nan_to_num(vals), w * 0.95, color=C[c], label=c)
    for x, v in zip(xs, vals):
        if not np.isnan(v):
            ax.text(x, v + 0.02, f"{v*100:.0f}%", ha="center", va="bottom", fontsize=12)
ax.set(xticks=range(1, 8), ylim=(0, 1.08), xlabel="Trust rating given just before the vote",
       ylabel="Votes that were Cooperate")
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.legend(frameon=False, loc="upper left")
ax.grid(axis="y", color="#E7E7E7")
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(FIG / "slide_rq2.png", dpi=180)
plt.close(fig)
print("ok")
