"""Cooperation over rounds for the report (figure + table numbers).

Reads results/tables/by_round.csv (made by src/analyse.py), so it runs without the raw,
git-ignored data. Writes report/figures/coop_by_round_numbers.pdf and prints a LaTeX table.

    python report/make_coop_figure.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "results" / "tables" / "by_round.csv"
OUT = ROOT / "report" / "figures" / "coop_by_round_numbers.pdf"

COLORS = {"Friendly": "#E8603C", "Reserved": "#1E88E5"}
MISTY = ["C", "D", "C", "C", "copy", "copy", "copy", "copy"]
# Human-human baseline: 10-round repeated PD, rounds 1-10 cooperation 52-57% on average
# (Cooper, DeJong, Forsythe & Ross, 1996, Table I).
HUMAN_BAND = (0.52, 0.57)


def counts(rate: float, n: int) -> tuple[int, int]:
    """Cooperate votes and valid votes. A missed vote lowers the denominator."""
    for valid in range(n, 0, -1):
        k = round(rate * valid)
        if abs(k / valid - rate) < 0.002:
            return k, valid
    return round(rate * n), n


def load() -> dict[str, list[tuple[int, int]]]:
    data: dict[str, list[tuple[int, int]]] = {"Friendly": [], "Reserved": []}
    with TABLE.open() as f:
        for row in csv.DictReader(f):
            data[row["condition"]].append(counts(float(row["coop_rate"]), int(row["n"])))
    return data


def main() -> None:
    data = load()
    rounds = list(range(1, 9))
    plt.rcParams.update({"font.size": 9, "font.family": "sans-serif"})
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    ax.axhspan(*HUMAN_BAND, color="0.86", zorder=0, label="Human–human baseline")
    for cond, vals in data.items():
        rates = [k / n for k, n in vals]
        ax.plot(rounds, rates, "-o", color=COLORS[cond], lw=1.8, ms=4,
                label=f"{cond} (n={vals[0][1]})")
        for r, (k, n) in zip(rounds, vals):
            dy = 0.06 if cond == "Friendly" else -0.09
            ax.text(r, k / n + dy, f"{k}/{n}", fontsize=6, color=COLORS[cond], ha="center")
    ax.axvspan(1.5, 2.5, color="#FDECEA", zorder=0)
    ax.set_xticks(rounds)
    ax.set_xticklabels([f"{r}\n{m}" for r, m in zip(rounds, MISTY)], fontsize=7)
    ax.set_xlabel("Round (Misty's move)", fontsize=8)
    ax.set_ylabel("Cooperate votes", fontsize=8)
    ax.set_ylim(-0.12, 1.32)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlim(0.6, 8.5)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=7, loc="upper right", bbox_to_anchor=(1.0, 1.07))
    fig.tight_layout(pad=0.3)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT)
    fig.savefig(OUT.with_suffix(".png"), dpi=200)

    # LaTeX rows for the per-round table
    for cond, vals in data.items():
        cells = " & ".join(f"{k}/{n}" for k, n in vals)
        total_k, total_n = sum(k for k, _ in vals), sum(n for _, n in vals)
        print(f"{cond} & {cells} & {total_k}/{total_n} ({100 * total_k / total_n:.0f}\\%) \\\\")


if __name__ == "__main__":
    main()
