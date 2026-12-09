"""Run every analysis for the report and write tables, figures and a results summary.

    python src/analyse.py

Outputs go to results/: tables/*.csv, figures/*.png and numbers.json (every number the
report quotes). The analysis plan follows the deck: RQ1 trust trajectory (drop R2->R3,
recovery R3->R4), RQ2 trust-behaviour link, manipulation check, round-1 confound, Q2 themes.
"""

from __future__ import annotations

import json
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

from load import ROOT, load_all

OUT = ROOT / "results"
TAB = OUT / "tables"
FIG = OUT / "figures"
COLORS = {"Friendly": "#FF6B4D", "Reserved": "#119BFE"}
CONDS = ["Friendly", "Reserved"]
warnings.filterwarnings("ignore")


def r3(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 3)


def mw(a, b):
    a, b = pd.Series(a).dropna(), pd.Series(b).dropna()
    u = stats.mannwhitneyu(a, b, alternative="two-sided")
    # rank-biserial correlation as effect size
    rbc = 1 - 2 * u.statistic / (len(a) * len(b))
    return {"U": r3(u.statistic), "p": r3(u.pvalue), "rank_biserial": r3(-rbc)}


def welch(a, b):
    a, b = pd.Series(a).dropna(), pd.Series(b).dropna()
    t = stats.ttest_ind(a, b, equal_var=False)
    sd = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return {"t": r3(t.statistic), "p": r3(t.pvalue), "d": r3((a.mean() - b.mean()) / sd)}


def desc(s):
    s = pd.Series(s).dropna()
    return {"n": int(len(s)), "mean": r3(s.mean()), "sd": r3(s.std(ddof=1)), "median": r3(s.median())}


def main() -> None:
    for d in (TAB, FIG):
        d.mkdir(parents=True, exist_ok=True)
    r, p = load_all()
    N = {}
    out: dict = {"n": {c: int((p["condition"] == c).sum()) for c in CONDS}}
    p.to_csv(TAB / "participants.csv", index=False)

    # ---------------- Manipulation check ----------------
    out["manipulation"] = {c: desc(p.loc[p.condition == c, "friendliness"]) for c in CONDS}
    out["manipulation"]["test"] = mw(
        p.loc[p.condition == "Friendly", "friendliness"], p.loc[p.condition == "Reserved", "friendliness"]
    )

    # ---------------- Descriptives per round ----------------
    by = (
        r.groupby(["condition", "round"])
        .agg(trust_mean=("trust", "mean"), trust_sd=("trust", "std"), n=("trust", "count"),
             coop_rate=("coop", "mean"))
        .reset_index()
    )
    by["trust_ci95"] = by.apply(
        lambda x: stats.t.ppf(0.975, x.n - 1) * x.trust_sd / np.sqrt(x.n), axis=1
    )
    by.round(3).to_csv(TAB / "by_round.csv", index=False)
    out["by_round"] = {
        c: {int(x["round"]): {"trust": r3(x.trust_mean), "sd": r3(x.trust_sd), "coop": r3(x.coop_rate)}
            for _, x in by[by.condition == c].iterrows()}
        for c in CONDS
    }

    # ---------------- RQ1: change scores ----------------
    p["drop_r2_r3"] = p["trust_r3"] - p["trust_r2"]
    p["rec_r3_r4"] = p["trust_r4"] - p["trust_r3"]
    p["net_r2_r4"] = p["trust_r4"] - p["trust_r2"]
    p["base_r1"] = p["trust_r1"]
    p["late_r5_r8"] = p[[f"trust_r{i}" for i in range(5, 9)]].mean(axis=1)
    rq1 = {}
    for col in ["base_r1", "drop_r2_r3", "rec_r3_r4", "net_r2_r4", "late_r5_r8", "mean_trust"]:
        f, rs = p.loc[p.condition == "Friendly", col], p.loc[p.condition == "Reserved", col]
        rq1[col] = {"Friendly": desc(f), "Reserved": desc(rs), "mann_whitney": mw(f, rs), "welch": welch(f, rs)}
        for c, s in (("Friendly", f), ("Reserved", rs)):
            if col.startswith(("drop", "rec", "net")) and s.dropna().ne(0).any():
                w = stats.wilcoxon(s.dropna())
                rq1[col][c]["wilcoxon_vs_0_p"] = r3(w.pvalue)
    out["rq1_change"] = rq1
    p.to_csv(TAB / "participants.csv", index=False)

    # Pooled drop across both conditions (is there a collapse at all?)
    w = stats.wilcoxon(p["drop_r2_r3"].dropna())
    out["rq1_pooled_drop"] = {**desc(p["drop_r2_r3"]), "wilcoxon_p": r3(w.pvalue)}

    # ---------------- RQ1: mixed model ----------------
    rr = r.dropna(subset=["trust"]).copy()
    m = smf.mixedlm("trust ~ C(round, Treatment(2)) * C(condition, Treatment('Reserved'))",
                    rr, groups=rr["participant"]).fit(reml=True)
    coef = pd.DataFrame({"coef": m.params, "se": m.bse, "p": m.pvalues}).round(3)
    coef.to_csv(TAB / "rq1_mixed_model.csv")
    keep = [k for k in coef.index if ("[T.3]" in k or "[T.4]" in k)]
    out["rq1_mixed"] = {k: {"coef": r3(coef.loc[k, "coef"]), "p": r3(coef.loc[k, "p"])} for k in keep}
    out["rq1_mixed"]["condition_main"] = {
        "coef": r3(coef.loc["C(condition, Treatment('Reserved'))[T.Friendly]", "coef"]),
        "p": r3(coef.loc["C(condition, Treatment('Reserved'))[T.Friendly]", "p"]),
    }

    # ---------------- Round-1 confound ----------------
    conf = (
        p.groupby(["condition", "r1_vote"])["drop_r2_r3"].agg(["count", "mean"]).round(3).reset_index()
    )
    conf.to_csv(TAB / "round1_split.csv", index=False)
    out["round1_split"] = conf.to_dict(orient="records")
    coop1 = p[p.r1_vote == "C"]
    out["rq1_r1_cooperators"] = {
        "Friendly": desc(coop1.loc[coop1.condition == "Friendly", "drop_r2_r3"]),
        "Reserved": desc(coop1.loc[coop1.condition == "Reserved", "drop_r2_r3"]),
        "mann_whitney": mw(coop1.loc[coop1.condition == "Friendly", "drop_r2_r3"],
                           coop1.loc[coop1.condition == "Reserved", "drop_r2_r3"]),
    }

    # ---------------- Who believed the round-2 promise? ----------------
    v2 = r[r["round"] == 2].set_index("participant")["human_vote"]
    p["r2_vote"] = p["participant"].map(v2)
    ct = pd.crosstab(p["condition"], p["r2_vote"]).reindex(index=CONDS, columns=["C", "D"], fill_value=0)
    out["r2_believed"] = {
        c: f"{int(ct.loc[c, 'C'])}/{int(ct.loc[c].sum())}" for c in CONDS
    }
    out["r2_believed"]["fisher_p"] = r3(stats.fisher_exact(ct.values)[1])
    ex = p.groupby(["condition", "r2_vote"])["drop_r2_r3"].agg(["count", "mean", "median"]).round(3).reset_index()
    ex.to_csv(TAB / "drop_by_r2_vote.csv", index=False)
    out["drop_by_r2_vote"] = ex.to_dict(orient="records")
    p.to_csv(TAB / "participants.csv", index=False)

    # ---------------- RQ2: trust -> vote ----------------
    d2 = r.dropna(subset=["trust", "coop"]).copy()
    d2["trust_c"] = d2["trust"] - d2.groupby("participant")["trust"].transform("mean")  # within-person
    d2["trust_pm"] = d2.groupby("participant")["trust"].transform("mean") - d2["trust"].mean()
    d2["friendly"] = (d2["condition"] == "Friendly").astype(int)
    gee = smf.gee("coop ~ trust_c * friendly + trust_pm * friendly", "participant", d2,
                  family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
    g = pd.DataFrame({"coef": gee.params, "OR": np.exp(gee.params), "se": gee.bse, "p": gee.pvalues}).round(3)
    g.to_csv(TAB / "rq2_gee.csv")
    out["rq2_gee"] = {k: {"OR": r3(g.loc[k, "OR"]), "p": r3(g.loc[k, "p"])} for k in g.index}
    # simple slopes: within-person trust effect per condition
    slopes = {}
    for c in CONDS:
        dc = d2[d2.condition == c]
        gc = smf.gee("coop ~ trust_c", "participant", dc, family=sm.families.Binomial(),
                     cov_struct=sm.cov_struct.Exchangeable()).fit()
        slopes[c] = {"OR_per_point": r3(np.exp(gc.params["trust_c"])), "p": r3(gc.pvalues["trust_c"])}
    out["rq2_slopes"] = slopes
    # per-participant correlation between trust and cooperation
    pc = []
    for pid, dd in d2.groupby("participant"):
        rho = np.nan
        if dd["coop"].nunique() > 1 and dd["trust"].nunique() > 1:
            rho = stats.pointbiserialr(dd["coop"], dd["trust"]).statistic
        pc.append({"participant": pid, "condition": dd.condition.iloc[0], "r_trust_coop": rho})
    pc = pd.DataFrame(pc)
    pc.round(3).to_csv(TAB / "rq2_per_participant.csv", index=False)
    out["rq2_per_participant"] = {
        "Friendly": desc(pc.loc[pc.condition == "Friendly", "r_trust_coop"]),
        "Reserved": desc(pc.loc[pc.condition == "Reserved", "r_trust_coop"]),
        "mann_whitney": mw(pc.loc[pc.condition == "Friendly", "r_trust_coop"],
                           pc.loc[pc.condition == "Reserved", "r_trust_coop"]),
        "undefined": pc.loc[pc.r_trust_coop.isna(), "participant"].tolist(),
    }
    # cooperation overall
    out["coop_overall"] = {c: desc(p.loc[p.condition == c, "coop_rate"]) for c in CONDS}
    out["coop_overall"]["test"] = mw(p.loc[p.condition == "Friendly", "coop_rate"],
                                     p.loc[p.condition == "Reserved", "coop_rate"])
    out["points"] = {c: desc(p.loc[p.condition == c, "final_points"]) for c in CONDS}

    # ---------------- Q2 themes ----------------
    th = p.groupby("condition")[["expected", "hurt", "surprised"]].agg(["sum", "count"])
    out["q2_themes"] = {
        c: {t: f"{int(th.loc[c, (t, 'sum')])}/{int(th.loc[c, (t, 'count')])}" for t in ["expected", "hurt", "surprised"]}
        for c in CONDS
    }

    # ---------------- Figures ----------------
    plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.axvspan(2.5, 3.5, color="#FF6B4D", alpha=0.10)
    ax.text(3, 6.75, "first rating after\nthe broken promise", ha="center", va="top", fontsize=11)
    for c, off in (("Friendly", -0.06), ("Reserved", 0.06)):
        b = by[by.condition == c]
        ax.errorbar(b["round"] + off, b["trust_mean"], yerr=b["trust_ci95"], marker="o", lw=2.5,
                    capsize=3, color=COLORS[c], label=f"{c} (n={out['n'][c]})")
    ax.set(xlabel="Round", ylabel="Trust (1–7)", ylim=(1, 7), xticks=range(1, 9))
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "rq1_trust_by_round.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.6))
    for c in CONDS:
        dc = d2[d2.condition == c].groupby("trust")["coop"].agg(["mean", "count"]).reset_index()
        ax.scatter(dc["trust"], dc["mean"], s=dc["count"] * 25, color=COLORS[c], alpha=0.7, label=c)
        # fitted line from a simple logistic GEE on raw trust
        gc = smf.gee("coop ~ trust", "participant", d2[d2.condition == c], family=sm.families.Binomial(),
                     cov_struct=sm.cov_struct.Exchangeable()).fit()
        xs = np.linspace(1, 7, 50)
        ax.plot(xs, gc.predict(pd.DataFrame({"trust": xs})), color=COLORS[c], lw=2.5)
    ax.set(xlabel="Trust rating given just before the vote", ylabel="Share who cooperated", ylim=(-0.05, 1.05))
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "rq2_coop_by_trust.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.6))
    for c in CONDS:
        b = by[by.condition == c]
        ax.plot(b["round"], b["coop_rate"], marker="o", lw=2.5, color=COLORS[c], label=c)
    ax.set(xlabel="Round", ylabel="Share who cooperated", ylim=(0, 1), xticks=range(1, 9))
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "coop_by_round.png", dpi=200)
    plt.close(fig)

    (OUT / "numbers.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
