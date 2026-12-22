"""Phase 5 figures.
  fig_cage_generations.png  every interbody cage clearance by decision year and generations from its oldest root; the
                            six 1996-2002 cage PMAs sit at generation 0 (anonymous: no device is named)
  fig_cascade_timing.png    device recall events by month relative to the nearest recall of one of its predicates
  fig_exposure_hr.png       hazard ratios (90% intervals) for the three predicate-recall exposure groups across outcomes
Usage: python code/p5_figures.py [cage|cascade|hr|all]
"""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import NullFormatter, NullLocator

ROOT = Path(__file__).resolve().parents[1]
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, GREEN, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#a9a8a3"
plt.rcParams.update({"font.family": "Helvetica", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.facecolor": SURF, "figure.facecolor": SURF,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True})
what = sys.argv[1] if len(sys.argv) > 1 else "all"


def cage():
    f = pd.read_csv(ROOT / "data/results/clearance_features_20260925.csv", parse_dates=["decision_date"])
    rec = pd.read_csv(ROOT / "data/derived/recalls_by_k_20260925.csv", parse_dates=["event_date_initiated"])
    first = rec.groupby("k_number").event_date_initiated.min()
    c = f[f.cls.isin(["Cervical interbody", "Lumbar interbody"]) & f.has_pdf & (f.n_pred > 0) & f.root_pma].copy()
    c["recalled"] = c.k_number.map(first).ge(c.decision_date).fillna(False)
    rng = np.random.default_rng(7)
    x = c.decision_date.dt.year + c.decision_date.dt.dayofyear / 366
    y = c.gen_long + rng.uniform(-0.3, 0.3, len(c))
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.scatter(x[~c.recalled], y[~c.recalled], s=9, color=BLUE, alpha=0.35, lw=0, label="Not recalled")
    ax.scatter(x[c.recalled], y[c.recalled], s=22, color=ORANGE, edgecolors=SURF, linewidths=0.6, label="Recalled after clearance", zorder=3)
    med = c.groupby("year").gen_long.median()
    med = med[c.groupby("year").size() >= 10]
    ax.plot(med.index + 0.5, med.values, color=INK, lw=2, label="Median generation by year")
    ax.scatter(np.linspace(1996.5, 2002.5, 6), np.zeros(6), marker="D", s=46, color=GREEN, zorder=4, label="Six cage PMAs, 1996-2002")
    ax.annotate("Cages reclassified from PMA\nto 510(k), 2007", xy=(2007.5, 1), xytext=(2003.2, 7), fontsize=8.5, color=INK2,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    slope = np.polyfit(med.index.values.astype(float), med.values, 1)[0]
    ax.set_xlim(1995, 2026.5); ax.set_ylim(-1.5, 38)
    ax.set_xlabel("Clearance date"); ax.set_ylabel("Generations from the oldest ancestor")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.legend(frameon=False, loc="upper left", fontsize=8.5)
    n, pct = len(c), 100 * c.recalled.mean()
    fig.suptitle("Six cages, three decades, one family", x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.text(0.01, 0.905, f"{n:,} cervical and lumbar interbody clearances that trace to a cage PMA; the median adds "
             f"{slope:.1f} generations a year. {pct:.1f}% were later recalled.", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(ROOT / "data/results/fig_cage_generations.png", dpi=200)
    json.dump({"cage_n": int(n), "cage_recalled_pct": round(pct, 1), "cage_gen_per_year": round(float(slope), 2)},
              open(ROOT / "data/results/p5_cage_figure_facts.json", "w"))
    print("cage figure", n, round(pct, 1), round(slope, 2))


def cascade():
    t = pd.read_csv(ROOT / "data/results/p5_sccs_relative_timing.csv").set_index("rel_month").reindex(range(-24, 25), fill_value=0)
    t.columns = [c.lower() for c in t.columns]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.bar(t.index, t["false"], width=0.8, color=BLUE, label="Separate recall of the device")
    ax.bar(t.index, t["true"], bottom=t["false"], width=0.8, color=ORANGE, label="Same recall event as its predicate")
    ax.axvline(-0.5, color=INK2, lw=1, ls=(0, (3, 3)))
    top = (t["false"] + t["true"]).max()
    ax.text(0.6, top * 0.97, f"{int(t.loc[0, 'true'])} joint recalls\nin the same month", fontsize=8.5, color=INK, va="top")
    ax.set_xlim(-24.8, 24.8)
    ax.set_xlabel("Months from the nearest recall of one of the device's predicates")
    ax.set_ylabel("Device recall events")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.legend(frameon=False, loc="upper left", fontsize=8.5)
    s = pd.read_csv(ROOT / "data/results/p5_sccs.csv")
    later = s[(s.outcome.str.startswith("recall events not")) & (s.term.str.startswith("later"))].iloc[0]
    fig.suptitle("Spine recalls travel as families", x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.text(0.01, 0.9, f"Self-controlled case series: separate recalls in the year after a predicate's recall, IRR {later.irr:.2f} "
             f"(95% CI {later.lo95:.2f}-{later.hi95:.2f})", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    fig.savefig(ROOT / "data/results/fig_cascade_timing.png", dpi=200)
    print("cascade figure")


def hr():
    groups = [("rec_before_design", "Predicate had a design recall before clearance (FDA rule)", ORANGE),
              ("rec_before_other", "Predicate had another recall before clearance", BLUE),
              ("rec_after_only", "Predicate recalled only after clearance (negative control)", GREY)]
    fits = [("p5_y_any_normal_full", "All first recalls", "hazard_ratios", "hr_unit_median", "hr_unit_90"),
            ("p5_y_nonjoint_normal_full", "Recalls not shared with a predicate", "hazard_ratios", "hr_unit_median", "hr_unit_90"),
            ("p5_y_design_normal_full", "Design-caused recalls", "hazard_ratios", "hr_unit_median", "hr_unit_90"),
            ("p5_y_label_normal_full", "Labeling recalls", "hazard_ratios", "hr_unit_median", "hr_unit_90"),
            ("p5_maude", "MAUDE malfunction reports (rate ratio)", "rate_ratios", "rr", "rr_90")]
    fits = [f for f in fits if (ROOT / f"data/results/{f[0]}.json").exists()]
    fig, ax = plt.subplots(figsize=(9, 5))
    ylab, yt = [], []
    y = 0
    for fit, lab, key, med, iv in fits[::-1]:
        res = json.load(open(ROOT / f"data/results/{fit}.json"))[key]
        for j, (cov, glab, col) in enumerate(groups[::-1]):
            r = res[cov]
            yy = y + j * 0.27
            ax.hlines(yy, r[iv][0], r[iv][1], color=col, lw=2.2, alpha=0.55)
            ax.scatter([r[med]], [yy], s=40, color=col, edgecolors=SURF, linewidths=1.5, zorder=3,
                       label=glab if fit == fits[0][0] else None)
        yt.append(y + 0.27); ylab.append(lab)
        y += 1.2
    ax.axvline(1, color=INK2, lw=1)
    ax.set_xscale("log"); ax.xaxis.set_minor_locator(NullLocator()); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks([0.25, 0.5, 1, 2, 4, 8]); ax.set_xticklabels(["0.25", "0.5", "1", "2", "4", "8"]); ax.set_xlim(0.22, 10)
    ax.set_yticks(yt, ylab, color=INK)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_xlabel("Ratio vs devices whose predicates were never recalled (90% interval, log scale)")
    h, l = ax.get_legend_handles_labels()
    ax.legend(h[::-1], l[::-1], frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.14), fontsize=8.5, ncol=1)
    fig.suptitle("Recall risk runs in device families", x=0.01, ha="left", fontsize=12,
                 fontweight="bold", color=INK)
    fig.text(0.01, 0.915, "Adjusted for device age, calendar time, class, company, sponsor experience and other lineage features",
             fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(ROOT / "data/results/fig_exposure_hr.png", dpi=200)
    print("hr figure")


for name, fn in [("cage", cage), ("cascade", cascade), ("hr", hr)]:
    if what in (name, "all"):
        fn()
