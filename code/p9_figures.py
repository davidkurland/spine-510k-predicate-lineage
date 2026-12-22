"""Phase 9 figures.
  fig_screens.png           Figure 5. A: screens at clearance (clearances decided 2005-2021, five-year recall; data/results/p9_screens.csv):
                            share flagged and share of recalls caught, all and clinically relevant. B: watch lists after
                            clearance (device-years starting 2020-2025, clinically relevant recall in the next year; rolling-origin
                            predictions, data/derived/p9_rolling_pred_y_clin_read_mm.npz): share watched against share caught for
                            the base model and the complaint model, with the one-complaint-report rule marked.
  fig_prediction_gains.png  Supplementary Fig. 3. Gain in held-out AUC over the base model by information family, rolling-origin test,
                            all first recalls (data/results/p9_rolling_y_any.csv, data/results/p9_rolling_y_any_mm.csv), 2013-2025 and 2020-2025,
                            logistic and boosted trees, family-resampled 95% intervals.
Usage: python code/p9_figures.py"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, GREEN, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#a9a8a3"
plt.rcParams.update({"font.family": "Helvetica", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.facecolor": SURF, "figure.facecolor": SURF,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True})

# ---------------- Figure 5 ----------------
S = pd.read_csv(ROOT / "data/results/p9_screens.csv")
order = [("FDA draft rule: predicate with a design recall", "FDA draft rule\n(design-recalled predicate)"),
         ("Any predicate recall before clearance", "Any recalled predicate"),
         ("Maker's recall record, same number flagged as the FDA rule", "Maker's recall record\n(same number flagged)"),
         ("FDA rule or maker's recall record", "FDA rule or\nmaker's record")]
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 5.4), gridspec_kw={"width_ratios": [1.05, 1]})
y = np.arange(len(order))[::-1]
for i, (key, lab) in enumerate(order):
    ra = S[(S.rule == key) & (S.outcome == "any recall")].iloc[0]
    rc = S[(S.rule == key) & (S.outcome == "clinically relevant recall")].iloc[0]
    a.barh(y[i] + 0.2, ra.flag_pct, height=0.36, color=GREY)
    a.barh(y[i] - 0.2, ra.sensitivity_pct, height=0.36, color=BLUE)
    a.scatter([rc.sensitivity_pct], [y[i] - 0.2], marker="D", s=34, color=ORANGE, edgecolors=SURF, linewidths=1, zorder=3)
    a.text(ra.flag_pct + 0.8, y[i] + 0.2, f"{ra.flag_pct:.1f}%", va="center", fontsize=8.5, color=INK2)
    a.text(max(ra.sensitivity_pct, rc.sensitivity_pct) + 0.8, y[i] - 0.2, f"{ra.sensitivity_pct:.1f}% ({rc.sensitivity_pct:.1f}%)",
           va="center", fontsize=8.5, color=INK)
a.set_yticks(y); a.set_yticklabels([o[1] for o in order], fontsize=9)
a.set_xlim(0, 42); a.set_xlabel("Percent")
a.grid(axis="x", color=GRID, lw=0.6)
a.scatter([], [], marker="s", color=GREY, label="Clearances flagged")
a.scatter([], [], marker="s", color=BLUE, label="Five-year recalls caught")
a.scatter([], [], marker="D", color=ORANGE, label="Clinically relevant recalls caught")
a.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.13), ncol=3, fontsize=8, handletextpad=0.2, columnspacing=1.0)
a.set_title("A  At clearance", loc="left", fontsize=11, fontweight="bold", color=INK)

X = pd.read_csv(ROOT / "data/derived/p9_features.csv", usecols=["calyear"])
O = pd.read_csv(ROOT / "data/derived/p9_outcomes.csv")
M = pd.read_csv(ROOT / "data/derived/p9_maude_monthly.csv", usecols=["mm_k_12m"])
Z = np.load(ROOT / "data/derived/p9_rolling_pred_y_clin_read_mm.npz")
m = X.calyear.between(2020, 2025).values
yy = O.y_clin_read.values[m]
def curve(p):
    o = np.argsort(-p); c = np.cumsum(yy[o]) / yy.sum()
    x = np.arange(1, len(p) + 1) / len(p)
    return 100 * x, 100 * c
for key, col, lab in [("base|gbm", GREY, "Company, class, age and year"), ("base+mde+mm|gbm", BLUE, "Adding the device's complaint reports")]:
    xs, ys = curve(Z[key][m])
    b.plot(xs, ys, color=col, lw=2.2, label=lab)
    i20 = np.searchsorted(xs, 20)
    b.scatter([20], [ys[i20]], s=30, color=col, zorder=3)
    b.text(18.5 if col != GREY else 21.5, ys[i20] + (4 if col != GREY else -5.5), f"{ys[i20]:.0f}%", fontsize=9.5, fontweight="bold",
           color=col if col != GREY else INK2, ha="right" if col != GREY else "left")
rep = np.expm1(M.mm_k_12m.values[m])
fl = rep >= 1
b.scatter([100 * fl.mean()], [100 * yy[fl].sum() / yy.sum()], marker="D", s=46, color=ORANGE, edgecolors=SURF, linewidths=1, zorder=4,
          label="Any complaint report in the prior 12 months")
b.plot([0, 100], [0, 100], color=INK2, lw=0.8, ls=(0, (3, 3)))
b.axvline(20, color=GRID, lw=1)
b.set_xlim(0, 50); b.set_ylim(0, 100)
b.set_xlabel("Device-years watched (%)"); b.set_ylabel("Next-year clinically relevant recalls caught (%)")
b.grid(color=GRID, lw=0.6)
b.legend(frameon=False, loc="lower right", fontsize=8.5)
b.set_title("B  After clearance", loc="left", fontsize=11, fontweight="bold", color=INK)
fig.suptitle("A predicate screen reaches few recalls; complaint reports reach most", x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
fig.text(0.01, 0.005, f"A: {int(S.clearances.iloc[0]):,} clearances decided 2005-2021. B: {int(m.sum()):,} device-years starting 2020-2025, "
         f"{int(yy.sum())} clinically relevant first recalls; each year scored by a model fit on earlier years.", fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 0.95))
fig.savefig(ROOT / "data/results/fig_screens.png", dpi=200)

# ---------------- Supplementary Fig. 3 ----------------
R = pd.concat([pd.read_csv(ROOT / "data/results/p9_rolling_y_any.csv"), pd.read_csv(ROOT / "data/results/p9_rolling_y_any_mm.csv")])
R = R.drop_duplicates(["subset", "model", "set"])
fams = [("base+lin", "Predicate lineage"), ("base+fam", "Family and product-code recalls"), ("base+des", "Design flags and test standards"),
        ("base+txt", "Summary text"), ("base+rev", "Review process"), ("base+evo", "Later modifications of the device"),
        ("base+cmp", "FDA inspections and 483 citations"), ("base+co", "Maker's recall record"),
        ("base+mde+mm", "Device complaint reports (MAUDE)"), ("base+mde+mm+co+cmp", "Complaints, maker's record, inspections")]
fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True)
from matplotlib.ticker import MaxNLocator
for ax, letter, sub in zip(axes, "AB", ["2013-2025", "2020-2025"]):
    for j, (key, lab) in enumerate(fams):
        for off, mdl, col in [(0.14, "logit", GREY), (-0.14, "gbm", BLUE)]:
            r = R[(R.subset == sub) & (R.model == mdl) & (R.set == key)]
            if not len(r): continue
            r = r.iloc[0]; yv = len(fams) - 1 - j + off
            ax.hlines(yv, r.dauc_lo, r.dauc_hi, color=col, lw=2, alpha=0.6)
            ax.scatter([r.dauc], [yv], s=30, color=col, zorder=3)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_title(f"{letter}  Test years {sub} ({int(R[R.subset == sub].events.iloc[0])} first recalls)", loc="left", fontsize=10.5, color=INK, fontweight="bold")
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.set_xlabel("Change in held-out AUC against the base model")
    ax.grid(axis="x", color=GRID, lw=0.6)
axes[0].set_yticks(range(len(fams))); axes[0].set_yticklabels([f[1] for f in fams][::-1], fontsize=9)
axes[1].scatter([], [], color=GREY, label="Logistic regression"); axes[1].scatter([], [], color=BLUE, label="Boosted trees")
axes[1].legend(frameon=False, loc="upper right", fontsize=8.5)
fig.suptitle("What predicts next-year recall", x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
fig.text(0.01, 0.005, "Base model: company, device class, device age and calendar year. Each year scored by a model fit on earlier years; "
         "95% intervals from 500 resamples of lineage families.", fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 0.95))
fig.savefig(ROOT / "data/results/fig_prediction_gains.png", dpi=200)
print("written")
