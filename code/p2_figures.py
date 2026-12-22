"""Phase 2: static atlas figures (PNG, 200 dpi) from the p2_* tables. Class-level only.

fig1_generations_by_class.png   median longest-path generations with IQR, by class
fig2_trends.png                 cross-company, recalled-predicate and clinical-data shares by year, 90% bands
fig3_depth_by_class_year.png    small multiples: median generations by decision year per class
fig4_recalled_predicate_by_class.png  share citing a predicate recalled before clearance (2005 on), 90% intervals
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/results"
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"  # validated categorical slots 1-3 (dataviz reference palette)
plt.rcParams.update({"font.family": "Helvetica", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.facecolor": SURF, "figure.facecolor": SURF,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.axisbelow": True})
cls = pd.read_csv(OUT / "p2_class_table.csv", index_col=0)
yr = pd.read_csv(OUT / "p2_year_trends.csv", index_col=0)
cy = pd.read_csv(OUT / "p2_class_year.csv")
classes = cls.drop("All spine").sort_values("gen_long_median").index


def title(ax, t, sub):
    ax.set_title(t, loc="left", fontsize=12, color=INK, pad=22, fontweight="bold")
    ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=9, color=INK2)


# fig 1
fig, ax = plt.subplots(figsize=(7.5, 3.8))
y = range(len(classes))
c = cls.loc[classes]
ax.hlines(y, c.gen_long_q1, c.gen_long_q3, color=S1, lw=2, alpha=0.45)
ax.plot(c.gen_long_median, y, "o", color=S1, ms=8, mec=SURF, mew=2)
for i, (m, n) in enumerate(zip(c.gen_long_median, c.clearances)):
    ax.text(c.gen_long_q3.iloc[i] + 0.6, i, f"{m:.0f}  (n={n:,.0f})", va="center", fontsize=9, color=INK2)
ax.set_yticks(list(y), classes, color=INK)
ax.set_xlabel("Generations back to a root, longest path (median and IQR)")
ax.set_xlim(right=c.gen_long_q3.max() + 7)  # room for the label beside the widest interval
ax.grid(axis="y", visible=False)
title(ax, "Interbody cages sit at the end of the longest predicate chains",
      f"Spine 510(k) clearances with a documented predicate, 1990-2026 (n={cls.loc['All spine','clearances']:,.0f})")
fig.tight_layout(); fig.savefig(OUT / "fig1_generations_by_class.png", dpi=200); plt.close(fig)

# fig 2
t = yr[yr.index >= 2005]
fig, ax = plt.subplots(figsize=(7.5, 4.2))
for col, colr, lab in [("cross_company_any", S1, "Cites another company's device"),
                       ("pred_recalled_before_2005on", S2, "Cites a predicate already recalled"),
                       ("clinical_any", S3, "Summary describes clinical data")]:
    ax.fill_between(t.index, t[f"{col}_lo90"], t[f"{col}_hi90"], color=colr, alpha=0.12, lw=0)
    ax.plot(t.index, t[f"{col}_pct"], color=colr, lw=2)
    ax.text(t.index[-1] + 0.3, t[f"{col}_pct"].iloc[-1], lab, color=INK, fontsize=9, va="center")
ax.set_ylim(0, 100); ax.set_xlim(2005, 2033); ax.set_ylabel("% of clearances")
ax.set_xticks(range(2005, 2027, 3))
title(ax, "Cross-company inheritance rose while clinical data stayed rare",
      "Spine 510(k) clearances with a documented predicate, by decision year; bands are 90% intervals")
fig.tight_layout(); fig.savefig(OUT / "fig2_trends.png", dpi=200); plt.close(fig)

# fig 3
fig, axes = plt.subplots(2, 3, figsize=(8.5, 4.8), sharex=True, sharey=True)
for ax, k in zip(axes.flat, cls.drop("All spine").sort_values("gen_long_median", ascending=False).index):
    d = cy[(cy.cls == k) & (cy.decision_year >= 2000) & (cy.clearances >= 5)]
    ax.plot(d.decision_year, d.gen_long_median, color=S1, lw=2)
    ax.set_title(k, fontsize=9.5, color=INK, loc="left")
    ax.set_xticks([2000, 2010, 2020])
for ax in axes[:, 0]:
    ax.set_ylabel("Median generations")
fig.suptitle("Predicate chains lengthen every year in every class", x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
fig.text(0.01, 0.92, "Median longest-path generations by decision year (years with at least 5 clearances)", fontsize=9, color=INK2)
fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(OUT / "fig3_depth_by_class_year.png", dpi=200); plt.close(fig)

# fig 4
c4 = cls.sort_values("pred_recalled_before_2005on_pct")
fig, ax = plt.subplots(figsize=(7.5, 3.8))
y = range(len(c4))
ax.hlines(y, c4.pred_recalled_before_2005on_lo90, c4.pred_recalled_before_2005on_hi90,
          colors=[INK2 if k == "All spine" else S2 for k in c4.index], lw=2, alpha=0.5)
cols4 = [INK2 if k == "All spine" else S2 for k in c4.index]  # the all-spine row is a reference, not a class
ax.scatter(c4.pred_recalled_before_2005on_pct, list(y), s=64, c=cols4, edgecolors=SURF, linewidths=2, zorder=3)
for i, v in enumerate(c4.pred_recalled_before_2005on_pct):
    ax.text(c4.pred_recalled_before_2005on_hi90.iloc[i] + 0.8, i, f"{v:.0f}%", va="center", fontsize=9, color=INK2)
ax.set_yticks(list(y), c4.index, color=INK)
ax.set_xlim(0, 45); ax.set_xlabel("% citing a predicate recalled before the subject's clearance (90% interval)")
ax.grid(axis="y", visible=False)
title(ax, "About one in five spine clearances leans on a recalled predicate",
      "Clearances decided 2005-2026 with a documented predicate; recalls from openFDA")
fig.tight_layout(); fig.savefig(OUT / "fig4_recalled_predicate_by_class.png", dpi=200); plt.close(fig)
print("figures written")
