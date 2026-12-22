"""Phase 3 figure: hazard ratios (90% intervals) for the two lineage signals across models and outcomes.
Output: data/results/fig5_lineage_hazard_ratios.png"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import NullFormatter, NullLocator

ROOT = Path(__file__).resolve().parents[1]
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
S1, S2 = "#2a78d6", "#eb6834"
plt.rcParams.update({"font.family": "Helvetica", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.facecolor": SURF, "figure.facecolor": SURF,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True})
h = pd.read_csv(ROOT / "data/results/p3_hr_table.csv")
fits = [("p3_lineage_y_any_normal_full", "All recalls, main model"),
        ("p3_lineage_y_any_default_full", "All recalls, shrinkage prior"),
        ("p3_lineage_y_design_normal_full", "Design-caused recalls"),
        ("p3_lineage_y_label_normal_full", "Labeling recalls (negative control)"),
        ("p3_network_y_any_normal_train", "All recalls, network model (train)"),
        ("p3_network_y_any_normal_train_crossedges", "Network, cross-company links only")]
fits = [f for f in fits if f[0] in set(h.fit)]
fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
for ax, (cov, lab, col) in zip(axes, [("pred_recalled_before", "Cites a predicate already recalled", S2),
                                       ("cross_strict", "Cites another company's device", S1)]):
    for i, (fit, _) in enumerate(fits):
        r = h[(h.fit == fit) & (h.covariate == cov)].iloc[0]
        y = len(fits) - 1 - i
        ax.hlines(y, r.lo90, r.hi90, color=col, lw=2, alpha=0.5)
        ax.scatter([r.hr], [y], s=56, color=col, edgecolors=SURF, linewidths=2, zorder=3)
        ax.text(max(r.hi90, 1) * 1.06, y, f"{r.hr:.2f}", va="center", fontsize=8.5, color=INK2)
    ax.axvline(1, color=INK2, lw=1)
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(NullLocator()); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks([0.5, 1, 2, 4]); ax.set_xticklabels(["0.5", "1", "2", "4"])
    ax.set_xlim(0.4, 5); ax.set_title(lab, loc="left", fontsize=10.5, color=INK)
    ax.grid(axis="x", color=GRID, lw=0.6)
axes[0].set_yticks(range(len(fits)), [f[1] for f in fits][::-1], color=INK)
axes[0].set_xlabel("Hazard ratio of first recall (90% interval, log scale)")
fig.suptitle("Lineage signals are modest and not specific to design failures", x=0.01, ha="left", fontsize=12,
             fontweight="bold", color=INK)
fig.text(0.01, 0.9, "Spine 510(k) clearances 2005-2025 followed to August 2026; adjusted for age, calendar, class, company, sponsor experience",
         fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig(ROOT / "data/results/fig5_lineage_hazard_ratios.png", dpi=200)
print("written")
