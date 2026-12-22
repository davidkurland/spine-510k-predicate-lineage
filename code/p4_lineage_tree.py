"""Phase 4 figure: the full predicate ancestry of one recent cervical interbody clearance, drawn on a decision-year axis.
No device or company names appear on the figure.
Output: data/results/fig_lineage_tree.png and a text note naming the clearance drawn (data/results/fig_lineage_tree_PRIVATE.txt, not stored)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({"font.family": "Helvetica", "font.size": 10, "axes.facecolor": SURF, "figure.facecolor": SURF})

e = pd.read_csv(ROOT / "data/derived/graph_edges.csv")
n = pd.read_csv(ROOT / "data/derived/graph_nodes.csv").set_index("number")
f = pd.read_csv(ROOT / "data/results/clearance_features_20260925.csv")
rec = pd.read_csv(ROOT / "data/derived/recalls_by_k_20260925.csv").groupby("k_number").event_date_initiated.min()
G = nx.DiGraph(); G.add_edges_from(zip(e.subject, e.number))

# pick: cervical interbody, decided 2024-2025, 80-220 ancestors, deepest chain, reaches a PMA root
cand = f[(f.cls == "Cervical interbody") & f.year.between(2024, 2025) & f.n_ancestors.between(80, 220) & f.root_pma]
k = cand.sort_values(["gen_long", "n_ancestors"], ascending=False).k_number.iloc[0]
sub = G.subgraph(nx.descendants(G, k) | {k}).copy()
d0 = n.decision_date.get(k)
dates = {v: pd.to_datetime(n.decision_date.get(v), errors="coerce") for v in sub}
x = {v: (dates[v].year + dates[v].dayofyear / 366) if pd.notna(dates[v]) else np.nan for v in sub}
depth = {k: 0}  # longest path (generations) from the new clearance to each ancestor, matching the paper's depth measure
for v in nx.topological_sort(sub):
    for w in sub.successors(v):
        if v in depth:
            depth[w] = max(depth.get(w, 0), depth[v] + 1)
rng = np.random.default_rng(3)
y = {v: depth[v] + rng.uniform(-0.35, 0.35) for v in sub}
fig, ax = plt.subplots(figsize=(10, 5.2))
for u, v in sub.edges():
    if np.isfinite(x[u]) and np.isfinite(x[v]):
        ax.plot([x[u], x[v]], [y[u], y[v]], color=GRID, lw=0.6, zorder=1)
kind = {}
for v in sub:
    if v == k:
        kind[v] = "subject"
    elif str(v).startswith("P"):
        kind[v] = "pma"
    elif v in rec.index and rec[v] < d0:
        kind[v] = "recalled"
    else:
        kind[v] = "other"
style = {"other": (GRID, 18, "Ancestor"), "recalled": (ORANGE, 34, "Ancestor recalled before the new clearance"),
         "pma": (GREEN, 70, "PMA root (1996-2002 cage approvals)"), "subject": (BLUE, 120, "New clearance (2024-2025)")}
for kk, (col, s, lab) in style.items():
    vs = [v for v in sub if kind[v] == kk and np.isfinite(x[v])]
    ax.scatter([x[v] for v in vs], [y[v] for v in vs], s=s, color=col, edgecolors=SURF if kk != "other" else "#c9c8c3",
               linewidths=1.2, zorder=3 if kk != "other" else 2, label=f"{lab} (n={len(vs)})")
ax.invert_yaxis()
ax.set_ylabel("Generations back from the new clearance", color=INK2)
ax.set_xlabel("FDA decision year", color=INK2)
for s_ in ["top", "right"]:
    ax.spines[s_].set_visible(False)
ax.spines["left"].set_color(GRID); ax.spines["bottom"].set_color(GRID)
ax.tick_params(colors=INK2)
ax.legend(loc="lower left", frameon=False, fontsize=8.5)
n_rec = sum(1 for v in sub if kind[v] == "recalled")
ax.set_title(f"One new cervical cage rests on {sub.number_of_nodes() - 1} earlier devices", loc="left", fontsize=12.5,
             fontweight="bold", color=INK, pad=20)
ax.text(0, 1.02, f"Its full predicate ancestry, {max(depth.values())} generations deep; {n_rec} ancestors had been recalled before it was cleared",
        transform=ax.transAxes, fontsize=9, color=INK2)
fig.tight_layout()
fig.savefig(ROOT / "data/results/fig_lineage_tree.png", dpi=220)
(ROOT / "data/results/fig_lineage_tree_PRIVATE.txt").write_text(f"{k}\nancestors={sub.number_of_nodes() - 1}\nrecalled_before={n_rec}\n"
                                                      f"max_generations={max(depth.values())}\ngen_long={cand.set_index('k_number').gen_long[k]}\n")
print(k, sub.number_of_nodes() - 1, "ancestors;", n_rec, "recalled before;", "max generations", max(depth.values()),
      "; gen_long", cand.set_index("k_number").gen_long[k], "; PMA roots", sum(1 for v in sub if kind[v] == "pma"))
