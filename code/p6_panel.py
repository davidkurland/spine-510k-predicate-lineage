"""Phase 6: robustness covariates for the recall hazard panel (extends data/derived/p5_panel.csv).

Popularity / installed base
  log_pred_indeg   log1p of the most-cited direct predicate's citation count BEFORE this clearance (earlier clearances
                   in the lineage graph that cite it); a proxy for how popular the predicate family already was
  log_n_di         log1p of GUDID device identifiers (SKUs) listing this 510(k) (openFDA device/udi); catalog breadth
  no_gudid         no GUDID listing found (older or discontinued devices); carried as its own term
Recall culture
  log_co_recall    log1p of recall events on the same parent's spine clearances in the 5 years before this clearance
Clustering
  family           the root reached by following, from each clearance, the predicate with the deepest ancestry;
                   roots are PMAs, De Novos, summaries with no predicate, or the download frontier
Exposure variants
  rec_before_design_strict  design recall before clearance with root cause Device Design, Component design/selection or
                            Software design (drops Process design)
  rec_before_nonstrict      any other prior predicate recall (the complement within rec_before_any)
Landmark (negative-control exposure without future information at the landmark)
  lm_pred_recall_0_5  a direct predicate recalled in years 0-5 after this clearance (and none before)
Output: data/derived/p6_panel.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P = pd.read_csv(ROOT / "data/derived/p5_panel.csv")
f = pd.read_csv(ROOT / "data/results/clearance_features_20260925.csv", parse_dates=["decision_date"]).set_index("k_number")
nodes = pd.read_csv(ROOT / "data/derived/graph_nodes.csv", parse_dates=["decision_date"]).set_index("number")
E = pd.read_csv(ROOT / "data/derived/graph_edges.csv", parse_dates=["s_date"])
rec = pd.read_csv(ROOT / "data/derived/recalls_by_k_20260925.csv", parse_dates=["event_date_initiated"])
udi = pd.read_csv(ROOT / "data/derived/udi_di_by_k_20260928.csv").set_index("k_number").n_di

B = P.drop_duplicates("k_number")[["k_number", "company"]].set_index("k_number")
B["date"] = f.decision_date.reindex(B.index)

# popularity: citations of each predicate before the child's decision date
cites = E[["number", "s_date"]].sort_values("s_date")
by_pred = {k: g.s_date.values for k, g in cites.groupby("number")}
preds = E.groupby("subject").number.apply(lambda s: sorted(set(s)))
def indeg(k, d):
    vals = [int((by_pred.get(p, np.array([], dtype="datetime64[ns]")) < np.datetime64(d)).sum()) for p in preds.get(k, [])]
    return max(vals) if vals else 0
B["pred_indeg"] = [indeg(k, d) for k, d in zip(B.index, B.date)]
B["log_pred_indeg"] = np.log1p(B.pred_indeg)
B["n_di"] = udi.reindex(B.index).fillna(0)
B["no_gudid"] = B.n_di.eq(0)
B["log_n_di"] = np.log1p(B.n_di)

# recall culture: recall events on the parent's spine clearances in the 5 years before
spine = f[["parent"]].copy()
ev = rec.merge(spine, left_on="k_number", right_index=True).drop_duplicates(["parent", "res_event_number"])
by_par = {p: g.event_date_initiated.values for p, g in ev.groupby("parent")}
B["co_recall_5y"] = [int(((by_par.get(c, np.array([], dtype="datetime64[ns]")) < np.datetime64(d)) &
                          (by_par.get(c, np.array([], dtype="datetime64[ns]")) >= np.datetime64(d - pd.DateOffset(years=5)))).sum())
                     if c != "unknown" else 0 for c, d in zip(B.company, B.date)]
B["log_co_recall"] = np.log1p(B.co_recall_5y)

# family: root of the deepest-ancestry chain
pmap = E.groupby("subject").number.apply(list).to_dict()
gen, best = {}, {}
def g(k, depth=0):
    if k in gen: return gen[k]
    gen[k] = 0
    bg, bp = 0, None
    for p in pmap.get(k, []):
        if p == k or depth > 200: continue
        x = g(p, depth + 1) + 1
        if x > bg: bg, bp = x, p
    gen[k], best[k] = bg, bp
    return bg
import sys
sys.setrecursionlimit(20000)
def root(k):
    g(k); seen = set()
    while best.get(k) and k not in seen:
        seen.add(k); k = best[k]
    return k
B["family"] = [root(k) for k in B.index]

# strict design exposure
strict_causes = {"Device Design", "Component design/selection", "Software design"}
rec["strict"] = rec.root_cause.isin(strict_causes)
first_strict = rec[rec.strict].groupby("k_number").event_date_initiated.min()
all_dates = rec.groupby("k_number").event_date_initiated.apply(lambda s: np.sort(s.values))
B["rec_before_design_strict"] = [any(first_strict.get(p, pd.NaT) < d for p in preds.get(k, [])) for k, d in zip(B.index, B.date)]

# landmark: predicate recalled in years 0-5 after clearance, none before
def lm(k, d):
    lo, hi = np.datetime64(d), np.datetime64(d + pd.DateOffset(years=5))
    hit = False
    for p in preds.get(k, []):
        ds = all_dates.get(p)
        if ds is None: continue
        if (ds < lo).any(): return False
        hit = hit or bool(((ds >= lo) & (ds < hi)).any())
    return hit
B["lm_pred_recall_0_5"] = [lm(k, d) for k, d in zip(B.index, B.date)]

cols = ["log_pred_indeg", "pred_indeg", "log_n_di", "n_di", "no_gudid", "co_recall_5y", "log_co_recall", "family",
        "rec_before_design_strict", "lm_pred_recall_0_5"]
P = P.merge(B[cols], left_on="k_number", right_index=True)
P["rec_before_nonstrict"] = P.rec_before_any.astype(bool) & ~P.rec_before_design_strict.astype(bool)
P.to_csv(ROOT / "data/derived/p6_panel.csv", index=False)
b = P.drop_duplicates("k_number")
print("clearances", len(b), "| families", b.family.nunique(), "| largest family share", round(b.family.value_counts(normalize=True).iloc[0], 3))
print("pred_indeg median", b.pred_indeg.median(), "| GUDID listed", int((~b.no_gudid).sum()), "| co_recall_5y median", b.co_recall_5y.median())
print("design strict", int(b.rec_before_design_strict.sum()), "vs design", int(b.rec_before_design.sum()), "| landmark exposed", int(b.lm_pred_recall_0_5.sum()))
print(b.groupby("rec_before_design")[["pred_indeg", "n_di", "co_recall_5y"]].median())
