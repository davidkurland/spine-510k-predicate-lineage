"""Phase 4: Evidence Debt Index (EDI) for spine clearances decided 2016 onward (a proxy for devices still on the market).

EDI is DESCRIPTIVE: how thin and borrowed a clearance's evidence base is. It is an index of evidence base and not a
predicted risk of recall. Only class-level results are written here.

Components (each scored 0-1; EDI = mean x 100):
  1 recalled_pred      cited a predicate already recalled at clearance (1/0)
  2 debt_came_due      a direct predicate was recalled after the clearance (1/0)
  3 recalled_near      share of ancestors within 2 generations recalled before clearance (percentile within class)
  4 depth_vs_peers     longest-path generations, percentile among same class and decision year
  5 borrowed          cites another company's device (conservative definition) (1/0)
  6 split             split-predicate proxy (1/0)
  7 stale_predicate    age of the oldest predicate, percentile within class
  8 no_clinical        summary describes no clinical data (1/0)
Outputs: data/results/p4_edi_class.csv, data/results/p4_debt_came_due_class.csv, data/results/p4_edi_summary.json (no device or company names)
"""
import json
from pathlib import Path
import networkx as nx
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
f = pd.read_csv(ROOT / "data/results/clearance_features_20260925.csv", parse_dates=["decision_date"])
e = pd.read_csv(ROOT / "data/derived/graph_edges.csv")
rec = pd.read_csv(ROOT / "data/derived/recalls_by_k_20260925.csv", parse_dates=["event_date_initiated"])
first = rec.groupby("k_number").event_date_initiated.min()
own = rec.groupby("k_number").agg(n_recalls=("res_event_number", "nunique"), last_recall=("event_date_initiated", "max"))
G = nx.DiGraph(); G.add_edges_from(zip(e.subject, e.number))

L = f[f.has_pdf & (f.n_pred > 0)].copy()
rows = []
for r in L.itertuples():
    k, d = r.k_number, r.decision_date
    preds = list(G.successors(k)) if k in G else []
    near = set(preds) | {g for p in preds if p in G for g in G.successors(p)}
    rec_near = [a for a in near if a in first.index and first[a] < d]
    rows.append(dict(k_number=k, debt_came_due=any(p in first.index and first[p] >= d for p in preds),
                     recalled_near_share=len(rec_near) / len(near) if near else 0.0, n_near=len(near)))
L = L.merge(pd.DataFrame(rows), on="k_number")
L["year"] = L.year.astype(int)
L["c1"] = L.pred_recalled_before.astype(float)
L["c2"] = L.debt_came_due.astype(float)
L["c3"] = L.groupby("cls").recalled_near_share.rank(pct=True)
L["c4"] = L.groupby(["cls", "year"]).gen_long.rank(pct=True)
L["c5"] = L.cross_company_strict.fillna(False).astype(float)
L["c6"] = ((L.n_pred >= 2) & (L.n_pred_codes >= 2) & L.other_code.fillna(False).astype(bool)).astype(float)
L["c7"] = L.groupby("cls").pred_age_oldest.rank(pct=True).fillna(0)
L["c8"] = (~L.clinical_any.astype(bool)).astype(float)
comp = ["c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8"]
L["edi"] = (L[comp].mean(axis=1) * 100).round(1)
L = L.merge(own, left_on="k_number", right_index=True, how="left")
L["n_recalls"] = L.n_recalls.fillna(0).astype(int)

W = L[L.year >= 2016].sort_values("edi", ascending=False).copy()
W["edi_rank"] = range(1, len(W) + 1)
W["edi_pct_in_class"] = W.groupby("cls").edi.rank(pct=True).round(3)
json.dump({"clearances_2016on": len(W), "edi_median": float(W.edi.median()),
           "debt_came_due_pct_2016on": round(100 * W.debt_came_due.mean(), 1)}, open(ROOT / "data/results/p4_edi_summary.json", "w"))
cl = W.groupby("cls").agg(clearances=("k_number", "size"), edi_median=("edi", "median"),
                          edi_q1=("edi", lambda s: s.quantile(.25)), edi_q3=("edi", lambda s: s.quantile(.75)),
                          debt_came_due_pct=("debt_came_due", lambda s: round(100 * s.mean(), 1)))
cl.to_csv(ROOT / "data/results/p4_edi_class.csv")
print(len(W), "clearances 2016 on; EDI median", W.edi.median(), "IQR", W.edi.quantile(.25), "-", W.edi.quantile(.75))
print(cl.to_string())
print("debt came due (any direct predicate recalled after clearance), all lineage clearances:", round(100 * L.debt_came_due.mean(), 1), "%")
# does EDI relate to the device's own recall record? (descriptive check only)
W["recalled_since"] = W.n_recalls > 0
print(W.groupby(pd.qcut(W.edi, 5, labels=["Q1 low", "Q2", "Q3", "Q4", "Q5 high"]), observed=True).recalled_since.mean().round(3).to_string())
# "debt came due" across all lineage clearances (class level, no names): a direct predicate recalled after clearance
dd = pd.concat([L.groupby("cls").debt_came_due.agg(["size", "mean"]),
                pd.DataFrame({"size": [len(L)], "mean": [L.debt_came_due.mean()]}, index=["All spine"])])
dd["pct"] = (100 * dd["mean"]).round(1)
dd.rename(columns={"size": "clearances"})[["clearances", "pct"]].to_csv(ROOT / "data/results/p4_debt_came_due_class.csv")
