"""Phase 5: extend the Phase 3 hazard panel with recall-timing exposures and joint-recall outcomes.

Baseline exposures (direct predicates, all lineage roles, as in Phase 3):
  rec_before_design  a predicate had a design-caused recall before the clearance (FDA 2023 draft best-practice rule)
  rec_before_other   a predicate had a recall before the clearance, none design-caused
  rec_after_only     no predicate recall before the clearance, but one on or after it (to 2026-08-24). Unknowable at
                     clearance, so it works as a negative-control exposure: any association reflects shared family risk,
                     not reliance on a known recall
  class1_before      a predicate had a Class I recall before the clearance (Kadakia et al. 2023 definition)
Outcome split of y_any (first recall after clearance):
  y_joint     the first recall shares a recall event (res_event_number) with a recall of one of its predicates
  y_nonjoint  every other first recall
Output: data/derived/p5_panel.csv, plus data/results/p5_panel_counts.csv
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
END = pd.Timestamp("2026-08-24")

P = pd.read_csv(ROOT / "data/derived/p3_panel.csv", parse_dates=["start"])
f = pd.read_csv(ROOT / "data/results/clearance_features_20260925.csv", parse_dates=["decision_date"]).set_index("k_number")
rec = pd.read_csv(ROOT / "data/derived/recalls_by_k_20260925.csv", parse_dates=["event_date_initiated"])
rec["label"] = rec.root_cause.fillna("").str.contains("label", case=False)
rec["design"] = rec.root_cause.fillna("").str.contains("design", case=False) & ~rec.label
rec["class1"] = rec.classification.eq("Class I")
ev = rec.groupby(["k_number", "res_event_number"]).agg(date=("event_date_initiated", "min"), design=("design", "any"),
                                                        class1=("class1", "any")).reset_index()
edges = pd.read_csv(ROOT / "data/derived/graph_edges.csv")
preds = edges.groupby("subject").number.apply(lambda s: sorted(set(s)))
ev_by_k = {k: g for k, g in ev.groupby("k_number")}

rows = []
for k in P.k_number.unique():
    d = f.loc[k, "decision_date"]
    pe = pd.concat([ev_by_k[p] for p in preds.get(k, []) if p in ev_by_k] or [ev.iloc[:0]])
    before, after = pe[pe.date < d], pe[(pe.date >= d) & (pe.date <= END)]
    own = ev_by_k.get(k, ev.iloc[:0])
    own = own[own.date >= d].sort_values("date")
    first_joint = bool(len(own)) and own.iloc[0].res_event_number in set(pe.res_event_number)
    rows.append(dict(k_number=k, rec_before_design=before.design.any(), rec_before_any=len(before) > 0,
                     rec_after_any=len(after) > 0, class1_before=before.class1.any(), first_joint=first_joint))
X = pd.DataFrame(rows)
X["rec_before_other"] = X.rec_before_any & ~X.rec_before_design
X["rec_after_only"] = ~X.rec_before_any & X.rec_after_any
P = P.merge(X, on="k_number")
P["y_joint"] = (P.y_any.eq(1) & P.first_joint).astype(int)
P["y_nonjoint"] = (P.y_any.eq(1) & ~P.first_joint).astype(int)
P.to_csv(ROOT / "data/derived/p5_panel.csv", index=False)

base = P.drop_duplicates("k_number")
grp = pd.Series("never recalled", index=base.index)
grp[base.rec_after_only] = "recalled only after clearance"
grp[base.rec_before_other] = "recalled before, not design"
grp[base.rec_before_design] = "design recall before (FDA rule)"
ev_k = P.groupby("k_number")[["y_any", "y_joint", "y_nonjoint", "y_design"]].sum()
yrs = P.groupby("k_number").exposure.sum()
t = pd.DataFrame({"group": grp.values, "k": base.k_number.values}).set_index("k")
t = t.join(ev_k).join(yrs)
out = t.groupby("group").agg(clearances=("y_any", "size"), device_years=("exposure", "sum"), first_recalls=("y_any", "sum"),
                             joint=("y_joint", "sum"), nonjoint=("y_nonjoint", "sum"), design=("y_design", "sum"))
out["per_1000_dy"] = (1000 * out.first_recalls / out.device_years).round(1)
out["nonjoint_per_1000_dy"] = (1000 * out.nonjoint / out.device_years).round(1)
out.round(1).to_csv(ROOT / "data/results/p5_panel_counts.csv")
print(out.round(1).to_string())
print("class1_before clearances:", int(base.class1_before.sum()), "| joint first recalls:", int(P.y_joint.sum()), "of", int(P.y_any.sum()))
