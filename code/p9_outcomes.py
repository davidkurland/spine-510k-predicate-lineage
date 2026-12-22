"""Phase 9: clinically relevant recall outcomes, aligned row by row with the hazard panel (data/derived/p6_panel.csv).
Each device's first recall after clearance (the event that ends follow-up) is typed; other first recalls count as
censoring for these outcomes, as y_design and y_label do in Phases 3-6.
  y_clin_rule   first recall whose FDA root cause is not labeling (Error in labeling, Labeling Change Control, Labeling
                False and Misleading, Labeling design, Labeling mix-ups) and not Use error
  y_clin_read   first recall whose reason text, read by a language-model classifier (Claude Sonnet; labels in
                data/derived/p9_first_recall_reading.csv; two records linked in error to non-spine devices, a BNP assay and a
                linear accelerator, are labelled mislinked_non_spine), describes implant failure, a surgical hazard
                (instrument, navigation or robot) or a sterility failure
  y_implant     reason text describes an implanted component that could fail in the patient
Output: data/derived/p9_outcomes.csv (k_number, start, y_any, y_clin_rule, y_clin_read, y_implant)"""
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
P = pd.read_csv(ROOT / "data/derived/p6_panel.csv")
rec = pd.read_csv(ROOT / "data/derived/recalls_by_k_20260925.csv", parse_dates=["event_date_initiated"])
f = pd.read_csv(ROOT / "data/results/clearance_features_20260925.csv", parse_dates=["decision_date"]).set_index("k_number")
r = rec[rec.k_number.isin(P.k_number)].copy(); r["dec"] = r.k_number.map(f.decision_date)
fe = r[r.event_date_initiated >= r.dec].sort_values("event_date_initiated").groupby("k_number").first()
LAB = {"Error in labeling", "Labeling Change Control", "Labeling False and Misleading", "Labeling design", "Labeling mix-ups", "Use error"}
k = P.k_number
O = P[["k_number", "start", "y_any"]].copy()
O["y_clin_rule"] = (P.y_any.eq(1) & ~k.map(fe.root_cause).isin(LAB)).astype(int)
rd = ROOT / "data/derived/p9_first_recall_reading.csv"
if rd.exists():
    C = pd.read_csv(rd).drop_duplicates("product_res_number").set_index("product_res_number")
    imp = k.map(fe.product_res_number).map(C.patient_impact)
    O["y_clin_read"] = (P.y_any.eq(1) & imp.isin(["implant_failure", "surgical_hazard", "sterility"])).astype(int)
    O["y_implant"] = (P.y_any.eq(1) & imp.eq("implant_failure")).astype(int)
O.to_csv(ROOT / "data/derived/p9_outcomes.csv", index=False)
print(O.drop(columns=["k_number", "start"]).sum().to_dict())
print("test period (2020+):", O[pd.to_datetime(O.start).dt.year >= 2020].drop(columns=["k_number", "start"]).sum().to_dict())
