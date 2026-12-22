"""Cohort flow: from the clearance list to each analysis set, with the reason for each
step, and the device-years and first recalls scored in each test year of the prediction analysis.
Usage: python code/p12_flow.py
Output: data/results/p12_cohort_flow.csv, data/results/p12_device_years_by_year.csv, data/results/p12_maude_report_counts.csv,
data/results/p12_linkage_counts.csv, data/results/p12_cohort_by_exposure.csv"""
import argparse
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
END = pd.Timestamp("2026-08-24")
f = pd.read_csv(ROOT / "data/results/clearance_features_20260925.csv", parse_dates=["decision_date"], low_memory=False)
lin = f[f.has_pdf & (f.n_pred > 0)]
early = lin.decision_date < "2005-01-01"
late = lin.decision_date >= END - pd.DateOffset(years=1)
P = pd.read_csv(ROOT / "data/derived/p6_panel.csv", low_memory=False)
coh = P.drop_duplicates("k_number")
assert len(coh) == int((~early & ~late).sum())
S = pd.read_csv(ROOT / "data/derived/p9_screen_flags.csv")
M = pd.read_json(ROOT / "data/results/p5_maude.json", typ="series")
rows = [
    ("Spine 510(k) clearances on the list, 1990-2026", len(f), ""),
    ("Summary available online", int(f.has_pdf.sum()), f"{int((~f.has_pdf).sum())} had no summary online"),
    ("Summary names at least one predicate (lineage atlas)", len(lin), f"{int(f.has_pdf.sum()) - len(lin)} named no predicate we could identify"),
    ("Decided January 1, 2005 to August 24, 2025 (hazard cohort)", len(coh),
     f"{int(early.sum())} decided before 2005, when recall records are incomplete; {int(late.sum())} decided after August 24, 2025, with under 1 year of follow-up"),
    ("Hazard cohort: device-years of follow-up", round(float(P.exposure.sum())), ""),
    ("Hazard cohort: first recalls", int(P.y_any.sum()), ""),
    ("Decided 2005-2021 (screens at clearance, five years of follow-up)", len(S), f"{len(coh) - len(S)} decided after 2021"),
    ("Still unrecalled at year 5 (landmark analysis)", int(P[P.age >= 5].k_number.nunique()),
     f"{len(coh) - int(P[P.age >= 5].k_number.nunique())} recalled or followed for under 5 years"),
    ("With a calendar year after clearance in 2019-2025 (MAUDE model)", int(M["devices"]),
     f"{len(coh) - int(M['devices'])} with no full calendar year after clearance in 2019-2025"),
    ("With follow-up from 2015 (hazard model with the maker's record and complaints)", int(P[P.calyear >= 2015].k_number.nunique()),
     f"{len(coh) - int(P[P.calyear >= 2015].k_number.nunique())} recalled before 2015"),
]
pd.DataFrame(rows, columns=["step", "n", "excluded"]).to_csv(ROOT / "data/results/p12_cohort_flow.csv", index=False)
X = pd.read_csv(ROOT / "data/derived/p9_features.csv", usecols=["k_number", "calyear"])
O = pd.read_csv(ROOT / "data/derived/p9_outcomes.csv")
X["y_any"], X["y_clin"] = O.y_any.values, O.y_clin_read.values
Y = X[X.calyear.between(2013, 2025)].groupby("calyear").agg(device_years=("k_number", "size"), devices=("k_number", "nunique"),
                                                         first_recalls=("y_any", "sum"), clinically_relevant=("y_clin", "sum")).reset_index()
Y["training_device_years"] = [int((X.calyear < t).sum()) for t in Y.calyear]
Y["training_first_recalls"] = [int(X[X.calyear < t].y_any.sum()) for t in Y.calyear]
Y.to_csv(ROOT / "data/results/p12_device_years_by_year.csv", index=False)
print(pd.DataFrame(rows, columns=["step", "n", "excluded"]).to_string()); print(Y.to_string())
print("2013-2025:", int(Y.device_years.sum()), int(Y.first_recalls.sum()), "| 2020-2025:", int(Y[Y.calyear >= 2020].device_years.sum()), int(Y[Y.calyear >= 2020].first_recalls.sum()))

# MAUDE reports behind the monthly complaint counts: pulled, received more than 180 days late, kept
R = pd.DataFrame([json.loads(l) for l in open(ROOT / "data/raw/openfda/maude_spine_fields_20260930.jsonl")]).drop_duplicates("mdr_report_key")
dr = pd.to_datetime(R.date_received, format="%Y%m%d", errors="coerce")
dm = pd.to_datetime(R.date_manufacturer_received, format="%Y%m%d", errors="coerce")
late = ((dr - dm).dt.days > 180) | dr.isna()
pd.DataFrame([("reports pulled", len(R)), ("received more than 180 days after the manufacturer became aware", int(late.sum())),
              ("kept for the monthly complaint counts", int((~late).sum()))], columns=["step", "n"]).to_csv(ROOT / "data/results/p12_maude_report_counts.csv", index=False)
print(len(R), int(late.sum()), int((~late).sum()))

# linkage: recall records that carry a K number; inspection matching of applicants to FDA firm records
rec = [json.loads(l) for l in open(ROOT / "data/raw/openfda/recalls_all_20260925.jsonl")]
with_k = sum(1 for r in rec if r.get("k_numbers"))
fm = pd.read_csv(ROOT / "data/derived/p9_compliance_firm_matches_20260930.csv", dtype=str)
link = [("openFDA device recall records pulled", len(rec)), ("recall records listing at least one 510(k) number", with_k),
        ("applicant names searched in FDA firm records", len(fm)),
        ("matched at high or medium confidence (used)", int(fm.conf.isin(["high", "medium"]).sum())),
        ("matched at low confidence (not used)", int((fm.conf == "low").sum()))]
pd.DataFrame(link, columns=["step", "n"]).to_csv(ROOT / "data/results/p12_linkage_counts.csv", index=False)
print(link)

# hazard cohort by exposure group: size, follow-up, events, crude rate ratio against never-recalled predicates
b = P.drop_duplicates("k_number").set_index("k_number")
grp = pd.Series("Never recalled", index=b.index)
grp[b.rec_before_other == 1] = "Other recall before clearance"; grp[b.rec_before_design == 1] = "Design recall before clearance"
grp[b.rec_after_only == 1] = "Recalled only after clearance"
P["grp"] = P.k_number.map(grp)
g = P.groupby("grp").agg(device_years=("exposure", "sum"), first_recalls=("y_any", "sum"))
g["clearances"] = grp.value_counts()
g["rate_per_1000"] = 1000 * g.first_recalls / g.device_years
g["crude_rate_ratio"] = g.rate_per_1000 / g.rate_per_1000["Never recalled"]
for c, f_ in [("median_predicates", lambda d: d.n_pred.median()), ("other_company_pct", lambda d: 100 * d.cross_strict.mean()),
              ("pma_root_pct", lambda d: 100 * d.root_pma.mean()), ("clinical_data_pct", lambda d: 100 * d.clinical_any.mean()),
              ("special_510k_pct", lambda d: 100 * d.special.mean())]:
    g[c] = [f_(b[grp == k]) for k in g.index]
g = g.loc[["Never recalled", "Design recall before clearance", "Other recall before clearance", "Recalled only after clearance"]].round(2).reset_index()
g.to_csv(ROOT / "data/results/p12_cohort_by_exposure.csv", index=False); print(g.to_string())
lm = P[P.age >= 5].k_number.nunique()
print("not at risk at year 5:", len(b) - lm, "| no year in 2019-2025:", len(b) - int(M["devices"]), "| no follow-up from 2015:", len(b) - int(P[P.calyear >= 2015].k_number.nunique()))
