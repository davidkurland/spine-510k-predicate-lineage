"""Records linked to clearances, by source, and the FDA root-cause values behind the two cause-specific outcomes.

Linkage is by 510(k) number throughout. For each source the table gives the records pulled, the records that carry a
510(k) number, the records linked to a clearance on the spine list and to a clearance in the hazard cohort, and the
number of clearances with at least one linked record. Firm-level records (inspections, citations, warning letters) are
matched by applicant name; their counts are carried over from data/results/p12_linkage_counts.csv.

The cause-specific outcomes follow code/p3_panel.py: a labeling recall has an FDA root cause containing "label"; a
design-caused recall has a root cause containing "design" and not "label". The second table lists the root-cause values
that fall under each rule among recall records linked to hazard-cohort clearances, with the number of recall records.

Usage: python code/p12_linkage_by_source.py
Output: data/results/p12_linkage_by_source.csv, data/results/p12_outcome_root_causes.csv, data/results/p12_maude_unlinked_by_code.csv (MAUDE reports
with a 510(k) number that is not on the spine list, by the product code of the report), data/results/p12_recall_record_no_event.csv
(hazard-cohort clearances with a recall record and no first recall counted in follow-up, with the reason)"""
import argparse, json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()

f = pd.read_csv(ROOT / "data/results/clearance_features_20260925.csv", low_memory=False)
spine = set(f.k_number)
cohort = set(pd.read_csv(ROOT / "data/derived/p6_panel.csv", usecols=["k_number"]).k_number)
L = pd.read_csv(ROOT / "data/results/p12_linkage_counts.csv").set_index("step").n

rec = pd.read_csv(ROOT / "data/derived/recalls_by_k_20260925.csv")
assert rec.product_res_number.nunique() == L["recall records listing at least one 510(k) number"]
rl, rc = rec[rec.k_number.isin(spine)], rec[rec.k_number.isin(cohort)]

M = pd.DataFrame([json.loads(l) for l in open(ROOT / "data/raw/openfda/maude_spine_fields_20260930.jsonl")]).drop_duplicates("mdr_report_key")
mk = M.pma_pmn_number.fillna("").str.strip().str.upper()

rows = [
    dict(source="openFDA device recall records, all devices", pulled=int(L["openFDA device recall records pulled"]),
         with_510k_number=rec.product_res_number.nunique(), linked_spine_list=rl.product_res_number.nunique(),
         spine_list_clearances=rl.k_number.nunique(), linked_hazard_cohort=rc.product_res_number.nunique(),
         hazard_cohort_clearances=rc.k_number.nunique()),
    dict(source="FDA recall events (event numbers) among those records", pulled="", with_510k_number=rec.res_event_number.nunique(),
         linked_spine_list=rl.res_event_number.nunique(), spine_list_clearances=rl.k_number.nunique(),
         linked_hazard_cohort=rc.res_event_number.nunique(), hazard_cohort_clearances=rc.k_number.nunique()),
    dict(source="openFDA MAUDE reports for the cohort's product codes, received 2014-2026", pulled=len(M),
         with_510k_number=int(mk.str.match(r"^K\d{6}$").sum()), linked_spine_list=int(mk.isin(spine).sum()),
         spine_list_clearances=mk[mk.isin(spine)].nunique(), linked_hazard_cohort=int(mk.isin(cohort).sum()),
         hazard_cohort_clearances=mk[mk.isin(cohort)].nunique()),
    dict(source="Applicant names searched in FDA firm records (inspections, citations, warning letters)",
         pulled=int(L["applicant names searched in FDA firm records"]), with_510k_number="",
         linked_spine_list=int(L["matched at high or medium confidence (used)"]), spine_list_clearances="",
         linked_hazard_cohort="", hazard_cohort_clearances=""),
]
T = pd.DataFrame(rows)
T.to_csv(ROOT / "data/results/p12_linkage_by_source.csv", index=False)
print(T.to_string())

un = M[mk.str.match(r"^K\d{6}$") & ~mk.isin(spine)]
U = un.product_code.value_counts().rename_axis("product_code").reset_index(name="reports")
U = pd.concat([U, pd.DataFrame([dict(product_code="HAW and OLO (navigation)", reports=int(un.product_code.isin(["HAW", "OLO"]).sum())),
                                dict(product_code="all", reports=len(un))])])
U.to_csv(ROOT / "data/results/p12_maude_unlinked_by_code.csv", index=False)
print(U.tail(2).to_string())

# cohort clearances with a recall record but no first recall counted in the yearly intervals of data/derived/p6_panel.csv
PN = pd.read_csv(ROOT / "data/derived/p6_panel.csv", usecols=["k_number", "y_any"])
events = set(PN[PN.y_any == 1].k_number)
dec = pd.to_datetime(f.set_index("k_number").decision_date)
first = pd.to_datetime(rc.event_date_initiated).groupby(rc.k_number).min()
last = pd.to_datetime(rc.event_date_initiated).groupby(rc.k_number).max()
N = pd.DataFrame({"decision_date": dec.reindex(first.index), "first_record": first, "last_record": last})
N = N[~N.index.isin(events)]
N["reason"] = ["recall records dated before the clearance only" if l < d else
               "recall dated on an anniversary of the clearance (interval boundary), not counted" if any(fr == d + pd.DateOffset(years=j) for j in range(1, 25))
               else "other" for d, fr, l in zip(N.decision_date, N.first_record, N.last_record)]
N.reset_index().to_csv(ROOT / "data/results/p12_recall_record_no_event.csv", index=False)
print(N.reason.value_counts().to_string(), "| first recalls counted:", len(events))
assert len(events) + len(N) == rc.k_number.nunique() and not (N.reason == "other").any()

rc = rc.assign(label=rc.root_cause.fillna("").str.contains("label", case=False))
rc = rc.assign(design=rc.root_cause.fillna("").str.contains("design", case=False) & ~rc.label)
C = pd.concat([rc[rc[k]].groupby("root_cause").product_res_number.nunique().rename("recall_records").reset_index().assign(outcome=name)
               for k, name in (("design", "Design-caused recall"), ("label", "Labeling recall"))])[["outcome", "root_cause", "recall_records"]]
C.to_csv(ROOT / "data/results/p12_outcome_root_causes.csv", index=False)
print(C.to_string())
