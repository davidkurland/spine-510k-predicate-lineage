"""Phase 6: design-recall exposure restricted to recalls whose reason text confirms a design or software fault.
Every exposure-defining predicate design recall event (110) was classified from FDA's reason-for-recall text by the
language-model classifier (Claude Sonnet; data/derived/p6_design_reason_classified*.csv). A clearance is 'verified' exposed when at
least one of its predicate's prior design-coded recall events reads as design or software; clearances whose only prior
design-coded recalls read as manufacturing, labeling, sterility or unclear move to the 'other prior recall' group.
Output: data/derived/p6_panel_verified.csv and data/results/p6_verified_summary.csv"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
s1 = pd.read_csv(ROOT / "data/derived/p6_design_reason_sample.csv")[["res_event_number", "product_res_number"]]
c1 = pd.read_csv(ROOT / "data/derived/p6_design_reason_classified.csv").merge(s1, on="product_res_number")
c2 = pd.read_csv(ROOT / "data/derived/p6_design_reason_classified_rest.csv")
C = pd.concat([c1, c2], ignore_index=True).drop_duplicates("res_event_number")
import sys
HIGH_ONLY = len(sys.argv) > 1 and sys.argv[1] == "high"  # harsher check: only high-confidence readings count
C["verified"] = C.true_cause.isin(["design", "software"]) & (C.confidence.eq("high") if HIGH_ONLY else C.confidence.isin(["high", "medium"]))
ver_events = set(C[C.verified].res_event_number)
P = pd.read_csv(ROOT / "data/derived/p6_panel.csv")
f = pd.read_csv(ROOT / "data/results/clearance_features_20260925.csv", parse_dates=["decision_date"]).set_index("k_number")
rec = pd.read_csv(ROOT / "data/derived/recalls_by_k_20260925.csv", parse_dates=["event_date_initiated"])
E = pd.read_csv(ROOT / "data/derived/graph_edges.csv")
x = E[E.subject.isin(P.k_number)].merge(rec[rec.res_event_number.isin(ver_events)], left_on="number", right_on="k_number")
x = x[x.event_date_initiated < x.subject.map(f.decision_date)]
ks = set(x.subject)
P["rec_before_design_verified"] = P.k_number.isin(ks)
P["rec_before_other_v"] = P.rec_before_any.astype(bool) & ~P.rec_before_design_verified
P.to_csv(ROOT / ("data/derived/p6_panel_verified_high.csv" if HIGH_ONLY else "data/derived/p6_panel_verified.csv"), index=False)
b = P.drop_duplicates("k_number")
out = pd.DataFrame([dict(events_classified=len(C), verified_events=int(C.verified.sum()), share_verified=round(100 * C.verified.mean(), 1),
                         unclear=int((C.true_cause == "unclear").sum()), clear_non_design=int((~C.true_cause.isin(["design", "software", "unclear"])).sum()), low_confidence_design=int((C.true_cause.isin(["design", "software"]) & ~C.verified).sum()),
                         design_exposed=int(b.rec_before_design.sum()), verified_exposed=int(b.rec_before_design_verified.sum()))])
out.to_csv(ROOT / ("data/results/p6_verified_summary_high.csv" if HIGH_ONLY else "data/results/p6_verified_summary.csv"), index=False)
print(out.to_string(index=False)); print(C.true_cause.value_counts().to_dict())
