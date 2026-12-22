"""Phase 6: sample of the predicate recall events that define the design-recall exposure, with FDA's recall reason text,
for an independent check of whether FDA's root-cause code "design" reflects a device design flaw.
Reads data/raw/openfda/recalls_all_20260925.jsonl (streamed, not edited). Output: data/derived/p6_design_reason_sample.csv
Usage: python code/p6_design_sample.py [rest]; the rest option draws the events not in the first sample and writes
data/derived/p6_design_reason_sample_rest.csv."""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P = pd.read_csv(ROOT / "data/derived/p6_panel.csv").drop_duplicates("k_number")
f = pd.read_csv(ROOT / "data/results/clearance_features_20260925.csv", parse_dates=["decision_date"]).set_index("k_number")
rec = pd.read_csv(ROOT / "data/derived/recalls_by_k_20260925.csv", parse_dates=["event_date_initiated"])
lab = rec.root_cause.fillna("").str.contains("label", case=False)
rec = rec[rec.root_cause.fillna("").str.contains("design", case=False) & ~lab]
E = pd.read_csv(ROOT / "data/derived/graph_edges.csv")
x = E[E.subject.isin(P[P.rec_before_design].k_number)].merge(rec, left_on="number", right_on="k_number")
x = x[x.event_date_initiated < x.subject.map(f.decision_date)]
events = x.drop_duplicates("res_event_number")
print("design events defining the exposure:", len(events), "| root causes:", events.root_cause.value_counts().to_dict())
s = pd.concat([g.sample(min(len(g), max(8, round(80 * len(g) / len(events)))), random_state=7) for _, g in events.groupby("root_cause")])
import sys
if len(sys.argv) > 1 and sys.argv[1] == "rest":  # the events not in the first sample, so every exposure-defining event is classified
    first = set(pd.read_csv(ROOT / "data/derived/p6_design_reason_sample.csv").res_event_number)
    s = events[~events.res_event_number.isin(first)]
want = set(s.product_res_number)
found = {}
with open(ROOT / "data/raw/openfda/recalls_all_20260925.jsonl") as fh:
    for line in fh:
        if not any(w in line for w in ("product_res_number",)): continue
        r = json.loads(line)
        if r.get("product_res_number") in want:
            found[r["product_res_number"]] = dict(reason_for_recall=r.get("reason_for_recall", ""), product_description=(r.get("product_description") or "")[:300],
                                                   action=(r.get("action") or "")[:200])
s = s.assign(**{k: s.product_res_number.map(lambda p: found.get(p, {}).get(k, "")) for k in ("reason_for_recall", "product_description", "action")})
s[["res_event_number", "product_res_number", "event_date_initiated", "root_cause", "product_code", "reason_for_recall", "product_description"]].to_csv(ROOT / ("data/derived/p6_design_reason_sample_rest.csv" if len(sys.argv) > 1 and sys.argv[1] == "rest" else "data/derived/p6_design_reason_sample.csv"), index=False)
print("sampled", len(s), "| with reason text", int((s.reason_for_recall != "").sum()))
