"""Phase 1: pull every openFDA device recall (2002 on) and enforcement report, for recall history of any predicate.

Raw JSONL in data/raw/openfda/ (never edited); slim join table data/derived/recalls_by_k_20260925.csv
(one row per recall x K number: k_number, product_res_number, res_event_number, event_date_initiated, root_cause,
product_code, recalling_firm, classification).
"""
import json, sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
from spineintel import openfda

RAW = ROOT / "data/raw/openfda"
rec_p, enf_p = RAW / "recalls_all_20260925.jsonl", RAW / "enforcement_all_20260925.jsonl"
if not rec_p.exists():
    with open(rec_p, "w") as f:
        for r in openfda.pull("recall", "event_date_initiated:[2002-01-01 TO 2026-12-31]", date_field="event_date_initiated"):
            f.write(json.dumps(r) + "\n")
if not enf_p.exists():
    with open(enf_p, "w") as f:
        for r in openfda.pull("enforcement", "report_date:[2004-01-01 TO 2026-12-31]", date_field="report_date"):
            f.write(json.dumps(r) + "\n")
rec = [json.loads(l) for l in open(rec_p)]
enf = {r["recall_number"]: r.get("classification") for r in map(json.loads, open(enf_p))}
rows = []
for r in rec:
    for k in r.get("k_numbers") or []:
        rows.append(dict(k_number=k, product_res_number=r.get("product_res_number"), res_event_number=r.get("res_event_number"),
                         event_date_initiated=r.get("event_date_initiated"), root_cause=r.get("root_cause_description"),
                         product_code=r.get("product_code"), recalling_firm=r.get("recalling_firm"),
                         classification=enf.get(r.get("product_res_number"))))
df = pd.DataFrame(rows)
df.to_csv(ROOT / "data/derived/recalls_by_k_20260925.csv", index=False)
print(len(rec), "recall records;", len(enf), "enforcement;", len(df), "recall x K rows;", df.k_number.nunique(), "K numbers;",
      df.classification.value_counts(dropna=False).to_dict(), df.event_date_initiated.min(), df.event_date_initiated.max())
