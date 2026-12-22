"""Phase 6: GUDID device-identifier (DI) counts per 510(k) number, a proxy for catalog breadth and installed base.
One openFDA count query per spine product code (plus OLO and HAW): device/udi, count=premarket_submissions.submission_number.
Raw responses: data/raw/openfda/udi_di_counts_by_code_20260928_v2.json (never edited). Table: data/derived/udi_di_by_k_20260928.csv"""
import json, sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
from spineintel import openfda

codes = list(pd.read_csv((Path(__file__).resolve().parents[1] / "data/reference/product_codes.csv")).product_code) + ["OLO", "HAW"]
raw, rows = {}, []
for c in codes:
    try:
        d = openfda.get("udi", {"search": f"product_codes.code:{c}", "count": "premarket_submissions.submission_number", "limit": 1000})
        res = d.get("results", [])
    except Exception as ex:
        print(c, "error", str(ex)[:80]); res = []
    raw[c] = res
    rows += [dict(product_code=c, k_number=r["term"].upper(), n_di=r["count"]) for r in res]
    print(c, len(res))
out = ROOT / "data/raw/openfda/udi_di_counts_by_code_20260928_v2.json"
if not out.exists():
    json.dump(raw, open(out, "w"))
T = pd.DataFrame(rows)
T = T[T.k_number.str.match(r"^K\d{6}$")].groupby("k_number").n_di.max().reset_index()  # a DI listing several codes appears under each; max avoids double counting
T.to_csv(ROOT / "data/derived/udi_di_by_k_20260928.csv", index=False)
print(len(T), "K numbers with GUDID DIs; median", T.n_di.median())
