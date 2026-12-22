"""Phase 9: sponsor FDA compliance history as time-respecting features for each device-year interval.

Source: data/derived/p9_compliance_events.csv (FDA Data Dashboard inspections, citations and compliance actions plus
FDA's warning-letter listing, matched to 510(k) sponsors; high and medium confidence matches only; not distributed).
Lags: inspection classifications and Form 483 citations count from 90 days after the inspection end date (classification
posts later); warning letters from 30 days after issue. Windows look back 5 years from the lagged date.
  cmp_has_record        any device inspection of the sponsor on file before s
  cmp_insp_60m          inspections (log1p)            cmp_oai_60m / cmp_vai_60m   official / voluntary action indicated
  cmp_cit_60m           Form 483 citations (log1p)     cmp_cit_<area>_60m          by quality-system area:
                        design (820.30), capa (820.100), complaint (820.198 and Part 803 MDR), supplier (820.50),
                        process (820.70, 820.72, 820.75, 820.80, 820.86, 820.90)
  cmp_wl_60m            warning letters                cmp_years_since_insp        years since the last inspection
Output: data/derived/p9_compliance.csv (k_number, start, cmp_*)
"""
import re
from bisect import bisect_right
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
C = pd.read_csv(ROOT / "data/derived/p9_compliance_events.csv", parse_dates=["event_date"])
C = C[C.match_confidence.isin(["high", "medium"])].copy()
C["insp_id"] = C.subject.str.extract(r"Inspection (\d+)")[0]
C["cfr"] = C.subject.str.extract(r"21 CFR (\d{3}\.\d+)")[0]
X = pd.read_csv(ROOT / "data/derived/p9_features.csv", usecols=["k_number", "start"], parse_dates=["start"])
ref = pd.read_csv(ROOT / "data/derived/k510_reference_20260923.csv", dtype=str).set_index("k_number")
X["applicant"] = X.k_number.map(ref.applicant)

AREA = {"design": lambda c: c == "820.30", "capa": lambda c: c == "820.100",
        "complaint": lambda c: c == "820.198" or c.startswith("803."), "supplier": lambda c: c == "820.50",
        "process": lambda c: c in {"820.70", "820.72", "820.75", "820.80", "820.86", "820.90"}}
L90, L30 = pd.Timedelta(days=90), pd.Timedelta(days=30)
e0 = np.array([], dtype="datetime64[ns]")
arrs = {}
for a, g in C.groupby("applicant"):
    ins = g[g.event_type == "inspection"].drop_duplicates("insp_id")
    cit = g[g.event_type == "citation"].drop_duplicates(["insp_id", "cfr"])
    wl = g[g.event_type == "warning_letter"].drop_duplicates("event_date")
    d = {"insp": np.sort((ins.event_date + L90).values), "oai": np.sort((ins[ins.classification == "OAI"].event_date + L90).values),
         "vai": np.sort((ins[ins.classification == "VAI"].event_date + L90).values), "cit": np.sort((cit.event_date + L90).values),
         "wl": np.sort((wl.event_date + L30).values), "insp_raw": np.sort((ins.event_date + L90).values)}
    for k, fn in AREA.items():
        d["cit_" + k] = np.sort((cit[cit.cfr.fillna("").map(fn).astype(bool).values].event_date + L90).values)
    arrs[a] = d

def win(arr, s, months=60):
    hi = np.datetime64(s); lo = np.datetime64(s - pd.DateOffset(months=months))
    return bisect_right(arr, hi) - bisect_right(arr, lo)

rows = []
for a, s in zip(X.applicant, X.start):
    d = arrs.get(a)
    if d is None:
        rows.append({"cmp_has_record": 0.0}); continue
    r = {"cmp_has_record": float(bisect_right(d["insp"], np.datetime64(s)) > 0)}
    for k in ["insp", "oai", "vai", "cit", "wl"] + ["cit_" + k for k in AREA]:
        r[f"cmp_{k}_60m"] = win(d[k], s)
    i = bisect_right(d["insp_raw"], np.datetime64(s))
    r["cmp_years_since_insp"] = (s - pd.Timestamp(d["insp_raw"][i - 1])).days / 365.25 if i > 0 else np.nan
    rows.append(r)
F = pd.DataFrame(rows).fillna({c: 0.0 for c in ["cmp_insp_60m", "cmp_oai_60m", "cmp_vai_60m", "cmp_cit_60m", "cmp_wl_60m"] + [f"cmp_cit_{k}_60m" for k in AREA]})
for c in ["cmp_insp_60m", "cmp_cit_60m"] + [f"cmp_cit_{k}_60m" for k in AREA]:
    F[c] = np.log1p(F[c])
F["cmp_oai_60m"] = F.cmp_oai_60m.clip(upper=3); F["cmp_wl_60m"] = F.cmp_wl_60m.clip(upper=3)
out = pd.concat([X[["k_number", "start"]], F], axis=1)
out.to_csv(ROOT / "data/derived/p9_compliance.csv", index=False)
print(out.describe().T[["count", "mean", "max"]].round(3).to_string())
