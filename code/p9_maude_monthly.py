"""Phase 9: monthly MAUDE complaint features from the raw field-subset pull (data/raw/openfda/maude_spine_fields_20260930.jsonl).

Reports are dated by date_received (what FDA held) and count only when received 30 days or more before the interval start
s. Late reports (received more than 180 days after the manufacturer became aware: retrospective and remediation batches)
are dropped. Keys: the report's K number (pma_pmn_number) and, for reach beyond K-linked reports, its brand
(manufacturer's first distinctive word + first brand word).
  mm_k_3m / 6m / 12m / 24m    reports on this K number in the trailing window (log1p)
  mm_k_inj_12m / mm_k_malf_12m
  mm_k_trend                  log1p(last 6 months) - log1p(prior 6 months)
  mm_k_<problem>_12m          reports naming breakage/fracture, migration/dislodgement, loosening, disassembly,
                              deformation or material problems, and use-error/implant-failure terms
  mm_brand_12m / mm_brand_trend  the same for the device's brand key
  mm_k_months_since           months since the last report (NaN if none)
Coverage: intervals starting 2015 or later (earlier rows NaN).
Output: data/derived/p9_maude_monthly.csv
"""
import json
import re
from bisect import bisect_left
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = pd.DataFrame([json.loads(l) for l in open(ROOT / "data/raw/openfda/maude_spine_fields_20260930.jsonl")])
R = R.drop_duplicates("mdr_report_key")
R["dr"] = pd.to_datetime(R.date_received, format="%Y%m%d", errors="coerce")
R["dm"] = pd.to_datetime(R.date_manufacturer_received, format="%Y%m%d", errors="coerce")
late = (R.dr - R.dm).dt.days > 180
print("reports", len(R), "late dropped", int(late.sum()))
R = R[~late & R.dr.notna()].copy()
R["k"] = R.pma_pmn_number.fillna("").str.upper().str.extract(r"(K\d{6})")[0]
pp = R.product_problems.apply(lambda v: " | ".join(str(x) for x in v if x) if isinstance(v, list) else "").str.lower()
PROB = {"break": r"break|fractur|crack", "migr": r"migrat|disloca|dislodg|expuls|backout|back out|shift", "loose": r"loos",
        "disas": r"disassembl|detach|separat|uncoupl", "deform": r"deform|bent|bend|collaps|materia", "fail": r"fail|malfunct"}
for k, pat in PROB.items():
    R["p_" + k] = pp.str.contains(pat)
R["inj"] = R.event_type.eq("Injury"); R["malf"] = R.event_type.eq("Malfunction")
STOP = {"inc", "llc", "ltd", "corp", "co", "the", "medical", "usa", "spine", "spinal", "orthopedics", "sofamor", "danek", "international"}
def bkey(m, b):
    mw = [w for w in re.findall(r"[a-z0-9]+", str(m).lower()) if w not in STOP and len(w) > 2]
    bw = [w for w in re.findall(r"[a-z0-9]+", str(b).lower()) if len(w) > 2]
    return (mw[0] if mw else "") + ":" + (bw[0] if bw else "")
R["bk"] = [bkey(m, b) for m, b in zip(R.manufacturer, R.brand)]

X = pd.read_csv(ROOT / "data/derived/p9_features.csv", usecols=["k_number", "start"], parse_dates=["start"])
# each K's brand key: most common brand key among its K-linked reports
kb = R.dropna(subset=["k"]).groupby("k").bk.agg(lambda s: s.mode().iat[0])
e0 = np.array([], dtype="datetime64[ns]")
def arrays(g):
    d = {"all": np.sort(g.dr.values), "inj": np.sort(g[g.inj].dr.values), "malf": np.sort(g[g.malf].dr.values)}
    for k in PROB: d[k] = np.sort(g[g["p_" + k]].dr.values)
    return d
byk = {k: arrays(g) for k, g in R.dropna(subset=["k"]).groupby("k")}
byb = {b: {"all": np.sort(g.dr.values)} for b, g in R.groupby("bk")}
def cnt(a, s, m, lag=30):
    hi = np.datetime64(s - pd.Timedelta(days=lag)); lo = np.datetime64(s - pd.Timedelta(days=lag) - pd.DateOffset(months=m))
    return bisect_left(a, hi) - bisect_left(a, lo)
rows = []
for k, s in zip(X.k_number, X.start):
    if s < pd.Timestamp("2015-01-01"):
        rows.append({}); continue
    d = byk.get(k, {}); b = byb.get(kb.get(k, "?"), {})
    a = d.get("all", e0)
    r = {f"mm_k_{m}m": cnt(a, s, m) for m in (3, 6, 12, 24)}
    r["mm_k_inj_12m"] = cnt(d.get("inj", e0), s, 12); r["mm_k_malf_12m"] = cnt(d.get("malf", e0), s, 12)
    r["mm_k_trend"] = np.log1p(r["mm_k_6m"]) - np.log1p(cnt(a, s - pd.DateOffset(months=6), 6))
    for p in PROB: r[f"mm_k_{p}_12m"] = cnt(d.get(p, e0), s, 12)
    ba = b.get("all", e0)
    r["mm_brand_12m"] = cnt(ba, s, 12)
    r["mm_brand_trend"] = np.log1p(cnt(ba, s, 6)) - np.log1p(cnt(ba, s - pd.DateOffset(months=6), 6))
    i = bisect_left(a, np.datetime64(s - pd.Timedelta(days=30)))
    r["mm_k_months_since"] = (s - pd.Timestamp(a[i - 1])).days / 30.4 if i > 0 else np.nan
    rows.append(r)
F = pd.DataFrame(rows)
for c in [c for c in F.columns if c.endswith("m") and c.startswith("mm_") and "since" not in c]:
    F[c] = np.log1p(F[c])
out = pd.concat([X, F], axis=1)
out.to_csv(ROOT / "data/derived/p9_maude_monthly.csv", index=False)
print("K-linked reports", int(R.k.notna().sum()), "of", len(R), "; cohort Ks with reports", len(set(byk) & set(X.k_number)))
print(out.describe().T[["count", "mean", "max"]].round(3).to_string())
