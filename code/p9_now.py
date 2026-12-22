"""Phase 9: the regulator's view. FDA learns of a recall when the firm initiates it, before public posting, so these
features count recall events with NO publication lag, in the 3 and 12 months before the interval start s:
  now_co_3m / now_co_12m       the sponsor's recall events across all FDA devices (recalling firm matched as in p9_features)
  now_sib_3m / now_sib_12m     recalls of clearances sharing a direct predicate
  now_pred_3m                  recalls of direct predicates
  now_code_3m                  recalls in the same product code (any firm)
  now_co_code_12m              the sponsor's recalls in the same product code
All counts are log1p. Output: data/derived/p9_now.csv (k_number, start, now_*)
"""
import re
import sys
from bisect import bisect_right
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
from spineintel import companies

X = pd.read_csv(ROOT / "data/derived/p9_features.csv", usecols=["k_number", "start", "co_key"], parse_dates=["start"])
f = pd.read_csv(ROOT / "data/results/clearance_features_20260925.csv").set_index("k_number")
E = pd.read_csv(ROOT / "data/derived/graph_edges.csv")
rec = pd.read_csv(ROOT / "data/derived/recalls_by_k_20260925.csv", parse_dates=["event_date_initiated"])
ev = rec.groupby(["k_number", "res_event_number"]).agg(t=("event_date_initiated", "min"), firm=("recalling_firm", "first"),
                                                        code=("product_code", "first")).reset_index()
STOP = {'inc', 'llc', 'ltd', 'corp', 'corporation', 'co', 'the', 'medical', 'usa', 'us', 'spine', 'spinal', 'orthopedics',
        'orthopaedics', 'international', 'group', 'company', 'technologies', 'technology', 'systems', 'surgical', 'sa', 'gmbh',
        'limited', 'ag', 'de', 'and', 'of', 'devices', 'device', 'holdings', 'america', 'north', 'solutions'}
def key(nm):
    par = companies.parent(str(nm))[0]
    if par and par != "Other": return "P:" + par
    w = [x for x in re.findall(r"[a-z0-9]+", str(nm).lower()) if x not in STOP and len(x) > 2]
    return "N:" + (w[0] if w else str(nm).lower())
ev["fkey"] = ev.firm.map({n: key(n) for n in ev.firm.dropna().unique()})
e0 = np.array([], dtype="datetime64[ns]")
by_firm = {c: np.sort(g.drop_duplicates("res_event_number").t.values) for c, g in ev.groupby("fkey")}
by_fc = {k: np.sort(g.drop_duplicates("res_event_number").t.values) for k, g in ev.groupby(["fkey", "code"])}
by_code = {c: np.sort(g.drop_duplicates("res_event_number").t.values) for c, g in ev.groupby("code")}
ev_k = {k: g for k, g in ev.groupby("k_number")}
preds1 = E.groupby("subject").number.apply(set).to_dict()
cites = E.groupby("number").subject.apply(set).to_dict()
K = X.k_number.unique()
def merged(ks):
    gs = [ev_k[k] for k in ks if k in ev_k]
    return np.sort(pd.concat(gs).drop_duplicates("res_event_number").t.values) if gs else e0
sib = {k: merged(set().union(*[cites.get(p, set()) for p in preds1.get(k, set())]) - {k}) if preds1.get(k) else e0 for k in K}
prd = {k: merged(preds1.get(k, set()) - {k}) for k in K}
def c(arr, s, m):
    return bisect_right(arr, np.datetime64(s)) - bisect_right(arr, np.datetime64(s - pd.DateOffset(months=m)))
pc = X.k_number.map(f.product_code)
out = X[["k_number", "start"]].copy()
out["now_co_3m"] = [c(by_firm.get(k, e0), s, 3) for k, s in zip(X.co_key, X.start)]
out["now_co_12m"] = [c(by_firm.get(k, e0), s, 12) for k, s in zip(X.co_key, X.start)]
out["now_sib_3m"] = [c(sib[k], s, 3) for k, s in zip(X.k_number, X.start)]
out["now_sib_12m"] = [c(sib[k], s, 12) for k, s in zip(X.k_number, X.start)]
out["now_pred_3m"] = [c(prd[k], s, 3) for k, s in zip(X.k_number, X.start)]
out["now_code_3m"] = [c(by_code.get(p, e0), s, 3) for p, s in zip(pc, X.start)]
out["now_co_code_12m"] = [c(by_fc.get((k, p), e0), s, 12) for k, p, s in zip(X.co_key, pc, X.start)]
for col in [c_ for c_ in out.columns if c_.startswith("now_")]:
    out[col] = np.log1p(out[col])
out.to_csv(ROOT / "data/derived/p9_now.csv", index=False)
print(out.describe().T[["mean", "max"]].round(3).to_string())
