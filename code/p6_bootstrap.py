"""Phase 6: family-clustered bootstrap for the screening-rule results.
Clearances in one lineage family are not independent, so we resample whole families with replacement, 2,000 times,
and report percentile 95% intervals for flag share, five-year risk flagged and unflagged, risk ratio and sensitivity.
Also a family-clustered bootstrap of the crude first-recall rate ratio (design recall before vs no predicate recall).
Output: data/results/p6_bootstrap.csv"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P = pd.read_csv(ROOT / "data/derived/p6_panel.csv")
f = pd.read_csv(ROOT / "data/results/clearance_features_20260925.csv", parse_dates=["decision_date"]).set_index("k_number")
rec = pd.read_csv(ROOT / "data/derived/recalls_by_k_20260925.csv", parse_dates=["event_date_initiated"])
first = rec.groupby("k_number").event_date_initiated.apply(lambda s: np.sort(s.values))
B = P.drop_duplicates("k_number").set_index("k_number")
B["date"] = f.decision_date.reindex(B.index)
B = B[B.date.dt.year <= 2021].copy()
def r5(k, d):
    ds = first.get(k)
    return int(ds is not None and bool(((ds >= np.datetime64(d)) & (ds < np.datetime64(d + pd.DateOffset(years=5)))).any()))
B["r5"] = [r5(k, d) for k, d in zip(B.index, B.date)]
rate = P.groupby("k_number").agg(y=("y_any", "sum"), t=("exposure", "sum"), d=("rec_before_design", "first"),
                                 anyb=("rec_before_any", "first"), after=("rec_after_only", "first"), fam=("family", "first"))
rate["never"] = ~rate.anyb.astype(bool) & ~rate.after.astype(bool)

rng = np.random.default_rng(20260928)
fams = B.family.unique()
idx = {fm: np.where(B.family.values == fm)[0] for fm in fams}
rfams = rate.fam.unique()
ridx = {fm: np.where(rate.fam.values == fm)[0] for fm in rfams}


def stats(D, col):
    fl = D[col].astype(bool).values
    y = D.r5.values
    p1, p0 = y[fl].mean() if fl.any() else np.nan, y[~fl].mean()
    return {"flag_pct": 100 * fl.mean(), "risk_flagged_pct": 100 * p1, "risk_unflagged_pct": 100 * p0,
            "risk_ratio": p1 / p0, "sensitivity_pct": 100 * y[fl].sum() / max(y.sum(), 1)}


rows = []
for lab, col in [("FDA draft rule (design recall)", "rec_before_design"), ("Any prior predicate recall", "rec_before_any")]:
    point = stats(B, col)
    boots = []
    for _ in range(2000):
        pick = np.concatenate([idx[fm] for fm in rng.choice(fams, len(fams), replace=True)])
        boots.append(stats(B.iloc[pick], col))
    bt = pd.DataFrame(boots)
    for k, v in point.items():
        rows.append(dict(rule=lab, measure=k, point=round(v, 2), lo95=round(bt[k].quantile(0.025), 2), hi95=round(bt[k].quantile(0.975), 2)))
def rr(R):
    a, b = R[R.d.astype(bool)], R[R.never]
    return (a.y.sum() / a.t.sum()) / (b.y.sum() / b.t.sum())
pt_rr = rr(rate)
bs = [rr(rate.iloc[np.concatenate([ridx[fm] for fm in rng.choice(rfams, len(rfams), replace=True)])]) for _ in range(2000)]
rows.append(dict(rule="Crude rate ratio, design recall before vs never recalled", measure="rate_ratio", point=round(pt_rr, 2),
                 lo95=round(np.quantile(bs, 0.025), 2), hi95=round(np.quantile(bs, 0.975), 2)))
out = pd.DataFrame(rows)
out.to_csv(ROOT / "data/results/p6_bootstrap.csv", index=False)
print(out.to_string(index=False))
