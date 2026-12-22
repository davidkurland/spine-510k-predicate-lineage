"""Phase 9: family bootstrap of the screening rules (155 lineage families, 2,000 resamples, seed 20260928). The resampling
sequence is that of code/p6_bootstrap.py (FDA rule, then any-recall rule), so those two rules reproduce data/results/p6_bootstrap.csv.
The same method is applied to the maker's recall record, the FDA rule or the maker's record (flags from code/p9_screens.py),
and the clinically relevant five-year outcome.
Output: data/results/p9_bootstrap.csv"""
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
FL = pd.read_csv(ROOT / "data/derived/p9_screen_flags.csv", index_col=0)
assert set(FL.index) == set(B.index) and (FL.r5.reindex(B.index).values == B.r5.values).all()
B["maker"] = FL.maker.reindex(B.index).astype(bool).values
B["fda_or_maker"] = B.rec_before_design.astype(bool) | B.maker
B["r5_clin"] = FL.r5_clin.reindex(B.index).values

rng = np.random.default_rng(20260928)
fams = B.family.unique()
idx = {fm: np.where(B.family.values == fm)[0] for fm in fams}
def stats(D, col, out="r5"):
    fl = D[col].astype(bool).values; y = D[out].values
    p1, p0 = y[fl].mean() if fl.any() else np.nan, y[~fl].mean()
    return {"flag_pct": 100 * fl.mean(), "risk_flagged_pct": 100 * p1, "risk_unflagged_pct": 100 * p0,
            "risk_ratio": p1 / p0, "sensitivity_pct": 100 * y[fl].sum() / max(y.sum(), 1)}
rows = []
jobs = [("FDA draft rule (design recall)", "rec_before_design", "r5"), ("Any prior predicate recall", "rec_before_any", "r5"),
        ("Maker's recall record", "maker", "r5"), ("FDA rule or maker's recall record", "fda_or_maker", "r5"),
        ("FDA draft rule (design recall)", "rec_before_design", "r5_clin"), ("Any prior predicate recall", "rec_before_any", "r5_clin"),
        ("Maker's recall record", "maker", "r5_clin"), ("FDA rule or maker's recall record", "fda_or_maker", "r5_clin")]
for lab, col, out in jobs:
    point = stats(B, col, out)
    boots = []
    for _ in range(2000):
        pick = np.concatenate([idx[fm] for fm in rng.choice(fams, len(fams), replace=True)])
        boots.append(stats(B.iloc[pick], col, out))
    bt = pd.DataFrame(boots)
    for k, v in point.items():
        rows.append(dict(rule=lab, outcome="any recall" if out == "r5" else "clinically relevant recall", measure=k, point=round(v, 2),
                         lo95=round(bt[k].quantile(0.025), 2), hi95=round(bt[k].quantile(0.975), 2)))
R = pd.DataFrame(rows)
R.to_csv(ROOT / "data/results/p9_bootstrap.csv", index=False)
old = pd.read_csv(ROOT / "data/results/p6_bootstrap.csv")
chk = R[R.outcome.eq("any recall") & R.rule.isin(old.rule)].merge(old, on=["rule", "measure"], suffixes=("", "_p6"))
print("reproduces p6:", bool(((chk.lo95 == chk.lo95_p6) & (chk.hi95 == chk.hi95_p6)).all()), len(chk))
print(R[R.measure.isin(["risk_ratio", "sensitivity_pct"])].to_string(index=False))
