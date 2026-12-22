"""Phase 9: screens at clearance on the Table 3 cohort and outcome (code/p5_rules.py): clearances decided 2005-2021, any
recall within five years of the decision date. Adds the clinically relevant outcome (the first recall within five years
describes implant failure, a surgical hazard or a sterility failure in its reason text; data/derived/p9_first_recall_reading.csv)
and the maker's recall record at clearance (the sponsor's recall events across all FDA devices in the prior 3 years,
90-day lag; code/p9_features.py, co_all_36m) flagging the same number of clearances as FDA's draft rule, alone and joined
with the rule. Ties at the cut broken at random (seed fixed). Wilson 95% intervals for risks; lineage-family resampled
95% intervals (1,000) for recalls caught and the risk ratio.
Output: data/results/p9_screens.csv, data/derived/p9_screen_flags.csv (per-clearance flags and outcomes for code/p9_bootstrap.py)"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
rng = np.random.default_rng(20260930)
P = pd.read_csv(ROOT / "data/derived/p5_panel.csv")
f = pd.read_csv(ROOT / "data/results/clearance_features_20260925.csv", parse_dates=["decision_date"]).set_index("k_number")
rec = pd.read_csv(ROOT / "data/derived/recalls_by_k_20260925.csv", parse_dates=["event_date_initiated"])
read = pd.read_csv(ROOT / "data/derived/p9_first_recall_reading.csv").drop_duplicates("product_res_number").set_index("product_res_number").patient_impact
F = pd.read_csv(ROOT / "data/derived/p9_features.csv", usecols=["k_number", "age", "co_all_36m", "family"])
F0 = F[F.age == 0].drop_duplicates("k_number").set_index("k_number")

B = P.drop_duplicates("k_number").set_index("k_number")
B["date"] = f.decision_date.reindex(B.index)
B = B[B.date.dt.year <= 2021].copy()
r = rec[rec.k_number.isin(B.index)].copy()
r["d"] = r.k_number.map(B.date)
r = r[r.event_date_initiated >= r.d].sort_values("event_date_initiated")
first = r.groupby("k_number").first()
within = first.event_date_initiated < first.d + pd.DateOffset(years=5)
B["r5"] = within.reindex(B.index).fillna(False).astype(int)
clin = first.product_res_number.map(read).isin(["implant_failure", "surgical_hazard", "sterility"])
B["r5_clin"] = (within & clin).reindex(B.index).fillna(False).astype(int)
B["maker"] = F0.co_all_36m.reindex(B.index).values
B["family"] = F0.family.reindex(B.index).values
fda = B.rec_before_design.astype(bool).values
k = int(fda.sum())
s = B.maker.values + rng.uniform(0, 1e-6, len(B))
maker = s >= np.sort(s)[-k]
RULES = {"FDA draft rule: predicate with a design recall": fda, "Any predicate recall before clearance": B.rec_before_any.astype(bool).values,
         "Predicate with a Class I recall": B.class1_before.astype(bool).values,
         "Maker's recall record, same number flagged as the FDA rule": maker, "FDA rule or maker's recall record": fda | maker}

def wilson(x, n, z=1.96):
    p = x / n; c = (p + z * z / (2 * n)) / (1 + z * z / n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h
fam = B.family.values; uf = np.unique(fam); fi = {u: np.where(fam == u)[0] for u in uf}
boots = [np.concatenate([fi[u] for u in rng.choice(uf, len(uf), replace=True)]) for _ in range(1000)]
rows = []
for outc, lab in [("r5", "any recall"), ("r5_clin", "clinically relevant recall")]:
    y = B[outc].values
    for name, fl in RULES.items():
        p1, p0 = y[fl].mean(), y[~fl].mean()
        l1, h1 = wilson(y[fl].sum(), fl.sum()); l0, h0 = wilson(y[~fl].sum(), (~fl).sum())
        bs = np.array([(y[b][fl[b]].sum() / max(1, y[b].sum()), y[b][fl[b]].mean() / max(1e-9, y[b][~fl[b]].mean())) for b in boots])
        rows.append(dict(outcome=lab, rule=name, clearances=len(B), flagged=int(fl.sum()), flag_pct=round(100 * fl.mean(), 1),
                         risk_flagged_pct=round(100 * p1, 1), risk_flagged_95=f"{100*l1:.1f}-{100*h1:.1f}",
                         risk_unflagged_pct=round(100 * p0, 1), risk_unflagged_95=f"{100*l0:.1f}-{100*h0:.1f}",
                         risk_ratio=round(p1 / p0, 2), rr_95_resampled=f"{np.nanquantile(bs[:, 1], 0.025):.2f}-{np.nanquantile(bs[:, 1], 0.975):.2f}",
                         recalls_total=int(y.sum()), recalls_flagged=int(y[fl].sum()), sensitivity_pct=round(100 * y[fl].sum() / y.sum(), 1),
                         sens_95_resampled=f"{100*np.quantile(bs[:, 0], 0.025):.1f}-{100*np.quantile(bs[:, 0], 0.975):.1f}",
                         flagged_per_extra_recall=round(1 / (p1 - p0), 1) if p1 > p0 else None))
R = pd.DataFrame(rows)
R.to_csv(ROOT / "data/results/p9_screens.csv", index=False)
B.assign(fda=fda, maker=maker)[["fda", "maker", "r5", "r5_clin"]].to_csv(ROOT / "data/derived/p9_screen_flags.csv")
print(R.to_string(index=False))
