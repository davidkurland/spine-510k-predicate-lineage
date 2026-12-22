"""Phase 9: head-to-head screens at clearance, same cohort and outcome as the at-clearance screen in
code/p5_rules.py (clearances decided 2005-2021, first recall within 5 years). FDA's draft rule (a direct predicate with a design recall before clearance) flags 6.6%.
Comparators flag the same share of clearances, ranked by information on file at the decision date:
  maker_36m   the sponsor's recall events across all FDA devices in the prior 3 years (90-day lag)
  maker_ever  the sponsor's recall events ever before clearance
  maker+fda   FDA rule OR the maker_36m top-ranked clearances: the FDA flags plus the top max(1, k - 0.5 * n_fda) clearances
              by maker_36m, where k = n_fda is the number of clearances the FDA rule flags
Ties at the cut are broken at random (200 draws; mean reported). Family-resampled 95% intervals (1,000).
Usage: python code/p9_rules.py [outcome]   (default y_any)
Output: data/results/p9_rules_<outcome>.csv, e.g. data/results/p9_rules_y_any.csv"""
from pathlib import Path
import sys
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
OUT = sys.argv[1] if len(sys.argv) > 1 else "y_any"
rng = np.random.default_rng(20260930)
F = pd.read_csv(ROOT / "data/derived/p9_features.csv", parse_dates=["start"])
F["y_out"] = pd.read_csv(ROOT / "data/derived/p9_outcomes.csv")[OUT].values
C = F[F.age == 0].drop_duplicates("k_number").set_index("k_number")
C = C[C.start.dt.year.between(2005, 2021)]
y5 = F[F.age <= 4].groupby("k_number").y_out.max()
C["y5"] = y5.reindex(C.index).values
C["fda"] = C.lin_rec_before_design.astype(bool)
n, rate = len(C), C.fda.mean()
k = int(round(rate * n))
print("clearances", n, "5y recalls", int(C.y5.sum()), "FDA flags", int(C.fda.sum()), round(100 * rate, 1), "%")
def flag_top(score, k, r):
    s = score + r.uniform(0, 1e-6, len(score))  # random tie-break
    return s >= np.sort(s)[-k]
def summarise(flag, y):
    caught = y[flag].sum(); rf, ru = y[flag].mean(), y[~flag].mean()
    return dict(flagged=int(flag.sum()), caught=int(caught), sens=100 * caught / y.sum(), risk_flag=100 * rf, risk_unflag=100 * ru, rr=rf / ru)
y = C.y5.values
fam = C.family.values; uf = np.unique(fam); fi = {f: np.where(fam == f)[0] for f in uf}
boots = [np.concatenate([fi[f] for f in rng.choice(uf, len(uf), replace=True)]) for _ in range(1000)]
rules = {"FDA draft rule (design-recalled predicate)": lambda r: C.fda.values,
         "Maker's recalls, prior 3 years (same flag rate)": lambda r: flag_top(C.co_all_36m.values, k, r),
         "Maker's recalls, ever (same flag rate)": lambda r: flag_top(C.co_all_ever.values, k, r),
         "FDA rule or maker's 3-year recalls (same total rate)": lambda r: C.fda.values | flag_top(C.co_all_36m.values, max(1, k - int(C.fda.sum() * 0.5)), r)}
rows = []
for name, fn in rules.items():
    draws = [summarise(fn(np.random.default_rng(i)), y) for i in range(200)]
    m = pd.DataFrame(draws).mean()
    fl = fn(np.random.default_rng(0))
    bs = [summarise(fl[b], y[b]) for b in boots]
    B = pd.DataFrame(bs)
    rows.append(dict(rule=name, flagged=round(m.flagged), flagged_pct=round(100 * m.flagged / n, 1), caught=round(m.caught, 1),
                     sens_pct=round(m.sens, 1), sens_lo=round(B.sens.quantile(0.025), 1), sens_hi=round(B.sens.quantile(0.975), 1),
                     risk_flag_pct=round(m.risk_flag, 1), risk_unflag_pct=round(m.risk_unflag, 1), rr=round(m.rr, 2),
                     rr_lo=round(B.rr.quantile(0.025), 2), rr_hi=round(B.rr.quantile(0.975), 2)))
R = pd.DataFrame(rows); R.to_csv(ROOT / f"data/results/p9_rules_{OUT}.csv", index=False); print(R.to_string())
