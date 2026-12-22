"""Phase 9: post-market watch lists, test years 2020-2025 (device-year intervals; outcome: first recall in the next year).
Flags by (a) simple complaint rules on MAUDE reports received in the prior 12 months (>=1, >=3, >=10 reports; data/derived/
p9_maude_monthly.csv), and (b) the rolling-origin models (out-of-year predictions saved by code/p9_rolling.py) at the same
flag budgets: base (company, class, age, calendar) and base + complaints (annual and monthly MAUDE), boosted trees.
Family-resampled 95% intervals (1,000).
Usage: python code/p9_watch.py [outcome]   (default y_any)
Requires out-of-year predictions from: python code/p9_rolling.py <outcome> raw base,base+mde+mm mm
Output: data/results/p9_watch_<outcome>.csv, e.g. data/results/p9_watch_y_any.csv"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
OUT = sys.argv[1] if len(sys.argv) > 1 else "y_any"
OC = pd.read_csv(ROOT / "data/derived/p9_outcomes.csv")
rng = np.random.default_rng(20260930)
X = pd.read_csv(ROOT / "data/derived/p9_features.csv", usecols=["k_number", "calyear", "y_any", "family"])
M = pd.read_csv(ROOT / "data/derived/p9_maude_monthly.csv", usecols=["mm_k_12m"])
Z = np.load(ROOT / f"data/derived/p9_rolling_pred_{OUT}_mm.npz")
m = X.calyear.between(2020, 2025).values
y = OC[OUT].values[m]; rep = np.expm1(M.mm_k_12m.values[m]); fam = X.family.values[m]
uf = np.unique(fam); fi = {f: np.where(fam == f)[0] for f in uf}
boots = [np.concatenate([fi[f] for f in rng.choice(uf, len(uf), replace=True)]) for _ in range(1000)]
def row(name, flag):
    s = lambda ix: (y[ix][flag[ix]].sum() / max(1, y[ix].sum()), y[ix][flag[ix]].mean() / max(1e-9, y[ix][~flag[ix]].mean()))
    B = np.array([s(b) for b in boots])
    sens, rr = s(np.arange(len(y)))
    return dict(rule=name, flagged_pct=round(100 * flag.mean(), 1), caught=int(y[flag].sum()), recalls=int(y.sum()),
                sens_pct=round(100 * sens, 1), sens_lo=round(100 * np.quantile(B[:, 0], 0.025), 1), sens_hi=round(100 * np.quantile(B[:, 0], 0.975), 1),
                risk_flag_pct=round(100 * y[flag].mean(), 2), risk_unflag_pct=round(100 * y[~flag].mean(), 2), rr=round(rr, 2),
                rr_lo=round(np.quantile(B[:, 1], 0.025), 2), rr_hi=round(np.quantile(B[:, 1], 0.975), 2))
rows = [row(f">= {t} complaint report(s) in prior 12 months", rep >= t) for t in (1, 3, 10)]
for budget in (0.05, 0.10, 0.20):
    for key, lab in [("base|gbm", "company, class, age, calendar"), ("base+mde+mm|gbm", "+ device complaints")]:
        p = Z[key][m]; cut = np.quantile(p, 1 - budget)
        rows.append(row(f"Model top {int(100 * budget)}%: {lab}", p >= cut))
R = pd.DataFrame(rows); R.to_csv(ROOT / f"data/results/p9_watch_{OUT}.csv", index=False); print(R.to_string())
print("device-years", int(m.sum()))
