"""Watch lists after clearance with the cut taken within each test year, 2020-2025.

Each year, the device-years that began in that year are ranked by the risk predicted from a model fit on earlier years
(rolling-origin boosted trees, code/p9_rolling.py), and the stated share with the highest predicted risk is flagged: a
yearly list of 1 device-year in 10 or in 5. Ties at the cut are broken at random (seed fixed). Outcome: first recall in
the following year (all first recalls, and clinically relevant first recalls with models trained on that outcome).

Rows
  base model (company, class, age, calendar year) and base + the device's complaint reports, top 10% and top 20%
  the same lists after removing FDA-requested and manufacturer remediation batches from the monthly complaint
  counts ("batch") and after removing every report flagged retrospective ("retro"); predictions for the three
  variants come from code/p11_maude_batch_sensitivity.py (data/derived/p11_rolling_pred_<outcome>.npz), whose "main"
  variant reproduces code/p9_rolling.py
  the simple rule, one or more complaint reports in the prior 12 months, which involves no cut, is carried over from
  data/results/p11_maude_batch_watch.csv so the table is complete
Intervals: 95%, from 1,000 resamples of lineage families within the 2020-2025 device-years, flags held fixed.

Usage: python code/p12_watch_yearly.py
Output: data/results/p12_watch_yearly.csv (one row per outcome, variant and rule), data/results/p12_watch_yearly_by_year.csv (flagged and
caught per year, with the share that one cut pooled over the six years flagged in each year for comparison)."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()

X = pd.read_csv(ROOT / "data/derived/p9_features.csv", usecols=["k_number", "calyear", "family"])
OC = pd.read_csv(ROOT / "data/derived/p9_outcomes.csv")
w = X.calyear.between(2020, 2025).values
yr, fam = X.calyear.values[w], X.family.values[w]
years = np.unique(yr)
rng = np.random.default_rng(20260930)
uf = np.unique(fam)
fi = {u: np.where(fam == u)[0] for u in uf}
BOOTS = [np.concatenate([fi[u] for u in rng.choice(uf, len(uf), replace=True)]) for _ in range(1000)]
tie = np.random.default_rng(20261118)
TIEKEY = tie.random(int(w.sum()))  # one random key per device-year, shared by every list, to order tied scores


def yearly_flag(p, budget):
    """Top share of each year's device-years by predicted risk; exactly round(budget x n) flagged per year."""
    flag = np.zeros(len(p), bool)
    for t in years:
        ix = np.where(yr == t)[0]
        k = int(np.floor(budget * len(ix) + 0.5))
        order = np.lexsort((TIEKEY[ix], -p[ix]))
        flag[ix[order[:k]]] = True
    return flag


def stats(y, flag):
    s = lambda ix: (y[ix][flag[ix]].sum() / max(1, y[ix].sum()), y[ix][flag[ix]].mean() / max(1e-9, y[ix][~flag[ix]].mean()))
    B = np.array([s(b) for b in BOOTS])
    sens, rr = s(np.arange(len(y)))
    return dict(flagged_pct=round(100 * flag.mean(), 1), caught=int(y[flag].sum()), recalls=int(y.sum()),
                sens_pct=round(100 * sens, 1), sens_lo=round(100 * np.quantile(B[:, 0], 0.025), 1),
                sens_hi=round(100 * np.quantile(B[:, 0], 0.975), 1), risk_flag_pct=round(100 * y[flag].mean(), 2),
                risk_unflag_pct=round(100 * y[~flag].mean(), 2), rr=round(rr, 2),
                rr_lo=round(np.quantile(B[:, 1], 0.025), 2), rr_hi=round(np.quantile(B[:, 1], 0.975), 2))


rows, by_year = [], []
simple = pd.read_csv(ROOT / "data/results/p11_maude_batch_watch.csv")
simple = simple[simple.rule.str.startswith(">= 1 complaint")]
for outcome in ("y_any", "y_clin_read"):
    y = OC[outcome].astype(int).values[w]
    Z = np.load(ROOT / f"data/derived/p11_rolling_pred_{outcome}.npz")
    saved = np.load(ROOT / f"data/derived/p9_rolling_pred_{outcome}_mm.npz")
    assert np.allclose(Z["base"][w], saved["base|gbm"][w]) and np.allclose(Z["main"][w], saved["base+mde+mm|gbm"][w]), \
        "predictions differ from code/p9_rolling.py"
    for variant in ("main", "batch", "retro"):
        r = simple[(simple.outcome == outcome) & (simple.variant == variant)].iloc[0]
        rows.append(dict(outcome=outcome, variant=variant, rule=r.rule, cut="none", flagged_pct=r.flagged_pct, caught=r.caught,
                         recalls=r.recalls, sens_pct=r.sens_pct, sens_lo=r.sens_lo, sens_hi=r.sens_hi, rr=r.rr, rr_lo=r.rr_lo,
                         rr_hi=r.rr_hi))
        for budget in (0.10, 0.20):
            for model, key in (("base", "base"), ("base + device complaints", variant)):
                if model == "base" and variant != "main":
                    continue
                p = Z[key][w]
                flag = yearly_flag(p, budget)
                rows.append(dict(outcome=outcome, variant=variant, rule=f"Model top {int(100 * budget)}%: {model}",
                                 cut="within year", **stats(y, flag)))
                pooled = p >= np.quantile(p, 1 - budget)
                for t in years:
                    m = yr == t
                    by_year.append(dict(outcome=outcome, variant=variant, model=model, budget=int(100 * budget), year=int(t),
                                        device_years=int(m.sum()), recalls=int(y[m].sum()), flagged=int(flag[m].sum()),
                                        caught=int(y[m & flag].sum()), pooled_cut_flagged_pct=round(100 * pooled[m].mean(), 1),
                                        pooled_cut_caught=int(y[m & pooled].sum())))
W = pd.DataFrame(rows)
W.to_csv(ROOT / "data/results/p12_watch_yearly.csv", index=False)
pd.DataFrame(by_year).to_csv(ROOT / "data/results/p12_watch_yearly_by_year.csv", index=False)
print(W.to_string())
print("device-years 2020-2025:", int(w.sum()))
