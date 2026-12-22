"""Phase 3 checks for the main model (lineage, all recalls, Normal(0, 0.5) prior, full data).

1. Prior predictive: total first recalls simulated from the priors vs observed (data/results/p3_prior_predictive.csv).
2. Posterior predictive by device class and by decision era: observed first recalls vs 90% predictive interval
   (data/results/p3_ppc_by_group.csv).
3. Calendar trend posterior and held-out calibration by decile for the main train fit (data/results/p3_calibration.csv).
"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
from spineintel import bayes  # noqa: F401  (imported for its side effect: sets the PyTensor workaround before pymc)
import arviz as az
import numpy as np
import pandas as pd
import pymc as pm

sys.path.insert(0, str(ROOT / "code"))
from p3_model import prep, build, COVS, AGE_BINS  # noqa: E402

rng = np.random.default_rng(20260925)
P = prep()
P["y"] = P.y_any

# 1. prior predictive
m, stats, cls_names, co_names = build(P, "lineage", "y", "normal")
with m:
    pri = pm.sample_prior_predictive(draws=500, random_seed=20260925)
tot = pri.prior_predictive["y"].sum(dim=[d for d in pri.prior_predictive["y"].dims if d not in ("chain", "draw")]).values.ravel()
pd.DataFrame({"simulated_total": tot}).to_csv(ROOT / "data/results/p3_prior_predictive.csv", index=False)
pp = {"observed": int(P.y.sum()), "prior_median": float(np.median(tot)), "prior_90": [float(np.percentile(tot, 5)), float(np.percentile(tot, 95))]}
print("prior predictive", pp)

# 2. posterior predictive by group (manual: Poisson means from posterior draws)
idata = az.from_netcdf(ROOT / "data/results/p3_lineage_y_any_normal_full.nc")
post = (idata.posterior.to_dataset() if hasattr(idata.posterior, "to_dataset") else idata.posterior).stack(s=("chain", "draw"))
mu, sd = stats
Xs = (P[COVS].values - mu) / sd
ci = pd.Index(cls_names).get_indexer(P.cls)
co = pd.Index(co_names).get_indexer(P.company)
P["era"] = pd.cut(P.year, [2004, 2009, 2014, 2019, 2026], labels=["2005-09", "2010-14", "2015-19", "2020-25"]).astype(str)
groups = {"cls": P.cls.values, "era": P.era.values}
sims = {g: [] for g in groups}
for s in rng.choice(post.sizes["s"], 400, replace=False):
    d = post.isel(s=s)
    age_full = np.concatenate([[0], d.age_eff.values])
    eta = (d.intercept.values + age_full[P.age_bin.values] + d.b_cal.values * P.cal.values
           + d.sigma_cls.values * d.z_cls.values[ci] + d.sigma_company.values * d.z_company.values[co] + Xs @ d.beta.values)
    y_sim = rng.poisson(np.exp(eta) * P.exposure.values)
    for g, key in groups.items():
        sims[g].append(pd.Series(y_sim).groupby(key).sum())
rows = []
for g, key in groups.items():
    S = pd.concat(sims[g], axis=1)
    obs = P.y.groupby(key).sum()
    for lvl in S.index:
        rows.append(dict(group=g, level=lvl, observed=int(obs[lvl]), pred_median=float(S.loc[lvl].median()),
                         lo90=float(S.loc[lvl].quantile(.05)), hi90=float(S.loc[lvl].quantile(.95)),
                         inside=bool(S.loc[lvl].quantile(.05) <= obs[lvl] <= S.loc[lvl].quantile(.95))))
ppc = pd.DataFrame(rows)
ppc.to_csv(ROOT / "data/results/p3_ppc_by_group.csv", index=False)
print(ppc.to_string(index=False))

# 3. calendar trend and held-out calibration (train fit)
tr = az.from_netcdf(ROOT / "data/results/p3_lineage_y_any_normal_train.nc")
bcal = (tr.posterior.to_dataset() if hasattr(tr.posterior, "to_dataset") else tr.posterior).b_cal.values.ravel()
res = json.load(open(ROOT / "data/results/p3_lineage_y_any_normal_train.json"))
cal = pd.DataFrame(res["test"]["deciles"])
cal.to_csv(ROOT / "data/results/p3_calibration.csv", index=False)
obs_rate = P.groupby("calyear").apply(lambda g: 1000 * g.y.sum() / g.exposure.sum(), include_groups=False).round(1)
print("calendar slope per 5 years (train):", np.round(np.exp(np.percentile(bcal, [5, 50, 95])), 2))
print("observed first recalls per 1,000 device-years by calendar year:", obs_rate.to_dict())
json.dump({"prior_predictive": pp, "hr_calendar_per_5y_train": list(np.round(np.exp(np.percentile(bcal, [5, 50, 95])), 3)),
           "rate_by_calyear": obs_rate.to_dict()}, open(ROOT / "data/results/p3_checks.json", "w"), indent=1)
