"""Phase 5: MAUDE malfunction reports as a second, more frequent outcome.

Source: the shared spine device dataset, maude_k_year_counts_20260925.csv (MAUDE reports by 510(k) number and
year). Outcome: malfunction reports filed on time (rows with no batch label: excludes FDA-requested retrospective
waves, two company remediation batches of 2024 and 2025, and reports filed > 180 days after awareness), 2019-2025,
when K-number coverage is highest (about two thirds of reports carry a K number, so counts undercount).
Panel: Phase 5 cohort clearances x calendar years 2019-2025 after the clearance year; devices with no report count 0.
Model: negative binomial with age-since-clearance bins, calendar-year effects, class and company random effects, and the
Phase 5 exposures and covariates (standardized; Normal(0, 0.5) per SD). Reports reflect sales and reporting practice as
well as failures, so rate ratios describe reporting, not failure rates.
Usage: python code/p5_maude.py   -> data/results/p5_maude.json, data/results/p5_maude.nc
"""
import json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
from spineintel import bayes  # noqa: E402
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
import nutpie

H = (Path(__file__).resolve().parents[1] / "data/external/device_intelligence")
COVS = ["rec_before_design", "rec_before_other", "rec_after_only", "log_n_pred", "log_pred_age", "cross_strict",
        "split_proxy", "root_pma", "clinical_any", "additive_any", "porous_any", "special", "log_firm_exp"]

m = pd.read_csv(H / "maude_k_year_counts_20260925.csv")
m = m[m.batch.isna() & m.year.between(2019, 2025)].groupby(["k_number", "year"]).malfunction.sum()
B = pd.read_csv(ROOT / "data/derived/p5_panel.csv").drop_duplicates("k_number")
rows = [(k, y) for k, y0 in zip(B.k_number, B.year) for y in range(max(2019, y0 + 1), 2026)]
D = pd.DataFrame(rows, columns=["k_number", "year"]).merge(B, on="k_number", suffixes=("", "_clear"))
D = D.rename(columns={"year_clear": "clear_year"}) if "year_clear" in D else D
D["clear_year"] = D.k_number.map(B.set_index("k_number").year)
D["y"] = [int(m.get((k, y), 0)) for k, y in zip(D.k_number, D.year)]
D["log_n_pred"] = np.log(D.n_pred)
D["log_pred_age"] = np.log1p(D.pred_age_newest.fillna(D.pred_age_newest.median()))
D["log_firm_exp"] = np.log1p(D.firm_experience)
D["dev_age"] = D.year - D.clear_year
D["age_bin"] = pd.cut(D.dev_age, [0, 2, 4, 7, 11, 99], right=False, labels=False)
X = D[COVS].astype(float).values
mu, sd = X.mean(0), X.std(0)
Xs = bayes.as_model_array((X - mu) / sd)
cls_codes, cls_names = pd.factorize(D.cls)
co_codes, co_names = pd.factorize(D.company)
yr_codes = (D.year - 2019).values
with pm.Model(coords={"cov": COVS, "cls": list(cls_names), "company": list(co_names)}) as model:
    a = pm.Normal("intercept", -1, 2)
    age_eff = pm.Normal("age_eff", 0, 1, shape=4)
    yr_eff = pm.Normal("yr_eff", 0, 0.5, shape=6)
    s_cls = pm.HalfNormal("sigma_cls", 1.0)
    z_cls = pm.Normal("z_cls", 0, 1, dims="cls")
    s_co = pm.HalfNormal("sigma_company", 1.5)
    z_co = pm.Normal("z_company", 0, 1, dims="company")
    beta = pm.Normal("beta", 0, 0.5, dims="cov")
    pm.Deterministic("rr_binary", pt.exp(beta / sd), dims="cov")
    eta = (a + pt.concatenate([pt.zeros(1), age_eff])[bayes.as_model_array(D.age_bin, dtype="int64")]
           + pt.concatenate([pt.zeros(1), yr_eff])[bayes.as_model_array(yr_codes, dtype="int64")]
           + s_cls * z_cls[cls_codes] + s_co * z_co[co_codes] + pt.dot(Xs, beta))
    alpha = pm.Gamma("alpha", 2, 2)
    pm.NegativeBinomial("y", mu=pt.exp(eta), alpha=alpha, observed=bayes.as_model_array(D.y, dtype="int64"))
idata = nutpie.sample(nutpie.compile_pymc_model(model), draws=int(os.environ.get("P5_DRAWS", 1500)),
                      tune=int(os.environ.get("P5_DRAWS", 1500)), chains=4, seed=20260927, progress_bar=False, target_accept=0.95)
post = idata.posterior.to_dataset() if hasattr(idata.posterior, "to_dataset") else idata.posterior
rr = post.rr_binary.stack(s=("chain", "draw"))
res = {"rows": len(D), "devices": int(D.k_number.nunique()), "devices_with_reports": int((D.groupby("k_number").y.sum() > 0).sum()),
       "reports": int(D.y.sum()), "diagnostics": bayes.diagnostics(idata, var_names=["intercept", "beta", "alpha", "sigma_company", "sigma_cls"]),
       "rate_ratios": {c: {"rr": round(float(rr.sel(cov=c).median()), 3),
                           "rr_90": [round(float(rr.sel(cov=c).quantile(q)), 3) for q in (0.05, 0.95)],
                           "p_gt1": round(float((rr.sel(cov=c) > 1).mean()), 3)} for c in COVS}}
json.dump(res, open(ROOT / "data/results/p5_maude.json", "w"), indent=1, default=str)
try:
    bayes.save(idata, ROOT / "data/results/p5_maude.nc")
except Exception as ex:
    print("posterior not saved:", ex)
print({k: res[k] for k in ("rows", "devices", "devices_with_reports", "reports", "diagnostics")})
for c, v in res["rate_ratios"].items():
    print(f"  {c:20s} RR {v['rr']:.2f} ({v['rr_90'][0]:.2f}-{v['rr_90'][1]:.2f}) P>1 {v['p_gt1']}")
