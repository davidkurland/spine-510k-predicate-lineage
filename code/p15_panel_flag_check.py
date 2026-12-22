"""Reproducibility check: the main fully adjusted hazard model (verified design exposure, all first recalls, Normal
prior, all follow-up) refitted with the porous and additive-manufacturing flags of the stored feature table.

The stored model panel carries these two flags from the feature run that preceded data/results/clearance_features_20260925.csv
(porous_any differs for 25 clearances, additive_any for 10). This script replaces the two columns of
data/derived/p6_panel_verified.csv with the feature table's values and fits the same model with the same sampler
settings and seed as code/p6_model.py. Post hoc.

Usage: python code/p15_panel_flag_check.py
Output: data/results/p15_panel_flag_check.json"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
import p6_model as m6
import p3_model as m3
import nutpie
from spineintel import bayes

ROOT = Path(__file__).resolve().parents[1]
argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
OUT = ROOT / "data/results/p15_panel_flag_check.json"
assert not OUT.exists(), f"{OUT.name} exists"
P = pd.read_csv(ROOT / "data/derived/p6_panel_verified.csv")
f = pd.read_csv(ROOT / "data/results/clearance_features_20260925.csv").set_index("k_number")
changed = {}
for c in ("porous_any", "additive_any"):
    new = f.loc[P.k_number, c].astype(int).to_numpy()
    d = P[c].astype(int).to_numpy() != new
    changed[c] = {"rows": int(d.sum()), "clearances": int(P.k_number[d].nunique())}
    P[c] = new
C = m6.covs("verified", "full")
T = m6.prep(C, "verified", panel=P)
T["y"] = T["y_any"]
model, stats, names = m6.build(T, C, "normal")
idata = nutpie.sample(nutpie.compile_pymc_model(model), draws=2000, tune=2000, chains=4, seed=20260928,
                      progress_bar=False, target_accept=0.95)
keep = [v for v in ["intercept", "b_cal", "sigma_cls", "sigma_company", "sigma_family", "age_eff", "beta"] if v in idata.posterior]
hb = m3.posterior(idata).hr_binary.stack(s=("chain", "draw"))
res = {"flags_changed": changed, "n_rows": len(T), "clearances": int(T.k_number.nunique()), "events": int(T.y.sum()),
       "diagnostics": bayes.diagnostics(idata, var_names=keep),
       "hazard_ratios": {c: {"hr_unit_median": round(float(hb.sel(cov=c).median()), 3),
                             "hr_unit_90": [round(float(hb.sel(cov=c).quantile(q)), 3) for q in (0.05, 0.95)]} for c in C}}
json.dump(res, open(OUT, "w"), indent=1, default=str)
print(json.dumps(res, default=str))
