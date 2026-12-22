"""Phase 3: collect every fit into data/results/p3_hr_table.csv (hazard ratios) and data/results/p3_model_table.csv (diagnostics, held-out)."""
import glob, json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
hr, mt = [], []
for f in sorted(glob.glob(str(ROOT / "data/results/p3_*_*_*_*.json"))):
    r = json.load(open(f))
    if "model" not in r:
        continue
    name = Path(f).stem
    t = r.get("test", {})
    mt.append(dict(fit=name, model=r["model"], outcome=r["outcome"], prior=r["prior"], split=r["split"], events=r["events"],
                   max_rhat=round(r["diagnostics"]["max_rhat"], 4), min_ess=round(r["diagnostics"]["min_ess_bulk"]),
                   divergences=r["diagnostics"]["divergences"], passes=r["diagnostics"]["pass"],
                   test_auc=t.get("auc"), test_observed=t.get("observed"), test_expected=t.get("expected"),
                   test_expected_90=t.get("expected_90"), rho=r.get("rho")))
    for c, v in r.get("hazard_ratios", {}).items():
        hr.append(dict(fit=name, covariate=c, hr=v["hr_unit_median"], lo90=v["hr_unit_90"][0], hi90=v["hr_unit_90"][1], p_harmful=v["p_harmful"]))
pd.DataFrame(hr).to_csv(ROOT / "data/results/p3_hr_table.csv", index=False)
m = pd.DataFrame(mt)
m.to_csv(ROOT / "data/results/p3_model_table.csv", index=False)
print(m.drop(columns=["model", "outcome", "prior", "split"]).to_string(index=False))
