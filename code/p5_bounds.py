"""Phase 5: what the recall-hazard posteriors rule out.

For the recalled-predicate hazard ratios in the Phase 3 fits (pred_recalled_before) and the Phase 5 fits (exposure
groups), report the median, 90% interval, 97.5th percentile and posterior probabilities that the HR exceeds 1.25, 1.5
and 2. Output: data/results/p5_bounds.csv
"""
from pathlib import Path
import arviz as az
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FITS = [("p3_lineage_y_any_normal_full", "pred_recalled_before", "Phase 3, Normal(0, 0.5) prior"),
        ("p3_lineage_y_any_default_full", "pred_recalled_before", "Phase 3, shrinkage (horseshoe) prior"),
        ("p3_lineage_y_any_informative_train", "pred_recalled_before", "Phase 3, informative prior (train)"),
        ("p5_y_any_normal_full", "rec_before_design", "Phase 5, design recall before"),
        ("p5_y_any_normal_full", "rec_before_other", "Phase 5, other recall before"),
        ("p5_y_any_normal_full", "rec_after_only", "Phase 5, recalled only after"),
        ("p5_y_any_default_full", "rec_before_design", "Phase 5 shrinkage, design recall before"),
        ("p5_y_nonjoint_normal_full", "rec_before_design", "Phase 5 separate recalls, design recall before"),
        ("p5_y_nonjoint_normal_full", "rec_after_only", "Phase 5 separate recalls, recalled only after")]
rows = []
for fit, cov, label in FITS:
    p = ROOT / f"data/results/{fit}.nc"
    if not p.exists():
        print("missing", fit)
        continue
    idata = az.from_netcdf(p)
    post = idata.posterior.to_dataset() if hasattr(idata.posterior, "to_dataset") else idata.posterior
    h = post.hr_binary.sel(cov=cov).values.ravel()
    s = pd.Series(h)
    rows.append(dict(fit=fit, covariate=cov, label=label, median=s.median(), lo90=s.quantile(0.05), hi90=s.quantile(0.95),
                     p97_5=s.quantile(0.975), p_gt_1_25=(s > 1.25).mean(), p_gt_1_5=(s > 1.5).mean(), p_gt_2=(s > 2).mean()))
if not rows:
    raise SystemExit("no posterior files found in data/results/; run the model fits first")
R = pd.DataFrame(rows).round(3)
R.to_csv(ROOT / "data/results/p5_bounds.csv", index=False)
print(R.drop(columns=["fit"]).to_string(index=False))
