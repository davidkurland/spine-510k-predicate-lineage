"""Phase 5: recall hazard with recall-timing exposures (FDA-rule test and negative-control exposure).

Same piecewise-exponential model as Phase 3 (code/p3_model.py: age bins, calendar trend, class and company random
effects), with the single recalled-predicate indicator replaced by three exposure groups against never-recalled
predicates: design recall before clearance (the FDA 2023 draft best-practice rule), other recall before clearance, and
recall only after clearance (negative-control exposure). pred_recalled_since is dropped because it overlaps the last group.

Usage: python code/p5_model.py <outcome> <prior> <split> [rule]
  outcome: y_any | y_nonjoint (first recall not shared with a predicate's recall event) | y_design | y_label
  prior:   normal | default (regularized horseshoe) | informative is not used here
  split:   full | train (fit < 2020, score 2020 on; drops rec_after_only, which uses future information)
  rule:    optional "rule" = exposures rec_before_design, rec_before_other and pred_recalled_since (no rec_after_only)
           plus the other covariates (for held-out scoring)
Writes data/results/p5_<outcome>_<prior>_<split>[_rule].json and .nc
"""
import json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import p3_model as m3  # imports spineintel.bayes first (PyTensor workaround)
import nutpie
from spineintel import bayes

ROOT = Path(__file__).resolve().parents[1]
OTHER = ["log_n_pred", "log_pred_age", "cross_strict", "split_proxy", "root_pma", "clinical_any", "additive_any",
         "porous_any", "special", "log_firm_exp"]


def prep(covs):
    P = pd.read_csv(ROOT / "data/derived/p5_panel.csv")
    P["log_n_pred"] = np.log(P.n_pred)
    P["log_pred_age"] = np.log1p(P.pred_age_newest.fillna(P.pred_age_newest.median()))
    P["log_firm_exp"] = np.log1p(P.firm_experience)
    for c in covs:
        P[c] = P[c].astype(float)
    P["age_bin"] = pd.cut(P.age, m3.AGE_BINS, right=False, labels=False)
    P["cal"] = (P.calyear - 2015) / 5
    return P


def main():
    outcome, prior, split = sys.argv[1:4]
    rule = len(sys.argv) > 4 and sys.argv[4] == "rule"
    expo = ["rec_before_design", "rec_before_other"] if (rule or split == "train") else ["rec_before_design", "rec_before_other", "rec_after_only"]
    if rule:
        expo = ["rec_before_design", "rec_before_other", "pred_recalled_since"]
    m3.COVS = expo + OTHER
    rng = np.random.default_rng(20260927)
    P = prep(m3.COVS)
    P["y"] = P[outcome]
    train = P[P.calyear < 2020].reset_index(drop=True) if split == "train" else P
    model, stats, cls_names, co_names = m3.build(train, "lineage", "y", prior)
    idata = nutpie.sample(nutpie.compile_pymc_model(model), draws=int(os.environ.get("P5_DRAWS", 2000)),
                          tune=int(os.environ.get("P5_DRAWS", 2000)), chains=4, seed=20260927, progress_bar=False,
                          target_accept=float(os.environ.get("P5_TA", 0.95)))
    name = f"p5_{outcome}_{prior}_{split}" + ("_rule" if rule else "")
    keep = [v for v in ["intercept", "b_cal", "sigma_cls", "sigma_company", "age_eff", "beta"] if v in idata.posterior]
    res = {"outcome": outcome, "prior": prior, "split": split, "covariates": m3.COVS, "n_rows": len(train),
           "events": int(train.y.sum()), "diagnostics": bayes.diagnostics(idata, var_names=keep)}
    hb = m3.posterior(idata).hr_binary.stack(s=("chain", "draw"))
    res["hazard_ratios"] = {c: {"hr_unit_median": round(float(hb.sel(cov=c).median()), 3),
                                "hr_unit_90": [round(float(hb.sel(cov=c).quantile(q)), 3) for q in (0.05, 0.95)],
                                "p_gt1": round(float((hb.sel(cov=c) > 1).mean()), 3),
                                "p_gt1_5": round(float((hb.sel(cov=c) > 1.5).mean()), 3),
                                "p_gt2": round(float((hb.sel(cov=c) > 2).mean()), 3)} for c in m3.COVS}
    if "rec_after_only" in m3.COVS:  # contrast: design recall before vs recall only after
        d = np.log(hb.sel(cov="rec_before_design")) - np.log(hb.sel(cov="rec_after_only"))
        res["ratio_design_before_vs_after_only"] = [round(float(np.exp(d.quantile(q))), 3) for q in (0.05, 0.5, 0.95)]
    if split == "train":
        res["test"] = m3.score(P[P.calyear >= 2020].reset_index(drop=True), idata, stats, cls_names, co_names, "lineage", None, rng)
    json.dump(res, open(ROOT / f"data/results/{name}.json", "w"), indent=1, default=str)
    try:
        bayes.save(idata, ROOT / f"data/results/{name}.nc")
    except Exception as ex:
        print("posterior not saved:", ex)
    print(name, res["events"], "events", json.dumps(res["diagnostics"], default=str)[:300])
    for c, v in res["hazard_ratios"].items():
        print(f"  {c:20s} HR {v['hr_unit_median']:.2f} ({v['hr_unit_90'][0]:.2f}-{v['hr_unit_90'][1]:.2f}) P>1 {v['p_gt1']}")
    if "test" in res:
        print("  test", {k: res["test"][k] for k in ("auc", "observed", "expected", "expected_90")})


if __name__ == "__main__":
    main()
