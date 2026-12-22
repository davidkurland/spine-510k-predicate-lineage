"""Phase 3: simplest non-Bayesian comparison. L2 logistic regression on person-year rows (event in interval), same
time split as the Bayesian models (train calyear < 2020, test 2020 on). Without and with lineage covariates; no company
effects (the Bayesian models pool companies). Output: data/results/p3_baseline_glm.json"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
P = pd.read_csv(ROOT / "data/derived/p3_panel.csv")
P["log_n_pred"] = np.log(P.n_pred)
P["log_pred_age"] = np.log1p(P.pred_age_newest.fillna(P.pred_age_newest.median()))
P["cal"] = (P.calyear - 2015) / 5
P["log_firm_exp"] = np.log1p(P.firm_experience)
COVS = ["pred_recalled_before", "pred_recalled_since", "log_n_pred", "log_pred_age", "cross_strict", "split_proxy",
        "root_pma", "clinical_any", "additive_any", "porous_any", "special", "log_firm_exp"]
base = pd.get_dummies(P[["cls"]].assign(age=pd.cut(P.age, [0, 1, 2, 3, 4, 5, 7, 10, 99], right=False).astype(str)), drop_first=True)
base["cal"], base["log_window"] = P.cal, np.log(P.window)
tr, te = P.calyear < 2020, P.calyear >= 2020
out = {}
for name, X in [("base", base), ("lineage", pd.concat([base, P[COVS].astype(float)], axis=1))]:
    Xs = (X - X[tr].mean()) / X[tr].std().replace(0, 1)
    m = LogisticRegression(C=1.0, max_iter=5000).fit(Xs[tr], P.y_any[tr])
    p = m.predict_proba(Xs[te])[:, 1]
    out[name] = {"test_auc": round(roc_auc_score(P.y_any[te], p), 3), "expected": round(float(p.sum()), 1), "observed": int(P.y_any[te].sum())}
    if name == "lineage":
        out[name]["odds_ratio_per_sd"] = {c: round(float(np.exp(m.coef_[0][list(X.columns).index(c)])), 2) for c in COVS}
json.dump(out, open(ROOT / "data/results/p3_baseline_glm.json", "w"), indent=1)
print(json.dumps(out, indent=1))
