"""Phase 9: one-at-a-time screen. For each candidate feature: rate ratio per SD (or yes vs no) for first recall in a
Poisson GLM with the base terms (age band, calendar year, class, company) and log exposure, fit on ALL intervals and on
the training period; and the held-out AUC of base + feature (L2 logistic) against base alone.
Usage: python code/p9_screen.py [outcome]   (default y_any)
Output: data/results/p9_screen_<outcome>.csv"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from scipy.stats import norm

def poisson(y, Xm, off, iters=60):
    """Poisson GLM by damped Newton with a tiny ridge; returns coefficients and standard errors"""
    Xm = np.asarray(Xm, float); y = np.asarray(y, float); b = np.zeros(Xm.shape[1]); b[0] = np.log(y.sum() / np.exp(off).sum())
    for _ in range(iters):
        mu = np.exp(np.clip(Xm @ b + off, -30, 10)); g = Xm.T @ (y - mu) - 1e-4 * b; Hm = (Xm * mu[:, None]).T @ Xm + 1e-4 * np.eye(len(b))
        step = np.linalg.solve(Hm, g); step *= min(1.0, 2.0 / max(1e-9, np.abs(step).max())); b += step
        if np.abs(step).max() < 1e-7: break
    return b, np.sqrt(np.diag(np.linalg.inv(Hm)))
ROOT = Path(__file__).resolve().parents[1]
OUT = sys.argv[1] if len(sys.argv) > 1 else "y_any"
X = pd.read_csv(ROOT / "data/derived/p9_features.csv", parse_dates=["start"]).merge(pd.read_csv(ROOT / "data/derived/p9_text.csv"), on="k_number", how="left")
cp = ROOT / "data/derived/p9_compliance.csv"
if cp.exists(): X = X.merge(pd.read_csv(cp, parse_dates=["start"]), on=["k_number", "start"], how="left")
mp = ROOT / "data/derived/p9_maude_monthly.csv"
if mp.exists(): X = X.merge(pd.read_csv(mp, parse_dates=["start"]), on=["k_number", "start"], how="left")
up = ROOT / "data/derived/p9_use.csv"
if up.exists(): X = X.merge(pd.read_csv(up, parse_dates=["start"]), on=["k_number", "start"], how="left")
npth = ROOT / "data/derived/p9_now.csv"
if npth.exists(): X = X.merge(pd.read_csv(npth, parse_dates=["start"]), on=["k_number", "start"], how="left")
P6 = pd.read_csv(ROOT / "data/derived/p6_panel.csv")
X["expo"] = P6.exposure.clip(lower=1 / 365).values
X["y"] = X[OUT].astype(int)
X["ageb"] = pd.cut(X.age, [-1, 0, 1, 2, 4, 7, 100], labels=False)
D = pd.get_dummies(X[["ageb", "cls", "company"]].astype(str), drop_first=True, dtype=float)
base = pd.concat([D, (X.calyear - 2015) / 5], axis=1)
feats = [c for c in X.columns if c.split("_")[0] in ("lin", "rev", "des", "fam", "mkt", "co", "evo", "mde", "txt", "cmp", "now", "use", "mm") and c != "co_key"]
tr, te = X.calyear < 2020, X.calyear >= 2020
def lr_auc(Z):
    Z = Z.fillna(0); mu, sd = Z[tr].mean(), Z[tr].std().replace(0, 1); Z = (Z - mu) / sd
    m = LogisticRegression(C=0.1, max_iter=3000).fit(Z[tr], X.y[tr]); return roc_auc_score(X.y[te], m.decision_function(Z[te]))
a0 = lr_auc(pd.concat([base, np.log(X.window.clip(lower=1 / 365))], axis=1))
rows = []
for c in feats:
    v = X[c].astype(float)
    if v.nunique() < 2: continue
    binary = set(v.dropna().unique()) <= {0.0, 1.0}
    z = v if binary else (v - v.mean()) / v.std()
    ok = z.notna()
    res = {}
    for lab, idx in [("all", ok), ("train", ok & tr)]:
        try:
            Xm = np.column_stack([np.ones(idx.sum()), base[idx].values, z[idx].values])
            keep = Xm.std(0) > 0; keep[0] = True
            b_, se_ = poisson(X.y[idx].values, Xm[:, keep], np.log(X.expo[idx].values))
            b, se = b_[-1], se_[-1]
            res[lab] = (np.exp(b), np.exp(b - 1.96 * se), np.exp(b + 1.96 * se), 2 * norm.sf(abs(b / se)))
        except Exception as e:
            res[lab] = (np.nan,) * 4
    Zf = pd.concat([base, np.log(X.window.clip(lower=1 / 365)), v.fillna(v.median()).rename("f"), v.isna().astype(float).rename("f_na")], axis=1)
    rows.append(dict(feature=c, block=c.split("_")[0], binary=binary, coverage=round(ok.mean(), 3), events_cov=int(X.y[ok].sum()),
                     rr_all=res["all"][0], lo_all=res["all"][1], hi_all=res["all"][2], p_all=res["all"][3],
                     rr_train=res["train"][0], p_train=res["train"][3], dauc_test=lr_auc(Zf) - a0))
R = pd.DataFrame(rows).round(4).sort_values("p_all")
R.to_csv(ROOT / f"data/results/p9_screen_{OUT}.csv", index=False)
print("base test AUC", round(a0, 3))
print(R.head(45).to_string())
