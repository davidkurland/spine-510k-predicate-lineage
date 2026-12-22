"""Phase 9: does anything improve held-out recall prediction?

Rows: device-year intervals of the hazard cohort (data/derived/p9_features.csv + p9_text.csv [+ p9_compliance.csv]).
Split: train on intervals starting before 2020, test on intervals starting 2020 or later (the Phase 3-6 held-out split).
Outcome: first recall in the interval (y_any); also separate first recalls (y_nonjoint) and design-caused (y_design).
Feature sets: base, base plus each block in turn (lin, rev, des, txt, fam/mkt, co, evo, mde, cmp; see p9_features.py), all blocks,
and a screened set (features with p < 0.01 in data/results/p9_screen_<outcome>.csv, so p9_screen.py runs first).
Models: L2 logistic regression (standardised, missing -> 0 with indicator) and gradient-boosted trees
(sklearn HistGradientBoosting). Tuning uses only the training period: fit before 2018, validate 2018-2019.
Metrics on the test period: AUC, average precision, share of recalls in the top 10% and 20% of risk, observed/expected.
Uncertainty: 1,000 resamples of lineage families in the test period for AUC and AUC gains over the base set.
Usage: python code/p9_model.py [outcome]   -> data/results/p9_model_<outcome>.csv, data/results/p9_model_<outcome>.json, data/results/p9_importance_<outcome>.csv
"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.inspection import permutation_importance

ROOT = Path(__file__).resolve().parents[1]
OUT = sys.argv[1] if len(sys.argv) > 1 else "y_any"
rng = np.random.default_rng(20260930)

X = pd.read_csv(ROOT / "data/derived/p9_features.csv", parse_dates=["start"])
X = X.merge(pd.read_csv(ROOT / "data/derived/p9_text.csv"), on="k_number", how="left")
cmp_path = ROOT / "data/derived/p9_compliance.csv"
if cmp_path.exists():
    X = X.merge(pd.read_csv(cmp_path, parse_dates=["start"]), on=["k_number", "start"], how="left")
X = X.drop(columns=["rev_third_party"], errors="ignore")
X["y"] = X[OUT].astype(int)

# base: age bands, calendar, class, company as indicators
X["base_age_b"] = pd.cut(X.age, [-1, 0, 1, 2, 4, 7, 100], labels=False)
dummies = pd.get_dummies(X[["base_age_b", "cls", "company"]].astype(str), prefix=["base_ageb", "base_cls", "base_co"], dtype=float)
X = pd.concat([X, dummies], axis=1)
BASE = ["base_cal", "base_log_window"] + list(dummies.columns)
blk = lambda p: [c for c in X.columns if c.startswith(p) and c != "co_key"]
B = {"lin": blk("lin_"), "rev": blk("rev_"), "des": blk("des_"), "txt": blk("txt_"), "fam": blk("fam_") + blk("mkt_"),
     "co": blk("co_all"), "evo": blk("evo_"), "mde": blk("mde_"), "cmp": blk("cmp_")}
ORDER = ["lin", "rev", "des", "txt", "fam", "co", "evo", "mde", "cmp"]
SETS = {"base": BASE}
for b in ORDER:
    if B[b]:
        SETS["base+" + b] = BASE + B[b]
ALL = BASE + sum([B[b] for b in ORDER], [])
SETS["all"] = ALL
# screened: features whose one-at-a-time rate ratio had p < 0.01 in the TRAINING period (code/p9_screen.py, p_train)
scr = pd.read_csv(ROOT / f"data/results/p9_screen_{OUT}.csv")
SEL = [c for c in scr[scr.p_train < 0.01].feature if c in X.columns]
SETS["screened"] = BASE + SEL
print("screened features:", SEL)
tr = X.calyear < 2020; te = ~tr
fit_ = X.calyear < 2018; val = tr & ~fit_

def prep(cols, idx_fit):
    Z = X[cols].astype(float)
    miss = [c for c in cols if Z[c].isna().any()]
    M = Z[miss].isna().astype(float).add_suffix("_na")
    Z = Z.fillna(0.0)
    mu, sd = Z[idx_fit].mean(), Z[idx_fit].std().replace(0, 1)
    return pd.concat([(Z - mu) / sd, M], axis=1)

def logit(cols):
    best = None
    cols = [c for c in cols if X.loc[fit_, c].notna().sum() >= 50]
    Zf = prep(cols, fit_)
    for C in [0.003, 0.01, 0.03, 0.1, 0.3]:
        m = LogisticRegression(C=C, max_iter=3000).fit(Zf[fit_], X.y[fit_])
        a = roc_auc_score(X.y[val], m.decision_function(Zf[val]))
        if best is None or a > best[0]: best = (a, C)
    Z = prep(cols, tr)
    m = LogisticRegression(C=best[1], max_iter=3000).fit(Z[tr], X.y[tr])
    return m.predict_proba(Z)[:, 1], {"C": best[1], "val_auc": round(best[0], 3)}, m, Z

def gbm(cols):
    best = None
    cols = [c for c in cols if X.loc[fit_, c].notna().sum() >= 50]
    Z = X[cols].astype(float)
    for lr, leaf, msl in [(0.03, 7, 80), (0.03, 15, 80), (0.05, 15, 40), (0.03, 31, 120)]:
        m = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=leaf, min_samples_leaf=msl, l2_regularization=1.0,
                                           max_iter=600, early_stopping=False, random_state=1)
        m.fit(Z[fit_], X.y[fit_])
        aucs = [roc_auc_score(X.y[val], p[:, 1]) for p in m.staged_predict_proba(Z[val])]
        it = int(np.argmax(aucs)) + 1
        if best is None or aucs[it - 1] > best[0]: best = (aucs[it - 1], lr, leaf, msl, it)
    _, lr, leaf, msl, it = best
    m = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=leaf, min_samples_leaf=msl, l2_regularization=1.0,
                                       max_iter=max(it, 20), early_stopping=False, random_state=1).fit(Z[tr], X.y[tr])
    return m.predict_proba(Z)[:, 1], {"lr": lr, "leaves": leaf, "min_leaf": msl, "iters": max(it, 20), "val_auc": round(best[0], 3)}, m, Z

def metrics(p, idx=te):
    y = X.y[idx].values; p = p[idx.values]
    o = np.argsort(-p); n = len(p)
    top = lambda q: y[o[:int(np.ceil(q * n))]].sum() / max(1, y.sum())
    return {"auc": roc_auc_score(y, p), "ap": average_precision_score(y, p), "top10": top(0.10), "top20": top(0.20),
            "obs": int(y.sum()), "exp": float(p.sum()), "n": int(n)}

fam_te = X.family[te].values
ufam = np.unique(fam_te)
fam_idx = {f: np.where(fam_te == f)[0] for f in ufam}
boot_idx = [np.concatenate([fam_idx[f] for f in rng.choice(ufam, len(ufam), replace=True)]) for _ in range(1000)]
yte = X.y[te].values
def boot_auc(p, ref=None):
    p = p[te.values]; r = ref[te.values] if ref is not None else None
    a, d = [], []
    for ix in boot_idx:
        yy = yte[ix]
        if yy.min() == yy.max(): continue
        a.append(roc_auc_score(yy, p[ix]))
        if r is not None: d.append(a[-1] - roc_auc_score(yy, r[ix]))
    q = lambda v: [round(float(np.quantile(v, 0.025)), 3), round(float(np.quantile(v, 0.975)), 3)]
    return q(a), (q(d) if r is not None else None), (float(np.mean(np.array(d) > 0)) if r is not None else None)

rows, preds, models = [], {}, {}
for name, cols in SETS.items():
    for kind, fn in [("logit", logit), ("gbm", gbm)]:
        p, hp, m, Z = fn(cols)
        preds[(name, kind)] = p; models[(name, kind)] = (m, Z, cols)
        met = metrics(p)
        rows.append(dict(set=name, model=kind, n_features=len(cols), **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in met.items()}, **hp))
        print(f"{name:26s} {kind:5s} AUC {met['auc']:.3f} AP {met['ap']:.3f} top10 {met['top10']:.2f} top20 {met['top20']:.2f} O/E {met['obs']}/{met['exp']:.1f}", flush=True)
R = pd.DataFrame(rows)
for i, r in R.iterrows():
    ref = preds[("base", r.model)]
    ci, dci, pgt = boot_auc(preds[(r.set, r.model)], None if r.set == "base" else ref)
    R.loc[i, "auc_lo"], R.loc[i, "auc_hi"] = ci[0], ci[1]
    if dci: R.loc[i, "dauc_lo"], R.loc[i, "dauc_hi"], R.loc[i, "p_gain"] = dci[0], dci[1], pgt
R["dauc"] = R.auc - R.model.map(R[R.set == "base"].set_index("model").auc)
R.to_csv(ROOT / f"data/results/p9_model_{OUT}.csv", index=False)

# best full model: block-level and feature-level permutation importance on the test period
best = R.sort_values("auc", ascending=False).iloc[0]
m, Z, cols = models[(best.set, best.model)]
Zt, yt = Z[te], X.y[te]
base_auc = roc_auc_score(yt, m.predict_proba(Zt)[:, 1])
blocks_imp = {}
groups = {"base": [c for c in Zt.columns if c.startswith("base")]} | {b: [c for c in Zt.columns if any(c.startswith(x) for x in (B[b] or ["@"]))] for b in ORDER}
for b, cs in groups.items():
    cs = [c for c in cs if c in Zt.columns]
    if not cs: continue
    drops = []
    for rep in range(20):
        Zp = Zt.copy(); perm = rng.permutation(len(Zp))
        Zp[cs] = Zp[cs].values[perm]
        drops.append(base_auc - roc_auc_score(yt, m.predict_proba(Zp)[:, 1]))
    blocks_imp[b] = [round(float(np.mean(drops)), 4), round(float(np.std(drops)), 4)]
pi = permutation_importance(m, Zt, yt, scoring="roc_auc", n_repeats=10, random_state=1)
fi = pd.Series(pi.importances_mean, index=Zt.columns).sort_values(ascending=False)
fi.head(40).round(4).to_csv(ROOT / f"data/results/p9_importance_{OUT}.csv", header=["auc_drop"])
json.dump({"outcome": OUT, "best": best.to_dict(), "block_importance_auc_drop": blocks_imp, "top_features": fi.head(25).round(4).to_dict(),
           "train_events": int(X.y[tr].sum()), "test_events": int(X.y[te].sum())},
          open(ROOT / f"data/results/p9_model_{OUT}.json", "w"), indent=1, default=str)
print(R[["set", "model", "auc", "auc_lo", "auc_hi", "dauc", "dauc_lo", "dauc_hi", "ap", "top10", "top20", "exp"]].to_string())
print("best", best.set, best.model, "block importance", blocks_imp)
print(fi.head(25).round(4).to_string())
