"""Phase 9: rolling-origin evaluation. For each test year Y (2013-2025), fit on intervals starting before Y and score
intervals starting in Y; pool the scored rows across years and compute AUC, top-decile capture and family-resampled
intervals for each feature set and the gain over base. Fixed hyperparameters (no tuning inside folds), so every year is
scored by a model that never saw it.
Sets: base; base + each block (lin, rev, des, txt, fam/mkt, co, evo, mde, cmp, and mm, now, use when their files exist);
base + mde + co + cmp (post-market and maker record); base + mde + mm and base + mde + mm + co + cmp when the monthly
MAUDE features exist; all.
Outcome: any 0/1 column of p9_features.csv or p9_outcomes.csv, e.g. y_any (all first recalls), y_nonjoint (separate first
recalls), y_design, y_clin_rule, y_clin_read. Subsets scored: 2013-2025, device age 0-2 years, 2020-2025.
Usage: python code/p9_rolling.py [outcome] [rank|raw] [comma-separated set list] [tag]
  outcome   default y_any
  rank      replaces drifting count features (co, cmp, mde, fam, mkt, evo blocks) by their within-calendar-year percentile
            ranks; any other value, or none, keeps raw values
  set list  keeps only the named sets (for example base,base+mde+mm); the set "all" is always added
  tag       appended to the output name
Output: data/results/p9_rolling_<tag>.csv and data/derived/p9_rolling_pred_<tag>.npz, where <tag> is the outcome, then _rank if rank
was given, then _<tag> if a tag was given (for example p9_rolling_y_any_rank.csv, p9_rolling_y_clin_read_mm.csv).
Family-resampled 95% intervals use 500 resamples.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
OUT = sys.argv[1] if len(sys.argv) > 1 else "y_any"
RANK = len(sys.argv) > 2 and sys.argv[2] == "rank"  # within-calendar-year percentile ranks for drifting count features
TAG = OUT + ("_rank" if RANK else "") + (("_" + sys.argv[4]) if len(sys.argv) > 4 else "")
rng = np.random.default_rng(20260930)
X = pd.read_csv(ROOT / "data/derived/p9_features.csv", parse_dates=["start"])
X = X.merge(pd.read_csv(ROOT / "data/derived/p9_text.csv"), on="k_number", how="left")
X = X.merge(pd.read_csv(ROOT / "data/derived/p9_compliance.csv", parse_dates=["start"]), on=["k_number", "start"], how="left")
for extra in ["p9_maude_monthly.csv", "p9_now.csv", "p9_use.csv", "p9_outcomes.csv"]:
    if (ROOT / "data/derived" / extra).exists():
        X = X.merge(pd.read_csv(ROOT / "data/derived" / extra, parse_dates=["start"]), on=["k_number", "start"], how="left")
X = X.drop(columns=["rev_third_party"], errors="ignore")
if RANK:
    for c in [c for c in X.columns if c.split("_")[0] in ("co", "cmp", "mde", "fam", "mkt", "evo") and c != "co_key" and X[c].dtype != object]:
        X[c] = X.groupby("calyear")[c].rank(pct=True)
X = X.drop(columns=[c for c in X.columns if c.endswith("_x")], errors="ignore").rename(columns=lambda c: c[:-2] if c.endswith("_y") and c[:-2] in ("y_any",) else c)
X["y"] = X[OUT].astype(int)
X["base_age_b"] = pd.cut(X.age, [-1, 0, 1, 2, 4, 7, 100], labels=False)
D = pd.get_dummies(X[["base_age_b", "cls", "company"]].astype(str), prefix=["base_ageb", "base_cls", "base_co"], dtype=float)
X = pd.concat([X, D], axis=1)
BASE = ["base_cal", "base_log_window", "base_age"] + list(D.columns)
blk = lambda p: [c for c in X.columns if c.startswith(p) and c != "co_key"]
B = {"lin": blk("lin_"), "rev": blk("rev_"), "des": blk("des_"), "txt": blk("txt_"), "fam": blk("fam_") + blk("mkt_"),
     "co": blk("co_all") + blk("co_code"), "evo": blk("evo_"), "mde": blk("mde_"), "cmp": blk("cmp_")}
SETS = {"base": BASE} | {"base+" + b: BASE + v for b, v in B.items()}
for b, pre in [("mm", "mm_"), ("now", "now_"), ("use", "use_")]:
    B[b] = blk(pre)
    if B[b]: SETS["base+" + b] = BASE + B[b]
SETS["base+mde+co+cmp"] = BASE + B["mde"] + B["co"] + B["cmp"]
if B["mm"]:
    SETS["base+mde+mm"] = BASE + B["mde"] + B["mm"]
    SETS["base+mde+mm+co+cmp"] = BASE + B["mde"] + B["mm"] + B["co"] + B["cmp"]
ONLY = sys.argv[3].split(",") if len(sys.argv) > 3 else None
if ONLY: SETS = {k: v for k, v in SETS.items() if k in ONLY}
SETS["all"] = BASE + sum(B.values(), [])

def gbm():
    return HistGradientBoostingClassifier(learning_rate=0.03, max_leaf_nodes=7, min_samples_leaf=100, l2_regularization=2.0,
                                          max_iter=250, early_stopping=False, random_state=1)
def logit_fit_pred(Ztr, ytr, Zte):
    Ztr, Zte = Ztr.copy(), Zte.copy()
    miss = [c for c in Ztr.columns if Ztr[c].isna().any() or Zte[c].isna().any()]
    for c in miss:
        Ztr[c + "_na"] = Ztr[c].isna().astype(float); Zte[c + "_na"] = Zte[c].isna().astype(float)
    Ztr, Zte = Ztr.fillna(0.0), Zte.fillna(0.0)
    mu, sd = Ztr.mean(), Ztr.std().replace(0, 1)
    m = LogisticRegression(C=0.03, max_iter=3000).fit((Ztr - mu) / sd, ytr)
    return m.predict_proba((Zte - mu) / sd)[:, 1]

YEARS = list(range(2013, 2026))
pred = {(s, k): np.full(len(X), np.nan) for s in SETS for k in ("logit", "gbm")}
for Y in YEARS:
    tr = (X.calyear < Y).values; te = (X.calyear == Y).values
    for s, cols in SETS.items():
        cols = [c for c in cols if X.loc[tr, c].notna().sum() >= 50]
        Z = X[cols].astype(float)
        pred[(s, "gbm")][te] = gbm().fit(Z[tr], X.y[tr]).predict_proba(Z[te])[:, 1]
        pred[(s, "logit")][te] = logit_fit_pred(Z[tr], X.y[tr], Z[te])
    print(Y, "done", int(X.y[te].sum()), "events", flush=True)

scored = X.calyear.between(YEARS[0], YEARS[-1]).values
fam = X.family.values
def evaluate(mask, label):
    idx = np.where(mask)[0]
    y = X.y.values[idx]
    ufam = np.unique(fam[idx]); fi = {f: np.where(fam[idx] == f)[0] for f in ufam}
    boots = [np.concatenate([fi[f] for f in rng.choice(ufam, len(ufam), replace=True)]) for _ in range(500)]
    rows = []
    for k in ("logit", "gbm"):
        p0 = pred[("base", k)][idx]
        for s in SETS:
            p = pred[(s, k)][idx]
            o = np.argsort(-p); top10 = y[o[:int(np.ceil(0.1 * len(p)))]].sum() / y.sum()
            a = roc_auc_score(y, p); d = []
            for b in boots:
                if y[b].min() == y[b].max(): continue
                d.append(roc_auc_score(y[b], p[b]) - roc_auc_score(y[b], p0[b]))
            rows.append(dict(subset=label, model=k, set=s, events=int(y.sum()), rows=len(y), auc=round(a, 3), top10=round(top10, 3),
                             dauc=round(a - roc_auc_score(y, p0), 3), dauc_lo=round(float(np.quantile(d, 0.025)), 3),
                             dauc_hi=round(float(np.quantile(d, 0.975)), 3), p_gain=round(float(np.mean(np.array(d) > 0)), 3)))
    return rows
R = pd.DataFrame(evaluate(scored, "2013-2025") + evaluate(scored & (X.age <= 1).values, "age 0-2 years")
                 + evaluate(scored & (X.calyear >= 2020).values, "2020-2025"))
R.to_csv(ROOT / f"data/results/p9_rolling_{TAG}.csv", index=False)
np.savez_compressed(ROOT / f"data/derived/p9_rolling_pred_{TAG}.npz", **{f"{s}|{k}": v for (s, k), v in pred.items()})
print(R.to_string())
