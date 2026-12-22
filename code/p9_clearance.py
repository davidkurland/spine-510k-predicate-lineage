"""Phase 9: the regulator's question at the moment of clearance. One row per clearance decided 2005 through 2024-08:
will the device have a first recall within 2 years? Features are those known on the decision date (the age-0 interval
of p9_features, p9_text, p9_compliance, p9_now), plus inherited complaints:
  inh_pred_mde   log1p of MAUDE implant reports on the device's direct predicates in the 3 calendar years before clearance
  inh_sib_mde    the same for siblings (clearances citing any of the same predicates), per sibling
  inh_pred_mde_any  any predicate MAUDE report on file (NaN before 2016 decisions)
Evaluation: rolling origin by decision year Y (2011-2024): fit on clearances decided in or before Y-2 (their 2-year
outcome window has closed), score clearances decided in Y.
Sets: base (class, company, calendar), + each block, + inherited complaints, all. L2 logistic and boosted trees.
Output: data/results/p9_clearance.csv, data/derived/p9_clearance_rows.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
H = (Path(__file__).resolve().parents[1] / "data/external")
rng = np.random.default_rng(20260930)
F = pd.read_csv(ROOT / "data/derived/p9_features.csv", parse_dates=["start"])
F = F.merge(pd.read_csv(ROOT / "data/derived/p9_text.csv"), on="k_number", how="left")
for extra in ["p9_compliance.csv", "p9_now.csv"]:
    F = F.merge(pd.read_csv(ROOT / "data/derived" / extra, parse_dates=["start"]), on=["k_number", "start"], how="left")
# outcome: first recall within 2 years = y in the age-0 or age-1 interval
y2 = F[F.age <= 1].groupby("k_number").agg(y2=("y_any", "max"), y2_sep=("y_nonjoint", "max"), y2_des=("y_design", "max"))
C = F[F.age == 0].drop_duplicates("k_number").set_index("k_number").join(y2)
C["dec_year"] = C.start.dt.year
C = C[C.start <= pd.Timestamp("2024-08-24")].copy()

# inherited complaints
E = pd.read_csv(ROOT / "data/derived/graph_edges.csv")
mk = pd.read_csv(H / "device_intelligence/maude_k_year_counts_20260925.csv")
mk = mk[mk.batch.isna() | ~mk.batch.fillna("").str.contains("remediation|CAPA|FDA-requested")]
mkk = (mk.n_reports - mk.n_instrument - mk.n_retrospective).clip(lower=0).groupby([mk.k_number, mk.year]).sum()
preds1 = E.groupby("subject").number.apply(set).to_dict()
cites = E.groupby("number").subject.apply(set).to_dict()
def reports(ks, y0, y1):
    return float(sum(mkk.get((k, y), 0.0) for k in ks for y in range(y0, y1 + 1)))
ip, isb = [], []
for k, d in zip(C.index, C.dec_year):
    if d - 1 < 2015:
        ip.append(np.nan); isb.append(np.nan); continue
    ps = preds1.get(k, set()) - {k}
    sb = set().union(*[cites.get(p, set()) for p in ps]) - {k} if ps else set()
    ip.append(reports(ps, max(2015, d - 3), d - 1))
    isb.append(reports(sb, max(2015, d - 3), d - 1) / max(1, len(sb)))
C["inh_pred_mde"] = np.log1p(ip); C["inh_sib_mde"] = np.log1p(isb)
C["inh_pred_mde_any"] = (C.inh_pred_mde > 0).astype(float).where(C.inh_pred_mde.notna())
C.reset_index().to_csv(ROOT / "data/derived/p9_clearance_rows.csv", index=False)

D = pd.get_dummies(C[["cls", "company"]].astype(str), prefix=["base_cls", "base_co"], dtype=float)
C = pd.concat([C, D], axis=1)
BASE = ["base_cal"] + list(D.columns)
blk = lambda p: [c for c in C.columns if c.startswith(p) and c != "co_key"]
B = {"lin": blk("lin_"), "rev": [c for c in blk("rev_") if c != "rev_third_party"], "des": blk("des_"), "txt": blk("txt_"),
     "fam": blk("fam_") + blk("mkt_"), "co": blk("co_all") + blk("co_code"), "cmp": blk("cmp_"), "inh": blk("inh_")}
SETS = {"base": BASE} | {"base+" + b: BASE + v for b, v in B.items()}
SETS["base+co+cmp+inh"] = BASE + B["co"] + B["cmp"] + B["inh"]
SETS["all"] = BASE + sum(B.values(), [])

def fitpred(kind, Ztr, ytr, Zte):
    if kind == "gbm":
        m = HistGradientBoostingClassifier(learning_rate=0.03, max_leaf_nodes=7, min_samples_leaf=40, l2_regularization=2.0,
                                           max_iter=200, early_stopping=False, random_state=1)
        return m.fit(Ztr, ytr).predict_proba(Zte)[:, 1]
    Ztr, Zte = Ztr.copy(), Zte.copy()
    for c in [c for c in Ztr.columns if Ztr[c].isna().any() or Zte[c].isna().any()]:
        Ztr[c + "_na"] = Ztr[c].isna().astype(float); Zte[c + "_na"] = Zte[c].isna().astype(float)
    Ztr, Zte = Ztr.fillna(0.0), Zte.fillna(0.0)
    mu, sd = Ztr.mean(), Ztr.std().replace(0, 1)
    return LogisticRegression(C=0.03, max_iter=3000).fit((Ztr - mu) / sd, ytr).predict_proba((Zte - mu) / sd)[:, 1]

rows = []
for OUT in ["y2", "y2_sep"]:
    pred = {(s, k): np.full(len(C), np.nan) for s in SETS for k in ("logit", "gbm")}
    for Y in range(2011, 2025):
        tr = (C.dec_year <= Y - 2).values; te = (C.dec_year == Y).values
        for s, cols in SETS.items():
            cols = [c for c in cols if C.loc[tr, c].notna().sum() >= 30]
            Z = C[cols].astype(float)
            for k in ("logit", "gbm"):
                pred[(s, k)][te] = fitpred(k, Z[tr], C[OUT][tr], Z[te])
    for label, mask in [("2011-2024", C.dec_year.between(2011, 2024)), ("2017-2024 (MAUDE era)", C.dec_year.between(2017, 2024))]:
        idx = np.where(mask.values)[0]; y = C[OUT].values[idx]; fam = C.family.values[idx]
        uf = np.unique(fam); fi = {f: np.where(fam == f)[0] for f in uf}
        boots = [np.concatenate([fi[f] for f in rng.choice(uf, len(uf), replace=True)]) for _ in range(500)]
        for k in ("logit", "gbm"):
            p0 = pred[("base", k)][idx]
            for s in SETS:
                p = pred[(s, k)][idx]; a = roc_auc_score(y, p)
                o = np.argsort(-p); top10 = y[o[:int(np.ceil(0.1 * len(p)))]].sum() / y.sum()
                d = [roc_auc_score(y[b], p[b]) - roc_auc_score(y[b], p0[b]) for b in boots if 0 < y[b].sum() < len(b)]
                rows.append(dict(outcome=OUT, subset=label, model=k, set=s, clearances=len(y), events=int(y.sum()), auc=round(a, 3),
                                 top10=round(top10, 3), dauc=round(a - roc_auc_score(y, p0), 3),
                                 dauc_lo=round(float(np.quantile(d, 0.025)), 3), dauc_hi=round(float(np.quantile(d, 0.975)), 3),
                                 p_gain=round(float(np.mean(np.array(d) > 0)), 3)))
    print(OUT, "done", flush=True)
R = pd.DataFrame(rows)
R.to_csv(ROOT / "data/results/p9_clearance.csv", index=False)
print(R.to_string())
