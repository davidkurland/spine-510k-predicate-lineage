"""Sensitivity of the post-market watch lists to MAUDE remediation batches.

The monthly complaint features (code/p9_maude_monthly.py) drop reports received more than 180 days after the manufacturer
became aware. Some retrospective and remediation filings pass that test. This script reads report-level filing flags
(data/derived/p11_maude_loader_flags.csv: `retrospective` and the named `batch` waves, exported from a MAUDE report
archive), rebuilds the monthly features without the flagged reports, refits the rolling-origin boosted trees
(code/p9_rolling.py, sets base and base+mde+mm) and scores watch lists with one cut pooled over 2020-2025, as
code/p9_watch.py does. The annual block (mde_) already excludes the named batches (code/p9_features.py) and is left as it is.

Variants
  main    the published features (late reports dropped); must reproduce data/results/p9_watch_<outcome>.csv
  batch   also drops reports in a named batch (FDA-requested filings, manufacturer remediation waves)
  retro   also drops every report the loader flags retrospective (narrative says resubmitted or retrospective, filed
          more than 180 days after awareness, or FDA requested)
Reports received after the loader's archive end (2026-08-31) or missing from it are kept; they fall after every test year.

Usage: python code/p11_maude_batch_sensitivity.py --help
Output: data/results/p11_maude_batch_counts.csv (reports dropped per variant), data/results/p11_maude_batch_watch.csv (watch lists with one
cut pooled over 2020-2025, 1,000 family resamples; the manuscript's watch lists take the cut within each year, see
code/p12_watch_yearly.py), data/results/p11_maude_batch_auc.csv (AUC gain of complaints over base, 500 family resamples), and
data/derived/p11_rolling_pred_<outcome>.npz (out-of-year predictions: base, and base + complaints for each variant)."""
import argparse
import io
import json
import re
from bisect import bisect_left
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()

# ---------------------------------------------------------------- reports and loader flags
R = pd.DataFrame([json.loads(l) for l in open(ROOT / "data/raw/openfda/maude_spine_fields_20260930.jsonl")])
R = R.drop_duplicates("mdr_report_key")
R["dr"] = pd.to_datetime(R.date_received, format="%Y%m%d", errors="coerce")
R["dm"] = pd.to_datetime(R.date_manufacturer_received, format="%Y%m%d", errors="coerce")
R = R[~((R.dr - R.dm).dt.days > 180) & R.dr.notna()].copy()
R["k"] = R.pma_pmn_number.fillna("").str.upper().str.extract(r"(K\d{6})")[0]
flags = pd.read_csv(ROOT / "data/derived/p11_maude_loader_flags.csv", dtype={"mdr_report_key": str}, keep_default_na=False)
flags = flags.rename(columns={"retrospective": "retro"}).set_index("mdr_report_key")
flags["retro"] = flags.retro.astype(str).eq("True")
R["key"] = R.mdr_report_key.astype(str)
R = R.join(flags, on="key")
R["matched"] = R.batch.notna()
R["batch"] = R.batch.fillna(""); R["retro"] = R.retro.fillna(False).astype(bool)
DROP = {"main": np.zeros(len(R), bool), "batch": (R.batch != "").values, "retro": R.retro.values}

counts = []
for v, d in DROP.items():
    counts.append(dict(variant=v, reports_kept=int((~d).sum()), reports_dropped=int(d.sum()),
                       k_linked_dropped=int((d & R.k.notna().values).sum()),
                       dropped_2014_2025=int((d & (R.dr.dt.year <= 2025).values).sum())))
for b, n in R[R.batch != ""].groupby("batch").size().items():
    counts.append(dict(variant="batch: " + b, reports_dropped=int(n), k_linked_dropped=int(R[(R.batch == b) & R.k.notna()].shape[0])))
counts.append(dict(variant="pull reports not in loader archive", reports_kept=int((~R.matched).sum())))
pd.DataFrame(counts).to_csv(ROOT / "data/results/p11_maude_batch_counts.csv", index=False)
print(pd.DataFrame(counts).to_string())

# ---------------------------------------------------------------- monthly features (as code/p9_maude_monthly.py)
pp = R.product_problems.apply(lambda v: " | ".join(str(x) for x in v if x) if isinstance(v, list) else "").str.lower()
PROB = {"break": r"break|fractur|crack", "migr": r"migrat|disloca|dislodg|expuls|backout|back out|shift", "loose": r"loos",
        "disas": r"disassembl|detach|separat|uncoupl", "deform": r"deform|bent|bend|collaps|materia", "fail": r"fail|malfunct"}
for k, pat in PROB.items():
    R["p_" + k] = pp.str.contains(pat)
R["inj"] = R.event_type.eq("Injury"); R["malf"] = R.event_type.eq("Malfunction")
STOP = {"inc", "llc", "ltd", "corp", "co", "the", "medical", "usa", "spine", "spinal", "orthopedics", "sofamor", "danek", "international"}
def bkey(m, b):
    mw = [w for w in re.findall(r"[a-z0-9]+", str(m).lower()) if w not in STOP and len(w) > 2]
    bw = [w for w in re.findall(r"[a-z0-9]+", str(b).lower()) if len(w) > 2]
    return (mw[0] if mw else "") + ":" + (bw[0] if bw else "")
R["bk"] = [bkey(m, b) for m, b in zip(R.manufacturer, R.brand)]
S = pd.read_csv(ROOT / "data/derived/p9_features.csv", usecols=["k_number", "start"], parse_dates=["start"])
e0 = np.array([], dtype="datetime64[ns]")
def cnt(a, s, m, lag=30):
    hi = np.datetime64(s - pd.Timedelta(days=lag)); lo = np.datetime64(s - pd.Timedelta(days=lag) - pd.DateOffset(months=m))
    return bisect_left(a, hi) - bisect_left(a, lo)
def monthly(Rv):
    kb = Rv.dropna(subset=["k"]).groupby("k").bk.agg(lambda s: s.mode().iat[0])
    def arrays(g):
        d = {"all": np.sort(g.dr.values), "inj": np.sort(g[g.inj].dr.values), "malf": np.sort(g[g.malf].dr.values)}
        for k in PROB: d[k] = np.sort(g[g["p_" + k]].dr.values)
        return d
    byk = {k: arrays(g) for k, g in Rv.dropna(subset=["k"]).groupby("k")}
    byb = {b: {"all": np.sort(g.dr.values)} for b, g in Rv.groupby("bk")}
    rows = []
    for k, s in zip(S.k_number, S.start):
        if s < pd.Timestamp("2015-01-01"):
            rows.append({}); continue
        d = byk.get(k, {}); b = byb.get(kb.get(k, "?"), {})
        a = d.get("all", e0)
        r = {f"mm_k_{m}m": cnt(a, s, m) for m in (3, 6, 12, 24)}
        r["mm_k_inj_12m"] = cnt(d.get("inj", e0), s, 12); r["mm_k_malf_12m"] = cnt(d.get("malf", e0), s, 12)
        r["mm_k_trend"] = np.log1p(r["mm_k_6m"]) - np.log1p(cnt(a, s - pd.DateOffset(months=6), 6))
        for p in PROB: r[f"mm_k_{p}_12m"] = cnt(d.get(p, e0), s, 12)
        ba = b.get("all", e0)
        r["mm_brand_12m"] = cnt(ba, s, 12)
        r["mm_brand_trend"] = np.log1p(cnt(ba, s, 6)) - np.log1p(cnt(ba, s - pd.DateOffset(months=6), 6))
        i = bisect_left(a, np.datetime64(s - pd.Timedelta(days=30)))
        r["mm_k_months_since"] = (s - pd.Timestamp(a[i - 1])).days / 30.4 if i > 0 else np.nan
        rows.append(r)
    F = pd.DataFrame(rows)
    for c in [c for c in F.columns if c.endswith("m") and c.startswith("mm_") and "since" not in c]:
        F[c] = np.log1p(F[c])
    return pd.read_csv(io.StringIO(F.to_csv(index=False)))  # the same CSV round trip as data/derived/p9_maude_monthly.csv
MM = {v: monthly(R[~d]) for v, d in DROP.items()}
pub = pd.read_csv(ROOT / "data/derived/p9_maude_monthly.csv").drop(columns=["k_number", "start"])
diff = (MM["main"][pub.columns].fillna(-9) - pub.fillna(-9)).abs().to_numpy().max()
print("main variant vs published monthly features, largest difference:", diff)
assert diff == 0, "the main variant does not reproduce data/derived/p9_maude_monthly.csv"

# ---------------------------------------------------------------- rolling-origin boosted trees (as code/p9_rolling.py)
X = pd.read_csv(ROOT / "data/derived/p9_features.csv", parse_dates=["start"])
X = X.merge(pd.read_csv(ROOT / "data/derived/p9_outcomes.csv", parse_dates=["start"]), on=["k_number", "start"], how="left")
X = X.drop(columns=[c for c in X.columns if c.endswith("_x")], errors="ignore").rename(
    columns=lambda c: c[:-2] if c.endswith("_y") and c[:-2] in ("y_any",) else c)
X["base_age_b"] = pd.cut(X.age, [-1, 0, 1, 2, 4, 7, 100], labels=False)
D = pd.get_dummies(X[["base_age_b", "cls", "company"]].astype(str), prefix=["base_ageb", "base_cls", "base_co"], dtype=float)
X = pd.concat([X, D], axis=1)
BASE = ["base_cal", "base_log_window", "base_age"] + list(D.columns)
MDE = [c for c in X.columns if c.startswith("mde_")]
MMC = list(MM["main"].columns)
def gbm():
    return HistGradientBoostingClassifier(learning_rate=0.03, max_leaf_nodes=7, min_samples_leaf=100, l2_regularization=2.0,
                                          max_iter=250, early_stopping=False, random_state=1)
def rolling(Z, y):
    p = np.full(len(Z), np.nan)
    for Y in range(2013, 2026):
        tr = (X.calyear < Y).values; te = (X.calyear == Y).values
        cols = [c for c in Z.columns if Z.loc[tr, c].notna().sum() >= 50]
        p[te] = gbm().fit(Z.loc[tr, cols], y[tr]).predict_proba(Z.loc[te, cols])[:, 1]
    return p

rng = np.random.default_rng(20260930)
w = X.calyear.between(2020, 2025).values
fam = X.family.values
def boots(mask, n, r):
    f = fam[mask]; uf = np.unique(f); fi = {u: np.where(f == u)[0] for u in uf}
    return [np.concatenate([fi[u] for u in r.choice(uf, len(uf), replace=True)]) for _ in range(n)]
B_w = boots(w, 1000, rng)
# resamples drawn in code/p9_rolling.py's order, so the main variant's AUC intervals equal the published ones
scored = X.calyear.between(2013, 2025).values
r_auc = np.random.default_rng(20260930)
B_all = boots(scored, 500, r_auc); boots(scored & (X.age <= 1).values, 500, r_auc); B_rec = boots(scored & w, 500, r_auc)
watch, auc = [], []
for outcome in ("y_any", "y_clin_read"):
    y = X[outcome].astype(int).values
    p0 = rolling(X[BASE].astype(float), y)
    preds = {"base": p0}
    saved = np.load(ROOT / f"data/derived/p9_rolling_pred_{outcome}_mm.npz")
    print(outcome, "base predictions match code/p9_rolling.py:", np.allclose(p0[w], saved["base|gbm"][w]), flush=True)
    for v, F in MM.items():
        Z = pd.concat([X[BASE + MDE], F[MMC]], axis=1).astype(float)
        p = rolling(Z, y)
        preds[v] = p
        if v == "main":
            print(outcome, "main predictions match code/p9_rolling.py:", np.allclose(p[w], saved["base+mde+mm|gbm"][w]), flush=True)
        yw, rep = y[w], np.expm1(F.mm_k_12m.values[w])
        def row(rule, flag):
            s = lambda ix: (yw[ix][flag[ix]].sum() / max(1, yw[ix].sum()), yw[ix][flag[ix]].mean() / max(1e-9, yw[ix][~flag[ix]].mean()))
            Bs = np.array([s(b) for b in B_w]); sens, rr = s(np.arange(len(yw)))
            return dict(outcome=outcome, variant=v, rule=rule, flagged_pct=round(100 * flag.mean(), 1), caught=int(yw[flag].sum()),
                        recalls=int(yw.sum()), sens_pct=round(100 * sens, 1), sens_lo=round(100 * np.quantile(Bs[:, 0], 0.025), 1),
                        sens_hi=round(100 * np.quantile(Bs[:, 0], 0.975), 1), rr=round(rr, 2),
                        rr_lo=round(np.quantile(Bs[:, 1], 0.025), 2), rr_hi=round(np.quantile(Bs[:, 1], 0.975), 2))
        watch.append(row(">= 1 complaint report in prior 12 months", rep >= 1))
        for budget in (0.10, 0.20):
            for key, q in (("base", p0[w]), ("base + device complaints", p[w])):
                if key == "base" and v != "main": continue
                watch.append(row(f"Model top {int(100 * budget)}%: {key}", q >= np.quantile(q, 1 - budget)))
        for label, m, Bs in (("2013-2025", scored, B_all), ("2020-2025", w, B_rec)):
            ym, pm, qm = y[m], p[m], p0[m]
            d = [roc_auc_score(ym[b], pm[b]) - roc_auc_score(ym[b], qm[b]) for b in Bs if ym[b].min() != ym[b].max()]
            auc.append(dict(outcome=outcome, variant=v, subset=label, events=int(ym.sum()), auc_base=round(roc_auc_score(ym, qm), 3),
                            auc=round(roc_auc_score(ym, pm), 3), dauc=round(roc_auc_score(ym, pm) - roc_auc_score(ym, qm), 3),
                            dauc_lo=round(float(np.quantile(d, 0.025)), 3), dauc_hi=round(float(np.quantile(d, 0.975)), 3)))
    np.savez(ROOT / f"data/derived/p11_rolling_pred_{outcome}.npz", **preds)
W = pd.DataFrame(watch); A = pd.DataFrame(auc)
W.to_csv(ROOT / "data/results/p11_maude_batch_watch.csv", index=False); A.to_csv(ROOT / "data/results/p11_maude_batch_auc.csv", index=False)
print(W.to_string()); print(A.to_string())
