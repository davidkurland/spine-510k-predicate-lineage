"""Phase 6: fully adjusted recall hazard models (robustness).

Same piecewise-exponential structure as Phase 3/5 (age bins, calendar trend, class and company random effects) plus a
lineage-family random effect (family = root of the deepest-ancestry chain), and adjustment for predicate
popularity (log citations before clearance), catalog breadth (log GUDID DIs; no-GUDID flag) and the parent's recent
recall habit (log recall events on its spine clearances in the prior 5 years).

Usage: python code/p6_model.py <variant> <outcome> <prior> [split]
  variant: adj      exposures = design before, other before, recalled only after (Phase 5 groups)
           strict   exposures = strict design before (Device Design, Component design/selection, Software design),
                    other prior recall, recalled only after
           verified exposure = predicate design recalls whose reason text reads as design or software (code/p6_verified.py)
           verifiedhigh  as verified, high-confidence readings only
           p9       exposures = design before, other before, recalled only after, plus the maker's recall record (co_all_36m),
                    device complaints (mm_k_12m) and 483 citations (cmp_cit_60m); rows 2015 on; see code/p9_features.py
           agesplit design-recall effect split by device age: 0-2, 2-5, 5+ years (all rows, all events)
           landmark rows from year 5 after clearance only (clearances still unrecalled at year 5);
                    exposure = predicate recalled in years 0-5 (known at the landmark), plus the prior-recall groups
  outcome: y_any | y_nonjoint | y_design | y_label
  prior:   normal | default (regularized horseshoe)
  split:   full (default) | train (fit < 2020, score 2020 on; adj without the after-clearance group)
Writes data/results/p6_<variant>_<outcome>_<prior>_<split>.json and .nc
"""
import json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import p3_model as m3  # PyTensor workaround via spineintel.bayes
import pymc as pm
import pytensor.tensor as pt
import nutpie
from spineintel import bayes

ROOT = Path(__file__).resolve().parents[1]
ADJ = ["log_n_pred", "log_pred_age", "cross_strict", "split_proxy", "root_pma", "clinical_any", "additive_any", "porous_any",
       "special", "log_firm_exp", "log_pred_indeg", "log_n_di", "no_gudid", "log_co_recall"]


def covs(variant, split):
    if variant == "adj":
        ex = ["rec_before_design", "rec_before_other"] + ([] if split == "train" else ["rec_after_only"])
    elif variant == "agesplit":  # design-recall effect allowed to differ by device age (years since clearance)
        ex = ["design_age0_2", "design_age2_5", "design_age5p", "rec_before_other", "rec_after_only"]
    elif variant in ("verified", "verifiedhigh"):
        ex = ["rec_before_design_verified", "rec_before_other_v", "rec_after_only"]
    elif variant == "p9":  # Phase 9: maker recall record, device complaints and 483 citations beside the lineage exposures
        ex = ["rec_before_design", "rec_before_other", "rec_after_only", "co_all_36m", "mm_k_12m", "cmp_cit_60m"]
    elif variant == "strict":
        ex = ["rec_before_design_strict", "rec_before_nonstrict", "rec_after_only"]
    else:
        ex = ["lm_pred_recall_0_5", "rec_before_design", "rec_before_other"]
    return ex + ADJ


def prep(C, variant, panel=None):
    """Model table for a variant; a panel passed in (code/p12_reread_hazard.py) replaces the variant's own file."""
    P = panel if panel is not None else pd.read_csv(ROOT / {"verified": "data/derived/p6_panel_verified.csv", "verifiedhigh": "data/derived/p6_panel_verified_high.csv"}.get(variant, "data/derived/p6_panel.csv"))
    if variant == "landmark":
        P = P[P.age >= 5].reset_index(drop=True)
    if variant == "p9":  # rows align one-to-one with the Phase 9 feature tables (built from this panel in order)
        F = pd.read_csv(ROOT / "data/derived/p9_features.csv", usecols=["k_number", "start", "co_all_36m"])
        M = pd.read_csv(ROOT / "data/derived/p9_maude_monthly.csv", usecols=["k_number", "start", "mm_k_12m"])
        Q = pd.read_csv(ROOT / "data/derived/p9_compliance.csv", usecols=["k_number", "start", "cmp_cit_60m"])
        assert (F.k_number.values == P.k_number.values).all() and (M.start.values == F.start.values).all() and (Q.start.values == F.start.values).all()
        P["co_all_36m"], P["mm_k_12m"], P["cmp_cit_60m"] = F.co_all_36m.values, M.mm_k_12m.values, Q.cmp_cit_60m.values
        P = P[P.calyear >= 2015].reset_index(drop=True)
    P["log_n_pred"] = np.log(P.n_pred)
    P["log_pred_age"] = np.log1p(P.pred_age_newest.fillna(P.pred_age_newest.median()))
    P["log_firm_exp"] = np.log1p(P.firm_experience)
    d = P.rec_before_design.astype(bool)
    P["design_age0_2"] = d & (P.age < 2)
    P["design_age2_5"] = d & (P.age >= 2) & (P.age < 5)
    P["design_age5p"] = d & (P.age >= 5)
    for c in C:
        P[c] = P[c].astype(float)
    P["age_bin"] = pd.cut(P.age, m3.AGE_BINS, right=False, labels=False)
    P["cal"] = (P.calyear - 2015) / 5
    return P


def build(P, C, prior):
    y = bayes.as_model_array(P.y, dtype="int64")
    cls_c, cls_n = pd.factorize(P.cls)
    co_c, co_n = pd.factorize(P.company)
    fa_c, fa_n = pd.factorize(P.family)
    X = P[C].values
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1
    Xs = bayes.as_model_array((X - mu) / sd)
    ages = sorted(P.age_bin.unique())
    age_idx = bayes.as_model_array(pd.Index(ages).get_indexer(P.age_bin), dtype="int64")
    with pm.Model(coords={"cov": C, "cls": list(cls_n), "company": list(co_n), "family": list(fa_n)}) as m:
        a = pm.Normal("intercept", -4.8, 1.0)
        age_eff = pm.Normal("age_eff", 0, 0.5, shape=max(len(ages) - 1, 1))
        age_full = pt.concatenate([pt.zeros(1), age_eff])
        b_cal = pm.Normal("b_cal", 0, 0.3)
        s_cls = pm.HalfNormal("sigma_cls", 0.5); z_cls = pm.Normal("z_cls", 0, 1, dims="cls")
        s_co = pm.HalfNormal("sigma_company", 1.0); z_co = pm.Normal("z_company", 0, 1, dims="company")
        s_fa = pm.HalfNormal("sigma_family", 1.0); z_fa = pm.Normal("z_family", 0, 1, dims="family")
        if prior == "normal":
            beta = pm.Normal("beta", 0, 0.5, dims="cov")
        else:
            D, N, p0 = len(C), max(int(y.sum()), 1), 3
            tau = pm.HalfStudentT("tau", 2, p0 / (D - p0) / np.sqrt(N))
            lam = pm.HalfStudentT("lam", 5, 1, dims="cov")
            c2 = pm.InverseGamma("c2", 2, 2)
            lam_t = pt.sqrt(c2 * lam**2 / (c2 + tau**2 * lam**2))
            zb = pm.Normal("zb", 0, 1, dims="cov")
            beta = pm.Deterministic("beta", zb * tau * lam_t, dims="cov")
        pm.Deterministic("hr_binary", pt.exp(beta / sd), dims="cov")
        eta = (a + age_full[age_idx] + b_cal * bayes.as_model_array(P.cal) + s_cls * z_cls[cls_c] + s_co * z_co[co_c]
               + s_fa * z_fa[fa_c] + pt.dot(Xs, beta))
        pm.Poisson("y_obs", mu=pt.exp(eta) * bayes.as_model_array(P.exposure), observed=y)
    return m, (mu, sd), (cls_n, co_n, fa_n, ages)


def score(Pt, idata, stats, names, C, rng):
    from sklearn.metrics import roc_auc_score
    post = m3.posterior(idata).stack(s=("chain", "draw"))
    take = rng.choice(post.sizes["s"], size=min(400, post.sizes["s"]), replace=False)
    mu, sd = stats
    cls_n, co_n, fa_n, ages = names
    Xs = (Pt[C].values - mu) / sd
    ci, co, fa = (pd.Index(n).get_indexer(Pt[c]) for n, c in ((cls_n, "cls"), (co_n, "company"), (fa_n, "family")))
    ai = pd.Index(ages).get_indexer(Pt.age_bin)
    probs = []
    for s in take:
        d = post.isel(s=s)
        af = np.concatenate([[0], d.age_eff.values])
        zc = np.where(co >= 0, d.z_company.values[np.clip(co, 0, None)], rng.standard_normal(len(co)))
        zf = np.where(fa >= 0, d.z_family.values[np.clip(fa, 0, None)], rng.standard_normal(len(fa)))
        eta = (d.intercept.values + af[np.clip(ai, 0, None)] + d.b_cal.values * Pt.cal.values + d.sigma_cls.values * d.z_cls.values[ci]
               + d.sigma_company.values * zc + d.sigma_family.values * zf + Xs @ d.beta.values)
        probs.append(1 - np.exp(-np.exp(eta) * Pt.window.values))
    probs = np.array(probs)
    sims = rng.binomial(1, probs).sum(1)
    return {"auc": round(roc_auc_score(Pt.y.values, probs.mean(0)), 3), "observed": int(Pt.y.sum()),
            "expected": round(float(probs.sum(1).mean()), 1), "expected_90": [int(np.percentile(sims, 5)), int(np.percentile(sims, 95))]}


def main():
    variant, outcome, prior = sys.argv[1:4]
    split = sys.argv[4] if len(sys.argv) > 4 else "full"
    C = covs(variant, split)
    P = prep(C, variant)
    P["y"] = P[outcome]
    train = P[P.calyear < 2020].reset_index(drop=True) if split == "train" else P
    model, stats, names = build(train, C, prior)
    idata = nutpie.sample(nutpie.compile_pymc_model(model), draws=int(os.environ.get("P6_DRAWS", 2000)),
                          tune=int(os.environ.get("P6_DRAWS", 2000)), chains=4, seed=20260928, progress_bar=False,
                          target_accept=float(os.environ.get("P6_TA", 0.95)))
    name = f"p6_{variant}_{outcome}_{prior}_{split}"
    keep = [v for v in ["intercept", "b_cal", "sigma_cls", "sigma_company", "sigma_family", "age_eff", "beta"] if v in idata.posterior]
    hb = m3.posterior(idata).hr_binary.stack(s=("chain", "draw"))
    res = {"variant": variant, "outcome": outcome, "prior": prior, "split": split, "covariates": C, "n_rows": len(train),
           "clearances": int(train.k_number.nunique()), "events": int(train.y.sum()), "diagnostics": bayes.diagnostics(idata, var_names=keep),
           "sigma_family": [round(float(m3.posterior(idata).sigma_family.quantile(q)), 3) for q in (0.05, 0.5, 0.95)],
           "hazard_ratios": {c: {"hr_unit_median": round(float(hb.sel(cov=c).median()), 3),
                                 "hr_unit_90": [round(float(hb.sel(cov=c).quantile(q)), 3) for q in (0.05, 0.95)],
                                 "p_gt1": round(float((hb.sel(cov=c) > 1).mean()), 3)} for c in C}}
    if split == "train":
        res["test"] = score(P[P.calyear >= 2020].reset_index(drop=True), idata, stats, names, C, np.random.default_rng(1))
    json.dump(res, open(ROOT / f"data/results/{name}.json", "w"), indent=1, default=str)
    try:
        bayes.save(idata, ROOT / f"data/results/{name}.nc")
    except Exception as ex:
        print("posterior not saved:", ex)
    print(name, res["clearances"], "clearances", res["events"], "events", json.dumps(res["diagnostics"], default=str)[:200], "sigma_family", res["sigma_family"])
    for c in C[:3] + ["log_pred_indeg", "log_n_di", "no_gudid", "log_co_recall"]:
        v = res["hazard_ratios"][c]
        print(f"  {c:26s} HR {v['hr_unit_median']:.2f} ({v['hr_unit_90'][0]:.2f}-{v['hr_unit_90'][1]:.2f}) P>1 {v['p_gt1']}")
    if "test" in res:
        print("  test", res["test"])


if __name__ == "__main__":
    main()
