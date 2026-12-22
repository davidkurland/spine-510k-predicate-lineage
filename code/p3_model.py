"""Phase 3: Bayesian recall hazard (piecewise-exponential over yearly intervals) with lineage covariates.

Usage: python code/p3_model.py <model> <outcome> <prior> <split>
  model:   base (age, calendar, class, company) | lineage (+ covariates, regularized horseshoe)
           | network (lineage + device latent risk inherited from predicates: u = rho * mean(u_predicates) + e;
             env P3_NET_EDGES=cross keeps only links between different companies)
  outcome: y_any | y_label (negative control: first recall caused by labeling) | y_design (design-caused recalls)
  prior:   default (regularized horseshoe) | normal (Normal(0, 0.5) per SD) | informative (pred_recalled_before
           log HR ~ N(log 1.5, 0.35))
  split:   train (fit calyear < 2020, score 2020 on) | full
Writes data/results/p3_<model>_<outcome>_<prior>_<split>.json (+ .nc posterior). The priors are described in the Supplementary Material (Appendix 6).
"""
import json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
from spineintel import bayes  # noqa: E402  (sets the PyTensor workaround before pymc)
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
import nutpie
from sklearn.metrics import roc_auc_score

COVS = ["pred_recalled_before", "pred_recalled_since", "log_n_pred", "log_pred_age", "cross_strict", "split_proxy",
        "root_pma", "clinical_any", "additive_any", "porous_any", "special", "log_firm_exp"]
AGE_BINS = [0, 1, 2, 3, 4, 5, 7, 10, 99]


def prep():
    P = pd.read_csv(ROOT / "data/derived/p3_panel.csv")
    P["log_n_pred"] = np.log(P.n_pred)
    P["log_pred_age"] = np.log1p(P.pred_age_newest.fillna(P.pred_age_newest.median()))
    P["log_firm_exp"] = np.log1p(P.firm_experience)  # confounder: sponsor's recent spine clearance count
    for c in COVS:
        P[c] = P[c].astype(float)
    P["age_bin"] = pd.cut(P.age, AGE_BINS, right=False, labels=False)
    P["cal"] = (P.calyear - 2015) / 5
    return P


def network_inputs(P):
    """Edges among spine lineage clearances (all decision years) and the depth bound for the Neumann series."""
    e = pd.read_csv(ROOT / "data/derived/graph_edges.csv")
    f = pd.read_csv(ROOT / "data/results/clearance_features_20260925.csv")
    nodes = sorted(set(f[f.has_pdf & (f.n_pred > 0)].k_number))
    idx = {k: i for i, k in enumerate(nodes)}
    e = e[e.subject.isin(idx) & e.number.isin(idx)].drop_duplicates(["subject", "number"])
    if os.environ.get("P3_NET_EDGES") == "cross":  # only links between different companies (current parent differs)
        par = pd.read_csv(ROOT / "data/derived/graph_nodes.csv").set_index("number").parent
        e = e[(e.role != "own_prior") & (e.subject.map(par) != e.number.map(par))]
    w = 1.0 / e.groupby("subject").number.transform("size")
    return nodes, idx, e.subject.map(idx).values, e.number.map(idx).values, w.values, int(f.gen_long.max()) + 1


def build(P, model, outcome, prior, net=None):
    y = bayes.as_model_array(P[outcome], dtype="int64")
    cls_codes, cls_names = pd.factorize(P.cls)
    co_codes, co_names = pd.factorize(P.company)
    X = P[COVS].values
    mu, sd = X.mean(0), X.std(0)
    Xs = bayes.as_model_array((X - mu) / sd)
    coords = {"cov": COVS, "cls": list(cls_names), "company": list(co_names), "age_step": list(range(1, len(AGE_BINS) - 1))}
    with pm.Model(coords=coords) as m:
        a = pm.Normal("intercept", -4.8, 1.0)
        age_eff = pm.Normal("age_eff", 0, 0.5, dims="age_step")
        age_full = pt.concatenate([pt.zeros(1), age_eff])
        b_cal = pm.Normal("b_cal", 0, 0.3)
        s_cls = pm.HalfNormal("sigma_cls", 0.5)
        z_cls = pm.Normal("z_cls", 0, 1, dims="cls")
        s_co = pm.HalfNormal("sigma_company", 1.0)
        z_co = pm.Normal("z_company", 0, 1, dims="company")
        eta = (a + age_full[bayes.as_model_array(P.age_bin, dtype="int64")] + b_cal * bayes.as_model_array(P.cal)
               + s_cls * z_cls[cls_codes] + s_co * z_co[co_codes])
        if model in ("lineage", "network"):
            # global scale from the number of events, not person-year rows: with a rare outcome the information is in
            # the events (Piironen-Vehtari tau0 with effective n = events)
            D, N, p0 = len(COVS), max(int(y.sum()), 1), 3
            tau = pm.HalfStudentT("tau", 2, p0 / (D - p0) / np.sqrt(N))
            lam = pm.HalfStudentT("lam", 5, 1, dims="cov")
            c2 = pm.InverseGamma("c2", 2, 2)  # slab scale about 1
            lam_t = pt.sqrt(c2 * lam**2 / (c2 + tau**2 * lam**2))
            zb = pm.Normal("zb", 0, 1, dims="cov")
            beta = zb * tau * lam_t
            if prior == "normal":  # alternative prior: independent Normal(0, 0.5) per SD, no shrinkage structure
                beta = pm.Normal("b_normal", 0, 0.5, dims="cov")
            if prior == "informative":
                b0 = pm.Normal("b_pred_recalled_raw", np.log(1.5), 0.35)  # log HR for the binary; convert to per-SD scale
                beta = pt.set_subtensor(beta[0], b0 * sd[0])
            beta = pm.Deterministic("beta", beta, dims="cov")
            pm.Deterministic("hr_per_sd", pt.exp(beta), dims="cov")
            pm.Deterministic("hr_binary", pt.exp(beta / sd), dims="cov")  # per unit change (binaries: yes vs no)
            eta = eta + pt.dot(Xs, beta)
        if model == "network":
            nodes, idx, src, dst, w, K = net
            rho = pm.Beta("rho", 2, 2)
            s_u = pm.HalfNormal("sigma_u", 0.5)
            z_u = pm.Normal("z_u", 0, 1, shape=len(nodes))
            e_u = s_u * z_u
            u, v = e_u, e_u
            for _ in range(K):  # u = sum_k (rho W)^k e; exact because the predicate graph is acyclic
                v = rho * pt.inc_subtensor(pt.zeros(len(nodes))[src], w * v[dst])
                u = u + v
            eta = eta + u[bayes.as_model_array(P.k_number.map(idx), dtype="int64")]
        # piecewise-exponential: events ~ Poisson(hazard x time at risk); equivalent to the survival likelihood
        pm.Poisson("y", mu=pt.exp(eta) * bayes.as_model_array(P.exposure), observed=y)
    return m, (mu, sd), cls_names, co_names


def posterior(idata):
    """ArviZ 1.x returns a DataTree; convert the posterior group to a plain Dataset."""
    p = idata.posterior
    return p.to_dataset() if hasattr(p, "to_dataset") else p


def score(P_test, idata, stats, cls_names, co_names, model, net, rng):
    """Posterior predictive for held-out rows: AUC, expected vs observed with 90% interval, deciles."""
    post = posterior(idata).stack(s=("chain", "draw"))
    S = post.sizes["s"]
    take = rng.choice(S, size=min(400, S), replace=False)
    mu, sd = stats
    Xs = (P_test[COVS].values - mu) / sd
    ci = pd.Index(cls_names).get_indexer(P_test.cls)
    co = pd.Index(co_names).get_indexer(P_test.company)
    age = P_test.age_bin.values
    probs = []
    for s in take:
        d = post.isel(s=s)
        age_full = np.concatenate([[0], d.age_eff.values])
        z_co = np.where(co >= 0, d.z_company.values[np.clip(co, 0, None)], rng.standard_normal(len(co)))  # new companies
        eta = (d.intercept.values + age_full[age] + d.b_cal.values * P_test.cal.values
               + d.sigma_cls.values * d.z_cls.values[ci] + d.sigma_company.values * z_co)
        if "beta" in d:
            eta = eta + Xs @ d.beta.values
        if model == "network":
            nodes, idx, src, dst, w, K = net
            e_u = d.sigma_u.values * d.z_u.values
            u, v = e_u.copy(), e_u.copy()
            for _ in range(K):
                v2 = np.zeros(len(nodes)); np.add.at(v2, src, w * v[dst]); v = d.rho.values * v2; u = u + v
            eta = eta + u[P_test.k_number.map(idx).values]
        probs.append(1 - np.exp(-np.exp(eta) * P_test.window.values))  # probability of a recall in the interval window
    probs = np.array(probs)
    y = P_test.y.values
    sims = rng.binomial(1, probs).sum(1)
    pm_ = probs.mean(0)
    dec = pd.qcut(pm_, 10, labels=False, duplicates="drop")
    cal = pd.DataFrame({"dec": dec, "p": pm_, "y": y}).groupby("dec").agg(expected=("p", "sum"), observed=("y", "sum"), n=("y", "size"))
    return {"auc": round(roc_auc_score(y, pm_), 3), "observed": int(y.sum()), "expected": round(float(probs.sum(1).mean()), 1),
            "expected_90": [int(np.percentile(sims, 5)), int(np.percentile(sims, 95))],
            "deciles": cal.round(2).reset_index().to_dict("records")}


def main():
    model, outcome, prior, split = sys.argv[1:5]
    rng = np.random.default_rng(20260925)
    P = prep()
    P["y"] = P[outcome]
    train = P[P.calyear < 2020].reset_index(drop=True) if split == "train" else P
    net = network_inputs(P) if model == "network" else None
    m, stats, cls_names, co_names = build(train, model, "y", prior, net)
    compiled = nutpie.compile_pymc_model(m)
    idata = nutpie.sample(compiled, draws=int(os.environ.get("P3_DRAWS", 2000)), tune=int(os.environ.get("P3_DRAWS", 2000)), chains=4, seed=20260925, progress_bar=False, target_accept=0.95)
    name = f"p3_{model}_{outcome}_{prior}_{split}" + ("_crossedges" if model == "network" and os.environ.get("P3_NET_EDGES") == "cross" else "")
    keep = [v for v in ["intercept", "b_cal", "sigma_cls", "sigma_company", "age_eff", "beta", "rho", "sigma_u"] if v in idata.posterior]
    diag = bayes.diagnostics(idata, var_names=keep)
    res = {"model": model, "outcome": outcome, "prior": prior, "split": split, "n_rows": len(train),
           "events": int(train.y.sum()), "diagnostics": diag}
    if "beta" in idata.posterior:
        hb = posterior(idata).hr_binary.stack(s=("chain", "draw"))
        hs = posterior(idata).hr_per_sd.stack(s=("chain", "draw"))
        res["hazard_ratios"] = {c: {"hr_unit_median": round(float(hb.sel(cov=c).median()), 3),
                                    "hr_unit_90": [round(float(hb.sel(cov=c).quantile(q)), 3) for q in (0.05, 0.95)],
                                    "hr_per_sd_median": round(float(hs.sel(cov=c).median()), 3),
                                    "p_harmful": round(float((hs.sel(cov=c) > 1).mean()), 3)} for c in COVS}
    if model == "network":
        res["rho"] = [round(float(posterior(idata).rho.quantile(q)), 3) for q in (0.05, 0.5, 0.95)]
        res["sigma_u"] = [round(float(posterior(idata).sigma_u.quantile(q)), 3) for q in (0.05, 0.5, 0.95)]
    res["sigma_company"] = [round(float(posterior(idata).sigma_company.quantile(q)), 3) for q in (0.05, 0.5, 0.95)]
    if split == "train":
        res["test"] = score(P[P.calyear >= 2020].reset_index(drop=True), idata, stats, cls_names, co_names, model, net, rng)
    json.dump(res, open(ROOT / f"data/results/{name}.json", "w"), indent=1, default=str)
    try:
        bayes.save(idata, ROOT / f"data/results/{name}.nc")
    except Exception as ex:
        print("posterior not saved:", ex)
    print(json.dumps({k: res[k] for k in res if k not in ("hazard_ratios",)}, default=str)[:900])
    if "hazard_ratios" in res:
        for c, v in res["hazard_ratios"].items():
            print(f"  {c:22s} HR {v['hr_unit_median']:.2f} ({v['hr_unit_90'][0]:.2f}-{v['hr_unit_90'][1]:.2f})  P(HR>1)={v['p_harmful']}")


if __name__ == "__main__":
    main()
