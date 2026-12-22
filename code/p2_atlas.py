"""Phase 2: descriptive lineage atlas by device class and decision year.

Unit: spine clearances with an online summary and >= 1 predicate link (the "lineage set"). Shares carry 90% Jeffreys
intervals. Recall-based measures use clearances decided 2005 onward (openFDA recalls begin 2002). "Split predicate"
is a proxy: >= 2 predicates spanning >= 2 product codes, one of them different from the subject's code.
Sensitivity: every measure is recomputed on a strict graph that drops inferred links (name, self_name) and
unlabelled context links.

Outputs (data/results/): p2_class_table.csv, p2_year_trends.csv, p2_type_table.csv, p2_sensitivity.csv, p2_class_year.csv,
p2_hub_concentration.csv. main() returns the lineage set, its links and predicate in-degrees for further tables.
"""
from pathlib import Path
import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
H = (Path(__file__).resolve().parents[1] / "data/external/device_intelligence")
OUT = ROOT / "data/results"


def jeffreys(x, n):
    if n == 0:
        return np.nan, np.nan, np.nan
    return x / n, beta.ppf(0.05, x + 0.5, n - x + 0.5), beta.ppf(0.95, x + 0.5, n - x + 0.5)


def share(s):
    s = s.dropna().astype(bool)
    p, lo, hi = jeffreys(int(s.sum()), len(s))
    return pd.Series({"n": len(s), "pct": round(100 * p, 1), "lo90": round(100 * lo, 1), "hi90": round(100 * hi, 1)})


def summarize(g):
    r = {"clearances": len(g)}
    for c in ["n_pred", "pred_age_newest", "pred_age_oldest", "gen_short", "gen_long", "n_ancestors"]:
        r[f"{c}_median"] = round(g[c].median(), 1)
        r[f"{c}_q1"], r[f"{c}_q3"] = round(g[c].quantile(.25), 1), round(g[c].quantile(.75), 1)
    for c in ["multi_pred", "split_proxy", "cross_company_any", "cross_company_all", "root_pma", "depth_censored",
              "clinical_any", "additive_any"]:
        s = share(g[c])
        r[f"{c}_pct"], r[f"{c}_lo90"], r[f"{c}_hi90"] = s.pct, s.lo90, s.hi90
    g05 = g[g.year >= 2005]
    for c in ["pred_recalled_before", "anc_recalled_before"]:
        s = share(g05[c])
        r[f"{c}_2005on_pct"], r[f"{c}_2005on_lo90"], r[f"{c}_2005on_hi90"] = s.pct, s.lo90, s.hi90
    return pd.Series(r)


def strict_metrics(f):
    """Rebuild generations and recalled-predicate share on the strict graph."""
    e = pd.read_csv(ROOT / "data/derived/graph_edges.csv")
    e = e[~e.source.isin(["name", "self_name"]) & (e.role != "context")]
    G = nx.DiGraph()
    G.add_edges_from(zip(e.subject, e.number))
    long_ = {}
    for n in reversed(list(nx.topological_sort(G))):
        succ = list(G.successors(n))
        long_[n] = 0 if not succ else 1 + max(long_[s] for s in succ)
    rec = pd.read_csv(ROOT / "data/derived/recalls_by_k_20260925.csv", dtype=str)
    first = rec.groupby("k_number").event_date_initiated.min()
    rows = []
    for r in f.itertuples():
        preds = list(G.successors(r.k_number)) if r.k_number in G else []
        rows.append(dict(k_number=r.k_number, strict_n_pred=len(preds), strict_gen_long=long_.get(r.k_number, 0),
                         strict_pred_recalled_before=any(p in first.index and first[p] < r.decision_date for p in preds)))
    return pd.DataFrame(rows)


def main():
    f = pd.read_csv(OUT / "clearance_features_20260925.csv")
    sp = pd.read_csv(H / "k510_classified_20260925_v2.csv", dtype=str).set_index("k_number")  # classified clearance list used for the analysis
    f["clearance_type"] = f.k_number.map(sp.clearance_type)
    f["year"] = f.year.astype(int)
    L = f[f.has_pdf & (f.n_pred > 0)].copy()
    L["multi_pred"] = L.n_pred >= 2
    L["split_proxy"] = (L.n_pred >= 2) & (L.n_pred_codes >= 2) & L.other_code.fillna(False).astype(bool)
    print(len(L), "clearances in the lineage set")

    cls = pd.concat([L.groupby("cls").apply(summarize, include_groups=False),
                     summarize(L).to_frame("All spine").T])
    cls.to_csv(OUT / "p2_class_table.csv")
    L.groupby("clearance_type").apply(summarize, include_groups=False).to_csv(OUT / "p2_type_table.csv")
    L98 = L[L.year >= 1998]
    yr = L98.groupby(L98.year.rename("decision_year")).apply(summarize, include_groups=False)  # keep year inside groups
    yr.to_csv(OUT / "p2_year_trends.csv")
    L98.groupby([L98.cls, L98.year.rename("decision_year")]).apply(summarize, include_groups=False).to_csv(OUT / "p2_class_year.csv")

    # sensitivity: strict graph
    s = strict_metrics(L).merge(L[["k_number", "cls", "year", "gen_long", "n_pred", "pred_recalled_before"]], on="k_number")
    s05 = s[s.year >= 2005]
    sens = pd.DataFrame([
        dict(measure="clearances with >=1 predicate", main=len(s), strict=int((s.strict_n_pred > 0).sum())),
        dict(measure="median predicates", main=s.n_pred.median(), strict=s[s.strict_n_pred > 0].strict_n_pred.median()),
        dict(measure="median generations (longest path)", main=s.gen_long.median(), strict=s[s.strict_n_pred > 0].strict_gen_long.median()),
        dict(measure="% citing a recalled predicate (2005 on)", main=round(100 * s05.pred_recalled_before.mean(), 1),
             strict=round(100 * s05[s05.strict_n_pred > 0].strict_pred_recalled_before.mean(), 1)),
    ])
    sens.to_csv(OUT / "p2_sensitivity.csv", index=False)
    print(sens.to_string(index=False))

    # hub concentration: share of links going to the most-cited predicates, by class
    e = pd.read_csv(ROOT / "data/derived/graph_edges.csv")
    e = e[e.subject.isin(L.k_number)]
    indeg = e.groupby("number").subject.nunique().sort_values(ascending=False)
    top = indeg.head(int(np.ceil(len(indeg) * 0.01)))
    conc = []
    for c, g in e.assign(cls=e.subject.map(L.set_index("k_number").cls)).groupby("cls"):
        d = g.groupby("number").subject.nunique().sort_values(ascending=False)
        k10 = d.head(10).sum() / len(g)
        conc.append(dict(cls=c, links=len(g), distinct_predicates=len(d), top10_share_pct=round(100 * k10, 1)))
    conc.append(dict(cls="All spine", links=len(e), distinct_predicates=len(indeg),
                     top10_share_pct=round(100 * indeg.head(10).sum() / len(e), 1),
                     top1pct_share_pct=round(100 * top.sum() / len(e), 1)))
    pd.DataFrame(conc).to_csv(OUT / "p2_hub_concentration.csv", index=False)
    print(pd.DataFrame(conc).to_string(index=False))
    return L, e, indeg


if __name__ == "__main__":
    main()
