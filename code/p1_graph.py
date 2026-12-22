"""Phase 1: build the predicate lineage graph and per-clearance lineage covariates.

Inputs: data/derived/links_final.csv (subject, number, role, source), the openFDA 510(k) reference, the spine clearance
list (from the shared spine device dataset), recall x K join, and summary availability. Edges point subject -> predicate; reference devices and
history are dropped. Edges whose predicate was decided on or after the subject are logged and dropped (keeps a DAG).

Outputs: data/derived/graph_nodes.csv, data/derived/graph_edges.csv, data/results/lineage_features_20260925.csv
"""
import sys
from pathlib import Path
import networkx as nx
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
from spineintel import companies

H = (Path(__file__).resolve().parents[1] / "data/external/device_intelligence")
PRED_ROLES = {"primary", "additional", "predicate", "reference_predicate", "context", "own_prior"}  # own_prior: earlier clearance of the same device (lineage edge)


def parent_of(applicant):
    p = companies.parent(applicant) if isinstance(applicant, str) else None
    return p[0] if p else companies.norm(applicant) if isinstance(applicant, str) else None


def main():
    links = pd.read_csv(ROOT / "data/derived/links_final.csv")
    ref = pd.read_csv(ROOT / "data/derived/k510_reference_20260923.csv", dtype=str).set_index("k_number")
    spine = pd.read_csv(H / "k510_classified_20260925_v2.csv", dtype=str).set_index("k_number")  # final spine clearance list
    rec = pd.read_csv(ROOT / "data/derived/recalls_by_k_20260925.csv", dtype=str)
    have_pdf = set(p.stem for p in (ROOT / "data/raw/pdf").glob("K*.pdf"))
    parsed = set(links.subject) | set(pd.read_csv(ROOT / "data/derived/parsed_subjects.csv").k_number)

    e = links[links.role.isin(PRED_ROLES)].drop_duplicates(["subject", "number"]).copy()
    e["s_date"] = e.subject.map(ref.decision_date)
    e["p_date"] = e.number.map(ref.decision_date)  # NaN for PMA / DEN not in list
    bad = e[e.p_date.notna() & (e.p_date >= e.s_date)]
    bad.to_csv(ROOT / "data/derived/graph_dropped_edges.csv", index=False)
    e = e.drop(bad.index)
    G = nx.DiGraph()
    G.add_edges_from(zip(e.subject, e.number))
    assert nx.is_directed_acyclic_graph(G), "cycle in lineage graph"

    # node table
    nodes = pd.DataFrame({"number": sorted(set(G.nodes) | set(spine.index))})
    nodes["kind"] = nodes.number.str.extract(r"^(DEN|K|P)")[0]
    # PMA roots: dates and applicants from the shared trial-pipeline PMA table (original PMAs have a blank supplement_number)
    pma = pd.read_csv((Path(__file__).resolve().parents[1] / "data/external/trial_pipeline/pma_spine_20260925.csv"), dtype=str)
    if "supplement_number" in pma:
        pma = pma[pma.supplement_number.isna()]
    pma = pma.drop_duplicates("pma_number").set_index("pma_number")
    nodes["decision_date"] = nodes.number.map(ref.decision_date).fillna(nodes.number.map(pma.decision_date))
    nodes["applicant"] = nodes.number.map(ref.applicant).fillna(nodes.number.map(pma.applicant))
    nodes["product_code"] = nodes.number.map(ref.product_code).fillna(nodes.number.map(pma.product_code))
    nodes["parent"] = nodes.applicant.map(parent_of)
    nodes["in_spine_set"] = nodes.number.isin(spine.index)
    nodes["has_pdf"] = nodes.number.isin(have_pdf)
    nodes["parsed"] = nodes.number.isin(parsed)
    nodes["n_predicates"] = nodes.number.map(lambda n: G.out_degree(n) if n in G else 0)
    nodes["root_type"] = None
    is_leaf = nodes.n_predicates == 0
    nodes.loc[is_leaf & (nodes.kind == "P"), "root_type"] = "PMA"
    nodes.loc[is_leaf & (nodes.kind == "DEN"), "root_type"] = "De Novo"
    tried404 = set(pd.read_csv(ROOT / "data/derived/pdf_inventory_20260925.csv").query("status == 404").k_number)
    for m in ["tier1", "tier2"]:
        mf = pd.read_csv(ROOT / f"data/raw/pdf_manifest_{m}.csv")
        tried404 |= set(mf[mf.status != 200].k_number)
    nodes.loc[is_leaf & (nodes.kind == "K") & ~nodes.has_pdf & nodes.number.isin(tried404), "root_type"] = "no summary online"
    nodes.loc[is_leaf & (nodes.kind == "K") & ~nodes.has_pdf & ~nodes.number.isin(tried404), "root_type"] = "frontier (not fetched, download cap)"
    nodes.loc[is_leaf & (nodes.kind == "K") & nodes.has_pdf & ~nodes.parsed, "root_type"] = "not parsed"
    nodes.loc[is_leaf & (nodes.kind == "K") & nodes.has_pdf & nodes.parsed, "root_type"] = "summary names no predicate"
    nodes.to_csv(ROOT / "data/derived/graph_nodes.csv", index=False)
    e.to_csv(ROOT / "data/derived/graph_edges.csv", index=False)
    nd = nodes.set_index("number")
    frontier_leaf = (nd.root_type == "frontier (not fetched, download cap)").to_dict()

    # recall dates per K
    first_recall = rec.groupby("k_number").event_date_initiated.apply(sorted)
    class1 = rec[rec.classification == "Class I"].groupby("k_number").event_date_initiated.apply(sorted)

    def recalled_before(n, d, table=first_recall):
        return n in table.index and table[n][0] < d

    # generations: shortest and longest path to a root (memoized over the DAG in reverse topological order)
    short, long_ = {}, {}
    for n in reversed(list(nx.topological_sort(G))):
        succ = list(G.successors(n))
        short[n] = 0 if not succ else 1 + min(short[s] for s in succ)
        long_[n] = 0 if not succ else 1 + max(long_[s] for s in succ)

    rows = []
    for k, s in spine.iterrows():
        d = s.decision_date
        preds = list(G.successors(k)) if k in G else []
        anc = nx.descendants(G, k) if k in G else set()
        pk = [p for p in preds if p in nd.index]
        ages = [(pd.Timestamp(d) - pd.Timestamp(nd.decision_date[p])).days / 365.25 for p in pk if isinstance(nd.decision_date[p], str)]
        sp = s.parent if isinstance(s.parent, str) else parent_of(s.applicant)
        ppar = [nd.parent[p] for p in pk if isinstance(nd.parent[p], str)]
        pcodes = {nd.product_code[p] for p in pk if isinstance(nd.product_code[p], str)}
        roles = e[e.subject == k].set_index("number").role
        rows.append(dict(
            k_number=k, decision_date=d, year=s.year, product_code=s.product_code, cls=s.cls, parent=sp,
            has_pdf=k in have_pdf, parsed=k in parsed,
            n_pred=len(preds), n_pred_k=sum(p.startswith("K") for p in preds), n_pred_pma=sum(p.startswith("P") for p in preds),
            n_primary=int((roles == "primary").sum()),
            pred_age_newest=min(ages) if ages else None, pred_age_oldest=max(ages) if ages else None,
            cross_company_any=any(p != sp for p in ppar) if ppar else None,
            cross_company_all=all(p != sp for p in ppar) if ppar else None,
            n_pred_codes=len(pcodes), other_code=bool(pcodes - {s.product_code}) if pcodes else None,
            pred_recalled_before=any(recalled_before(p, d) for p in preds),
            n_pred_recalled_before=sum(recalled_before(p, d) for p in preds),
            pred_class1_before=any(recalled_before(p, d, class1) for p in preds),
            n_ancestors=len(anc), anc_recalled_before=any(recalled_before(a, d) for a in anc),
            n_anc_recalled_before=sum(recalled_before(a, d) for a in anc),
            gen_short=short.get(k, 0), gen_long=long_.get(k, 0),
            root_pma=any(a.startswith("P") for a in anc),
            depth_censored=any(frontier_leaf.get(a, False) for a in anc | {k}),  # ancestry reaches an unfetched node
        ))
    f = pd.DataFrame(rows)
    f.to_csv(ROOT / "data/results/lineage_features_20260925.csv", index=False)
    print(len(f), "clearances;", G.number_of_nodes(), "nodes;", G.number_of_edges(), "edges;", len(bad), "edges dropped (predicate not older)")
    print(nodes.root_type.value_counts().to_dict())


if __name__ == "__main__":
    main()
