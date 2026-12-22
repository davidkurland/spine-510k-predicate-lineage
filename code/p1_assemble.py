"""Phase 1: assemble one row per spine clearance (lineage covariates + evidence features).

Inputs: data/results/lineage_features_20260925.csv (p1_graph.py), data/derived/features_all.csv (p1_features.py),
k_attr_flags_20260925_v2.csv from the shared UDI portfolio dataset (family-level flags, high/moderate confidence only).
Combined material flags = summary text OR UDI family flag (the text flag is precise but misses line extensions).
Outputs: data/results/clearance_features_20260925.csv and data/results/lineage_features_plus_20260925.csv (lineage covariates plus
cross_company_strict).
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SH = (Path(__file__).resolve().parents[1] / "data/external")

lin = pd.read_csv(ROOT / "data/results/lineage_features_20260925.csv")
tx = pd.read_csv(ROOT / "data/derived/features_all.csv")
u = pd.read_csv(SH / "udi_portfolio/k_attr_flags_20260925_v2.csv", dtype=str)  # conflicts between UDI records resolved against the FDA summaries
u = u[u.confidence.isin(["high", "moderate"])]
uf = pd.DataFrame({c: u.assign(v=u[c].str.lower() == "true").groupby("k_number").v.max() for c in ["additive", "porous", "patient_specific"]})
uf.columns = [f"udi_{c}" for c in uf.columns]
df = lin.merge(tx, on="k_number", how="left").merge(uf, left_on="k_number", right_index=True, how="left")
df["additive_any"] = df.mat_additive.fillna(False).astype(bool) | df.udi_additive.fillna(False).astype(bool)
df["porous_any"] = df.mat_porous.fillna(False).astype(bool) | df.udi_porous.fillna(False).astype(bool)
df["patient_specific_any"] = df.mat_patient_specific.fillna(False).astype(bool) | df.udi_patient_specific.fillna(False).astype(bool)
df["clinical_any"] = df.clinical_data.isin(["some", "mixed"])
cs = ROOT / "data/results/p2_cross_company_strict_by_k.csv"  # conservative cross-company (p2_cross_strict.py), if built
if cs.exists():
    df = df.merge(pd.read_csv(cs), on="k_number", how="left")
df.to_csv(ROOT / "data/results/clearance_features_20260925.csv", index=False)
print(len(df), "clearances;", int(df.has_pdf.sum()), "with summary;", int((df.n_pred > 0).sum()), "with >=1 predicate")

cov = ROOT / "data/results/lineage_features_plus_20260925.csv"
df[list(pd.read_csv(ROOT / "data/results/lineage_features_20260925.csv", nrows=1).columns) +
   [c for c in ["cross_company_strict"] if c in df]].to_csv(cov, index=False)
