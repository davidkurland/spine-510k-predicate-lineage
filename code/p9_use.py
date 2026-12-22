"""Phase 9: surgeon uptake of the device's brand family from Open Payments to surgeons (shared
surgeon-network dataset, parent x family x year, 2013-2025). K numbers map to a brand family through their MAUDE family (shared
spine device dataset, MAUDE counts by 510(k) number) or through GUDID brand flags (shared UDI dataset). For each interval start s, prior calendar year:
  use_recipients_prev_yr  log1p surgeons paid in connection with the family
  use_usd_prev_yr         log1p dollars
  use_growth              change in log1p recipients over the prior two years
  use_mapped              the device maps to an Open Payments family (else NaN features)
Output: data/derived/p9_use.csv"""
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
H = (Path(__file__).resolve().parents[1] / "data/external")
op = pd.read_csv(H / "surgeon_networks/op_company_family_year_20260925.csv")
op["fam"] = op.family.str.upper()
op = op[~op.fam.isin(["GENERAL SPINE", "UNKNOWN", "(NO PRODUCT NAMED)"])]
g = op.groupby(["parent", "fam", "year"]).agg(usd=("usd", "sum"), rec=("n_recipients", "sum"))
mk = pd.read_csv(H / "device_intelligence/maude_k_year_counts_20260925.csv")
m1 = mk.groupby("k_number").agg(parent=("parent", "first"), fam=("family_mode", lambda s: s.mode().iat[0] if s.notna().any() else None))
attr = pd.read_csv(H / "udi_portfolio/k_attr_flags_20260925_v2.csv").drop_duplicates("k_number").set_index("k_number")
X = pd.read_csv(ROOT / "data/derived/p9_features.csv", usecols=["k_number", "start"], parse_dates=["start"])
keys = set(zip(g.index.get_level_values(0), g.index.get_level_values(1)))
def fam(k):
    if k in m1.index and m1.fam[k] and (m1.parent[k], str(m1.fam[k]).upper()) in keys: return (m1.parent[k], str(m1.fam[k]).upper())
    if k in attr.index and (attr.company[k], str(attr.family[k]).upper()) in keys: return (attr.company[k], str(attr.family[k]).upper())
    return None
fmap = {k: fam(k) for k in X.k_number.unique()}
def get(k, y, col):
    f = fmap[k]
    if f is None or y < 2014: return np.nan
    try: return g.loc[(f[0], f[1], y), col]
    except KeyError: return 0.0
yr = X.start.dt.year - 1
X["use_recipients_prev_yr"] = np.log1p([get(k, y, "rec") for k, y in zip(X.k_number, yr)])
X["use_usd_prev_yr"] = np.log1p([get(k, y, "usd") for k, y in zip(X.k_number, yr)])
X["use_growth"] = X.use_recipients_prev_yr - np.log1p([get(k, y - 1, "rec") for k, y in zip(X.k_number, yr)])
X["use_mapped"] = X.k_number.map(lambda k: float(fmap[k] is not None))
X.to_csv(ROOT / "data/derived/p9_use.csv", index=False)
print(X.describe().T.round(3).to_string()); print("mapped devices", sum(v is not None for v in fmap.values()))
