"""Phase 9: a like-for-like clearance-level screen. Clearances decided 2016-2021 (MAUDE era, 5-year follow-up possible
through 2026-08) still unrecalled one year after clearance. Early-complaint flag: one or more (or three or more) MAUDE
reports on the K number received in the first 12 months after clearance (reports received more than 180 days after the
manufacturer's awareness are dropped). Outcome: first recall in years 1-5 after clearance. Compared on the same clearances with FDA's draft rule, the maker's recall record at clearance
(same flag rate) and their combinations. Family-resampled 95% intervals (1,000).
Usage: python code/p9_early.py [outcome]   (default y_any)
Output: data/results/p9_early_<outcome>.csv, e.g. data/results/p9_early_y_any.csv"""
import json
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
OUT = sys.argv[1] if len(sys.argv) > 1 else "y_any"
OC = pd.read_csv(ROOT / "data/derived/p9_outcomes.csv")
rng = np.random.default_rng(20260930)
F = pd.read_csv(ROOT / "data/derived/p9_features.csv", parse_dates=["start"])
F["y_out"] = OC[OUT].values
C = F[F.age == 0].drop_duplicates("k_number").set_index("k_number")
C = C[C.start.dt.year.between(2016, 2021)]
y1 = F[F.age == 0].set_index("k_number").y_any
C = C[y1.reindex(C.index).fillna(0).values == 0]  # unrecalled in year 1
C["y15"] = F[(F.age >= 1) & (F.age <= 4)].groupby("k_number").y_out.max().reindex(C.index).fillna(0).values
R = pd.DataFrame([json.loads(l) for l in open(ROOT / "data/raw/openfda/maude_spine_fields_20260930.jsonl")]).drop_duplicates("mdr_report_key")
R["dr"] = pd.to_datetime(R.date_received, format="%Y%m%d", errors="coerce")
R["dm"] = pd.to_datetime(R.date_manufacturer_received, format="%Y%m%d", errors="coerce")
R = R[~((R.dr - R.dm).dt.days > 180)]
R["k"] = R.pma_pmn_number.fillna("").str.upper().str.extract(r"(K\d{6})")[0]
R = R.dropna(subset=["k"])
R["dec"] = R.k.map(C.start)
R = R[R.dec.notna() & (R.dr >= R.dec) & (R.dr < R.dec + pd.DateOffset(years=1))]
n1 = R.groupby("k").size()
C["early_reports"] = n1.reindex(C.index).fillna(0).values
y = C.y15.values; n = len(C)
fam = C.family.values; uf = np.unique(fam); fi = {f: np.where(fam == f)[0] for f in uf}
boots = [np.concatenate([fi[f] for f in rng.choice(uf, len(uf), replace=True)]) for _ in range(1000)]
def top(score, k):
    s = score + np.random.default_rng(0).uniform(0, 1e-6, len(score)); return s >= np.sort(s)[-k]
fda = C.lin_rec_before_design.astype(bool).values
e1, e3 = C.early_reports.values >= 1, C.early_reports.values >= 3
maker_same_as_e1 = top(C.co_all_36m.values, int(e1.sum()))
rules = {"FDA draft rule (design-recalled predicate)": fda, ">=1 complaint report in first year": e1, ">=3 complaint reports in first year": e3,
         "Maker's 3-year recalls, same flag rate as >=1 complaint": maker_same_as_e1,
         "FDA rule or >=1 early complaint": fda | e1, "Maker's record (top 6.6%) or >=1 early complaint": top(C.co_all_36m.values, int(round(0.066 * n))) | e1}
rows = []
for name, fl in rules.items():
    def s(ix): return fl[ix][y[ix] == 1].mean(), y[ix][fl[ix]].mean() / max(1e-9, y[ix][~fl[ix]].mean())
    B = np.array([s(b) for b in boots]); sens, rr = s(np.arange(n))
    rows.append(dict(rule=name, clearances=n, recalls_y1_5=int(y.sum()), flagged=int(fl.sum()), flagged_pct=round(100 * fl.mean(), 1),
                     caught=int(y[fl].sum()), sens_pct=round(100 * sens, 1), sens_lo=round(100 * np.nanquantile(B[:, 0], 0.025), 1),
                     sens_hi=round(100 * np.nanquantile(B[:, 0], 0.975), 1), risk_flag_pct=round(100 * y[fl].mean(), 1),
                     risk_unflag_pct=round(100 * y[~fl].mean(), 1), rr=round(rr, 2), rr_lo=round(np.nanquantile(B[:, 1], 0.025), 2),
                     rr_hi=round(np.nanquantile(B[:, 1], 0.975), 2), per_extra=round(fl.sum() / max(1e-9, y[fl].sum() - fl.sum() * y[~fl].mean()), 1)))
out = pd.DataFrame(rows); out.to_csv(ROOT / f"data/results/p9_early_{OUT}.csv", index=False); print(out.to_string())
