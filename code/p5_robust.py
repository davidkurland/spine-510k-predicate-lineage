"""Phase 5: crude robustness of the FDA-rule exposure (first recalls per 1,000 device-years).
Rows: all links; own-prior links excluded from the exposure; each of the six parents with most exposed clearances left out.
Output: data/results/p5_robust.csv"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P = pd.read_csv(ROOT / "data/derived/p5_panel.csv")
f = pd.read_csv(ROOT / "data/results/clearance_features_20260925.csv", parse_dates=["decision_date"]).set_index("k_number")
e = pd.read_csv(ROOT / "data/derived/graph_edges.csv")
r = pd.read_csv(ROOT / "data/derived/recalls_by_k_20260925.csv", parse_dates=["event_date_initiated"])
lab = r.root_cause.fillna("").str.contains("label", case=False)
des = r[r.root_cause.fillna("").str.contains("design", case=False) & ~lab].groupby("k_number").event_date_initiated.min()
x = e[e.role != "own_prior"].copy()
x["ok"] = x.number.map(des) < x.subject.map(f.decision_date)
xo = x[x.ok].subject.unique()
B = P.groupby("k_number").agg(y=("y_any", "sum"), yn=("y_nonjoint", "sum"), t=("exposure", "sum"), d=("rec_before_design", "first"),
                              co=("company", "first"), anyb=("rec_before_any", "first"), after=("rec_after_only", "first"))
B["never"] = ~B.anyb & ~B.after
B["d_xown"] = B.index.isin(xo)
rate = lambda s: round(1000 * s.y.sum() / s.t.sum(), 1)
rows = [dict(check="all links", exposed=int(B.d.sum()), rate_exposed=rate(B[B.d]), rate_never=rate(B[B.never])),
        dict(check="own-prior links excluded", exposed=int(B.d_xown.sum()), rate_exposed=rate(B[B.d_xown]), rate_never=rate(B[B.never]))]
for c in B[B.d].co.value_counts().head(6).index:
    s = B[B.co != c]
    rows.append(dict(check=f"leave out parent #{len(rows) - 1}", exposed=int(s.d.sum()), rate_exposed=rate(s[s.d]), rate_never=rate(s[s.never])))
out = pd.DataFrame(rows)
out.to_csv(ROOT / "data/results/p5_robust.csv", index=False)
print(out.to_string(index=False))
