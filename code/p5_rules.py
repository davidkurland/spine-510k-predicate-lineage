"""Phase 5: how would predicate-recall screening rules have performed on past spine clearances?

Cohort: Phase 5 panel clearances decided 2005-2021 (five full years of follow-up before 2026-08-24).
Outcome: any recall within five years of clearance (and the subset not shared with a predicate's recall event).
Rules, applied at the clearance date:
  fda_design   a direct predicate had a design-caused recall (FDA 2023 draft guidance best practice)
  any_before   a direct predicate had any recall
  class1       a direct predicate had a Class I recall (Kadakia et al. 2023)
Reports flag rate, five-year risk flagged vs not (Wilson 95% intervals), risk ratio, sensitivity (share of five-year
recalls the rule flagged), and clearances flagged per extra recall (1 / risk difference).
Output: data/results/p5_rules.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P = pd.read_csv(ROOT / "data/derived/p5_panel.csv")
f = pd.read_csv(ROOT / "data/results/clearance_features_20260925.csv", parse_dates=["decision_date"]).set_index("k_number")
rec = pd.read_csv(ROOT / "data/derived/recalls_by_k_20260925.csv", parse_dates=["event_date_initiated"])
edges = pd.read_csv(ROOT / "data/derived/graph_edges.csv")
preds = edges.groupby("subject").number.apply(set)

B = P.drop_duplicates("k_number").set_index("k_number")
B["date"] = f.decision_date.reindex(B.index)
B = B[B.date.dt.year <= 2021].copy()
ev = rec.groupby(["k_number", "res_event_number"]).event_date_initiated.min().reset_index()
by_k = {k: g for k, g in ev.groupby("k_number")}


def five_year(k, d):
    g = by_k.get(k)
    if g is None:
        return 0, 0
    g = g[(g.event_date_initiated >= d) & (g.event_date_initiated < d + pd.DateOffset(years=5))]
    if not len(g):
        return 0, 0
    pev = set().union(*[set(by_k[p].res_event_number) for p in preds.get(k, set()) if p in by_k]) if preds.get(k) else set()
    return 1, int(any(e not in pev for e in g.res_event_number))


B[["r5", "r5_nonjoint"]] = [five_year(k, d) for k, d in zip(B.index, B.date)]


def wilson(x, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = x / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


rows = []
for name, col in [("FDA draft rule: predicate with a design recall", "rec_before_design"),
                  ("Any predicate recall before clearance", "rec_before_any"),
                  ("Predicate with a Class I recall", "class1_before")]:
    for outc in ["r5", "r5_nonjoint"]:
        fl = B[col].astype(bool)
        a, b = B[fl], B[~fl]
        p1, p0 = a[outc].mean(), b[outc].mean()
        lo1, hi1 = wilson(a[outc].sum(), len(a))
        lo0, hi0 = wilson(b[outc].sum(), len(b))
        rows.append(dict(rule=name, outcome="any recall" if outc == "r5" else "recall not shared with a predicate",
                         clearances=len(B), flagged=int(fl.sum()), flag_pct=round(100 * fl.mean(), 1),
                         risk_flagged_pct=round(100 * p1, 1), risk_flagged_95=f"{100*lo1:.1f}-{100*hi1:.1f}",
                         risk_unflagged_pct=round(100 * p0, 1), risk_unflagged_95=f"{100*lo0:.1f}-{100*hi0:.1f}",
                         risk_ratio=round(p1 / p0, 2), recalls_total=int(B[outc].sum()), recalls_flagged=int(a[outc].sum()),
                         sensitivity_pct=round(100 * a[outc].sum() / B[outc].sum(), 1),
                         flagged_per_extra_recall=round(1 / (p1 - p0), 1) if p1 > p0 else None))
R = pd.DataFrame(rows)
R.to_csv(ROOT / "data/results/p5_rules.csv", index=False)
print(R.drop(columns=["risk_flagged_95", "risk_unflagged_95"]).to_string(index=False))
