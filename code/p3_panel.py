"""Phase 3: person-year panel for the discrete-time recall hazard.

Cohort: spine clearances in the lineage set (online summary, >= 1 predicate) decided 2005-01-01 to 2025-08-24 (recall
records begin 2002, so predicate recall status before clearance is observable). Follow-up in yearly intervals from the
decision date to the first recall (any class) or 2026-08-24 (last recall date in the openFDA pull); the last interval
carries its exposure fraction. exposure = time at risk (to event or censoring; Poisson piecewise-exponential
likelihood); window = the interval's full length ignoring the event (used to score held-out predictions).

Baseline covariates: pred_recalled_before, n_pred, newest predicate age, conservative cross-company, split-predicate
proxy, PMA root, clinical data, additive, porous, Special 510(k). Time-varying: a direct predicate recalled after the
subject's clearance and before the interval starts (pred_recalled_since).
Outcomes: y_any (first recall of any class), y_label (first recall caused by labeling; negative control), y_design
(first recall caused by design, not labeling; where inherited design risk should show most).
Confounder: firm_experience = the applicant's spine clearances in the 5 years before this one.
Output: data/derived/p3_panel.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
H = (Path(__file__).resolve().parents[1] / "data/external/device_intelligence")
END = pd.Timestamp("2026-08-24")

f = pd.read_csv(ROOT / "data/results/clearance_features_20260925.csv", parse_dates=["decision_date"])
sp = pd.read_csv(H / "k510_classified_20260925_v2.csv", dtype=str).set_index("k_number")
cs = pd.read_csv(ROOT / "data/results/p2_cross_company_strict_by_k.csv").set_index("k_number").cross_company_strict
f = f[f.has_pdf & (f.n_pred > 0) & (f.decision_date >= "2005-01-01") & (f.decision_date < END - pd.DateOffset(years=1))].copy()
f["cross_strict"] = f.k_number.map(cs).fillna(False).astype(bool)
f["split_proxy"] = (f.n_pred >= 2) & (f.n_pred_codes >= 2) & f.other_code.fillna(False).astype(bool)
f["special"] = f.k_number.map(sp.clearance_type).eq("Special")
f["company"] = f.parent.fillna("unknown")
allsp = pd.read_csv(H / "k510_classified_20260925_v2.csv", parse_dates=["decision_date"])
norm = lambda a: " ".join(sorted(w for w in str(a).lower().replace(",", " ").replace(".", " ").split()
                              if w not in {"inc", "llc", "ltd", "corp", "corporation", "co", "the", "usa"}))
allsp["app"] = allsp.applicant.map(norm)
f["app"] = f.k_number.map(allsp.set_index("k_number").app)
f["firm_experience"] = [((allsp.app == a) & (allsp.decision_date < d) & (allsp.decision_date >= d - pd.DateOffset(years=5))).sum()
                        for a, d in zip(f.app, f.decision_date)]

rec = pd.read_csv(ROOT / "data/derived/recalls_by_k_20260925.csv", parse_dates=["event_date_initiated"])
rec["label"] = rec.root_cause.fillna("").str.contains("label", case=False)
rec["design"] = rec.root_cause.fillna("").str.contains("design", case=False) & ~rec.label
first_any = rec.groupby("k_number").event_date_initiated.apply(sorted)
first_lab = rec[rec.label].groupby("k_number").event_date_initiated.apply(sorted)
first_des = rec[rec.design].groupby("k_number").event_date_initiated.apply(sorted)
first_all = rec.groupby("k_number").event_date_initiated.min()

links = pd.read_csv(ROOT / "data/derived/graph_edges.csv")
preds = links.groupby("subject").number.apply(list)


def first_after(table, k, d):
    if k not in table.index:
        return pd.NaT
    later = [x for x in table[k] if x >= d]
    return later[0] if later else pd.NaT


rows = []
for r in f.itertuples():
    d = r.decision_date
    t_any, t_lab = first_after(first_any, r.k_number, d), first_after(first_lab, r.k_number, d)
    t_des = first_after(first_des, r.k_number, d)
    stop = min(t_any, END) if pd.notna(t_any) else END
    p_rec = [first_all[p] for p in preds.get(r.k_number, []) if p in first_all.index]
    j = 0
    while True:
        a, b = d + pd.DateOffset(years=j), d + pd.DateOffset(years=j + 1)
        if a >= stop:
            break
        e = min(b, stop)
        rows.append(dict(k_number=r.k_number, age=j, start=a, calyear=a.year, exposure=(e - a).days / 365.25,
                         window=(min(b, END) - a).days / 365.25,  # full interval ignoring the event (for scoring)
                         y_any=int(pd.notna(t_any) and a <= t_any < b),
                         y_label=int(pd.notna(t_lab) and a <= t_lab < b and not (pd.notna(t_any) and t_any < t_lab)),
                         y_design=int(pd.notna(t_des) and a <= t_des < b and not (pd.notna(t_any) and t_any < t_des)),
                         pred_recalled_since=any(d <= x < a for x in p_rec)))
        j += 1
P = pd.DataFrame(rows)
base = ["k_number", "cls", "company", "year", "pred_recalled_before", "n_pred", "pred_age_newest", "cross_strict",
        "split_proxy", "root_pma", "clinical_any", "additive_any", "porous_any", "special", "firm_experience"]
P = P.merge(f[base], on="k_number")
P.to_csv(ROOT / "data/derived/p3_panel.csv", index=False)
print(len(f), "clearances;", len(P), "person-years;", int(P.y_any.sum()), "first recalls;", int(P.y_label.sum()),
      "labeling-only first recalls;", round(P.exposure.sum()), "years at risk")
print("train (<2020):", int(P[P.calyear < 2020].y_any.sum()), "events; test (>=2020):", int(P[P.calyear >= 2020].y_any.sum()))
print(P.groupby("pred_recalled_before").apply(lambda g: round(1000 * g.y_any.sum() / g.exposure.sum(), 1), include_groups=False).rename("recalls per 1,000 device-years").to_string())
