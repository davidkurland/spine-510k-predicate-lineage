"""Confirmed-design exposure under the blind second reading of the predicate recall reasons, and its hazard ratio.

code/p6_verified.py restricts the design-recall exposure to predicate recall events that the first reading called a
design or software fault at high or medium confidence. This script applies the same rule with the blind second reading
(data/derived/p12_reread_design.csv, from code/p12_reread_agreement.py) under two definitions
  second   events confirmed by the second reading
  both     events confirmed by both readings
and refits the fully adjusted model of code/p6_model.py (all first recalls, Normal prior, all follow-up). A clearance
whose prior design-coded predicate recalls are all unconfirmed moves to the other-prior-recall group. The first-reading
definition is rebuilt first and must reproduce data/derived/p6_panel_verified.csv.

Usage: python code/p12_reread_hazard.py
Output: data/results/p12_reread_exposure.csv (events and clearances under each definition) and
data/results/p12_reread_hazard_<definition>.json (same layout as data/results/p6_verified_y_any_normal_full.json)."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
import p6_model as m6
import p3_model as m3
import nutpie
from spineintel import bayes

ROOT = Path(__file__).resolve().parents[1]
argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
I = ROOT / "data/derived"
DESIGN = ["design", "software"]

ev = pd.concat([pd.read_csv(I / "p6_design_reason_sample.csv")[["res_event_number", "product_res_number"]],
                pd.read_csv(I / "p6_design_reason_classified_rest.csv")[["res_event_number", "product_res_number"]]])
G = pd.read_csv(I / "p12_reread_design.csv").merge(ev, on="product_res_number", validate="1:1")
assert G.res_event_number.is_unique and len(G) == 110
first = G.true_cause.isin(DESIGN) & G.confidence.isin(["high", "medium"])
second = G.true_cause_2.isin(DESIGN) & G.confidence_2.isin(["high", "medium"])
DEFS = {"first": first, "second": second, "both": first & second}

P0 = pd.read_csv(I / "p6_panel.csv")
f = pd.read_csv(ROOT / "data/results/clearance_features_20260925.csv", parse_dates=["decision_date"]).set_index("k_number")
rec = pd.read_csv(I / "recalls_by_k_20260925.csv", parse_dates=["event_date_initiated"])
E = pd.read_csv(I / "graph_edges.csv")
E = E[E.subject.isin(P0.k_number)]


def panel(confirmed):
    """The hazard table with the design exposure restricted to the confirmed events."""
    x = E.merge(rec[rec.res_event_number.isin(set(G.res_event_number[confirmed]))], left_on="number", right_on="k_number")
    x = x[x.event_date_initiated < x.subject.map(f.decision_date)]
    P = P0.copy()
    P["rec_before_design_verified"] = P.k_number.isin(set(x.subject))
    P["rec_before_other_v"] = P.rec_before_any.astype(bool) & ~P.rec_before_design_verified
    return P


V = pd.read_csv(I / "p6_panel_verified.csv", usecols=["rec_before_design_verified", "rec_before_other_v"])
chk = panel(DEFS["first"])
assert (chk.rec_before_design_verified.values == V.rec_before_design_verified.values).all() and \
    (chk.rec_before_other_v.values == V.rec_before_other_v.values).all(), "first-reading exposure not reproduced"

C = m6.covs("verified", "full")
rows = []
for name, confirmed in DEFS.items():
    P = panel(confirmed)
    b = P.drop_duplicates("k_number")
    row = dict(definition=name, events=110, confirmed_events=int(confirmed.sum()), confirmed_pct=round(100 * confirmed.mean(), 1),
               design_exposed=int(b.rec_before_design.sum()), confirmed_exposed=int(b.rec_before_design_verified.sum()),
               first_recalls_in_confirmed_exposed=int(P.y_any[P.rec_before_design_verified].sum()))
    if name == "first":
        res = json.load(open(ROOT / "data/results/p6_verified_y_any_normal_full.json"))
    else:
        P = m6.prep(C, "verified", panel=P)
        P["y"] = P["y_any"]
        model, stats, names = m6.build(P, C, "normal")
        idata = nutpie.sample(nutpie.compile_pymc_model(model), draws=2000, tune=2000, chains=4, seed=20260928, progress_bar=False,
                              target_accept=0.95)
        keep = [v for v in ["intercept", "b_cal", "sigma_cls", "sigma_company", "sigma_family", "age_eff", "beta"] if v in idata.posterior]
        hb = m3.posterior(idata).hr_binary.stack(s=("chain", "draw"))
        res = {"definition": name, "outcome": "y_any", "prior": "normal", "split": "full", "covariates": C, "n_rows": len(P),
               "clearances": int(P.k_number.nunique()), "events": int(P.y.sum()), "diagnostics": bayes.diagnostics(idata, var_names=keep),
               "sigma_family": [round(float(m3.posterior(idata).sigma_family.quantile(q)), 3) for q in (0.05, 0.5, 0.95)],
               "hazard_ratios": {c: {"hr_unit_median": round(float(hb.sel(cov=c).median()), 3),
                                     "hr_unit_90": [round(float(hb.sel(cov=c).quantile(q)), 3) for q in (0.05, 0.95)],
                                     "p_gt1": round(float((hb.sel(cov=c) > 1).mean()), 3)} for c in C}}
        json.dump(res, open(ROOT / f"data/results/p12_reread_hazard_{name}.json", "w"), indent=1, default=str)
    for c, k in (("rec_before_design_verified", "design"), ("rec_before_other_v", "other"), ("rec_after_only", "after")):
        h = res["hazard_ratios"][c]
        row.update({f"hr_{k}": round(h["hr_unit_median"], 2), f"hr_{k}_lo": round(h["hr_unit_90"][0], 2), f"hr_{k}_hi": round(h["hr_unit_90"][1], 2)})
    d = res["diagnostics"]
    row.update(max_rhat=round(float(d["max_rhat"]), 3), min_ess_bulk=int(d["min_ess_bulk"]), divergences=int(d["divergences"]))
    rows.append(row)
    print(row, flush=True)
pd.DataFrame(rows).to_csv(ROOT / "data/results/p12_reread_exposure.csv", index=False)
