"""Design-recall hazard ratio with the exposure restricted to predicate recall events the human readers confirmed.

Mirrors code/p12_reread_hazard.py: the fully adjusted model of code/p6_model.py (all first recalls, Normal prior, all
follow-up) is refitted with the design exposure limited to the events confirmed under each definition, with the
sampler's target acceptance at 0.99. A definition is fitted only when the readings it needs exist in
data/results/p14_human_partA_rows.csv (code/p14_human_reading_score.py). Confirmed = design or software at high or medium
confidence; the "_any" repeats count any confidence. The consensus is the events confirmed by at least two of the three
human readings. The dbk_first definition (the third reader's reading alone) is post hoc and carries that label. A
repeat whose event set equals one already fitted is not refitted and points to it. The first-reading exposure is rebuilt
first and must reproduce data/derived/p6_panel_verified.csv.

Usage: python code/p14_human_hazard.py
Output: data/results/p14_human_exposure_ta99.csv and data/results/p14_human_hazard_<definition>_ta99.json (existing fits are reused, not refitted)."""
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
I, OUT = ROOT / "data/derived", ROOT / "data/results"
DESIGN = ["design", "software"]
TA, TAG = 0.99, "_ta99"  # sampler target acceptance and the tag it gives the output names

ev = pd.concat([pd.read_csv(I / "p6_design_reason_sample.csv")[["res_event_number", "product_res_number"]],
                pd.read_csv(I / "p6_design_reason_classified_rest.csv")[["res_event_number", "product_res_number"]]])
G = pd.read_csv(OUT / "p14_human_partA_rows.csv").merge(ev, on="product_res_number", validate="1:1")
assert G.res_event_number.is_unique and len(G) == 110
ok = lambda cause, conf, anyc=False: G[cause].isin(DESIGN) & (True if anyc else G[conf].isin(["high", "medium"]))
has = lambda r: f"cause_{r}" in G
hum = lambda r, a=False: ok(f"cause_{r}", f"confidence_{r}", a)
first, second = ok("true_cause", "confidence"), ok("true_cause_2", "confidence_2")
DEFS = {}
for a, tag in ((False, ""), (True, "_any")):
    if has("GK"):
        DEFS["gk_first" + tag] = hum("GK", a)
    if has("NB"):
        DEFS["nb_first" + tag] = hum("NB", a)
    if has("GK") and has("NB"):
        DEFS["humans_both_first" + tag] = hum("GK", a) & hum("NB", a)
        DEFS["humans_either_first" + tag] = hum("GK", a) | hum("NB", a)
    if has("GK") and has("NB") and has("DBK"):  # consensus: at least two of the three human readings
        cons = (hum("GK", a).astype(int) + hum("NB", a).astype(int) + hum("DBK", a).astype(int)) >= 2
        DEFS["consensus" + tag] = cons
        DEFS["all_four" + tag] = cons & (ok("true_cause", "", True) & ok("true_cause_2", "", True) if a else first & second)
if has("DBK"):  # the third reader's reading alone: a post hoc fit
    DEFS["dbk_first"] = hum("DBK")
POST_HOC = {"dbk_first"}

P0 = pd.read_csv(I / "p6_panel.csv")
f = pd.read_csv(OUT / "clearance_features_20260925.csv", parse_dates=["decision_date"]).set_index("k_number")
rec = pd.read_csv(I / "recalls_by_k_20260925.csv", parse_dates=["event_date_initiated"])
E = pd.read_csv(I / "graph_edges.csv")
E = E[E.subject.isin(P0.k_number)]


def panel(confirmed):
    x = E.merge(rec[rec.res_event_number.isin(set(G.res_event_number[confirmed]))], left_on="number", right_on="k_number")
    x = x[x.event_date_initiated < x.subject.map(f.decision_date)]
    P = P0.copy()
    P["rec_before_design_verified"] = P.k_number.isin(set(x.subject))
    P["rec_before_other_v"] = P.rec_before_any.astype(bool) & ~P.rec_before_design_verified
    return P


V = pd.read_csv(I / "p6_panel_verified.csv", usecols=["rec_before_design_verified", "rec_before_other_v"])
chk = panel(first)
assert (chk.rec_before_design_verified.values == V.rec_before_design_verified.values).all() and \
    (chk.rec_before_other_v.values == V.rec_before_other_v.values).all(), "first-reading exposure not reproduced"

C = m6.covs("verified", "full")
rows, fitted = [], {}
for name, confirmed in DEFS.items():
    P = panel(confirmed)
    b = P.drop_duplicates("k_number")
    n_rec = int(P.y_any[P.rec_before_design_verified].sum())
    row = dict(definition=name, events=110, confirmed_events=int(confirmed.sum()), confirmed_pct=round(100 * confirmed.mean(), 1),
               design_exposed=int(b.rec_before_design.sum()), confirmed_exposed=int(b.rec_before_design_verified.sum()),
               first_recalls_in_confirmed_exposed=n_rec, too_few_events=n_rec < 10,
               label="post hoc" if name in POST_HOC else "prespecified")
    key = tuple(confirmed.values)
    out = OUT / f"p14_human_hazard_{name}{TAG}.json"
    if key in fitted:
        row["same_events_as"] = fitted[key]
        out = OUT / f"p14_human_hazard_{fitted[key]}{TAG}.json"
    fitted.setdefault(key, name)
    if out.exists():
        res = json.load(open(out))
    else:
        P = m6.prep(C, "verified", panel=P)
        P["y"] = P["y_any"]
        model, stats, names = m6.build(P, C, "normal")
        idata = nutpie.sample(nutpie.compile_pymc_model(model), draws=2000, tune=2000, chains=4, seed=20260928, progress_bar=False,
                              target_accept=TA)
        keep = [v for v in ["intercept", "b_cal", "sigma_cls", "sigma_company", "sigma_family", "age_eff", "beta"] if v in idata.posterior]
        hb = m3.posterior(idata).hr_binary.stack(s=("chain", "draw"))
        res = {"definition": name, "outcome": "y_any", "prior": "normal", "split": "full", "covariates": C, "n_rows": len(P),
               "clearances": int(P.k_number.nunique()), "events": int(P.y.sum()), "diagnostics": bayes.diagnostics(idata, var_names=keep),
               "sigma_family": [round(float(m3.posterior(idata).sigma_family.quantile(q)), 3) for q in (0.05, 0.5, 0.95)],
               "hazard_ratios": {c: {"hr_unit_median": round(float(hb.sel(cov=c).median()), 3),
                                     "hr_unit_90": [round(float(hb.sel(cov=c).quantile(q)), 3) for q in (0.05, 0.95)],
                                     "p_gt1": round(float((hb.sel(cov=c) > 1).mean()), 3)} for c in C}}
        json.dump(res, open(out, "w"), indent=1, default=str)
    for c, k in (("rec_before_design_verified", "design"), ("rec_before_other_v", "other"), ("rec_after_only", "after")):
        h = res["hazard_ratios"][c]
        row.update({f"hr_{k}": round(h["hr_unit_median"], 2), f"hr_{k}_lo": round(h["hr_unit_90"][0], 2), f"hr_{k}_hi": round(h["hr_unit_90"][1], 2)})
    d = res["diagnostics"]
    row.update(max_rhat=round(float(d["max_rhat"]), 3), min_ess_bulk=int(d["min_ess_bulk"]), divergences=int(d["divergences"]),
               diagnostics_pass=bool(d["pass"]), holds=bool(row["hr_design_lo"] > 1))
    rows.append(row)
    print(row, flush=True)
pd.DataFrame(rows).to_csv(OUT / f"p14_human_exposure{TAG}.csv", index=False)
