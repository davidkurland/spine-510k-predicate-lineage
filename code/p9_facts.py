"""Phase 9: add the numbers that the manuscript and Supplement take from Phase 9 to the numbers ledger.
Output: data/results/p9_numbers_ledger.csv = the Phase 6 ledger (data/results/p6_numbers_ledger.csv, written by p6_facts.py) plus the Phase 9 rows."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
O = ROOT / "data/results"
L = pd.read_csv(O / "p6_numbers_ledger.csv")
rows = []
def add(fid, val, src, field, note=""):
    rows.append(dict(fact_id=fid, value=val, source=src, field=field, note=note))

S = pd.read_csv(O / "p9_screens.csv")
short = {"FDA draft rule: predicate with a design recall": "fda", "Any predicate recall before clearance": "any",
         "Predicate with a Class I recall": "class1", "Maker's recall record, same number flagged as the FDA rule": "maker",
         "FDA rule or maker's recall record": "fda_or_maker"}
for _, r in S.iterrows():
    o = "all" if r.outcome == "any recall" else "clin"
    k = f"screen_{short[r.rule]}_{o}"
    for c in ["flagged", "flag_pct", "risk_flagged_pct", "risk_flagged_95", "risk_unflagged_pct", "risk_unflagged_95", "risk_ratio",
              "rr_95_resampled", "recalls_total", "recalls_flagged", "sensitivity_pct", "sens_95_resampled", "flagged_per_extra_recall"]:
        add(f"{k}__{c}", r[c], "data/results/p9_screens.csv", f"{r.rule} / {r.outcome} / {c}")

for fn, tag in [("p9_rolling_y_any.csv", "any"), ("p9_rolling_y_any_mm.csv", "any"), ("p9_rolling_y_clin_read_mm.csv", "clin"),
                ("p9_rolling_y_clin_rule_mm.csv", "clinrule"), ("p9_rolling_y_nonjoint.csv", "sep"), ("p9_rolling_y_any_rank.csv", "anyrank")]:
    R = pd.read_csv(O / fn)
    for _, r in R.iterrows():
        k = f"roll_{tag}_{r.subset.replace(' ', '')}_{r.model}_{r.set}"
        add(k + "__auc", r.auc, f"data/results/{fn}", f"{r.subset} {r.model} {r.set} auc")
        add(k + "__events", r.events, f"data/results/{fn}", f"{r.subset} events")
        add(k + "__top10", round(100 * r.top10, 1), f"data/results/{fn}", "top-decile capture pct")
        if r.set != "base":
            add(k + "__dauc", f"{r.dauc:+.3f} ({r.dauc_lo:.3f} to {r.dauc_hi:.3f})", f"data/results/{fn}", "gain over base, 95% family-resampled")

for fn, tag in [("p9_watch_y_any.csv", "any"), ("p9_watch_y_clin_read.csv", "clin")]:
    W = pd.read_csv(O / fn)
    for _, r in W.iterrows():
        k = f"watch_{tag}_" + r.rule.replace(" ", "_").replace(">=", "ge").replace(",", "").replace("(", "").replace(")", "")[:60]
        for c in ["flagged_pct", "caught", "recalls", "sens_pct", "sens_lo", "sens_hi", "rr", "rr_lo", "rr_hi"]:
            add(f"{k}__{c}", r[c], f"data/results/{fn}", f"{r.rule} / {c}")

C = pd.read_csv(O / "p9_clearance.csv")
for _, r in C.iterrows():
    add(f"clear_{r.outcome}_{r.subset.split()[0]}_{r.model}_{r.set}__auc", r.auc, "data/results/p9_clearance.csv", f"{r.outcome} {r.subset} {r.model} {r.set}")
    if r.set != "base":
        add(f"clear_{r.outcome}_{r.subset.split()[0]}_{r.model}_{r.set}__dauc", f"{r.dauc:+.3f} ({r.dauc_lo:.3f} to {r.dauc_hi:.3f})", "data/results/p9_clearance.csv", "gain")

for o in ["y_any", "y_nonjoint"]:
    r = json.load(open(O / f"p6_p9_{o}_normal_full.json"))
    add(f"bayes_p9_{o}__clearances", r["clearances"], f"data/results/p6_p9_{o}_normal_full.json", "clearances 2015 on")
    add(f"bayes_p9_{o}__events", r["events"], f"data/results/p6_p9_{o}_normal_full.json", "events")
    for c, v in r["hazard_ratios"].items():
        add(f"bayes_p9_{o}__{c}", f"{v['hr_unit_median']:.2f} ({v['hr_unit_90'][0]:.2f}-{v['hr_unit_90'][1]:.2f})", f"data/results/p6_p9_{o}_normal_full.json", c)

rd = pd.read_csv(ROOT / "data/derived/p9_first_recall_reading.csv")
add("reading__records", len(rd), "data/derived/p9_first_recall_reading.csv", "recall records read")
for c, n in rd.patient_impact.value_counts().items():
    add(f"reading__impact_{c}", int(n), "data/derived/p9_first_recall_reading.csv", "patient_impact count")
for c, n in rd.true_cause.value_counts().items():
    add(f"reading__cause_{c}", int(n), "data/derived/p9_first_recall_reading.csv", "true_cause count")
oc = pd.read_csv(ROOT / "data/derived/p9_outcomes.csv", parse_dates=["start"])
for c in ["y_any", "y_clin_rule", "y_clin_read", "y_implant"]:
    add(f"outcome__{c}", int(oc[c].sum()), "data/derived/p9_outcomes.csv", c)
    add(f"outcome__{c}_2020_2025", int(oc[oc.start.dt.year.between(2020, 2025)][c].sum()), "data/derived/p9_outcomes.csv", c + " intervals starting 2020-2025")

# data assembly counts
mm = [json.loads(l) for l in open(ROOT / "data/raw/openfda/maude_spine_fields_20260930.jsonl")]
add("maude_pull__reports", len({m["mdr_report_key"] for m in mm}), "data/raw/openfda/maude_spine_fields_20260930.jsonl", "unique reports 2014-2026")
ce = pd.read_csv(ROOT / "data/derived/p9_compliance_events.csv")
ce = ce[ce.match_confidence.isin(["high", "medium"])]
add("compliance__sponsors_matched", ce.applicant.nunique(), "data/derived/p9_compliance_events.csv", "applicants with a device-program record, high/medium")
add("compliance__sponsors_total", len(pd.read_csv(ROOT / "data/derived/p9_firm_list.csv")), "data/derived/p9_firm_list.csv", "cohort sponsors")
for t in ["inspection", "citation", "warning_letter"]:
    add(f"compliance__{t}_rows", int((ce.event_type == t).sum()), "data/derived/p9_compliance_events.csv", t)

Pn = pd.read_csv(ROOT / "data/derived/p6_panel.csv")
rec = pd.read_csv(ROOT / "data/derived/recalls_by_k_20260925.csv", parse_dates=["event_date_initiated"])
fcl = pd.read_csv(O / "clearance_features_20260925.csv", parse_dates=["decision_date"]).set_index("k_number")
rr_ = rec[rec.k_number.isin(Pn.k_number)].copy(); rr_["dec"] = rr_.k_number.map(fcl.decision_date)
fe = rr_[rr_.event_date_initiated >= rr_.dec].sort_values("event_date_initiated").groupby("k_number").first()
fe = fe[fe.index.isin(Pn[Pn.y_any == 1].k_number)]
add("first_recalls__class2", int((fe.classification == "Class II").sum()), "data/derived/recalls_by_k_20260925.csv", "first recalls with Class II")
add("first_recalls__classified", int(fe.classification.notna().sum()), "data/derived/recalls_by_k_20260925.csv", "first recalls with a class")
BT = pd.read_csv(O / "p9_bootstrap.csv")
for _, r in BT.iterrows():
    add(f"boot9_{r.rule[:20].replace(' ', '_')}_{'all' if r.outcome == 'any recall' else 'clin'}__{r.measure}", f"{r.point} ({r.lo95}-{r.hi95})", "data/results/p9_bootstrap.csv", f"{r.rule} / {r.outcome} / {r.measure}")
P = pd.DataFrame(rows)
out = pd.concat([L, P], ignore_index=True)
out.to_csv(O / "p9_numbers_ledger.csv", index=False)
print("phase 9 facts", len(P), "total", len(out))
