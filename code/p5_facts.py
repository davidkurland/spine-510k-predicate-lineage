"""Phase 5: numbers ledger, part 2. Starts from the Phase 4 ledger (data/results/p4_numbers_ledger.csv) and adds every Phase 5 number,
each with its source file and field. Output: data/results/p5_numbers_ledger.csv"""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
O = ROOT / "data/results"
rows = pd.read_csv(O / "p4_numbers_ledger.csv").to_dict("records")


def add(fid, value, src, field):
    rows.append(dict(fact_id=fid, value=value, source=str(Path(src).relative_to(ROOT)), field=field, note="phase 5"))


def fmt(v):
    return f"{v['hr_unit_median']:.2f} ({v['hr_unit_90'][0]:.2f}-{v['hr_unit_90'][1]:.2f})"


# hazard models
for fit in ["p5_y_any_normal_full", "p5_y_nonjoint_normal_full", "p5_y_design_normal_full", "p5_y_label_normal_full",
            "p5_y_any_default_full", "p5_y_nonjoint_default_full", "p5_y_any_normal_train_rule"]:
    p = O / f"{fit}.json"
    if not p.exists():
        print("missing", fit); continue
    r = json.load(open(p))
    add(f"{fit}__events", r["events"], p, "events")
    add(f"{fit}__diag_pass", r["diagnostics"]["pass"], p, "diagnostics.pass")
    for c, v in r["hazard_ratios"].items():
        add(f"{fit}__{c}", fmt(v), p, f"hazard_ratios.{c}")
        add(f"{fit}__{c}__p_gt1", v["p_gt1"], p, f"hazard_ratios.{c}.p_gt1")
    if "ratio_design_before_vs_after_only" in r:
        add(f"{fit}__ratio_design_vs_after", r["ratio_design_before_vs_after_only"], p, "ratio_design_before_vs_after_only")
    if "test" in r:
        for k in ("auc", "observed", "expected", "expected_90"):
            add(f"{fit}__test_{k}", r["test"][k], p, f"test.{k}")
# exposure-group counts
c = pd.read_csv(O / "p5_panel_counts.csv", index_col=0)
for g in c.index:
    for k in c.columns:
        add(f"grp[{g}]__{k}", c.loc[g, k], O / "p5_panel_counts.csv", f"{g} / {k}")
add("joint_first_recalls", int(c.joint.sum()), O / "p5_panel_counts.csv", "sum joint")
add("first_recalls", int(c.first_recalls.sum()), O / "p5_panel_counts.csv", "sum first_recalls")
add("hazard_clearances", int(c.clearances.sum()), O / "p5_panel_counts.csv", "sum clearances")
# screening rules
R = pd.read_csv(O / "p5_rules.csv")
for _, r in R.iterrows():
    tag = {"FDA draft rule: predicate with a design recall": "fda", "Any predicate recall before clearance": "any",
           "Predicate with a Class I recall": "class1"}[r.rule] + ("" if r.outcome == "any recall" else "_sep")
    for k in ["clearances", "flagged", "flag_pct", "risk_flagged_pct", "risk_flagged_95", "risk_unflagged_pct",
              "risk_unflagged_95", "risk_ratio", "recalls_total", "recalls_flagged", "sensitivity_pct", "flagged_per_extra_recall"]:
        add(f"rule_{tag}__{k}", r[k], O / "p5_rules.csv", f"{r.rule} / {r.outcome} / {k}")
# SCCS
S = pd.read_csv(O / "p5_sccs.csv")
for _, r in S[~S.term.str.startswith("age")].iterrows():
    tag = ("all" if r.outcome == "all recall events" else "sep") + "__" + r.term.split(" ")[0]
    add(f"sccs_{tag}", f"{r.irr:.2f} ({r.lo95:.2f}-{r.hi95:.2f})", O / "p5_sccs.csv", f"{r.outcome} / {r.term}")
    add(f"sccs_{tag}__events", int(r.events_in_window), O / "p5_sccs.csv", f"{r.outcome} / {r.term} / events")
sj = json.load(open(O / "p5_sccs_summary.json"))
add("sccs_cases", sj["cases"], O / "p5_sccs_summary.json", "cases")
add("sccs_cases_exposed", sj["cases_with_predicate_recall_window"], O / "p5_sccs_summary.json", "cases_with_predicate_recall_window")
add("sccs_events_all", sj["all recall events"]["events"], O / "p5_sccs_summary.json", "all recall events.events")
add("sccs_events_sep", sj["recall events not shared with a predicate"]["events"], O / "p5_sccs_summary.json", "not shared.events")
add("sccs_cases_sep", sj["recall events not shared with a predicate"]["cases"], O / "p5_sccs_summary.json", "not shared.cases")
# MAUDE
p = O / "p5_maude.json"
if p.exists():
    m = json.load(open(p))
    for k in ("rows", "devices", "devices_with_reports", "reports"):
        add(f"maude_{k}", m[k], p, k)
    add("maude_diag_pass", m["diagnostics"]["pass"], p, "diagnostics.pass")
    for cv, v in m["rate_ratios"].items():
        add(f"maude__{cv}", f"{v['rr']:.2f} ({v['rr_90'][0]:.2f}-{v['rr_90'][1]:.2f})", p, f"rate_ratios.{cv}")
# bounds
B = pd.read_csv(O / "p5_bounds.csv")
for _, r in B.iterrows():
    for k in ["median", "lo90", "hi90", "p97_5", "p_gt_1_25", "p_gt_1_5", "p_gt_2"]:
        add(f"bound[{r.fit}/{r.covariate}]__{k}", r[k], O / "p5_bounds.csv", f"{r.fit} / {r.covariate} / {k}")
# robustness (crude rates per 1,000 device-years)
rb = pd.read_csv(O / "p5_robust.csv")
for _, r in rb.iterrows():
    for k in ["exposed", "rate_exposed", "rate_never"]:
        add(f"robust[{r.check}]__{k}", r[k], O / "p5_robust.csv", f"{r.check} / {k}")
lo = rb[rb.check.str.startswith("leave out")]
add("robust_leaveout_exposed_range", f"{lo.rate_exposed.min()}-{lo.rate_exposed.max()}", O / "p5_robust.csv", "leave-out rate_exposed min-max")
add("robust_leaveout_never_range", f"{lo.rate_never.min()}-{lo.rate_never.max()}", O / "p5_robust.csv", "leave-out rate_never min-max")
# exposure group sizes and cohort
Pn = pd.read_csv(ROOT / "data/derived/p5_panel.csv")
add("hazard_device_years", round(Pn.exposure.sum()), ROOT / "data/derived/p5_panel.csv", "sum exposure")
Bn = Pn.drop_duplicates("k_number")
for c in ["rec_before_design", "rec_before_other", "rec_after_only"]:
    add(f"n_{c}", int(Bn[c].sum()), ROOT / "data/derived/p5_panel.csv", f"{c} sum")
    add(f"pct_{c}", round(100 * Bn[c].mean(), 1), ROOT / "data/derived/p5_panel.csv", f"{c} mean")
# cage figure
cf = json.load(open(O / "p5_cage_figure_facts.json"))
for k, v in cf.items():
    add(k, v, O / "p5_cage_figure_facts.json", k)
L = pd.DataFrame(rows)
L.to_csv(O / "p5_numbers_ledger.csv", index=False)
print(len(L), "facts;", int((L.note == "phase 5").sum()), "from Phase 5")
