"""Numbers ledger, Phase 11: the Phase 9 ledger (data/results/p9_numbers_ledger.csv) plus further numbers the manuscript
states: validation intervals, the summary counts behind extraction, the recall-reason shares, the
Figure 1B ancestry counts and the remediation-batch sensitivity. Output: data/results/p11_numbers_ledger.csv
Usage: python code/p11_facts.py"""
import json
from pathlib import Path
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
O = ROOT / "data/results"
L = pd.read_csv(O / "p9_numbers_ledger.csv")
rows = []


def wilson(k, n, level=0.95):
    z = norm.ppf(0.5 + level / 2); p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return centre - half, centre + half


def add(fid, value, source, field, note="phase 11"):
    rows.append({"fact_id": fid, "value": value, "source": str(Path(source).relative_to(ROOT)), "field": field, "note": note})


# validation: printed-number links after adjudication (273 agreed; 3 ours only, 5 reader only)
v = pd.read_csv(O / "p1_validation_adjudicated.csv")
for name, k, n in [("precision", 273, 276), ("recall", 273, 278)]:
    lo, hi = wilson(k, n)
    add(f"validation_{name}_ci", f"{100 * k / n:.1f} ({100 * lo:.1f}-{100 * hi:.1f})", O / "p1_validation_adjudicated.csv", f"{k}/{n}, Wilson 95%")

# summaries: extracted text, spine and out-of-set; spine summaries naming at least one predicate
e = pd.read_csv(ROOT / "data/derived/extract_stats.csv")
f = pd.read_csv(O / "clearance_features_20260925.csv")
uk, inset = set(e.k_number), set(f.k_number[f.has_pdf])
add("summaries_extracted", len(uk), ROOT / "data/derived/extract_stats.csv", "unique k_number")
add("summaries_extracted_spine", len(uk & inset), ROOT / "data/derived/extract_stats.csv", "k_number in spine set with summary")
add("summaries_extracted_out_of_set", len(uk - inset), ROOT / "data/derived/extract_stats.csv", "k_number outside spine set")
w = f[f.has_pdf]
add("summaries_with_predicate", int((w.n_pred > 0).sum()), O / "clearance_features_20260925.csv", "has_pdf & n_pred > 0")
add("summaries_with_predicate_pct", round(100 * (w.n_pred > 0).mean(), 1), O / "clearance_features_20260925.csv", "share of has_pdf")

# reasons for first recalls (262 recall records read)
rd = pd.read_csv(ROOT / "data/derived/p9_first_recall_reading.csv")
n = len(rd)
groups = {"design_software": ["design", "software"],
          "process": ["manufacturing", "labeling", "sterility_packaging", "supplier_component"]}
add("reason_records", n, ROOT / "data/derived/p9_first_recall_reading.csv", "rows")
for g, cats in groups.items():
    k = int(rd.true_cause.isin(cats).sum())
    add(f"reason_{g}_n", k, ROOT / "data/derived/p9_first_recall_reading.csv", f"true_cause in {cats}")
    add(f"reason_{g}_pct", round(100 * k / n, 1), ROOT / "data/derived/p9_first_recall_reading.csv", f"{k}/{n}")
k = int((rd.patient_impact == "surgical_hazard").sum())
add("reason_surgical_hazard_n", k, ROOT / "data/derived/p9_first_recall_reading.csv", "patient_impact == surgical_hazard")
add("reason_surgical_hazard_pct", round(100 * k / n, 1), ROOT / "data/derived/p9_first_recall_reading.csv", f"{k}/{n}")

# share of five-year recalls each screen missed at clearance (100 minus the share caught)
sc = pd.read_csv(O / "p9_screens.csv")
for rule, fid in [("FDA draft rule: predicate with a design recall", "fda_rule_missed_pct"),
                  ("Any predicate recall before clearance", "any_recall_rule_missed_pct")]:
    r = sc[(sc.outcome == "any recall") & (sc.rule == rule)].iloc[0]
    add(fid, round(100 - r.sensitivity_pct, 1), O / "p9_screens.csv", f"100 - sensitivity_pct ({rule})")

# Figure 1B: the ancestry drawn
fb = json.load(open(O / "p10_figure1b_facts.json"))
for key, val in fb.items():
    add(f"fig1b_{key}", val, O / "p10_figure1b_facts.json", key)

# MAUDE remediation-batch sensitivity (code/p11_maude_batch_sensitivity.py)
w = pd.read_csv(O / "p11_maude_batch_watch.csv")
for outcome, variant, fid in [("y_any", "batch", "watch20_nobatch_any_sens_pct"), ("y_clin_read", "batch", "watch20_nobatch_clin_sens_pct"),
                              ("y_any", "retro", "watch20_noretro_any_sens_pct"), ("y_clin_read", "retro", "watch20_noretro_clin_sens_pct")]:
    r = w[(w.outcome == outcome) & (w.variant == variant) & (w.rule == "Model top 20%: base + device complaints")].iloc[0]
    add(fid, r.sens_pct, O / "p11_maude_batch_watch.csv", f"sens_pct ({outcome}, {variant}, top 20%)")
c = pd.read_csv(O / "p11_maude_batch_counts.csv").set_index("variant")
add("maude_batch_reports_dropped", int(c.reports_dropped["batch"]), O / "p11_maude_batch_counts.csv", "reports_dropped (batch)")
add("maude_retro_reports_dropped", int(c.reports_dropped["retro"]), O / "p11_maude_batch_counts.csv", "reports_dropped (retro)")

out = pd.concat([L, pd.DataFrame(rows)], ignore_index=True)
out.to_csv(O / "p11_numbers_ledger.csv", index=False)
print(len(L), "+", len(rows), "facts ->", len(out)); print(pd.DataFrame(rows)[["fact_id", "value"]].to_string(index=False))
