"""Phase 6: extend the numbers ledger with the robustness results. Output: data/results/p6_numbers_ledger.csv"""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
O = ROOT / "data/results"
rows = pd.read_csv(O / "p5_numbers_ledger.csv").to_dict("records")
def add(fid, value, src, field):
    rows.append(dict(fact_id=fid, value=value, source=str(Path(src).relative_to(ROOT)), field=field, note="phase 6"))
for p in sorted(O.glob("p6_*_full.json")) + sorted(O.glob("p6_*_train.json")):
    r = json.load(open(p)); n = p.stem
    add(f"{n}__events", r["events"], p, "events"); add(f"{n}__clearances", r["clearances"], p, "clearances")
    add(f"{n}__diag_pass", r["diagnostics"]["pass"], p, "diagnostics.pass")
    add(f"{n}__sigma_family", r["sigma_family"], p, "sigma_family [5,50,95]")
    for c, v in r["hazard_ratios"].items():
        add(f"{n}__{c}", f"{v['hr_unit_median']:.2f} ({v['hr_unit_90'][0]:.2f}-{v['hr_unit_90'][1]:.2f})", p, f"hazard_ratios.{c}")
    if "test" in r:
        for k in ("auc", "observed", "expected", "expected_90"):
            add(f"{n}__test_{k}", r["test"][k], p, f"test.{k}")
b = pd.read_csv(O / "p6_bootstrap.csv")
for _, r in b.iterrows():
    tag = {"FDA draft rule (design recall)": "fda", "Any prior predicate recall": "any"}.get(r.rule, "crude")
    add(f"boot_{tag}__{r.measure}", f"{r.point} ({r.lo95}-{r.hi95})", O / "p6_bootstrap.csv", f"{r.rule} / {r.measure}")
for _, r in pd.read_csv(O / "p6_evalues.csv").iterrows():
    add(f"evalue[{r.fit}/{r.exposure}]", f"{r.e_point} / {r.e_lower}", O / "p6_evalues.csv", "e_point / e_lower")
for k, v in json.load(open(O / "p6_spec_facts.json")).items():
    add(k, v, O / "p6_spec_facts.json", k)
for fn in ["p6_verified_summary.csv", "p6_verified_summary_high.csv"]:
    s = pd.read_csv(O / fn).iloc[0]
    for k, v in s.items():
        add(f"{fn[:-4]}__{k}", v, O / fn, k)
pn = pd.read_csv(ROOT / "data/derived/p6_panel.csv").drop_duplicates("k_number")
add("families", pn.family.nunique(), ROOT / "data/derived/p6_panel.csv", "unique family")
add("largest_family_pct", round(100 * pn.family.value_counts(normalize=True).iloc[0], 1), ROOT / "data/derived/p6_panel.csv", "largest family share")
add("gudid_listed", int((~pn.no_gudid.astype(bool)).sum()), ROOT / "data/derived/p6_panel.csv", "n with GUDID DIs")
add("gudid_listed_pct", round(100 * (~pn.no_gudid.astype(bool)).mean(), 1), ROOT / "data/derived/p6_panel.csv", "share with GUDID DIs")
add("n_di_median_listed", float(pn[~pn.no_gudid.astype(bool)].n_di.median()), ROOT / "data/derived/p6_panel.csv", "median DIs among listed")
add("pred_indeg_median_design", float(pn[pn.rec_before_design.astype(bool)].pred_indeg.median()), ROOT / "data/derived/p6_panel.csv", "median predicate citations, design-exposed")
add("pred_indeg_median_other", float(pn[~pn.rec_before_design.astype(bool)].pred_indeg.median()), ROOT / "data/derived/p6_panel.csv", "median predicate citations, not design-exposed")
add("strict_exposed", int(pn.rec_before_design_strict.sum()), ROOT / "data/derived/p6_panel.csv", "strict design exposed")
add("landmark_exposed", int(pn.lm_pred_recall_0_5.sum()), ROOT / "data/derived/p6_panel.csv", "landmark exposed")
pc = pd.read_csv((Path(__file__).resolve().parents[1] / "data/reference/product_codes.csv"))
rows.append(dict(fact_id="spine_implant_product_codes", value=int((~pc.product_code.isin(["OLO", "HAW"])).sum()), source="data/reference/product_codes.csv", field="rows excluding navigation codes OLO, HAW", note="phase 6"))
rows.append(dict(fact_id="navigation_product_codes", value=int(pc.product_code.isin(["OLO", "HAW"]).sum()), source="data/reference/product_codes.csv", field="OLO, HAW", note="phase 6"))
Pp = pd.read_csv(ROOT / "data/derived/p6_panel.csv"); dd = Pp.rec_before_design.astype(bool)
for lo, hi, tag in [(0, 2, "0_2"), (2, 5, "2_5"), (5, 99, "5p")]:
    m = (Pp.age >= lo) & (Pp.age < hi)
    add(f"design_events_age{tag}", int(Pp[m & dd].y_any.sum()), ROOT / "data/derived/p6_panel.csv", f"first recalls, design-exposed, age {lo}-{hi}")
L = pd.DataFrame(rows)
L.to_csv(O / "p6_numbers_ledger.csv", index=False)
print(len(L), "facts;", int((L.note == "phase 6").sum()), "new")
# Phase 8: lineage-alert simulation
p8 = ROOT / "data/results/p8_lineage_alert_summary.json"
if p8.exists():
    rows8 = []
    for key, r in json.load(open(p8)).items():
        for fld in ["alerts", "devices_flagged", "observed", "expected", "sir", "sir_lo95", "sir_hi95", "sir_boot95",
                    "share_of_all_separate_recalls_pct", "total_separate_recalls", "alerts_per_recall_found"]:
            rows8.append(dict(fact_id=f"alert[{key}]__{fld}", value=r[fld], source="data/results/p8_lineage_alert_summary.json", field=f"{key}.{fld}", note="phase 8"))
    L2 = pd.concat([pd.read_csv(O / "p6_numbers_ledger.csv"), pd.DataFrame(rows8)], ignore_index=True)
    L2.to_csv(O / "p6_numbers_ledger.csv", index=False)
    print(len(rows8), "phase 8 facts added")
