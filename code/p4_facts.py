"""Phase 4: numbers ledger. Numbers quoted in the manuscript are collected here with their source file and field (the list
size, the summaries online and the adjudicated validation figures are entered as constants), so the text can be
checked against data/results/p4_numbers_ledger.csv (fact_id, value, source file, source field).
"""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
O = ROOT / "data/results"
rows = []


def add(fid, value, src, field, note=""):
    rows.append(dict(fact_id=fid, value=value, source=str(src.relative_to(ROOT)), field=field, note=note))


# cohort and extraction
add("spine_clearances_list", 4708, ROOT / "data/results/clearance_features_20260925.csv", "rows")
add("summaries_online", 4517, ROOT / "data/results/clearance_features_20260925.csv", "has_pdf sum")
cf = pd.read_csv(O / "clearance_features_20260925.csv")
add("lineage_set", int((cf.has_pdf & (cf.n_pred > 0)).sum()), O / "clearance_features_20260925.csv", "has_pdf & n_pred>0")
lk = pd.read_csv(ROOT / "data/derived/links_final.csv")
add("links_total", len(lk), ROOT / "data/derived/links_final.csv", "rows")
m1 = pd.read_csv(ROOT / "data/raw/pdf_manifest_tier1.csv"); m2 = pd.read_csv(ROOT / "data/raw/pdf_manifest_tier2.csv")
add("pdfs_tier1", int((m1.status == 200).sum()), ROOT / "data/raw/pdf_manifest_tier1.csv", "status==200")
add("pdfs_tier2", int((m2.status == 200).sum()), ROOT / "data/raw/pdf_manifest_tier2.csv", "status==200")
es = pd.read_csv(ROOT / "data/derived/extract_stats.csv").drop_duplicates("k_number", keep="last")
add("pdfs_extracted", len(es), ROOT / "data/derived/extract_stats.csv", "unique k")
add("pdfs_with_ocr", int((es.ocr_pages > 0).sum()), ROOT / "data/derived/extract_stats.csv", "ocr_pages>0")
add("validation_files", 100, O / "p1_validation_adjudicated.csv", "sample size")
add("validation_precision_pct", 98.9, O / "p1_validation_adjudicated.csv", "273/(273+3)")
add("validation_recall_pct", 98.2, O / "p1_validation_adjudicated.csv", "273/(273+5)")

# atlas
c = pd.read_csv(O / "p2_class_table.csv", index_col=0)
a = c.loc["All spine"]
for k in ["clearances", "n_pred_median", "multi_pred_pct", "split_proxy_pct", "gen_long_median", "gen_long_q1", "gen_long_q3",
          "root_pma_pct", "pred_recalled_before_2005on_pct", "pred_recalled_before_2005on_lo90",
          "pred_recalled_before_2005on_hi90", "anc_recalled_before_2005on_pct", "clinical_any_pct", "pred_age_newest_median",
          "pred_age_oldest_median", "depth_censored_pct"]:
    add(f"all_{k}", a[k], O / "p2_class_table.csv", f"All spine / {k}")
for cls in c.index.drop("All spine"):
    for k in ["clearances", "gen_long_median", "root_pma_pct", "pred_recalled_before_2005on_pct",
              "pred_recalled_before_2005on_lo90", "pred_recalled_before_2005on_hi90", "clinical_any_pct", "split_proxy_pct"]:
        add(f"{cls}_{k}", c.loc[cls, k], O / "p2_class_table.csv", f"{cls} / {k}")
x = pd.read_csv(O / "p2_cross_company_strict.csv").set_index("cls")
for cls in x.index:
    add(f"{cls}_cross_strict_pct", x.loc[cls, "cross_strict_pct"], O / "p2_cross_company_strict.csv", cls)
    add(f"{cls}_cross_any_pct", x.loc[cls, "cross_any_pct"], O / "p2_cross_company_strict.csv", cls)
add("all_cross_strict_lo90", x.loc["All spine", "lo90"], O / "p2_cross_company_strict.csv", "All spine lo90")
add("all_cross_strict_hi90", x.loc["All spine", "hi90"], O / "p2_cross_company_strict.csv", "All spine hi90")
y = pd.read_csv(O / "p2_year_trends.csv", index_col=0)
for yr in [2005, 2013, 2025]:
    for k in ["cross_company_any_pct", "gen_long_median", "pred_recalled_before_2005on_pct", "additive_any_pct"]:
        add(f"y{yr}_{k}", y.loc[yr, k], O / "p2_year_trends.csv", f"{yr} / {k}")
t = pd.read_csv(O / "p2_type_table.csv", index_col=0)
for ty in t.index:
    for k in ["clearances", "clinical_any_pct", "cross_company_any_pct", "pred_recalled_before_2005on_pct"]:
        add(f"{ty}_{k}", t.loc[ty, k], O / "p2_type_table.csv", f"{ty} / {k}")
hc = pd.read_csv(O / "p2_hub_concentration.csv").set_index("cls")
add("links_spine_graph", int(hc.loc["All spine", "links"]), O / "p2_hub_concentration.csv", "All spine links")
add("distinct_predicates", int(hc.loc["All spine", "distinct_predicates"]), O / "p2_hub_concentration.csv", "All spine")
add("top10_share_pct", hc.loc["All spine", "top10_share_pct"], O / "p2_hub_concentration.csv", "All spine")
s = pd.read_csv(O / "p2_sensitivity.csv").set_index("measure")
add("strict_gen_long_median", s.loc["median generations (longest path)", "strict"], O / "p2_sensitivity.csv", "strict")
add("strict_recalled_pct", s.loc["% citing a recalled predicate (2005 on)", "strict"], O / "p2_sensitivity.csv", "strict")

# hazard models
ck = json.load(open(O / "p3_checks.json"))
P = pd.read_csv(ROOT / "data/derived/p3_panel.csv")
add("hz_clearances", P.k_number.nunique(), ROOT / "data/derived/p3_panel.csv", "unique k")
add("hz_device_years", round(P.exposure.sum()), ROOT / "data/derived/p3_panel.csv", "sum exposure")
add("hz_first_recalls", int(P.y_any.sum()), ROOT / "data/derived/p3_panel.csv", "y_any")
add("hz_design_recalls", int(P.y_design.sum()), ROOT / "data/derived/p3_panel.csv", "y_design")
add("hz_label_recalls", int(P.y_label.sum()), ROOT / "data/derived/p3_panel.csv", "y_label")
add("hz_test_recalls", int(P[P.calyear >= 2020].y_any.sum()), ROOT / "data/derived/p3_panel.csv", "calyear>=2020")
g = P.groupby("pred_recalled_before").apply(lambda d: round(1000 * d.y_any.sum() / d.exposure.sum(), 1), include_groups=False)
add("crude_rate_recalled_pred", g[True], ROOT / "data/derived/p3_panel.csv", "per 1,000 device-years")
add("crude_rate_no_recalled_pred", g[False], ROOT / "data/derived/p3_panel.csv", "per 1,000 device-years")
h = pd.read_csv(O / "p3_hr_table.csv")
for fit in h.fit.unique():
    for cov in ["pred_recalled_before", "cross_strict", "special"]:
        r = h[(h.fit == fit) & (h.covariate == cov)]
        if len(r):
            r = r.iloc[0]
            add(f"{fit}__{cov}", f"{r.hr:.2f} ({r.lo90:.2f}-{r.hi90:.2f})", O / "p3_hr_table.csv", f"{fit} {cov}")
mt = pd.read_csv(O / "p3_model_table.csv").set_index("fit")
for fit in mt.index:
    if pd.notna(mt.loc[fit, "test_auc"]):
        add(f"{fit}__auc", mt.loc[fit, "test_auc"], O / "p3_model_table.csv", fit)
        add(f"{fit}__expected", mt.loc[fit, "test_expected"], O / "p3_model_table.csv", fit)
    if isinstance(mt.loc[fit, "rho"], str):
        add(f"{fit}__rho", mt.loc[fit, "rho"], O / "p3_model_table.csv", fit)
add("max_rhat_all_fits", mt.max_rhat.max(), O / "p3_model_table.csv", "max")
glm = json.load(open(O / "p3_baseline_glm.json"))
add("glm_base_auc", glm["base"]["test_auc"], O / "p3_baseline_glm.json", "base")
add("glm_lineage_auc", glm["lineage"]["test_auc"], O / "p3_baseline_glm.json", "lineage")
add("calendar_hr_5y", ck["hr_calendar_per_5y_train"], O / "p3_checks.json", "hr_calendar_per_5y_train")

# evidence debt
ed = json.load(open(O / "p4_edi_summary.json"))
add("edi_clearances_2016on", ed["clearances_2016on"], O / "p4_edi_summary.json", "clearances_2016on")
add("edi_median", ed["edi_median"], O / "p4_edi_summary.json", "edi_median")
add("debt_came_due_pct_2016on", ed["debt_came_due_pct_2016on"], O / "p4_edi_summary.json", "debt_came_due_pct_2016on")

L = pd.DataFrame(rows)
L.to_csv(O / "p4_numbers_ledger.csv", index=False)
print(len(L), "facts in ledger")
dd = pd.read_csv(O / "p4_debt_came_due_class.csv", index_col=0)
for cls in dd.index:
    rows.append(dict(fact_id=f"{cls}_debt_came_due_pct", value=dd.loc[cls, "pct"], source="data/results/p4_debt_came_due_class.csv", field=cls, note="all lineage clearances"))
pd.DataFrame(rows).to_csv(O / "p4_numbers_ledger.csv", index=False)
print(len(rows), "facts in ledger (with debt-came-due)")
# share of clearances whose oldest (and newest) predicate is older than 10 years
cf2 = cf[cf.has_pdf & (cf.n_pred > 0)]
for lab, sub in [("all", cf2), ("2016on", cf2[cf2.year >= 2016])]:
    s = sub.pred_age_oldest.dropna()
    rows.append(dict(fact_id=f"oldest_pred_over10y_pct_{lab}", value=round(100 * (s > 10).mean(), 1),
                     source="data/results/clearance_features_20260925.csv", field=f"pred_age_oldest>10, {lab}", note=""))
    s2 = sub.pred_age_newest.dropna()
    rows.append(dict(fact_id=f"newest_pred_over10y_pct_{lab}", value=round(100 * (s2 > 10).mean(), 1),
                     source="data/results/clearance_features_20260925.csv", field=f"pred_age_newest>10, {lab}", note=""))
pd.DataFrame(rows).to_csv(O / "p4_numbers_ledger.csv", index=False)
print(len(rows), "facts (with predicate age shares)")
