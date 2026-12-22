# Does a Recalled Predicate Predict Recall?

Predicate lineage, recall hazard and recall prediction for spine implant 510(k) clearances, 1990-2026: analysis code
and derived data.

This repository accompanies the manuscript *Does a Recalled Predicate Predict Recall? A Lineage Atlas and Recall Hazard Analysis of 4,708 Spine Implant 510(k) Clearances* (Karayi, Beller, Kurland). Each tagged release is archived on Zenodo with its own
DOI. Contact: David B. Kurland, dkurland@brownhealth.org.

All inputs are public US Food and Drug Administration records: 510(k) decisions and summaries (accessdata.fda.gov),
openFDA device recall, enforcement, PMA, GUDID (UDI) and MAUDE endpoints, and FDA inspection, Form 483 and
warning-letter listings; surgeon uptake comes from CMS Open Payments. Raw downloads (about 1.7 GB of summary PDFs and
JSON) are not stored here; `code/p1_download.py`, `code/p1_recalls.py`, `code/p6_udi_counts.py` and
`code/p9_maude_pull.py` fetch them again. The openFDA 510(k) bulk file that `code/p1_k510_reference.py` reads
(`data/raw/openfda/device-510k-0001-of-0001_20260923.json.zip`) comes from https://open.fda.gov/data/downloads/, and a
second pass of `code/p1_download.py` (`tier2 <list.csv>`) fetched the summaries of cited predicates outside the spine
product codes, listed by K number.

## Data

`data/derived/`: tables built from the FDA records.

| File | Rows x columns | Content |
|---|---|---|
| `data/derived/links_final.csv` | 17,034 x 4 | every predicate citation extracted from the 510(k) summaries (17,034 links), with role and source |
| `data/derived/graph_edges.csv` | 16,617 x 6 | the predicate links used for the lineage graph and models |
| `data/derived/graph_nodes.csv` | 6,510 x 11 | every clearance in the lineage graph, with applicant, corporate parent and root type |
| `data/derived/recalls_by_k_20260925.csv` | 48,296 x 8 | openFDA recall events joined to 510(k) numbers |
| `data/derived/p6_panel.csv` | 39,711 x 44 | device-year panel for the recall hazard models, with every exposure and covariate |
| `data/derived/udi_di_by_k_20260928.csv` | 2,604 x 2 | GUDID device identifiers per 510(k) number (openFDA, September 2026) |
| `data/derived/validation_sample_20260925.csv` | 100 x 7 | the 100 summaries sampled for the independent validation reading |
| `data/derived/extract_stats.csv` | 6,102 x 6 | pages, pages read by OCR and characters extracted from each downloaded 510(k) summary |
| `data/derived/p6_design_reason_sample.csv` | 82 x 7 | predicate design-recall events read for the recall-reason check (first set) |
| `data/derived/p6_design_reason_classified.csv` | 82 x 6 | reading of those events (first set) |
| `data/derived/p6_design_reason_sample_rest.csv` | 28 x 7 | predicate design-recall events read for the recall-reason check (second set) |
| `data/derived/p6_design_reason_classified_rest.csv` | 28 x 7 | reading of those events (second set) |
| `data/derived/p9_features.csv` | 39,711 x 136 | device-year prediction features (time-respecting), all information families |
| `data/derived/p9_feature_dictionary.csv` | 123 x 2 | information family of each feature built by p9_features.py |
| `data/derived/p9_outcomes.csv` | 39,711 x 6 | device-year outcomes: any first recall, clinically relevant recall (rule and reading), implant recall |
| `data/derived/p9_maude_monthly.csv` | 39,711 x 18 | device-year MAUDE complaint features from monthly report counts |
| `data/derived/p11_maude_loader_flags.csv` | 112,910 x 3 | report-level MAUDE filing flags for the remediation-batch sensitivity analysis |
| `data/derived/p9_now.csv` | 39,711 x 9 | device-year recall-history features without the public posting lag |
| `data/derived/p9_compliance.csv` | 39,711 x 14 | device-year FDA inspection, Form 483 and warning-letter features of the sponsor |
| `data/derived/p9_use.csv` | 39,711 x 6 | device-year surgeon-uptake features of the brand family (Open Payments) |
| `data/derived/p9_firm_list.csv` | 623 x 3 | 510(k) applicants with corporate parent and number of clearances |
| `data/derived/p9_first_recalls_for_reading.csv` | 262 x 7 | the 262 first-recall records read for clinical relevance (FDA recall text) |
| `data/derived/p9_first_recall_reading.csv` | 262 x 9 | reading of those records: cause, patient impact and agreement with FDA's root cause |
| `data/derived/p12_reread_design.csv` | 110 x 7 | the 110 predicate design-recall events with the first reading and the blind second reading |
| `data/derived/p12_reread_first.csv` | 262 x 8 | the 262 first-recall records with the first reading and the blind second reading |
| `data/derived/human_reading/part_b_sample.csv` | 40 x 2 | the 40 validation summaries read by two of the authors (K number and FDA summary URL) |

`data/derived/validation_output/reading_NN.json`: the independent reading of the 100 validation summaries (10 files),
which `code/p1_validate.py` scores the extraction against.

`data/derived/p12_reread/<set>_outN.csv`: the blind second reading of the recall reasons (2 files for the 110
design-recall events, 4 for the 262 first recalls), which `code/p12_reread_agreement.py` joins to the first reading.

`data/derived/human_reading/reading_<initials>.xlsx`: the reading by three of the authors (GK, NB and DBK), one
workbook per reader. Sheet `Part A recalls` holds the cause and confidence the reader gave to each of the 110
design-coded predicate recalls, by FDA recall number; sheet `Part B summaries` (GK and NB) holds the predicate numbers
the reader wrote for each of 40 validation summaries. `code/p14_human_reading_score.py` scores them.

`data/external/`: inputs from a shared spine device dataset built from the same public sources.

| File | Rows x columns | Content |
|---|---|---|
| `data/external/device_intelligence/k510_classified_20260925.csv` | 4,696 x 18 | spine 510(k) decisions with corporate parent and device themes (initial list, used for the summary inventory) |
| `data/external/device_intelligence/k510_classified_20260925_v2.csv` | 4,708 x 18 | the same list as finalised for the analysis (4,708 decisions) |
| `data/external/device_intelligence/maude_k_year_counts_20260925.csv` | 4,844 x 15 | MAUDE reports by 510(k) number and year |
| `data/external/device_intelligence/maude_family_year_counts_20260925.csv` | 6,309 x 14 | MAUDE reports by brand family and year |
| `data/external/trial_pipeline/pma_spine_20260925.csv` | 54 x 12 | spine PMA approvals (roots of the lineage graph) |
| `data/external/udi_portfolio/k_attr_flags_20260925_v2.csv` | 869 x 16 | design attributes per 510(k) from GUDID brand research |
| `data/external/surgeon_networks/op_company_family_year_20260925.csv` | 6,736 x 7 | Open Payments to surgeons by brand family and year |

`data/reference/product_codes.csv`: the 22 spine implant and 2 navigation product codes.

`data/results/`: every model summary (JSON) and table (CSV) behind the manuscript, named after the script that
writes it.

| Files | Content |
|---|---|
| `clearance_features_20260925.csv, lineage_features_plus_20260925.csv` | per-clearance lineage, predicate and summary-text features (4,708 clearances) |
| `p1_*` | validation of the predicate extraction against the independent reading |
| `p2_*` | the lineage atlas: tables by device class, type and year, hub concentration, sensitivity to inferred links |
| `p3_*` | recall hazard models: summaries of every fit (JSON), hazard ratio tables, calibration and predictive checks |
| `p4_*` | class-level tables of predicates recalled after clearance |
| `p5_*` | recall timing exposures, the FDA screening rule, self-controlled case series, MAUDE model and bounds |
| `p6_*` | robustness: adjusted and family-effect fits, landmark and age split, verified design recalls, clustered bootstrap, specification curve, E-values |
| `p8_*` | simulation of review triggered along the lineage |
| `p9_*` | prediction: rolling held-out AUC by information family, at-clearance test, screening rules, watch-list performance, feature screen and importances |
| `p10_*` | rows of the table of screens at clearance and watch lists after clearance |
| `p11_*` | watch lists and AUC gain after removing FDA-requested and remediation batches from the complaint reports (lists with one cut pooled over the test years) |
| `p12_*` | clearances at each step from the list to each analysis set, device-years by test year, the cohort by recall history of the predicate, records linked to clearances by source, the yearly watch lists, and the blind second reading of the recall reasons (`p12_reread_*`: agreement with the first reading, and the design-recall exposure and hazard ratio under each reading) |
| `p14_*` | the reading by three of the authors: agreement of each reader with the two model readings and with the other readers, cause tables and the cause and confidence each reader gave to each event (`p14_human_partA_*`), the predicate numbers two readers wrote for 40 validation summaries against the extraction (`p14_human_partB_*`), and the design-recall exposure and hazard ratio under each definition of a confirmed event (`p14_human_exposure_ta99.csv`, `p14_human_hazard_<definition>_ta99.json`), with the first GK fit at the sampler's target acceptance of 0.95 (`p14_human_hazard_gk_first.json`) |
| `p15_panel_flag_check.json` | the model limited to recalls whose text confirms design, refitted with the porous and additive-manufacturing flags of the stored feature table (post hoc) |
| `numbers_ledger.csv` | every number in the manuscript and Supplement with its source file and field |

`supplement/`: the Supplementary Tables as CSV (`SupplementaryTableNN_*.csv`; a table printed in two parts has its
second part in `*_part2.csv`) and Supplementary Figs. as PNG (`SupplementaryFigN_*.png`), numbered as in the
Supplementary Material.

Not included: posterior draws (NetCDF, about 1.7 GB; each fit reruns from `data/derived/p6_panel.csv` and the
`data/derived/p9_*` tables), held-out prediction arrays (rerun with `code/p9_rolling.py` and
`code/p11_maude_batch_sensitivity.py`), the extracted summary text,
per-device text scores and screening flags (rerun with `code/p9_text.py`, `code/p9_clearance.py` and
`code/p9_screens.py`), and the FDA inspection and warning-letter records matched to named firms, which
`code/p9_compliance.py`, `code/p9_facts.py` and `code/p12_flow.py` read; the device-year features built from those
records are in
`data/derived/p9_compliance.csv`, and every result is in `data/results/`. Device- and company-level tables
(the most-cited predicates, cross-company flows, per-device evidence-debt scores) come from scripts that are not
included; they are not part of the published results.

## Code

`code/` holds the pipeline and the shared helper modules it imports (`code/spineintel/`: openFDA client, Bayesian
utilities, company attribution). `code/README.md` gives the run order; `code/environment.yml` the pinned environment.

Some steps used a language model: reading the 634 summaries that printed no predicate number (`p1_agent_inputs.py`,
`p1_merge.py`), the independent reading of the 100 validation summaries (`data/derived/validation_output/`, scored by
`p1_validate.py`; disagreements adjudicated in `data/results/p1_validation_adjudicated.csv`), reading the reason for
recall of the 110 predicate design-recall events (`p6_design_sample.py`, `p6_verified.py`) and of the 262 first recalls
(`data/derived/p9_first_recall_reading.csv`, used by `p9_outcomes.py`), a second reading of both sets by a reader given
the recall text without FDA's root-cause code (`p12_reread_inputs.py`; readings in `data/derived/p12_reread/`, scored by
`p12_reread_agreement.py` and carried into the hazard model by `p12_reread_hazard.py`), and matching FDA inspection and
warning-letter records to 510(k) sponsors (used by `p9_compliance.py`). The readings are included, so the steps that use
them run without model access, and `code/reader_instructions/` holds the written instructions given to the readers.

Three of the authors (GK, NB and DBK) read the recall text of the 110 design-coded predicate recalls without FDA's
root-cause code or the model readings, and two of them (GK and NB) also read 40 validation summaries
(`data/derived/human_reading/`, scored by `p14_human_reading_score.py`). Events confirmed by two or more readers form
the human consensus, and `p14_human_hazard.py` refits the hazard model for each definition of a confirmed event. The fit
on the reading by the third reader alone (`dbk_first`) was post hoc.

## Citing

Cite the archived release, not the repository URL. The DOI appears on the Zenodo record created for each release; see
`CITATION.cff`.

## Licence

Code in `code/` is MIT licensed (`LICENSE`). Data in `data/` and `supplement/` are CC BY 4.0 (`LICENSE-data`). The
underlying FDA and CMS records are US government works in the public domain.
