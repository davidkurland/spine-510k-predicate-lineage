# Pipeline

Python 3.12; create the environment from `environment.yml`. Run each script from the repository root
(`python code/<script>.py`); scripts read and write paths relative to the repository root, and `spineintel` imports
from `code/spineintel/`.

Inputs and outputs:
- `data/raw/` holds the downloads the first steps fetch from FDA (created on first run, not stored in the repository);
- `data/derived/` holds tables built from them. The model panels, feature tables and readings are stored; working
  files that one step writes for the next are not (list below);
- `data/external/` and `data/reference/` hold the shared inputs;
- `data/results/` receives every model summary, table and figure.

Run order: phases in the order of the table and scripts in the order listed. Two steps wait for a later phase:
`p6_facts.py` runs after Phase 8, and the last two `p6_model.py` fits run after the Phase 9 feature tables exist (notes
below the table).

| Phase | Scripts | What they do |
|---|---|---|
| 0 | p0_inventory_pdfs, p0_sample20, p0_extract_test | inventory of 510(k) summaries, extraction test and 20-summary sample |
| 1 | p1_k510_reference, p1_download, p1_extract, p1_parse, p1_agent_inputs, p1_merge, p1_resolve_names, p1_merge (again, with the resolved names), p1_features, p1_graph, p1_recalls, p1_validate, p1_assemble | clearance list, summary download, text extraction and OCR, predicate parsing, model-assisted reading of summaries with no printed number, name resolution, lineage graph, recalls, validation, assembly |
| 2 | p2_atlas, p2_cross_strict, p1_assemble (again, to add the conservative cross-company flag), p2_figures | the lineage atlas and its figures |
| 3 | p3_panel, p3_model, p3_baseline_glm, p3_checks, p3_summary, p3_figures | recall hazard panel and Bayesian piecewise-exponential models |
| 4 | p4_evidence_debt, p4_facts, p4_lineage_tree | class-level tables of predicates recalled after clearance, numbers ledger, single-cage ancestry figure |
| 5 | p5_panel, p5_model, p5_rules, p5_sccs, p5_maude, p5_bounds, p5_robust, p5_figures, p5_facts | recall-timing exposures, FDA screening rule, self-controlled case series, MAUDE outcome, bounds |
| 6 | p6_udi_counts, p6_panel, p6_model, p6_bootstrap, p6_design_sample, p6_verified, p6_speccurve, p6_facts | robustness: device popularity, lineage-family effects, recall-reason reading, landmark and age split, clustered bootstrap, specification curve, E-values |
| 8 | p8_lineage_alert | simulation of review triggered along the lineage (run before p6_facts, which reads its summary) |
| 9 | p9_maude_pull, p9_features, p9_outcomes, p9_maude_monthly, p9_now, p9_compliance, p9_use, p9_text, p9_screen, p9_model, p9_rolling, p9_rules, p9_early, p9_watch, p9_clearance, p9_screens, p9_bootstrap, p9_figures, p9_facts | time-respecting prediction features, outcomes, rolling held-out prediction, screening rules, watch-list performance, at-clearance test, figures and the Phase 9 numbers ledger |
| 10 | p10_exhibits | multipanel figures and the table of screens at clearance |
| 11 | p11_maude_batch_sensitivity, p11_facts | sensitivity of the watch lists to MAUDE remediation batches; ledger additions (validation intervals, summary counts, recall-reason shares) |
| 12 | p12_flow, p12_linkage_by_source, p12_watch_yearly, p12_reread_inputs, p12_reread_agreement, p12_reread_hazard, p12_facts | cohort flow, records linked by source, watch lists cut within each test year, the blind second reading of the recall reasons (reader files, agreement with the first reading, hazard model under each reading), and the Phase 12 numbers ledger |
| 14 | p14_human_reading_score, p14_human_hazard, p14_facts | the reading by three of the authors: agreement of each reader with the model readings and with the other readers, predicate numbers of 40 validation summaries against the extraction, the hazard model refitted for each definition of a confirmed event, and the final numbers ledger |
| 15 | p15_panel_flag_check | check of the main model with the porous and additive-manufacturing flags of the stored feature table (post hoc) |

Not stored, and written again by the step named: the extracted summary text and the parsed and merged predicate
tables of Phases 0 and 1 (`p1_extract.py`, `p1_parse.py`, `p1_merge.py`), the 510(k) reference list
(`p1_k510_reference.py`), the lineage and text feature tables (`p1_features.py`, `p1_graph.py`), the Phase 3 and
Phase 5 panels (`p3_panel.py`, `p5_panel.py`), the summary text scores (`p9_text.py`), the screening flags
(`p9_screens.py`), the rolling prediction arrays (`p9_rolling.py`, `p11_maude_batch_sensitivity.py`) and the posterior
draws. A script whose input is on this list stops until the earlier step has run. Three Phase 1 scripts take
arguments, given in their docstrings (`p1_agent_inputs.py`, `p1_features.py`, `p1_resolve_names.py`).

The stored model panel (`data/derived/p6_panel.csv`) is the one every reported fit used. It carries the porous and
additive-manufacturing flags of the feature run that preceded the stored `clearance_features_20260925.csv`; the two
runs differ in `porous_any` for 25 clearances and in `additive_any` for 10, so `p3_panel.py`, `p5_panel.py` and
`p6_panel.py` run again from the stored feature table give a panel that differs in those flags.
`p15_panel_flag_check.py` refits the model limited to recalls whose text confirms design with the stored table's flags
(`data/results/p15_panel_flag_check.json`): the design-recall hazard ratio is 2.49 (1.73-3.54) against 2.50 (1.75-3.53).

Phase 9 scripts take the outcome as their first argument (`y_any`, the default: any first recall; `y_nonjoint`:
separate recalls; `y_clin_rule` and `y_clin_read`: clinically relevant recalls by rule and by reading; `y_implant`).
The shipped results come from `p9_rules.py` and `p9_early.py` with `y_any`, `y_clin_rule`, `y_clin_read` and
`y_implant`; `p9_rolling.py` with `y_any`, `y_any rank`, `y_nonjoint`, and with `<outcome> raw <set list> mm` for
`y_any`, `y_clin_rule` and `y_clin_read` (the set lists are those in the `set` column of each
`data/results/p9_rolling_*_mm.csv`); and `p9_watch.py` with `y_any`, `y_clin_rule` and `y_clin_read`, which reads the
matching `mm` prediction arrays.

Watch lists come in two forms. `p9_watch.py` and `p11_maude_batch_sensitivity.py` take one cut pooled over the test
years 2020-2025. `p12_watch_yearly.py` takes the cut within each test year from the prediction arrays that
`p11_maude_batch_sensitivity.py` saves; the manuscript reports these yearly lists (`data/results/p12_watch_yearly.csv`).
`p11_maude_batch_sensitivity.py` reads the report-level filing flags in `data/derived/p11_maude_loader_flags.csv`
(FDA-requested filings, manufacturer remediation waves, and reports marked retrospective), which were exported from a
MAUDE archive that is not part of this repository.

Phase 9 also feeds two Phase 6 fits: after the Phase 9 feature tables exist, `p6_model.py` fits the full-adjustment
models with the maker's record, complaints and inspections (`data/results/p6_p9_*`). `p9_facts.py` then adds every
Phase 9 number to the ledger, `p11_facts.py` adds more after `p10_exhibits.py` has run, `p12_facts.py` adds the
cohort flow, linkage, yearly watch-list and second-reading numbers, and `p14_facts.py` adds the numbers of the reading
by the authors and writes the final ledger (`data/results/numbers_ledger.csv`). Each ledger step extends the ledger
written by the one before it (`p4_facts.py`, `p5_facts.py`, `p6_facts.py`, `p9_facts.py`, `p11_facts.py`,
`p12_facts.py`, `p14_facts.py`); the final ledger alone is stored.

Model fits (`p3_model.py`, `p5_model.py`, `p5_maude.py`, `p6_model.py`, `p12_reread_hazard.py`, `p14_human_hazard.py`)
use PyMC with the nutpie sampler and take from minutes to about an hour each; posterior draws are written to
`data/results/*.nc` and summarised in the matching JSON (`p12_reread_hazard.py` and `p14_human_hazard.py` write the
summary only; `p14_human_hazard.py` fits one model per definition and reuses a summary that is already there).

The reading by the authors (Phase 14): three of the authors (GK, NB and DBK) read the recall text of the 110
design-coded predicate recalls without FDA's root-cause code or the model readings, and two of them (GK and NB) also
read 40 validation summaries. `data/derived/human_reading/reading_<initials>.xlsx` holds each reader's cause and
confidence per recall and the predicate numbers written per summary; `p14_human_reading_score.py` scores them against
the two model readings, the extraction and each other. `p14_human_hazard.py` refits the fully adjusted hazard model
with the design exposure limited to the events confirmed under each definition; events confirmed by two or more readers
form the human consensus, and the fit on the reading by the third reader alone (`dbk_first`) was post hoc. The first GK
fit, at a target acceptance of 0.95, returned 3 divergent draws (`data/results/p14_human_hazard_gk_first.json`); every
reported fit uses 0.99 (`_ta99`). Two inputs
of these scripts come from earlier steps and are not stored: `p14_human_reading_score.py` checks each predicate number
against the extracted summary text (`p1_extract.py`) and the 510(k) reference list (`p1_k510_reference.py`), and
`p14_human_hazard.py` checks its rebuilt first-reading exposure against `data/derived/p6_panel_verified.csv`
(`p6_verified.py`). `p15_panel_flag_check.py` reads the same file.

Steps that used a language model: the 100-summary validation reading (`data/derived/validation_output/`), scored by
`p1_validate.py`; `p1_agent_inputs.py` writes the excerpts read and `p1_merge.py` merges the readings,
keeping a predicate number only when it appears in the summary text; `p6_design_sample.py` draws the predicate
design-recall events and `p6_verified.py` uses their reading; the reading of the 262 first recalls is
`data/derived/p9_first_recall_reading.csv`, used by `p9_outcomes.py`; `p12_reread_inputs.py` writes the files and
instructions for the blind second reading of both sets, whose readings (`data/derived/p12_reread/`) are scored by
`p12_reread_agreement.py`; FDA compliance records were matched to 510(k)
sponsors before `p9_compliance.py` (the matched records are not included). The other readings are included, so the
steps that use them run without model access. The written instructions given to the readers are in
`code/reader_instructions/`.
