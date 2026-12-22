# Reading of first recalls for cause and patient impact

A language model (Claude Sonnet) read the reason for recall and the product description of the 262 first-recall records in four slices (66, 66, 65 and 65 records). The standing instructions were those of the design-recall reading, with one run note; the file each reader received carried FDA's root-cause column.

## Standing instructions

```text
# Brief
You are a worker with no memory of the conversation that spawned you. Everything you need is below or in
the message that launched you. Do exactly the job described; do not widen it.

## Job
Read the CSV named in the launch message. For every row, read `reason_for_recall` and `product_description`
(ignore the FDA `root_cause` column while judging, then compare). Assign one `true_cause`:
- `design` - the device as designed fails or is unsafe (geometry, strength, material choice, mechanism, specification error)
- `manufacturing` - made out of specification, process deviation, contamination, wrong part assembled, machining defect
- `labeling` - label, IFU, UDI or marking error, missing warnings
- `sterility_packaging` - sterile barrier, packaging, sterilization
- `software` - software or firmware fault in a navigation or robotic system
- `supplier_component` - a purchased component failed its own specification
- `unclear` - the text does not say enough
Then set `fda_design_agrees` = yes if `true_cause` is design or software (FDA codes software design as design), else no.

## Inputs you will receive in the launch message
- Path to the input CSV; path to write the output CSV.

## Output (return this and nothing else)
Write a CSV with columns: product_res_number, root_cause, true_cause, fda_design_agrees, confidence (high/medium/low),
rationale (at most 20 words, your own words, no quotes). Then reply with: rows read, counts by true_cause,
share with fda_design_agrees = yes overall and by root_cause, and the output path.

## Rules
- [One line of workspace file-handling rules is omitted.]
- Write only the output file named in the launch message.
- Judge from the text only; do not look anything up. If a row is ambiguous, mark `unclear` and continue.
```

## Run note carried in the standing instructions

```text
- 2026-09-28 (predicate_lineage, 82 recall reasons, sonnet): 72% agreed with FDA design code, 17% unclear (sparse text), 11% clear non-design. Clean single pass; give it the product_res_number column so disagreements can be joined back.
```

## Launch message

Slice 1 (the others differ in the slice number, file names and record count):

```text
Slice 1 of 4. Input CSV: <working folder>/clin_slice1.csv (66 FDA spine device recall records). Output CSV: <working folder>/clin_out1.csv.
Follow your brief, and ALSO add the `patient_impact` column described in your brief's Learned-from-runs extension (implant_failure | surgical_hazard | sterility | administrative | unclear), placed right after true_cause. Column order: product_res_number, root_cause, true_cause, patient_impact, fda_design_agrees, confidence, rationale. Every input row must appear once in the output. Reply with the counts your brief asks for plus counts by patient_impact.
```

## Patient-impact categories

The launch message names five patient-impact values and points to definitions in the standing instructions. Those definitions were not in the standing instructions the readers received. Each reader reported the working definitions it applied:

Reader of slice 1:

```text
- implant_failure: the implant itself fails or is wrongly made.
- surgical_hazard: an instrument, navigation or assembly fault that affects the operation.
- sterility: contamination, sterilization or shelf-life problems.
- administrative: label, IFU or marking discrepancies where the device itself works.
- unclear: the text gives too little to judge.
```

Reader of slice 2:

```text
- implant_failure: an implant fails or is the wrong size in the patient.
- surgical_hazard: an instrument or intraoperative risk.
- sterility: sterile barrier, cleaning or sterility failure.
- administrative: a label or paperwork error with no physical failure.
- unclear: used once, for the Alere BNP diagnostic test, which has no spine-device patient impact category.
```

Reader of slice 3:

```text
- implant_failure: a fracture, loosening, disassembly or fixation loss risk in the implanted device.
- surgical_hazard: an instrument fault, or a wrong size or part that affects the operation.
- sterility: sterile barrier, sterilization or cleaning-instruction problems.
- administrative: label, IFU or documentation errors with no physical defect.
```

Reader of slice 4:

```text
- surgical_hazard: instrument or intraoperative risk.
- implant_failure: post-implant failure or loss of function.
- administrative: label or marking errors with no stated physical failure.
- sterility: sterile barrier, packaging or reprocessing.
```
