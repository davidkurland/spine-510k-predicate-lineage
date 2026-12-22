# Reading of the reason for recall of the predicate design-recall events

A language model (Claude Sonnet) read the 110 predicate recall events that FDA coded to a design root cause, in two sets (82 and 28 events). The file it read carried FDA's root-cause column, and the instructions asked it to set that column aside while judging and to copy it to the output.

## First set (82 events): message as sent

```text
You are a worker with no memory of the conversation that spawned you. Do exactly this job.

Read the CSV data/derived/p6_design_reason_sample.csv (82 FDA device recall records; columns include product_res_number, root_cause, reason_for_recall, product_description). For every row, read reason_for_recall and product_description (ignore the FDA root_cause column while judging, then compare). Assign one true_cause:
- design: the device as designed fails or is unsafe (geometry, strength, material choice, mechanism, specification error)
- manufacturing: made out of specification, process deviation, contamination, wrong part assembled, machining defect
- labeling: label, IFU, UDI or marking error, missing warnings
- sterility_packaging: sterile barrier, packaging, sterilization
- software: software or firmware fault in a navigation or robotic system
- supplier_component: a purchased component failed its own specification
- unclear: the text does not say enough
Set fda_design_agrees = yes if true_cause is design or software (FDA codes software design as design), else no.

Write a CSV to data/derived/p6_design_reason_classified.csv with columns: product_res_number, root_cause, true_cause, fda_design_agrees, confidence (high/medium/low), rationale (at most 20 words, your own words, no quotes). Use the Write tool (or a short Python script run with python if you have Bash). Write only that one file. Never delete anything. Judge from the text only; do not look anything up.

Reply with: rows read, counts by true_cause, share with fda_design_agrees = yes overall and by root_cause, and the output path.
```

## Second set (28 events): standing instructions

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

## Second set: launch message

```text
Input CSV: data/derived/p6_design_reason_sample_rest.csv (28 FDA device recall records; columns include res_event_number, product_res_number, root_cause, reason_for_recall, product_description).
Output CSV: data/derived/p6_design_reason_classified_rest.csv
Follow your brief exactly (same true_cause categories and columns). Also include the res_event_number column in the output as the first column.
```
