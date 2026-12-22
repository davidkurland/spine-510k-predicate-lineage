# Blind second reading of the recall reasons

A language model (Claude Sonnet) read the 110 predicate design-recall events (two slices of 55) and the 262 first-recall records (slices of 66, 66, 65 and 65) a second time. Each reader received one file holding the recall number, the product code, the reason for recall and the product description, without FDA's root-cause code and without the first reading, and one instruction file that defined every category. `code/p12_reread_inputs.py` wrote the slices and the instruction files; `code/p12_reread_agreement.py` scores the second reading against the first. In this repository `<working folder>` is `data/derived/p12_reread/`, which holds the six readings (`<set>_outN.csv`); the script writes the slices and instruction files there again.

## Launch message

Design-recall events, slice 1 (the others differ in the set name and slice number):

```text
Your instructions are in the file <working folder>/instructions_design_1.txt. Paths inside it are relative to the folder <project folder>. Read that file and do exactly what it says, nothing else. Do not open any other file in that project apart from the one input file it names.
```

## Instruction file, design-recall events

Slice 1 (slice 2 differs in the slice number):

```text
You are reading FDA medical device recall records. Do exactly this job and nothing else.

Read the CSV file <working folder>/design_slice1.csv (55 recall records; columns: product_res_number, product_code, reason_for_recall, product_description). Open no other file and look nothing up; judge from the text of each row only.

For every row, read reason_for_recall and product_description and assign one true_cause:
- design: the device as designed fails or is unsafe (geometry, strength, material choice, mechanism, specification error)
- manufacturing: made out of specification, process deviation, contamination, wrong part assembled, machining defect
- labeling: label, IFU, UDI or marking error, missing warnings
- sterility_packaging: sterile barrier, packaging, sterilization
- software: software or firmware fault in a navigation or robotic system
- supplier_component: a purchased component failed its own specification
- unclear: the text does not say enough
Give a confidence (high, medium or low) and a rationale of at most 20 words in your own words, with no quotes.

Write a CSV file to <working folder>/design_out1.csv with the columns product_res_number, true_cause, confidence, rationale; one row per input row, in the input order. Write only that file. Reply with the number of rows read and the counts by true_cause.
```

## Instruction file, first recalls

Slice 1 (the others differ in the slice number and record count):

```text
You are reading FDA medical device recall records. Do exactly this job and nothing else.

Read the CSV file <working folder>/first_slice1.csv (66 recall records; columns: product_res_number, product_code, reason_for_recall, product_description). Open no other file and look nothing up; judge from the text of each row only.

For every row, read reason_for_recall and product_description and assign one true_cause:
- design: the device as designed fails or is unsafe (geometry, strength, material choice, mechanism, specification error)
- manufacturing: made out of specification, process deviation, contamination, wrong part assembled, machining defect
- labeling: label, IFU, UDI or marking error, missing warnings
- sterility_packaging: sterile barrier, packaging, sterilization
- software: software or firmware fault in a navigation or robotic system
- supplier_component: a purchased component failed its own specification
- unclear: the text does not say enough
Then assign one patient_impact, judging the plausible consequence from the text, not the kind of recall:
- implant_failure: an implanted component could break, loosen, migrate, disassemble, wear or be dimensionally wrong in the patient
- surgical_hazard: an instrument, navigation or robotic fault could injure the patient or disrupt surgery
- sterility: sterile barrier or sterilization failure, infection risk
- administrative: labeling, IFU, UDI, registration or paperwork with no plausible direct patient harm
- unclear: the text does not say enough
Give a confidence (high, medium or low) and a rationale of at most 20 words in your own words, with no quotes.

Write a CSV file to <working folder>/first_out1.csv with the columns product_res_number, true_cause, patient_impact, confidence, rationale; one row per input row, in the input order. Write only that file. Reply with the number of rows read and the counts by true_cause and by patient_impact.
```
