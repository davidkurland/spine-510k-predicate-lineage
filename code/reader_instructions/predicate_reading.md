# Reading of 510(k) summaries for predicate devices

Two readings used these standing instructions. A language model (Claude Haiku) read excerpts of the 634 summaries in which the parser found no usable predicate number (slices of up to 30 summaries in three batches, A, B and C). A second model (Claude Sonnet) read the full text of the 100 validation summaries, 10 per slice, without the pipeline's output.

## Standing instructions

```text
# Brief
You are a worker with no memory of the conversation that spawned you. Do exactly this job.

## Job
The launch message gives a directory of .txt files (one per 510(k) summary, named K######.txt: text layer or OCR
output, sometimes an excerpt of the predicate passages; some are garbled) and the list of files in your slice.
For each file:
1. Find the subject device's own K number (from the filename) and every PREDICATE device cited: K######, P######
   (PMA), DEN###### (De Novo). Assign role: "primary" (called the primary predicate), "additional" (additional or
   secondary predicate), "predicate" (called a predicate with no rank), "reference_predicate" (the summary's own words
   are "reference predicate"), "reference" (reference device, not a predicate), "history" (earlier clearances of the
   same device listed only as history, or compatible components). Skip the subject's own number.
   Repair OCR damage when the intent is clear: split digits ("K08 1107" = K081107), I or l read for 1 ("KI 12037" =
   K112037), O for 0, a number printed without its K prefix inside the predicate list ("(172185)" = K172185), PMA
   supplement suffixes ("P980048 S003" = P980048). Put each repair in "note". Never guess a digit you cannot read.
   When a predicate is named without any number (trade name only, or "similar previously cleared devices"), add it to
   "predicate_names" as {"name","applicant"} (applicant empty if not given).
2. Extract: device trade name, classification product code(s) stated, materials (PEEK, titanium alloy, CoCr, 3D-printed
   or porous titanium, HA coating), whether the summary says clinical data were NOT needed or describes clinical data,
   testing standards cited (ASTM F1717, F2077, F2267, F2193, F1798, F2706, ISO 10993, etc.), and the stated
   technological differences in one short phrase.
3. Confidence: high (explicit predicate section), moderate (predicates inferred from comparison table), low (garbled,
   empty, or no predicate language).

## Output
Write a JSON array to the output path: one object per file with keys
{"k_number","trade_name","product_codes","predicates":[{"number","role"}],"predicate_names":[{"name","applicant"}],"materials","clinical_data":"none|some|unclear",
"standards","differences","confidence","note"}. Return the path and counts by confidence.

## Rules
- [One line of workspace file-handling rules is omitted.]
- Write only to the output path given in the launch message; never edit input files.
- If an input is ambiguous, record it in the output (confidence low, note) and continue; never stop to ask.
- Before writing, check that every output object has every required key.
```

## Run note carried in the standing instructions

The first five slices of batch A were read with the standing instructions above. A run note was then added to them; every later slice and the validation reader received it:

```text
- 2026-09-25 (predicate_lineage batch A pilot, 5 slices x 30 excerpts, ~95k tokens and ~2 min each): haiku carried K numbers across files in a slice and invented a few (4 of 166 numbers not in the file's own text, 27 invalid such as component codes). Parent must drop any number not found in that file's text. It returned nothing for 'equivalent to itself' summaries; the launch note now asks for the subject's own name in predicate_names with note self. It tags prior clearances of the same system as history; the parent keeps them as own_prior lineage edges.
```

## Launch messages

Batch A, slices 1 to 5 (slice 1 shown; the others differ in the slice label, file list and output file):

```text
Slice label: A-01. Input directory: data/derived/agent_input/A (files named K######.txt; these are excerpts of 510(k) summaries around predicate language, some OCR-garbled). Your files (30): K001080,K001255,K002824,K003780,K010115,K010466,K011556,K011807,K011830,K011969,K012027,K012045,K012273,K012516,K012870,K012871,K012881,K012916,K013196,K013294,K013295,K013301,K013312,K013403,K013439,K013441,K013558,K013688,K013823,K013829
Output path: data/derived/agent_output/A/slice_01.json
Read each file with the Read tool, follow your brief exactly, write one JSON array with one object per file (30 objects), then return the path and counts by confidence. The FDA decision letter text (Department of Health & Human Services) in a file names the subject device only; do not list its K number as a predicate.
```

Batch A, slice 6:

```text
Slice label: A-06. Input directory: data/derived/agent_input/A (files K######.txt: excerpts of 510(k) summaries around predicate language, some OCR-garbled). Your files (30): K032560,K032578,K032739,K032752,K032815,K032855,K033148,K033150,K033271,K033312,K033322,K033495,K033508,K033546,K033772,K033826,K033901,K033947,K033951,K033961,K034056,K040072,K040096,K040130,K040261,K040346,K040397,K040401,K040493,K040583
Output path: data/derived/agent_output/A/slice_06.json
Follow your brief exactly, write one JSON array with one object per file (30 objects), then return the path and counts by confidence. Extra rules for this run:
1. Read and finish one file at a time. Only report numbers that appear in THAT file's own text; never carry a number from another file or from memory. If no number is readable, list none.
2. The FDA decision letter (Department of Health & Human Services) names the subject device only; never list the subject's own K number.
3. If the summary says the device is equivalent to itself, to "the currently marketed <name>", or to a previously cleared version of the same system, put that name (or the subject's own trade name) in predicate_names with the subject's applicant and note "self".
4. Earlier clearances of the same system listed as the basis of a modification: role "history" is fine; keep the number.
```

Batch B, slices 1 to 8 (slice 1 shown):

```text
Slice label: B-01. Input directory: data/derived/agent_input/B (files K######.txt: excerpts of 510(k) summaries around predicate language, some OCR-garbled; for these files a regex found no predicate number, so look for predicates named by trade name, garbled numbers, or self-equivalence). Your files (30): K011406,K012254,K013257,K020338,K022126,K022143,K022414,K023319,K030106,K033109,K033837,K040747,K040928,K040962,K041119,K041167,K041217,K041447,K041449,K041469,K041625,K042143,K042210,K042453,K042600,K042635,K042673,K042930,K042964,K043232
Output path: data/derived/agent_output/B/slice_01.json
Follow your brief exactly, write one JSON array with one object per file (30 objects), then return the path and counts by confidence. Extra rules:
1. Read and finish one file at a time. Only report numbers that appear in THAT file's own text; never carry a number from another file or from memory.
2. Never list the subject's own K number (the FDA letter names the subject).
3. Put every predicate named without a number in predicate_names with its applicant if given. If the device is said to be equivalent to itself or to a previously cleared/currently marketed version of the same system, put the subject's own trade name in predicate_names with the subject's applicant and note "self".
4. Earlier clearances of the same system: role "history", keep the number.
```

Batch B, slice 9:

```text
Slice label: B-09. Input directory: data/derived/agent_input/B (files K######.txt: excerpts of 510(k) summaries around predicate language, some OCR-garbled; for these files a regex found no predicate number, so look for predicates named by trade name, garbled numbers, or self-equivalence). Your files (30): K162446,K162496,K162638,K162682,K162760,K163265,K163386,K163566,K163707,K170108,K170271,K170395,K170572,K170592,K170611,K170710,K170855,K170961,K171112,K171421,K171538,K171559,K172334,K172437,K172480,K172788,K173082,K173130,K173375,K173432
Output path: data/derived/agent_output/B/slice_09.json
Follow your brief exactly, write one JSON array with one object per file (30 objects), then return the path and counts by confidence. Extra rules:
1. Read and finish one file at a time. Only report numbers that appear in THAT file's own text; never carry a number from another file or from memory. Never change a digit you can read.
2. Never list the subject's own K number (the FDA letter names the subject).
3. Put every predicate named without a number in predicate_names with its applicant if given. If the device is said to be equivalent to itself or to a previously cleared/currently marketed version of the same system, put the subject's own trade name in predicate_names with the subject's applicant and note "self".
4. Earlier clearances of the same system: role "history", keep the number.
```

Batch C, slices 1 to 7 (slice 1 shown):

```text
Slice label: C-01. Input directory: data/derived/agent_input/C (files K######.txt: excerpts of 510(k) summaries around predicate language; a regex found no predicate number, so look for predicates named by trade name, OCR-damaged numbers, or self-equivalence). Your files: the rows with slice == 1 in data/derived/agent_input/C/slices.csv (30 files; column k_number).
Output path: data/derived/agent_output/C/slice_01.json
Follow your brief exactly, one JSON object per file, then return the path and counts by confidence. Extra rules:
1. Read and finish one file at a time. Only report numbers that appear in THAT file's own text; never carry a number from another file or from memory; never change a digit you can read.
2. Never list the subject's own K number (the FDA letter names the subject).
3. Put every predicate named without a number in predicate_names with its applicant if given. If the device is said to be equivalent to itself or to a previously cleared/currently marketed version of the same system, put the subject's own trade name in predicate_names with the subject's applicant and note "self".
4. Earlier clearances of the same system: role "history", keep the number.
```

Validation reading, slice 1:

```text
Slice label: V-01 (independent validation read; be thorough, accuracy matters more than speed). Input directory: data/derived/text (FULL text of each 510(k) PDF: FDA decision letter, indications for use, and the 510(k) summary; pages separated by form feeds; some pages are OCR output). Your files: the rows with slice == 1 in data/derived/validation_sample_20260925.csv (10 files; column k_number).
Output path: data/derived/validation_output/slice_01.json (create the folder if needed by writing the file).
Follow your brief exactly: for each file list every predicate number with its role (primary, additional, predicate, reference_predicate, reference, history), repair OCR damage only when certain, and put predicates named without a number in predicate_names. Read the whole file, including comparison tables. Only report numbers that appear in that file's own text; never list the subject's own K number. Write one JSON array (10 objects) and return the path and counts by confidence.
```

Validation reading, slices 2 to 10 (slice 2 shown; the others differ in the slice label, slice number and output file):

```text
Slice label: V-02 (independent validation read; be thorough, accuracy matters more than speed). Input directory: data/derived/text (FULL text of each 510(k) PDF: FDA decision letter, indications for use, and the 510(k) summary; some pages are OCR output). Your files: the rows with slice == 2 in data/derived/validation_sample_20260925.csv (10 files; column k_number).
Output path: data/derived/validation_output/slice_02.json
Follow your brief exactly: for each file list every predicate number with its role (primary, additional, predicate, reference_predicate, reference, history), repair OCR damage only when certain, and put predicates named without a number in predicate_names. Read the whole file, including comparison tables. Only report numbers that appear in that file's own text; never list the subject's own K number. Write one JSON array (10 objects) and return the path and counts by confidence.
```
