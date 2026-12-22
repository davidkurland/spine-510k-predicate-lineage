"""Blind second reading of the recall-reason texts: input slices and the instructions given to the reader.

The first readings (data/derived/p6_design_reason_classified*.csv and data/derived/p9_first_recall_reading.csv) were
made from files that also carried FDA's root-cause column, and the patient-impact categories of the first-recall reading
were named without written definitions. This script prepares a second reading of the same records by a language model
(Claude Sonnet) that sees the recall number, the product code, the reason for recall and the product description only,
with every category defined in the instructions:
  design   the 110 predicate recall events that define the design exposure (cause), 2 slices
  first    the 262 first-recall records (cause and patient impact), 4 slices
Slices are random with a fixed seed. Each reader is told to read one instruction file, written here with its input and
output paths, and nothing else. code/p12_reread_agreement.py scores the second reading against the first.

Usage: python code/p12_reread_inputs.py
Output: data/derived/p12_reread/<set>_slice<N>.csv and data/derived/p12_reread/instructions_<set>_<N>.txt"""
import argparse
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
D = ROOT / "data/derived/p12_reread"
D.mkdir(exist_ok=True)
KEEP = ["product_res_number", "product_code", "reason_for_recall", "product_description"]

CAUSE = """For every row, read reason_for_recall and product_description and assign one true_cause:
- design: the device as designed fails or is unsafe (geometry, strength, material choice, mechanism, specification error)
- manufacturing: made out of specification, process deviation, contamination, wrong part assembled, machining defect
- labeling: label, IFU, UDI or marking error, missing warnings
- sterility_packaging: sterile barrier, packaging, sterilization
- software: software or firmware fault in a navigation or robotic system
- supplier_component: a purchased component failed its own specification
- unclear: the text does not say enough"""
IMPACT = """Then assign one patient_impact, judging the plausible consequence from the text, not the kind of recall:
- implant_failure: an implanted component could break, loosen, migrate, disassemble, wear or be dimensionally wrong in the patient
- surgical_hazard: an instrument, navigation or robotic fault could injure the patient or disrupt surgery
- sterility: sterile barrier or sterilization failure, infection risk
- administrative: labeling, IFU, UDI, registration or paperwork with no plausible direct patient harm
- unclear: the text does not say enough"""
TEMPLATE = """You are reading FDA medical device recall records. Do exactly this job and nothing else.

Read the CSV file {inp} ({n} recall records; columns: product_res_number, product_code, reason_for_recall, product_description). Open no other file and look nothing up; judge from the text of each row only.

{categories}
Give a confidence (high, medium or low) and a rationale of at most 20 words in your own words, with no quotes.

Write a CSV file to {out} with the columns {cols}; one row per input row, in the input order. Write only that file. Reply with the number of rows read and the counts by {counts}.
"""
SETS = {
    "design": dict(files=["p6_design_reason_sample.csv", "p6_design_reason_sample_rest.csv"], slices=2, seed=20261119,
                   categories=CAUSE, cols="product_res_number, true_cause, confidence, rationale", counts="true_cause"),
    "first": dict(files=["p9_first_recalls_for_reading.csv"], slices=4, seed=20261120,
                  categories=CAUSE + "\n" + IMPACT, cols="product_res_number, true_cause, patient_impact, confidence, rationale",
                  counts="true_cause and by patient_impact"),
}
for name, s in SETS.items():
    t = pd.concat([pd.read_csv(ROOT / "data/derived" / f) for f in s["files"]], ignore_index=True)
    assert t.product_res_number.is_unique, name
    t = t[KEEP].sample(frac=1, random_state=s["seed"]).reset_index(drop=True)
    for i in range(s["slices"]):
        part = t.iloc[i::s["slices"]]
        inp, out = D / f"{name}_slice{i + 1}.csv", D / f"{name}_out{i + 1}.csv"
        part.to_csv(inp, index=False)
        (D / f"instructions_{name}_{i + 1}.txt").write_text(TEMPLATE.format(
            inp=inp.relative_to(ROOT), out=out.relative_to(ROOT), n=len(part), categories=s["categories"], cols=s["cols"],
            counts=s["counts"]))
        print(name, i + 1, len(part), "records")
