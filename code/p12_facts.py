"""Final numbers ledger: the ledger of code/p11_facts.py plus the numbers that come from the cohort flow, the records
linked to clearances by source, the yearly watch lists, and the blind second reading of the recall reasons.

Rows for model watch lists with one cut pooled over the test years (from data/results/p9_watch_<outcome>.csv and
data/results/p11_maude_batch_watch.csv) are left out, because the manuscript reports the lists cut within each test year
(code/p12_watch_yearly.py); the pooled-cut tables stay among the results as a comparison. The complaint-count rules, which
involve no cut, stay.

Usage: python code/p12_facts.py
Output: data/results/p12_numbers_ledger.csv"""
import argparse
import json
import re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
O = ROOT / "data/results"
argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()

L = pd.read_csv(O / "p11_numbers_ledger.csv")
pooled = L.fact_id.str.match(r"watch_(any|clin)_Model_top_|watch20_no(batch|retro)_")
assert L.source[pooled].str.contains("p9_watch_|p11_maude_batch_watch").all()
rows = []


def slug(x):
    return re.sub(r"[^A-Za-z0-9%+.]+", "_", str(x)).strip("_")[:70]


def add_table(name, keys, cols=None):
    """One ledger row per filled cell of data/results/<name>.csv outside the key columns."""
    t = pd.read_csv(O / f"{name}.csv")
    for _, r in t.iterrows():
        key = " / ".join(str(r[k]) for k in keys)
        for c in cols or [c for c in t.columns if c not in keys]:
            if pd.notna(r[c]):
                v = r[c]
                if isinstance(v, float) and v.is_integer():
                    v = int(v)
                rows.append({"fact_id": f"{name}_{slug(key)}__{c}", "value": v, "source": f"data/results/{name}.csv",
                             "field": f"{key} / {c}", "note": "phase 12"})


add_table("p12_cohort_flow", ["step"])
add_table("p12_cohort_by_exposure", ["grp"])
add_table("p12_device_years_by_year", ["calyear"])
add_table("p12_linkage_counts", ["step"])
add_table("p12_maude_report_counts", ["step"])
add_table("p12_linkage_by_source", ["source"])
add_table("p12_maude_unlinked_by_code", ["product_code"])
add_table("p12_outcome_root_causes", ["outcome", "root_cause"])
add_table("p12_watch_yearly", ["outcome", "variant", "rule", "cut"])
add_table("p12_watch_yearly_by_year", ["outcome", "variant", "model", "budget", "year"],
          cols=["device_years", "recalls", "flagged", "caught"])
add_table("p12_reread_agreement", ["set", "measure"])
add_table("p12_reread_design_by_code", ["root_cause"])
add_table("p12_reread_design_first_only", ["second_reading"])
add_table("p12_reread_design_confidence", ["reading"])
add_table("p12_reread_design_cause", ["true_cause"])
add_table("p12_reread_first_impact", ["patient_impact"])
add_table("p12_reread_first_shares", ["reading"])
add_table("p12_reread_first_cause3", ["first_reading"])
add_table("p12_reread_exposure", ["definition"])
for d in ("second", "both"):  # family variation of the two refits (the other cells are in data/results/p12_reread_exposure.csv)
    r = json.load(open(O / f"p12_reread_hazard_{d}.json"))
    rows.append({"fact_id": f"p12_reread_hazard_{d}__sigma_family", "value": str(r["sigma_family"]),
                 "source": f"data/results/p12_reread_hazard_{d}.json", "field": "sigma_family [5,50,95]", "note": "phase 12"})
ne = pd.read_csv(O / "p12_recall_record_no_event.csv").reason.value_counts()
for reason, n in ne.items():
    rows.append({"fact_id": f"p12_recall_record_no_event_{slug(reason)}__n", "value": int(n),
                 "source": "data/results/p12_recall_record_no_event.csv", "field": f"clearances with reason: {reason}", "note": "phase 12"})

new = pd.DataFrame(rows)
assert not new.fact_id.duplicated().any() and not new.fact_id.isin(L.fact_id).any()
out = pd.concat([L[~pooled], new], ignore_index=True)
out.to_csv(O / "p12_numbers_ledger.csv", index=False)
print(len(L), "-", int(pooled.sum()), "pooled-cut rows +", len(new), "facts ->", len(out))
