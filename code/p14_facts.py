"""Numbers ledger with the human readings: the ledger of code/p12_facts.py plus every cell of the human-reader agreement,
predicate-number and hazard tables (code/p14_human_reading_score.py, code/p14_human_hazard.py) and the counts the text
derives from them.

Usage: python code/p14_facts.py
Output: data/results/numbers_ledger.csv"""
import argparse
import json
import re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
O = ROOT / "data/results"
argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
L = pd.read_csv(O / "p12_numbers_ledger.csv")
rows = []
slug = lambda x: re.sub(r"[^A-Za-z0-9%+.]+", "_", str(x)).strip("_")[:70]


def add(fid, value, source, field):
    rows.append({"fact_id": fid, "value": value, "source": source, "field": field, "note": "phase 14"})


def add_table(name, keys):
    t = pd.read_csv(O / f"{name}.csv")
    for _, r in t.iterrows():
        key = " / ".join(str(r[k]) for k in keys)
        for c in [c for c in t.columns if c not in keys]:
            v = r[c]
            if pd.notna(v) and not isinstance(v, (bool, str)):
                add(f"{name}_{slug(key)}__{c}", int(v) if float(v).is_integer() else v, f"data/results/{name}.csv", f"{key} / {c}")


add_table("p14_human_partA_agreement", ["pair", "measure"])
add_table("p14_human_partB_summary", ["reader", "against", "defn"])
add_table("p14_human_exposure_ta99", ["definition"])
B = pd.read_csv(O / "p14_human_partB_summary.csv")
for r in B.itertuples():  # shares shown as percentages
    for c in ("precision", "recall"):
        add(f"p14_partB_{slug(r.reader)}_{slug(r.against)}_{r.defn}__{c}_pct", round(100 * getattr(r, c), 1), "data/results/p14_human_partB_summary.csv", f"{c} x 100")
D = pd.read_csv(O / "p14_human_partB_disagreements.csv")
for (reader, side), n in D.groupby(["reader", "side"]).size().items():
    add(f"p14_partB_disagreements_{reader}_{side}__n", int(n), "data/results/p14_human_partB_disagreements.csv", f"{reader} / {side} rows")
W = pd.read_csv(O / "p14_human_partA_rows.csv")
conf = lambda n: W[f"cause_{n}"].isin(["design", "software"]) & W[f"confidence_{n}"].isin(["high", "medium"])
add("p14_gk_nb_differ_confirmed__n", int((conf("GK") != conf("NB")).sum()), "data/results/p14_human_partA_rows.csv", "events on which GK and NB differ in confirmed status")
for n in ("GK", "NB", "DBK"):
    add(f"p14_design_or_software_any_{n}__n", int(W[f"cause_{n}"].isin(["design", "software"]).sum()), "data/results/p14_human_partA_rows.csv", f"{n} design or software, any confidence")
for f in sorted(O.glob("p14_human_hazard_*_ta99.json")):
    j = json.load(open(f))
    d = f.stem[len("p14_human_hazard_"):-len("_ta99")]
    for q, v in zip((5, 50, 95), j["sigma_family"]):
        add(f"p14_hazard_{d}__sigma_family_q{q}", round(v, 2), f"data/results/{f.name}", f"sigma_family quantile {q}")
    add(f"p14_hazard_{d}__max_rhat", round(j["diagnostics"]["max_rhat"], 3), f"data/results/{f.name}", "max_rhat")
    add(f"p14_hazard_{d}__min_ess_bulk", int(j["diagnostics"]["min_ess_bulk"]), f"data/results/{f.name}", "min_ess_bulk")
first = json.load(open(O / "p14_human_hazard_gk_first.json"))  # the first fit, at target acceptance 0.95
add("p14_first_fit_divergences__n", first["diagnostics"]["divergences"], "data/results/p14_human_hazard_gk_first.json",
    "diagnostics / divergences")
add("p14_first_fit_draws__n", 4 * 2000, "data/results/p14_human_hazard_gk_first.json", "4 chains of 2,000 draws")
new = pd.DataFrame(rows)
assert not new.fact_id.duplicated().any() and not new.fact_id.isin(L.fact_id).any()
out = pd.concat([L, new], ignore_index=True)
out.to_csv(O / "numbers_ledger.csv", index=False)
print(len(L), "+", len(new), "facts ->", len(out))
