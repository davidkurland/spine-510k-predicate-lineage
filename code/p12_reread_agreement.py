"""Agreement between the first reading of the recall-reason texts and the blind second reading.

The second reading (code/p12_reread_inputs.py) saw the recall number, product code, reason for recall and product
description only, with every category defined in its instructions. This script joins it to the first reading and scores
  design   the 110 predicate recall events that define the design exposure: confirmed design (design or software at
           high or medium confidence, the definition of code/p6_verified.py), design or software at any confidence, and
           the seven cause categories
  first    the first-recall records: clinically relevant (implant failure, surgical hazard or sterility, the outcome of
           code/p9_outcomes.py), the five patient-impact categories, design or software cause, and the seven cause
           categories; the two records linked in error to non-spine devices are left out
Agreement is the share of records given the same value by both readings, with Cohen's kappa and a 95% interval from
2,000 resamples of records (seed fixed).

Usage: python code/p12_reread_agreement.py
Output: data/derived/p12_reread_design.csv and data/derived/p12_reread_first.csv (both readings side by side),
data/results/p12_reread_agreement.csv (one row per set and measure), data/results/p12_reread_design_cause.csv and
data/results/p12_reread_first_impact.csv (first reading in rows, second reading in columns),
data/results/p12_reread_design_by_code.csv (both readings of the design-recall events by FDA root cause),
data/results/p12_reread_design_first_only.csv (what the second reading called the events only the first reading confirmed),
data/results/p12_reread_design_confidence.csv (design or software calls of each reading, confirmed and at low confidence),
data/results/p12_reread_first_shares.csv and data/results/p12_reread_first_cause3.csv (cause groups of all first-recall records under
each reading, and the first reading against the second)."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
I, D = ROOT / "data/derived", ROOT / "data/derived/p12_reread"
RELEVANT = ["implant_failure", "surgical_hazard", "sterility"]
DESIGN = ["design", "software"]
rng = np.random.default_rng(20261119)


def second(name, slices):
    t = pd.concat([pd.read_csv(D / f"{name}_out{i}.csv") for i in range(1, slices + 1)], ignore_index=True)
    assert t.product_res_number.is_unique and t.notna().all().all(), name
    return t.rename(columns={c: c + "_2" for c in t.columns if c != "product_res_number"})


def kappa(a, b):
    cats = np.union1d(a, b)
    po = np.mean(a == b)
    pe = sum(np.mean(a == c) * np.mean(b == c) for c in cats)
    return np.nan if pe == 1 else (po - pe) / (1 - pe)


def score(rows, setname, measure, a, b, positive=None):
    a, b = np.asarray(a), np.asarray(b)
    n = len(a)
    boots = [kappa(a[ix], b[ix]) for ix in (rng.integers(0, n, n) for _ in range(2000))]
    r = dict(set=setname, measure=measure, records=n, agree=int((a == b).sum()), agree_pct=round(100 * np.mean(a == b), 1),
             kappa=round(kappa(a, b), 2), kappa_lo=round(np.nanquantile(boots, 0.025), 2), kappa_hi=round(np.nanquantile(boots, 0.975), 2))
    if positive is not None:
        r.update(first_yes=int(a.sum()), first_pct=round(100 * a.mean(), 1), second_yes=int(b.sum()), second_pct=round(100 * b.mean(), 1),
                 both_yes=int((a & b).sum()), first_only=int((a & ~b).sum()), second_only=int((~a & b).sum()), neither=int((~a & ~b).sum()))
    rows.append(r)


rows = []
# ---------------------------------------------------------------- design-recall events
first = pd.concat([pd.read_csv(I / "p6_design_reason_classified.csv"), pd.read_csv(I / "p6_design_reason_classified_rest.csv")],
                  ignore_index=True)[["product_res_number", "root_cause", "true_cause", "confidence"]]
assert first.product_res_number.is_unique
G = first.merge(second("design", 2), on="product_res_number", validate="1:1")
assert len(G) == len(first) == 110
G.to_csv(I / "p12_reread_design.csv", index=False)
ok = lambda cause, conf: (cause.isin(DESIGN) & conf.isin(["high", "medium"])).values
score(rows, "design", "confirmed design (design or software, high or medium confidence)", ok(G.true_cause, G.confidence),
      ok(G.true_cause_2, G.confidence_2), positive=True)
score(rows, "design", "design or software, any confidence", G.true_cause.isin(DESIGN).values, G.true_cause_2.isin(DESIGN).values, positive=True)
score(rows, "design", "cause, seven categories", G.true_cause.values, G.true_cause_2.values)
pd.crosstab(G.true_cause, G.true_cause_2, margins=True, margins_name="All").to_csv(ROOT / "data/results/p12_reread_design_cause.csv")
group = lambda cause: cause.map(lambda c: "design_or_software" if c in DESIGN else "too_sparse" if c == "unclear" else "other")
by = pd.concat([pd.crosstab(G.root_cause, group(G.true_cause), margins=True, margins_name="All").add_prefix("first_"),
                pd.crosstab(G.root_cause, group(G.true_cause_2), margins=True, margins_name="All").add_prefix("second_")], axis=1)
by = by.rename(columns={"first_All": "events"}).drop(columns="second_All").fillna(0).astype(int)
by[["events"] + [f"{r}_{g}" for r in ("first", "second") for g in ("design_or_software", "too_sparse", "other")]].to_csv(
    ROOT / "data/results/p12_reread_design_by_code.csv")
c1, c2 = ok(G.true_cause, G.confidence), ok(G.true_cause_2, G.confidence_2)
call = G.true_cause_2.map(lambda c: "design or software at low confidence" if c in DESIGN else "too sparse to judge" if c == "unclear"
                          else c.replace("_", " ") + " fault")
pd.DataFrame([dict(reading=name, events=len(G), design_or_software=int(cause.isin(DESIGN).sum()), confirmed=int(c.sum()),
                   confirmed_pct=round(100 * c.mean(), 1), low_confidence=int((cause.isin(DESIGN) & ~c).sum()))
              for name, cause, c in (("first", G.true_cause, c1), ("second", G.true_cause_2, c2))]).to_csv(
    ROOT / "data/results/p12_reread_design_confidence.csv", index=False)
fo = call[c1 & ~c2].value_counts().rename_axis("second_reading").reset_index(name="events")
pd.concat([fo, pd.DataFrame([{"second_reading": "All", "events": int(fo.events.sum())}])]).to_csv(
    ROOT / "data/results/p12_reread_design_first_only.csv", index=False)

# ---------------------------------------------------------------- first recalls
first = pd.read_csv(I / "p9_first_recall_reading.csv")[["product_res_number", "true_cause", "patient_impact", "confidence"]]
F = first.merge(second("first", 4), on="product_res_number", validate="1:1")
assert len(F) == len(first) == 262
F.to_csv(I / "p12_reread_first.csv", index=False)
OTHER = ["manufacturing", "labeling", "sterility_packaging", "supplier_component"]
group3 = lambda cause: cause.map(lambda c: "design_or_software" if c in DESIGN else "other_fault" if c in OTHER else "too_sparse")
g1, g2 = group3(F.true_cause), group3(F.true_cause_2)
pd.DataFrame([dict(reading=name, records=len(F), **{k: v for c in ("design_or_software", "other_fault", "too_sparse")
                                                    for k, v in ((c, int((g == c).sum())), (c + "_pct", round(100 * (g == c).mean(), 1)))})
              for name, g in (("first", g1), ("second", g2))]).to_csv(ROOT / "data/results/p12_reread_first_shares.csv", index=False)
pd.crosstab(g1.rename("first_reading"), g2.rename("second_reading"), margins=True, margins_name="All").to_csv(ROOT / "data/results/p12_reread_first_cause3.csv")
F = F[F.patient_impact != "mislinked_non_spine"]
assert len(F) == 260
score(rows, "first", "clinically relevant (implant failure, surgical hazard or sterility)", F.patient_impact.isin(RELEVANT).values,
      F.patient_impact_2.isin(RELEVANT).values, positive=True)
score(rows, "first", "patient impact, five categories", F.patient_impact.values, F.patient_impact_2.values)
score(rows, "first", "design or software cause", F.true_cause.isin(DESIGN).values, F.true_cause_2.isin(DESIGN).values, positive=True)
score(rows, "first", "cause, seven categories", F.true_cause.values, F.true_cause_2.values)
pd.crosstab(F.patient_impact, F.patient_impact_2, margins=True, margins_name="All").to_csv(ROOT / "data/results/p12_reread_first_impact.csv")

A = pd.DataFrame(rows)
A.to_csv(ROOT / "data/results/p12_reread_agreement.csv", index=False)
print(A.to_string())
