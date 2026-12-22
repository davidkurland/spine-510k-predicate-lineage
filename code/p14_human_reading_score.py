"""Score the human readers' workbooks against the two model readings and the predicate extraction.

Each reader's workbook is data/derived/human_reading/reading_<initials>.xlsx (cause, confidence and predicate-number
columns only).
Part A  the 110 predicate design-recall events. The reader's cause and confidence are scored against the first and the
        blind second model reading on the three measures of code/p12_reread_agreement.py (confirmed design, design or
        software at any confidence, seven cause categories), with Cohen's kappa and a 95% interval from 2,000 resamples.
Part B  40 validation summaries. K, P and DEN numbers are read from the reader's cells and pass the same checks as the
        extraction (code/p1_validate.py). strict = the predicate column; lineage = predicate plus reference-or-history
        column. Scored against our links and against the model validation reading for the same 40 summaries.
With two readers present the script also scores reader against reader.

Usage: python code/p14_human_reading_score.py
Output: data/results/p14_human_partA_agreement.csv, data/results/p14_human_partA_cause_<reader>.csv (reader in rows, each model reading
in columns), data/results/p14_human_partA_rows.csv, data/results/p14_human_partB_summary.csv, data/results/p14_human_partB_disagreements.csv."""
import argparse, json, re, sys
from pathlib import Path
import numpy as np
import openpyxl
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from p1_merge import norm, valid, in_text  # noqa: E402
from p1_validate import STRICT, LINEAGE  # noqa: E402

argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
RAW, I, OUT = ROOT / "data/derived/human_reading", ROOT / "data/derived", ROOT / "data/results"
DESIGN = ["design", "software"]
CATS = ["design", "manufacturing", "labeling", "sterility_packaging", "software", "supplier_component", "unclear"]
rng = np.random.default_rng(20261220)
# Readers copied numbers as the PDF shows them, so scanned-text artifacts are repaired as the extraction repairs them:
# a space inside the number, l or I for 1, O for 0, and a bare six-digit number in brackets (read as K).
NUM = re.compile(r"\b(DEN|K|P)\s*-?\s*([0-9lIO](?:\s?[0-9lIO]){5})\b|\((\d{6})\)")


def numbers(cell):
    out = []
    for m in NUM.finditer(str(cell or "")):
        raw = m.group(0)
        n = "K" + m.group(3) if m.group(3) else m.group(1).upper() + re.sub(r"\s", "", m.group(2)).translate(str.maketrans("lIO", "110"))
        out.append((n, re.sub(r"[\s()-]", "", raw).upper() != n))
    return out


def kappa(a, b):
    cats = np.union1d(a, b)
    po = np.mean(a == b)
    pe = sum(np.mean(a == c) * np.mean(b == c) for c in cats)
    return np.nan if pe == 1 else (po - pe) / (1 - pe)


def score(rows, pair, measure, a, b, positive=False):
    a, b = np.asarray(a), np.asarray(b)
    n = len(a)
    boots = [kappa(a[ix], b[ix]) for ix in (rng.integers(0, n, n) for _ in range(2000))]
    r = dict(pair=pair, measure=measure, records=n, agree=int((a == b).sum()), agree_pct=round(100 * np.mean(a == b), 1),
             kappa=round(kappa(a, b), 2), kappa_lo=round(np.nanquantile(boots, 0.025), 2), kappa_hi=round(np.nanquantile(boots, 0.975), 2))
    if positive:
        r.update(a_yes=int(a.sum()), a_pct=round(100 * a.mean(), 1), b_yes=int(b.sum()), b_pct=round(100 * b.mean(), 1),
                 both_yes=int((a & b).sum()), a_only=int((a & ~b).sum()), b_only=int((~a & b).sum()), neither=int((~a & ~b).sum()))
    rows.append(r)


def sheet(wb, start):
    ws = next(w for w in wb if w.title.startswith(start))
    rows = list(ws.iter_rows(values_only=True))
    return pd.DataFrame(rows[1:], columns=[str(c) for c in rows[0]])


readers = {}
for f in sorted(RAW.glob("reading_*.xlsx")):
    readers[f.stem.split("_")[1]] = f  # one workbook per reader
assert readers, "no workbook in data/derived/human_reading"
G = pd.read_csv(I / "p12_reread_design.csv")
ok = lambda cause, conf: (cause.isin(DESIGN) & conf.isin(["high", "medium"])).values
sample = pd.read_csv(ROOT / "data/derived/human_reading/part_b_sample.csv").k_number.tolist()
links = pd.read_csv(I / "links_final.csv")
model = []
for f in sorted((I / "validation_output").glob("reading_*.json")):
    for o in json.load(open(f)):
        for p in o.get("predicates") or []:
            n = norm(p.get("number"))
            if n and n != o["k_number"] and valid(n) and in_text(o["k_number"], n):
                model.append(dict(subject=o["k_number"], number=n, role=str(p.get("role", "predicate")).lower()))
model = pd.DataFrame(model)

arows, brows, dis, wide = [], [], [], G[["product_res_number", "root_cause", "true_cause", "confidence", "true_cause_2", "confidence_2"]].copy()
partb = {}
for name, f in readers.items():
    wb = openpyxl.load_workbook(f, data_only=True)
    # ------------------------------------------------------------ Part A
    A = sheet(wb, "Part A")[["recall_number", "cause", "confidence", "note"]].rename(columns={"recall_number": "product_res_number"})
    A["cause"], A["confidence"] = A.cause.str.strip().str.lower(), A.confidence.str.strip().str.lower()
    assert len(A) == 110 and A.product_res_number.is_unique and A.cause.isin(CATS).all() and A.confidence.isin(["high", "medium", "low"]).all(), name
    M = G.merge(A, on="product_res_number", validate="1:1", suffixes=("", "_h"))
    assert len(M) == 110
    h = ok(M.cause, M.confidence_h)
    for tag, cause, conf in (("first model reading", M.true_cause, M.confidence), ("second model reading", M.true_cause_2, M.confidence_2)):
        pair = f"{name} vs {tag}"
        score(arows, pair, "confirmed design (design or software, high or medium confidence)", h, ok(cause, conf), True)
        score(arows, pair, "design or software, any confidence", M.cause.isin(DESIGN).values, cause.isin(DESIGN).values, True)
        score(arows, pair, "cause, seven categories", M.cause.values, cause.values)
    pd.concat([pd.crosstab(M.cause, M.true_cause, margins=True, margins_name="All").add_prefix("first_"),
               pd.crosstab(M.cause, M.true_cause_2, margins=True, margins_name="All").add_prefix("second_")], axis=1).fillna(0).astype(int).to_csv(
        OUT / f"p14_human_partA_cause_{name}.csv")
    wide = wide.merge(A.rename(columns={c: f"{c}_{name}" for c in ("cause", "confidence", "note")}), on="product_res_number")
    # ------------------------------------------------------------ Part B
    if not any(w.title.startswith("Part B") for w in wb):  # a reader who read Part A only
        continue
    B = sheet(wb, "Part B")
    assert sorted(B.k_number) == sorted(sample), name
    hum = []
    for r in B.itertuples(index=False):
        k = r[1]
        for col, role in ((3, "predicate"), (4, "history")):
            for n, repaired in numbers(r[col]):
                n = norm(n)
                hum.append(dict(subject=k, number=n, role=role, repaired=repaired, kept=bool(n and n != k and valid(n) and in_text(k, n))))
    hum = pd.DataFrame(hum)
    partb[name] = hum
    kept = hum[hum.kept].drop_duplicates(["subject", "number"])
    for other, T in (("our extraction", links), ("model validation reading", model)):
        for defn, roles in (("strict", STRICT), ("lineage", LINEAGE)):
            tp = o_ = t_ = exact = 0
            for k in sample:
                ours = set(T[(T.subject == k) & T.role.isin(roles)].number)
                theirs = set(kept[(kept.subject == k) & kept.role.isin(roles)].number)
                tp, o_, t_ = tp + len(ours & theirs), o_ + len(ours), t_ + len(theirs)
                exact += ours == theirs
                if defn == "lineage" and other == "our extraction":
                    dis += [dict(reader=name, k_number=k, number=n, side="ours_only", our_role=T[(T.subject == k) & (T.number == n)].role.iloc[0],
                                 our_source=T[(T.subject == k) & (T.number == n)].source.iloc[0] if "source" in T else None,
                                 reader_wrote_names=bool(str(B[B.k_number == k].iloc[0, 5] or "").strip() not in ("", "N/A")))
                            for n in sorted(ours - theirs)]
                    dis += [dict(reader=name, k_number=k, number=n, side="reader_only") for n in sorted(theirs - ours)]
            brows.append(dict(reader=name, against=other, defn=defn, files=len(sample), links_other=o_, links_reader=t_, agree=tp,
                              precision=round(tp / o_, 3), recall=round(tp / t_, 3), files_exact=int(exact),
                              reader_numbers_written=len(hum), reader_numbers_repaired=int(hum.repaired.sum()),
                              reader_numbers_dropped=int((~hum.kept).sum()),
                              rows_no_number=int(len(sample) - kept.subject.nunique())))

from itertools import combinations
for a, b in combinations(list(readers), 2):
    ca, cb, fa, fb = (wide[f"cause_{a}"], wide[f"cause_{b}"], wide[f"confidence_{a}"], wide[f"confidence_{b}"])
    pair = f"{a} vs {b}"
    score(arows, pair, "confirmed design (design or software, high or medium confidence)", ok(ca, fa), ok(cb, fb), True)
    score(arows, pair, "design or software, any confidence", ca.isin(DESIGN).values, cb.isin(DESIGN).values, True)
    score(arows, pair, "cause, seven categories", ca.values, cb.values)
pd.DataFrame(arows).to_csv(OUT / "p14_human_partA_agreement.csv", index=False)
wide.to_csv(OUT / "p14_human_partA_rows.csv", index=False)
pd.DataFrame(brows).to_csv(OUT / "p14_human_partB_summary.csv", index=False)
pd.DataFrame(dis).to_csv(OUT / "p14_human_partB_disagreements.csv", index=False)
pd.set_option("display.width", 250)
print(pd.DataFrame(arows).to_string(index=False))
print(pd.DataFrame(brows).to_string(index=False))
print(len(dis), "Part B disagreements with our extraction")
