"""Phase 1: score the final predicate links against the independent validation reading (100 summaries read by a language model, Claude Sonnet).

Two definitions of a lineage link are scored:
- strict: predicates only (primary, additional, predicate, reference_predicate, context)
- lineage: strict plus earlier clearances of the same device (our own_prior; the reader's history)
Reader numbers pass the same checks as ours (valid K/DEN in the openFDA list or P + 6 digits; digits present in the text).
Outputs: data/results/p1_validation_summary.csv, data/results/p1_validation_disagreements.csv (for adjudication).
"""
import json, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from p1_merge import norm, valid, in_text  # noqa: E402

STRICT = {"primary", "additional", "predicate", "reference_predicate", "context"}
LINEAGE = STRICT | {"own_prior", "history"}


def main():
    s = pd.read_csv(ROOT / "data/derived/validation_sample_20260925.csv")
    s["era"] = pd.cut(s.year, [1989, 2001, 2007, 2013, 2019, 2027], labels=["1990-01", "2002-07", "2008-13", "2014-19", "2020-26"]).astype(str)
    links = pd.read_csv(ROOT / "data/derived/links_final.csv")
    val = []
    for f in sorted((ROOT / "data/derived/validation_output").glob("reading_*.json")):
        for o in json.load(open(f)):
            k = o["k_number"]
            for p in o.get("predicates") or []:
                n = norm(p.get("number"))
                if n and n != k and valid(n) and in_text(k, n):
                    val.append(dict(subject=k, number=n, role=str(p.get("role", "predicate")).lower()))
            if not o.get("predicates") and o.get("predicate_names"):
                val.append(dict(subject=k, number=None, role="names_only"))
    v = pd.DataFrame(val)
    read = set(v.subject) | {o["k_number"] for f in (ROOT / "data/derived/validation_output").glob("reading_*.json") for o in json.load(open(f))}
    s = s[s.k_number.isin(read)]
    rows, dis = [], []
    for defn, roles in [("strict", STRICT), ("lineage", LINEAGE)]:
        for r in s.itertuples():
            ours = set(links[(links.subject == r.k_number) & links.role.isin(roles)].number)
            theirs = set(v[(v.subject == r.k_number) & v.role.isin(roles)].number.dropna())
            rows.append(dict(defn=defn, k_number=r.k_number, era=r.era, ocr=r.ocr, ours=len(ours), theirs=len(theirs),
                             both=len(ours & theirs), names_only=bool(((v.subject == r.k_number) & (v.role == "names_only")).any())))
            if defn == "lineage":
                for n in ours - theirs:
                    dis.append(dict(k_number=r.k_number, number=n, side="ours_only",
                                    our_role=links[(links.subject == r.k_number) & (links.number == n)].role.iloc[0]))
                for n in theirs - ours:
                    dis.append(dict(k_number=r.k_number, number=n, side="reader_only",
                                    reader_role=v[(v.subject == r.k_number) & (v.number == n)].role.iloc[0]))
    d = pd.DataFrame(rows)
    out = []
    groups = []
    for a in ["strict", "lineage"]:
        da = d[d.defn == a]
        groups.append((a, "all", da))
        groups += [(a, f"ocr={o}", da[da.ocr == o]) for o in [False, True]]
        groups += [(a, f"era={e}", da[da.era == e]) for e in sorted(da.era.unique())]
    for defn, grp, g in groups:
        tp, o_, t_ = g.both.sum(), g.ours.sum(), g.theirs.sum()
        out.append(dict(defn=defn, group=grp, files=len(g), links_ours=o_, links_reader=t_, agree=tp,
                        precision=round(tp / o_, 3) if o_ else None, recall=round(tp / t_, 3) if t_ else None,
                        files_exact=int(((g.both == g.ours) & (g.both == g.theirs)).sum())))
    pd.DataFrame(out).to_csv(ROOT / "data/results/p1_validation_summary.csv", index=False)
    pd.DataFrame(dis).to_csv(ROOT / "data/results/p1_validation_disagreements.csv", index=False)
    print(pd.DataFrame(out).to_string(index=False))
    print(len(dis), "disagreements written to data/results/p1_validation_disagreements.csv")


if __name__ == "__main__":
    main()
