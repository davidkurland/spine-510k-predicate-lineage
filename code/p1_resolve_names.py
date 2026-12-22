"""Phase 1: resolve predicates named without a number (predicate_names field of the language-model reader output) to K numbers.

Candidates: openFDA 510(k) records decided before the subject's decision date that share a distinctive name token other
than the applicant's own name. Score = Jaccard overlap of distinctive name tokens + 0.2 x overlap of full name tokens
+ 0.3 if the applicant matches (same corporate parent or shared name token). Accept the best match when its Jaccard
overlap is >= 0.4, its score is >= 0.6 and it beats the best differently named runner-up by >= 0.1; among clearances of
the same device name, take the most recent one before the subject. Everything else gets status no_tokens, no_candidate
or ambiguous and is reported.
Usage: python code/p1_resolve_names.py <names_csv: subject,name,applicant> <out_csv>
"""
import re, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
from spineintel import companies

GENERIC = set("system systems spinal spine device devices implant implants the and of for with fixation plate plates cage "
              "cages screw screws rod rods set instruments instrument inc llc ltd corp corporation co company medical usa "
              "interbody fusion anterior posterior cervical lumbar thoracic body vertebral".split())


def toks(s):
    return {w for w in re.findall(r"[a-z0-9]+", str(s).lower()) if w not in GENERIC and len(w) > 1}


def full_toks(s):
    return {w for w in re.findall(r"[a-z0-9]+", str(s).lower()) if len(w) > 1 and w not in {"the", "and", "of", "for", "with", "inc", "llc"}}


def main():
    names, out = pd.read_csv(sys.argv[1]), sys.argv[2]
    ref = pd.read_csv(f"{ROOT}/data/derived/k510_reference_20260923.csv", dtype=str)
    ref["tok"] = ref.device_name.map(toks)
    ref["applicant"] = ref.applicant.fillna("")
    ref["par"] = ref.applicant.map(lambda a: companies.parent(a)[0] if companies.parent(a) else None)
    date = dict(zip(ref.k_number, ref.decision_date))
    rows = []
    for r in names.itertuples():
        nt, sub_date = toks(r.name), date.get(r.subject, "9999")
        if not nt:
            rows.append(dict(subject=r.subject, name=r.name, applicant=r.applicant, number=None, score=0, status="no_tokens"))
            continue
        c = ref[(ref.decision_date < sub_date) & ref.tok.map(lambda t: bool(t & nt))].copy()
        if c.empty:
            rows.append(dict(subject=r.subject, name=r.name, applicant=r.applicant, number=None, score=0, status="no_candidate"))
            continue
        # a match must share a word other than the company's own name ("DePuy Mountaineer" is not "DePuy Set Screw")
        c = c[c.apply(lambda x: bool((x.tok & nt) - toks(x.applicant)), axis=1)]
        if c.empty:
            rows.append(dict(subject=r.subject, name=r.name, applicant=r.applicant, number=None, score=0, status="no_candidate"))
            continue
        full = full_toks(r.name)
        c["jac"] = c.tok.map(lambda t: len(t & nt) / len(t | nt))
        # device-type words (plate, cage, interbody...) break ties between same-brand product lines
        c["score"] = c.jac + 0.2 * c.device_name.map(lambda s: len(full_toks(s) & full) / max(len(full_toks(s) | full), 1))
        ap = str(r.applicant or "")
        if ap and ap != "nan":
            p = companies.parent(ap)
            at = toks(ap)
            c["score"] += c.apply(lambda x: 0.3 if (p and x.par == p[0]) or (at & toks(x.applicant)) else 0, axis=1)
        c = c.sort_values(["score", "decision_date"], ascending=[False, False])
        best = c.iloc[0]
        runner = c[c.device_name.str.upper() != str(best.device_name).upper()].score.max() if len(c) > 1 else 0
        ok = best.jac >= 0.4 and best.score >= 0.6 and (pd.isna(runner) or best.score - runner >= 0.1)
        rows.append(dict(subject=r.subject, name=r.name, applicant=r.applicant, number=best.k_number if ok else None,
                         matched_name=best.device_name, matched_applicant=best.applicant, score=round(best.score, 2),
                         status="resolved" if ok else "ambiguous"))
    d = pd.DataFrame(rows)
    d.to_csv(out, index=False)
    print(len(d), d.status.value_counts().to_dict())


if __name__ == "__main__":
    main()
