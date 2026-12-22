"""Phase 1: merge regex links, language-model reader outputs (Claude Haiku) and resolved names into links_final.csv.

Rules
- Every parsed file keeps its valid regex links (roles primary/additional/predicate/reference_predicate/context/reference).
- For files the language-model reader read: add reader predicates the regex missed; the reader's role wins when both found
  a number; numbers the reader labels history become own_prior (earlier clearance of the same device) and numbers it labels
  reference keep the reference role. K and DEN numbers must exist in the openFDA list.
- Names the reader could not number are written to data/derived/names_to_resolve.csv, resolved by p1_resolve_names.py into
  data/derived/names_resolved.csv, and joined on a second run of this script with source "name".
- Audit files (the fixed 10% sample of files the regex pass did not flag): regex-vs-reader agreement is written to
  data/results/p1_audit_agreement.csv before the union.
- Diagnostic outputs: data/derived/agent_features.csv (the reader's clinical_data, standards and materials fields) and
  data/derived/agent_numbers_not_in_text.csv (reader numbers dropped because they are absent from the subject's text).

Usage: python code/p1_merge.py <parse_prefix> [<parse_prefix> ...]
Reads data/derived/agent_output/*/*.json and data/derived/names_resolved.csv (if present).
"""
import json, re, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REF = set(pd.read_csv(ROOT / "data/derived/k510_reference_20260923.csv", usecols=["k_number"]).k_number)
PRED = {"primary", "additional", "predicate", "reference_predicate", "context"}
FIX = str.maketrans({"I": "1", "l": "1", "|": "1", "O": "0", "o": "0"})


def norm(num):
    s = re.sub(r"[\s\-]", "", str(num)).upper()
    m = re.match(r"^(DEN|K|P)([0-9IlO|]{6})", s)
    if not m:
        return None
    return m.group(1) + m.group(2).translate(FIX)


_TEXT = {}


def in_text(k, n):
    """Reader numbers must appear in the subject's own text (guards against numbers carried over from other files)."""
    if k not in _TEXT:
        p = ROOT / "data/derived/text" / f"{k}.txt"
        t = p.read_text(errors="ignore") if p.exists() else ""
        _TEXT[k] = re.sub(r"\s", "", t).upper().translate(FIX)
    return n[-6:] in _TEXT[k]


def valid(n):
    return bool(n) and (n in REF if n.startswith(("K", "DEN")) else bool(re.fullmatch(r"P\d{6}", n)))


SELF = re.compile(r"equivalent to itself|currently marketed|previously cleared|previously marketed|modification (?:of|to) (?:the|its)", re.I)
GENERIC = set("system systems spinal spine device devices implant implants the and of for with set instruments instrument".split())


def self_links(subjects, links):
    """Clearances with no predicate found that say they modify or equal themselves (or are Special 510(k)s): link to the
    same corporate parent's most recent earlier clearance whose device name shares >= half its distinctive tokens."""
    from spineintel import companies
    ref = pd.read_csv(ROOT / "data/derived/k510_reference_20260923.csv", dtype=str)
    ref["tok"] = ref.device_name.map(lambda s: {w for w in re.findall(r"[a-z0-9]+", str(s).lower()) if w not in GENERIC and len(w) > 1})
    ref["par"] = ref.applicant.fillna("").map(lambda a: (companies.parent(a) or [companies.norm(a)])[0])
    r = ref.set_index("k_number")
    have = set(links[links.role.isin(PRED | {"own_prior"})].subject)
    rows = []
    for k in subjects:
        if k in have or k not in r.index:
            continue
        p = ROOT / "data/derived/text" / f"{k}.txt"
        t = p.read_text(errors="ignore") if p.exists() else ""
        if not (SELF.search(t) or r.clearance_type[k] == "Special"):
            continue
        s = r.loc[k]
        c = ref[(ref.par == s.par) & (ref.decision_date < s.decision_date) & (ref.k_number != k)]
        c = c.assign(j=c.tok.map(lambda x: len(x & s.tok) / len(x | s.tok) if (x | s.tok) else 0))
        c = c[c.j >= 0.5]
        c = c[c.j >= c.j.max() - 0.1].sort_values("decision_date", ascending=False)  # best-matching names, then latest
        if len(c):
            rows.append(dict(subject=k, number=c.iloc[0].k_number, role="own_prior", source="self_name"))
    print(len(rows), "own-prior links added by name for clearances with no predicate found")
    return pd.DataFrame(rows, columns=["subject", "number", "role", "source"])


def main():
    prefixes = sys.argv[1:]
    regex = pd.concat([pd.read_csv(f"{p}_links.csv") for p in prefixes], ignore_index=True)
    files = pd.concat([pd.read_csv(f"{p}_files.csv") for p in prefixes], ignore_index=True).drop_duplicates("k_number", keep="last")
    regex = regex[regex.valid].drop_duplicates(["subject", "number"], keep="last")
    regex["source"] = "regex"

    slices = pd.concat([pd.read_csv(f) for f in (ROOT / "data/derived/agent_input").glob("*/slices.csv")], ignore_index=True)
    why = dict(zip(slices.k_number, slices.why))
    agent_rows, names, feats, bad, not_in_text = [], [], [], 0, []
    for f in sorted((ROOT / "data/derived/agent_output").glob("*/*.json")):
        for o in json.load(open(f)):
            k = o.get("k_number")
            feats.append({kk: o.get(kk) for kk in ["k_number", "clinical_data", "standards", "materials", "confidence", "note"]})
            for p in o.get("predicates") or []:
                n = norm(p.get("number"))
                if n == k:
                    continue
                if not valid(n):
                    bad += 1
                    continue
                if not in_text(k, n):
                    not_in_text.append(dict(subject=k, number=n, file=f.name))
                    continue
                role = str(p.get("role", "predicate")).lower()
                role = "own_prior" if role == "history" else role  # earlier clearance of the same device: a lineage edge
                agent_rows.append(dict(subject=k, number=n, role=role, source="agent"))
            for nm in o.get("predicate_names") or []:
                names.append(dict(subject=k, name=nm.get("name"), applicant=nm.get("applicant") or ""))
    agent = pd.DataFrame(agent_rows, columns=["subject", "number", "role", "source"]).drop_duplicates(["subject", "number"])
    pd.DataFrame(not_in_text, columns=["subject", "number", "file"]).to_csv(ROOT / "data/derived/agent_numbers_not_in_text.csv", index=False)
    print(len(not_in_text), "agent numbers dropped: not in the subject's own text")
    pd.DataFrame(feats).to_csv(ROOT / "data/derived/agent_features.csv", index=False)
    pd.DataFrame(names, columns=["subject", "name", "applicant"]).to_csv(ROOT / "data/derived/names_to_resolve.csv", index=False)

    # audit agreement (regex alone vs the language-model reader, predicates only)
    aud = [k for k, w in why.items() if w == "audit" and k in set(agent.subject)]
    rows = []
    for k in aud:
        r = set(regex[(regex.subject == k) & regex.role.isin(PRED)].number)
        a = set(agent[(agent.subject == k) & agent.role.isin(PRED)].number)
        rows.append(dict(k_number=k, regex=len(r), agent=len(a), both=len(r & a), regex_only=";".join(sorted(r - a)), agent_only=";".join(sorted(a - r))))
    pd.DataFrame(rows).to_csv(ROOT / "data/results/p1_audit_agreement.csv", index=False)

    # union with the reader's roles winning
    m = regex.merge(agent[["subject", "number", "role"]], on=["subject", "number"], how="outer", suffixes=("_rx", "_ag"), indicator=True)
    m["role"] = m.role_ag.fillna(m.role_rx)
    m["source"] = m["_merge"].map({"left_only": "regex", "right_only": "agent", "both": "both"})
    out = m[["subject", "number", "role", "source"]]
    rp = ROOT / "data/derived/names_resolved.csv"
    if rp.exists():
        rn = pd.read_csv(rp)
        rn = rn[rn.status == "resolved"].assign(role="predicate", source="name")[["subject", "number", "role", "source"]]
        out = pd.concat([out, rn[~rn.set_index(["subject", "number"]).index.isin(out.set_index(["subject", "number"]).index)]])
    out = out[out.subject != out.number]
    out = pd.concat([out, self_links(files.k_number, out)])
    out.to_csv(ROOT / "data/derived/links_final.csv", index=False)
    files[["k_number"]].to_csv(ROOT / "data/derived/parsed_subjects.csv", index=False)
    print(len(out), "links;", out.source.value_counts().to_dict(), out.role.value_counts().to_dict())
    print(len(agent), "agent links;", bad, "agent numbers dropped as invalid;", len(names), "names to resolve;", len(rows), "audit files scored")
    if rows:
        a = pd.DataFrame(rows)
        print(f"audit: regex {a.regex.sum()}, agent {a.agent.sum()}, both {a.both.sum()}; regex recall vs agent {a.both.sum() / max(a.agent.sum(), 1):.1%}")


if __name__ == "__main__":
    main()
