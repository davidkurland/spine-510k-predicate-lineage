"""Phase 1: parse predicate citations from extracted 510(k) summary text (regex pass with repairs and roles).

For each text file: find K/P/DEN numbers (repairing OCR splits and I/l/O swaps), check them against the openFDA 510(k)
list, assign a role from the nearest preceding role cue (primary / additional / reference / predicate), and flag files
a language-model reader (Claude Haiku) should read (needs_agent).

Usage: python code/p1_parse.py <text_dir> <out_prefix>
Outputs: <out_prefix>_links.csv (one row per subject-predicate link) and <out_prefix>_files.csv (one row per file).
"""
import csv, re, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REF = pd.read_csv(ROOT / "data/derived/k510_reference_20260923.csv", usecols=["k_number", "decision_date"])
KNOWN = set(REF.k_number)

# A number token: prefix, then 6 digit-like characters possibly split by single spaces (OCR), e.g. "K08 1107", "KI 12037"
TOKEN = re.compile(r"(?<![A-Za-z0-9])(DEN|K|P)\s?((?:[0-9IlO|]\s?){5}[0-9IlO|])(?![0-9])")
BARE = re.compile(r"\((\d{6})\)")  # "(172185)": K number printed without its prefix
FIX = str.maketrans({"I": "1", "l": "1", "|": "1", "O": "0"})

PRED_CUE = re.compile(r"predicate|legally[- ]marketed|substantial(?:ly)? equivalen|identical to|same as .{0,40}cleared", re.I)
ROLE_CUES = [
    ("reference_predicate", re.compile(r"reference predicates?", re.I)),  # sponsor wording; kept as a predicate, flagged
    ("reference", re.compile(r"reference devices?", re.I)),
    ("primary", re.compile(r"primary predicate", re.I)),
    ("additional", re.compile(r"(?:additional|secondary|other) predicate", re.I)),
    ("predicate", re.compile(r"predicate device|predicate\(s\)|predicates?:|legally marketed (?:predicate )?device|substantially equivalent to|equivalence to", re.I)),
]
NAME_ONLY = re.compile(r"(similar|various) (previously )?(cleared|marketed|legally marketed) (devices|systems)|equivalent to itself", re.I)


def tokens(t):
    for m in TOKEN.finditer(t):
        pre, raw = m.group(1), m.group(2)
        digits = re.sub(r"\s", "", raw).translate(FIX)
        repaired = raw != digits
        if not digits.isdigit():
            continue
        yield m.start(), m.end(), pre + digits, repaired


def role_at(t, pos):
    """Nearest role cue within 600 characters before pos."""
    best, best_pos = None, -1
    window = t[max(0, pos - 600):pos]
    for role, rx in ROLE_CUES:
        for m in rx.finditer(window):
            # a generic cue inside "Additional Predicate Devices" or "Reference Predicates" belongs to the specific cue
            if role == "predicate" and re.search(r"(primary|additional|secondary|other|reference)\s*$", window[max(0, m.start() - 15):m.start()], re.I):
                continue
            if m.start() > best_pos:
                best, best_pos = role, m.start()
    return best


def parse(k, t):
    t = re.sub(r"[ \t]+", " ", t)
    links = {}
    for s, e, num, repaired in tokens(t):
        if num == k:
            continue
        near = PRED_CUE.search(t[max(0, s - 500): e + 150])
        if not near:
            continue
        role = role_at(t, s) or "context"
        valid = num in KNOWN if num.startswith(("K", "DEN")) else True
        prev = links.get(num)
        rank = {"primary": 0, "additional": 1, "reference_predicate": 2, "predicate": 3, "reference": 4, "context": 5}
        if prev is None or rank[role] < rank[prev["role"]]:
            links[num] = dict(subject=k, number=num, role=role, repaired=repaired, valid=valid,
                              snippet=t[max(0, s - 80): e + 40].replace("\n", " ")[:160])
    # K numbers printed without a prefix inside a predicate passage
    for m in BARE.finditer(t):
        num = "K" + m.group(1)
        if num != k and num not in links and num in KNOWN and PRED_CUE.search(t[max(0, m.start() - 300): m.end()]):
            links[num] = dict(subject=k, number=num, role=role_at(t, m.start()) or "context", repaired=True, valid=True,
                              snippet=t[max(0, m.start() - 80): m.end() + 40].replace("\n", " ")[:160])
    return list(links.values()), bool(NAME_ONLY.search(t))


def main():
    tdir, prefix = Path(sys.argv[1]), sys.argv[2]
    stats = {}
    sp = ROOT / "data/derived/extract_stats.csv"
    if sp.exists():
        stats = {r["k_number"]: r for r in csv.DictReader(open(sp))}
    all_links, files = [], []
    for f in sorted(tdir.glob("K*.txt")):
        k = f.stem
        t = f.read_text(errors="ignore")
        links, name_only = parse(k, t)
        all_links += links
        preds = [l for l in links if l["role"] != "reference"]
        st = stats.get(k, {})
        ocr = int(st.get("ocr_pages") or 0)
        reasons = []
        if not preds:
            reasons.append("no_predicates")
        if name_only:
            reasons.append("name_only_language")
        if any(not l["valid"] for l in links):
            reasons.append("invalid_number")
        if ocr and any(l["repaired"] for l in links):
            reasons.append("ocr_repaired")
        if ocr and len(preds) >= 6:
            reasons.append("ocr_long_list")
        if all(l["role"] == "context" for l in preds) and preds:
            reasons.append("no_role_cue")
        files.append(dict(k_number=k, chars=len(t), ocr_pages=ocr, n_links=len(links), n_predicates=len(preds),
                          n_reference=sum(l["role"] == "reference" for l in links),
                          n_invalid=sum(not l["valid"] for l in links), name_only=name_only,
                          needs_agent=bool(reasons), reasons=";".join(reasons)))
    pd.DataFrame(all_links).to_csv(f"{prefix}_links.csv", index=False)
    fd = pd.DataFrame(files)
    fd.to_csv(f"{prefix}_files.csv", index=False)
    print(len(fd), "files;", len(all_links), "links;", int(fd.needs_agent.sum()), "flagged for language-model reading")
    print(fd.reasons.str.split(";").explode().value_counts().to_dict())


if __name__ == "__main__":
    main()
