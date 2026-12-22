"""Phase 1: build trimmed text excerpts of the summaries that the language-model reading step (Claude Haiku) processes.

Selects files the regex pass flagged (needs_agent) plus a fixed 10% sample of unflagged files, used to check the regex pass
against the model reading; files already listed in an existing slices.csv are skipped. Each excerpt keeps
the passages around predicate language (+-1,500 characters, merged), capped at 12,000 characters.
Usage: python code/p1_agent_inputs.py <parse_prefix> <text_dir> <label> [slice_size]
Writes data/derived/agent_input/<label>/K*.txt and data/derived/agent_input/<label>/slices.csv (k_number, slice, why);
a slice is a group of slice_size consecutive files (default 30) in K-number order.
"""
import re, sys, zlib
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CUE = re.compile(r"predicate|legally marketed|substantial(?:ly)? equivalen|510\s*\(?k\)?\s*summary|reference device", re.I)


def excerpt(t, cap=12000, pad=1500):
    t = re.sub(r"[ \t]+", " ", t)
    spans = []
    for m in CUE.finditer(t):
        s, e = max(0, m.start() - pad), min(len(t), m.end() + pad)
        if spans and s <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], e)
        else:
            spans.append([s, e])
    if not spans:
        return t[:cap]
    out = "\n[...]\n".join(t[s:e] for s, e in spans)
    return out[:cap]


def main():
    prefix, tdir, label = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
    size = int(sys.argv[4]) if len(sys.argv) > 4 else 30
    files = pd.read_csv(f"{prefix}_files.csv")
    flagged = files[files.needs_agent].assign(why=lambda d: d.reasons)
    clean = files[~files.needs_agent]
    # fixed 10% sample: CRC32 of the K number gives a deterministic, seed-free selection
    audit = clean[clean.k_number.map(lambda k: zlib.crc32(k.encode()) % 10 == 0)].assign(why="audit")
    sel = pd.concat([flagged, audit])[["k_number", "why"]]
    prior = ROOT / "data/derived/agent_input"
    seen = set()
    for f in prior.glob("*/slices.csv"):
        seen |= set(pd.read_csv(f).k_number)
    sel = sel[~sel.k_number.isin(seen)].sort_values("k_number").reset_index(drop=True)
    out = prior / label
    out.mkdir(parents=True, exist_ok=True)
    for k in sel.k_number:
        (out / f"{k}.txt").write_text(excerpt((tdir / f"{k}.txt").read_text(errors="ignore")))
    sel["slice"] = sel.index // size + 1
    sel.to_csv(out / "slices.csv", index=False)
    print(len(flagged), "flagged +", len(audit), "audit =", len(sel), "files in", sel.slice.max(), "slices")


if __name__ == "__main__":
    main()
