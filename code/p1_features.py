"""Phase 1: clearance evidence features from summary text (regex; every file).

clinical_data: none_stated (summary says clinical data not needed / not applicable), some (clinical data or study
described), mixed (both), not_mentioned (neither; usual for bench-only spine submissions). performance: bench testing
reported, explicitly not provided, or unclear. Standards cited (ASTM F####, ISO #####). Materials and technology flags.

Usage: python code/p1_features.py <text_dir> <out_csv>
"""
import re, sys
from pathlib import Path
import pandas as pd

NONE_CLIN = re.compile(
    r"(?<![Nn]on-)(?<![Nn]on)(?<![Nn]on )\bclinical (?:data|testing|studies|study|evaluation|performance data)[^.]{0,60}?(?:(?:was|were|is|are) not (?:required|necessary|needed|provided|submitted|conducted|performed)|not applicable|n/?a\b)"
    r"|no clinical (?:data|date|testing|studies|study|trials?)|(?:summary of )?clinical (?:tests?|testing|data)\s*[:\-]?\s*\(?(?:not applicable|none|n/?a)\b"
    r"|did not (?:require|include) clinical|without clinical (?:data|testing)", re.I)
SOME_CLIN = re.compile(
    r"(?<![Nn]on-)(?<![Nn]on)(?<![Nn]on )(?<![Nn]o )\bclinical (?:data|study|studies|testing|trial|evaluation|outcomes?|literature)[^.]{0,80}?(?<!not )(?:was|were|is|are) (?:provided|submitted|presented|conducted|performed|used|included)"
    r"|(?:prospective|retrospective|multicenter|randomized)[^.]{0,40}(?:study|trial|patients)|\bIDE\b|\d+ (?:patients|subjects) (?:were|was|underwent|enrolled|implanted)", re.I)
NO_PERF = re.compile(r"performance (?:data|testing)[^.]{0,40}(?:was|were) not (?:provided|required|submitted)|no (?:new )?performance (?:data|testing)", re.I)
PERF = re.compile(r"ASTM F\s?\d{3,4}|static (?:and|&) dynamic|fatigue|compression[- ]shear|torsion|subsidence|axial pull|mechanical testing|bench testing|non-?clinical test", re.I)
ASTM = re.compile(r"ASTM\s*F\s?-?\s?(\d{3,4})")
ISO = re.compile(r"\bISO\s*(\d{4,5})")
MAT = {
    "peek": r"\bPEEK\b|polyether ?ether ?ketone",
    "titanium": r"titanium|Ti-?6Al-?4V|\bTi\b|ASTM F\s?136\b|ASTM F\s?67\b|ASTM F\s?1472",
    "cocr": r"cobalt[- ]chrom|\bCoCr|ASTM F\s?1537|ASTM F\s?90\b",
    "stainless": r"stainless steel|ASTM F\s?138\b",
    "additive": r"3D[- ]?print|additive(?:ly)? manufactur|\bEBM\b|electron beam melt|laser (?:powder bed|sinter|melt)|ASTM F\s?3001|ASTM F\s?2924",
    "porous": r"porous|trabecular|lattice",
    "ha_coating": r"hydroxyapatite|\bHA[- ]coat|HA coating",
    "expandable": r"expandable|expansion",
    "patient_specific": r"(?<!not )(?<!not a )(?<!non-)(?<!non)\bpatient[- ](?:specific|matched)",  # skip "not patient-matched"
    "navigation": r"navigat|robot|stereotax|image[- ]guid",
}
MAT = {k: re.compile(v, re.I) for k, v in MAT.items()}


def features(k, t):
    t = re.sub(r"\s+", " ", t)
    none_c, some_c = bool(NONE_CLIN.search(t)), bool(SOME_CLIN.search(t))
    # most spine summaries never mention clinical data; silence means a bench-only submission ("not_mentioned")
    clinical = "none_stated" if none_c and not some_c else "some" if some_c and not none_c else "mixed" if none_c else "not_mentioned"
    perf = "not_provided" if NO_PERF.search(t) else "bench" if PERF.search(t) else "unclear"
    row = dict(k_number=k, clinical_data=clinical, performance=perf,
               astm=";".join(sorted({"F" + m for m in ASTM.findall(t)})), iso=";".join(sorted(set(ISO.findall(t)))))
    row["n_astm"] = len(row["astm"].split(";")) if row["astm"] else 0
    row.update({f"mat_{k2}": bool(rx.search(t)) for k2, rx in MAT.items()})
    return row


def main():
    tdir, out = Path(sys.argv[1]), sys.argv[2]
    rows = [features(f.stem, f.read_text(errors="ignore")) for f in sorted(tdir.glob("K*.txt"))]
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(len(df), df.clinical_data.value_counts().to_dict(), df.performance.value_counts().to_dict())


if __name__ == "__main__":
    main()
