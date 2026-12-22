"""Phase 0: pick a stratified sample of 20 spine 510(k)s (one per chosen year, rotating class) and download their PDFs."""
import csv, random, time, subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
SRC = (Path(__file__).resolve().parents[1] / "data/external/device_intelligence/k510_classified_20260925.csv")
OUT = ROOT / "data/raw/pdf_sample"
UA = "Mozilla/5.0 (academic research; contact dkurland@brownhealth.org)"
YEARS = [1994, 1997, 1999, 2001, 2003, 2005, 2007, 2008, 2010, 2012, 2013, 2015, 2016, 2018, 2019, 2020, 2021, 2023, 2024, 2026]
rows = list(csv.DictReader(open(SRC)))
classes = sorted({r["cls"] for r in rows})
random.seed(20260925)
picks = []
for i, y in enumerate(YEARS):
    pool = [r for r in rows if r["year"] == str(y) and r["cls"] == classes[i % len(classes)]] or [r for r in rows if r["year"] == str(y)]
    picks.append(random.choice(pool))
with open(ROOT / "data/derived/sample20_20260925.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["k_number", "year", "cls", "applicant", "device_name", "url", "bytes"])
    for r in picks:
        k = r["k_number"]; yy = int(k[1:3])
        dirs = ["pdf"] if yy >= 90 or yy <= 1 else [f"pdf{yy}", "pdf"]
        dest = OUT / f"{k}.pdf"; got = None
        for d in dirs:
            url = f"https://www.accessdata.fda.gov/cdrh_docs/{d}/{k}.pdf"
            rc = subprocess.run(["curl", "-sf", "-A", UA, "-o", str(dest), url]).returncode
            time.sleep(0.5)
            if rc == 0: got = url; break
        w.writerow([k, r["year"], r["cls"], r["applicant"], r["device_name"], got or "", dest.stat().st_size if got else 0])
        print(k, r["year"], r["cls"], "ok" if got else "MISSING")
