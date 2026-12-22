"""Phase 0: inventory 510(k) summary PDFs with HEAD requests only (no downloads).

For every spine clearance in the shared spine device dataset (k510_classified_20260925.csv), find the accessdata.fda.gov
PDF URL and its size. Output: data/derived/pdf_inventory_20260925.csv (k_number, year, cls, url, status, bytes, content_type).
"""
import csv, threading, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = (Path(__file__).resolve().parents[1] / "data/external/device_intelligence/k510_classified_20260925.csv")
OUT = ROOT / "data/derived/pdf_inventory_20260925.csv"
UA = "Mozilla/5.0 (academic research; contact dkurland@brownhealth.org)"
BASE = "https://www.accessdata.fda.gov/cdrh_docs/"


def candidates(k):
    yy = int(k[1:3])
    # K-number years 1990-2001 sit in cdrh_docs/pdf/; 2002 onward in pdf{YY}/ (YY from the K number, not decision year)
    dirs = ["pdf"] if yy >= 90 or yy <= 1 else [f"pdf{yy}", "pdf"]
    return [f"{BASE}{d}/{k}.pdf" for d in dirs]


def head(url):
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": UA})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, int(r.headers.get("Content-Length") or 0), r.headers.get("Content-Type", "")
        except urllib.error.HTTPError as e:
            if e.code in (404, 410):
                return e.code, 0, ""
            time.sleep(2 * (attempt + 1))
        except Exception:
            time.sleep(2 * (attempt + 1))
    return -1, 0, ""


def main():
    rows = list(csv.DictReader(open(SRC)))
    done = set()
    if OUT.exists():
        done = {r["k_number"] for r in csv.DictReader(open(OUT))}
    new = not OUT.exists()
    with open(OUT, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["k_number", "year", "cls", "url", "status", "bytes", "content_type"])
        lock = threading.Lock()

        def one(r):
            k = r["k_number"]
            res = None
            for url in candidates(k):
                st, n, ct = head(url)
                time.sleep(0.5)
                res = (url, st, n, ct)
                if st == 200:
                    break
            with lock:
                w.writerow([k, r["year"], r["cls"], *res])
                f.flush()

        todo = [r for r in rows if r["k_number"] not in done]
        print(len(todo), "to check", flush=True)
        with ThreadPoolExecutor(4) as ex:  # ~4-6 requests/s in total
            list(ex.map(one, todo))

if __name__ == "__main__":
    main()
