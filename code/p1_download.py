"""Phase 1: download 510(k) summary PDFs from accessdata.fda.gov.

Usage: python code/p1_download.py tier1            # spine summaries listed as available (status 200) in data/derived/pdf_inventory_20260925.csv
       python code/p1_download.py tier2 <list.csv>  # predicates outside the spine set (CSV with a k_number column)

Two connections, a pause between requests, resumable (skips files already present with the expected size).
Files go to data/raw/pdf/ and are never edited. Manifest: data/raw/pdf_manifest_<tier>.csv (url, bytes, sha256).
"""
import csv, hashlib, sys, threading, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/raw/pdf"
OUT.mkdir(parents=True, exist_ok=True)
UA = "Mozilla/5.0 (academic research, predicate lineage study; contact dkurland@brownhealth.org)"
BASE = "https://www.accessdata.fda.gov/cdrh_docs/"


def urls_for(k):
    if not k.startswith("K"):
        return []
    yy = int(k[1:3])
    dirs = ["pdf"] if yy >= 76 or yy <= 1 else [f"pdf{yy}", "pdf"]
    return [f"{BASE}{d}/{k}.pdf" for d in dirs]


def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return 200, r.read()
        except urllib.error.HTTPError as e:
            if e.code in (404, 410):
                return e.code, b""
            time.sleep(5 * (attempt + 1))
        except Exception:
            time.sleep(5 * (attempt + 1))
    return -1, b""


def run(items, manifest):
    """items: list of (k_number, [candidate urls], expected_bytes or None)."""
    done = set()
    if manifest.exists():
        done = {r["k_number"] for r in csv.DictReader(open(manifest)) if r["status"] in ("200", "404")}
    new = not manifest.exists()
    lock = threading.Lock()
    with open(manifest, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["k_number", "url", "status", "bytes", "sha256"])

        def one(item):
            k, urls, expect = item
            dest = OUT / f"{k}.pdf"
            if dest.exists() and (expect is None or dest.stat().st_size == expect):
                data = dest.read_bytes()
                row = [k, "", 200, len(data), hashlib.sha256(data).hexdigest()]
            else:
                row = [k, "", 404, 0, ""]
                for url in urls:
                    st, data = fetch(url)
                    time.sleep(0.6)
                    if st == 200 and data[:4] == b"%PDF":
                        dest.write_bytes(data)
                        row = [k, url, 200, len(data), hashlib.sha256(data).hexdigest()]
                        break
                    row = [k, url, st, 0, ""]
            with lock:
                w.writerow(row)
                f.flush()

        todo = [it for it in items if it[0] not in done]
        print(len(todo), "to fetch", flush=True)
        with ThreadPoolExecutor(2) as ex:
            list(ex.map(one, todo))


def main():
    tier = sys.argv[1]
    if tier == "tier1":
        inv = [r for r in csv.DictReader(open(ROOT / "data/derived/pdf_inventory_20260925.csv")) if r["status"] == "200"]
        items = [(r["k_number"], [r["url"]], int(r["bytes"])) for r in inv]
    else:
        ks = [r["k_number"] for r in csv.DictReader(open(sys.argv[2]))]
        items = [(k, urls_for(k), None) for k in ks]
    run(items, ROOT / f"data/raw/pdf_manifest_{tier}.csv")


if __name__ == "__main__":
    main()
