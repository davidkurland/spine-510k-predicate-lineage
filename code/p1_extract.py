"""Phase 1: extract text from every downloaded summary PDF (incremental; skips files already extracted).

Text layer via pypdfium2; any page with < 150 non-space characters is OCRed with macOS Vision (ocrmac, 300 dpi).
Pages are separated by form feeds. Output: data/derived/text/K*.txt and data/derived/extract_stats.csv
(k_number, pages, ocr_pages, chars, seconds, error).
Usage: python code/p1_extract.py [n_workers] [redo_list.txt]   (redo_list: K numbers to extract again, one per line)
"""
import csv, re, sys, time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "data/raw/pdf"
TXT = ROOT / "data/derived/text"
TXT.mkdir(parents=True, exist_ok=True)
STATS = ROOT / "data/derived/extract_stats.csv"


SHIFTED = re.compile(r"\b(?:WKH|DQG|GHYLFH|SUHGLFDWH|VSLQDO|6\\VWHP)\b")  # 'the', 'and', 'device', 'predicate', 'spinal', 'System' shifted by 29
COMMON = re.compile(r"\b(?:the|and|of|to|for|with|device|system|is|in|or|a|this|that|be|are|by)\b", re.I)


def garbled(pt):
    """Text layers with a broken font map (e.g. every character shifted by 29: 'WKH' = 'the') pass a length test but
    carry no readable words. Flag pages with three or more shifted-alphabet tokens, symbol soup (letters under 50% of
    non-space characters), or too few common English words (under 8 per 1,000 letters, or under 3% of tokens)."""
    toks = re.findall(r"[A-Za-z]{2,}", pt)
    if len(SHIFTED.findall(pt)) >= 3:
        return True
    letters, nonspace = len(re.findall(r"[A-Za-z]", pt)), len(re.sub(r"\s", "", pt))
    if nonspace >= 150 and letters / nonspace < 0.5:  # symbol soup from an unmapped font
        return True
    if letters >= 200 and len(COMMON.findall(pt)) * 1000 / letters < 8:  # normal prose runs 30-50 per 1,000 letters
        return True
    return len(toks) >= 30 and len(COMMON.findall(pt)) / len(toks) < 0.03


def extract(pdf):
    import pypdfium2 as pdfium
    from ocrmac import ocrmac
    t0 = time.time()
    k = pdf.stem
    try:
        doc = pdfium.PdfDocument(str(pdf))
        texts, n_ocr = [], 0
        for i in range(len(doc)):
            pt = doc[i].get_textpage().get_text_range()
            if len(re.sub(r"\s", "", pt)) < 150 or garbled(pt):
                img = doc[i].render(scale=300 / 72, grayscale=True).to_pil()
                pt = "\n".join(t for t, c, b in ocrmac.OCR(img, recognition_level="accurate").recognize())
                n_ocr += 1
            texts.append(pt)
        t = "\f".join(texts)
        (TXT / f"{k}.txt").write_text(t)
        return [k, len(texts), n_ocr, len(re.sub(r"\s", "", t)), round(time.time() - t0, 1), ""]
    except Exception as e:  # corrupt or encrypted PDF: record and move on
        return [k, 0, 0, 0, round(time.time() - t0, 1), repr(e)[:200]]


def main():
    done = set()
    if STATS.exists():
        done = {r["k_number"] for r in csv.DictReader(open(STATS))}
    if len(sys.argv) > 2:  # re-extract a named list (one K number per line), appending new stats rows
        redo = set(open(sys.argv[2]).read().split())
        done -= redo
    now = time.time()  # skip files touched in the last minute (download may still be writing them)
    todo = [p for p in sorted(PDF.glob("K*.pdf")) if p.stem not in done and now - p.stat().st_mtime > 60]
    print(len(todo), "to extract", flush=True)
    new = not STATS.exists()
    with open(STATS, "a", newline="") as f, Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as pool:
        w = csv.writer(f)
        if new:
            w.writerow(["k_number", "pages", "ocr_pages", "chars", "seconds", "error"])
        for i, row in enumerate(pool.imap_unordered(extract, todo, chunksize=4)):
            w.writerow(row)
            f.flush()
            if i % 250 == 0:
                print(i, row[:5], flush=True)


if __name__ == "__main__":
    main()
