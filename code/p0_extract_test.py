"""Phase 0: text-extraction quality on the sample PDFs.

Text layer via pypdfium2; pages with almost no text are OCRed with macOS Vision (ocrmac). Then regex K/P/DEN numbers, split
into those near "predicate" language and the rest. Output: data/derived/sample20_text/*.txt and data/results/p0_extract_test.csv.
"""
import csv, re
import pypdfium2 as pdfium
from ocrmac import ocrmac
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PDFS = ROOT / "data/raw/pdf_sample"
TXT = ROOT / "data/derived/sample20_text"
TXT.mkdir(parents=True, exist_ok=True)
NUM = re.compile(r"\b(K\s?\d{6}|P\s?\d{6}|DEN\s?\d{6})\b")
PRED = re.compile(r"predicate|substantially equivalent|substantial equivalence|legally marketed", re.I)


def page_texts(pdf):
    doc = pdfium.PdfDocument(str(pdf))
    return doc, [doc[i].get_textpage().get_text_range() for i in range(len(doc))]


def ocr_page(doc, i):
    img = doc[i].render(scale=300 / 72, grayscale=True).to_pil()
    return "\n".join(t for t, conf, box in ocrmac.OCR(img, recognition_level="accurate").recognize())


def main():
    rows = []
    for pdf in sorted(PDFS.glob("K*.pdf")):
        k = pdf.stem
        doc, texts = page_texts(pdf)
        n = len(texts)
        n_ocr = 0
        for i, pt in enumerate(texts):  # OCR pages with no usable text layer (scanned)
            if len(re.sub(r"\s", "", pt)) < 150:
                texts[i] = ocr_page(doc, i)
                n_ocr += 1
        t = "\f".join(texts)
        chars = len(re.sub(r"\s", "", t))
        method = "text" if n_ocr == 0 else ("ocr" if n_ocr == n else f"mixed({n_ocr}/{n} ocr)")
        (TXT / f"{k}.txt").write_text(t)
        nums = {re.sub(r"\s", "", m) for m in NUM.findall(t)} - {k}
        near = set()
        for m in NUM.finditer(t):
            num = re.sub(r"\s", "", m.group(1))
            if num != k and PRED.search(t[max(0, m.start() - 400): m.end() + 200]):
                near.add(num)
        rows.append(dict(k_number=k, pages=n, method=method, chars=chars, chars_per_page=round(chars / max(n, 1)),
                         has_summary=bool(re.search(r"510\s*\(?k\)?\s*summary", t, re.I)),
                         has_predicate_word=bool(re.search(r"predicate", t, re.I)),
                         n_numbers=len(nums), n_near_predicate=len(near), near_predicate=";".join(sorted(near)),
                         other_numbers=";".join(sorted(nums - near))))
    out = ROOT / "data/results/p0_extract_test.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} files -> {out}")


if __name__ == "__main__":
    main()
