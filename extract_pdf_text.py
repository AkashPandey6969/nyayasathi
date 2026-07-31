"""Extract text from Nepali PDFs to .txt files for cleaning."""
import os
import sys

import fitz  # PyMuPDF

# Skip English PDF
SKIP = {"civil_code_1st_amendment_en.pdf"}


def extract_pdf(pdf_path: str, out_path: str) -> dict:
    doc = fitz.open(pdf_path)
    pages_text = []
    total_chars = 0

    for i, page in enumerate(doc):
        text = page.get_text("text") or ""
        pages_text.append(text)
        total_chars += len(text.strip())

    full_text = "\n\n".join(pages_text)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(full_text)

    return {
        "pages": len(doc),
        "chars": total_chars,
        "needs_ocr": total_chars < 100,
    }


def main():
    base = os.path.dirname(os.path.abspath(__file__))
    os.chdir(base)

    pdfs = sorted(f for f in os.listdir(".") if f.lower().endswith(".pdf") and f not in SKIP)
    if not pdfs:
        print("No PDF files found.", file=sys.stderr)
        sys.exit(1)

    log_lines = []
    for pdf in pdfs:
        stem = os.path.splitext(pdf)[0]
        out = f"{stem}.txt"
        info = extract_pdf(pdf, out)
        log_lines.append(
            f"{pdf} -> {out} | pages={info['pages']} chars={info['chars']} ocr_needed={info['needs_ocr']}"
        )

    log_path = os.path.join(base, "extraction_log.txt")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines))

    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(log_lines))


if __name__ == "__main__":
    main()
