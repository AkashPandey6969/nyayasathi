import json
import os
import re
import sys

if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

FILES = {
    "criminal": os.path.join(OUTPUT_DIR, "criminal_chunks.json"),
    "family": os.path.join(OUTPUT_DIR, "family_chunks.json"),
    "land": os.path.join(OUTPUT_DIR, "land_chunks.json")
}

def audit_file(domain, filepath):
    print(f"\n{'='*70}\nAUDITING {domain.upper()} CORPUS ({os.path.basename(filepath)})\n{'='*70}")
    if not os.path.exists(filepath):
        print(f"File not found: {filepath}")
        return

    with open(filepath, 'r', encoding='utf-8') as f:
        chunks = json.load(f)

    total_chunks = len(chunks)
    print(f"Total Chunks: {total_chunks}")

    truncated_errors = []
    metadata_mismatch_errors = []
    ocr_typo_errors = []
    short_chunks = []
    trailing_dangling_markers = []

    # Patterns indicating text was severed in the middle of a sentence
    DANGLING_END_RE = re.compile(r'(?:दफा\s*[०-९0-9]+|उपदफा\s*\([०-९0-9]+\)|खण्ड\s*\([क-ह]\)|:\s*\([०-९0-9]+\)\s*दफा)\s*$')
    
    # Common OCR/Preeti corruptions
    OCR_CORRUPTION_RE = re.compile(r'(?:िोही|सम्पशत्त|उन्नशत्त|पामलका|मबगो|किाई|जग्गािा|बिोशजि|भएिा|साि्यन|तोङ्गक|मनष्का|सिामप्त)')

    for idx, chunk in enumerate(chunks):
        text = chunk.get("text", "").strip()
        meta = chunk.get("metadata", {})
        section_meta = meta.get("section_number", "")

        # 1. Check for very short / empty chunks (< 35 chars)
        if len(text) < 35:
            short_chunks.append((idx, text, section_meta))

        # 2. Check for text ending abruptly with section/subsection references
        if DANGLING_END_RE.search(text):
            truncated_errors.append((idx, text, section_meta))

        # 3. Check for text starting abruptly without section header (e.g. "वा १(२ मा जुनसुकै...")
        if re.match(r'^(?:वा\s+[०-९0-9\(\)]+\s*मा|मा\s+जुनसुकै|र\s+अन्य\s+कुनै)', text):
            truncated_errors.append((idx, text, section_meta))

        # 4. Check for Section Number mismatch between text header and metadata
        header_match = re.match(r'^(?:दफा\s+([०-९0-9]+[क-ह]?))', text)
        if header_match and section_meta:
            text_sec = header_match.group(1).rstrip('.')
            meta_sec_match = re.search(r'([०-९0-9]+[क-ह]?)', section_meta)
            if meta_sec_match:
                meta_sec = meta_sec_match.group(1).rstrip('.')
                if text_sec != meta_sec:
                    metadata_mismatch_errors.append((idx, f"Text says Dafa {text_sec} but metadata says {meta_sec}", text[:60]))

        # 5. Check for OCR corruptions
        ocr_match = OCR_CORRUPTION_RE.search(text)
        if ocr_match:
            ocr_typo_errors.append((idx, ocr_match.group(0), text[:60]))

    print(f"\n1. Severe Truncation / Split Errors: {len(truncated_errors)}")
    for item in truncated_errors[:10]:
        print(f"   [Chunk #{item[0]} | Meta: {item[2]}] Text: \"{item[1]}\"")

    print(f"\n2. Metadata Mismatch Errors: {len(metadata_mismatch_errors)}")
    for item in metadata_mismatch_errors[:10]:
        print(f"   [Chunk #{item[0]}] {item[1]} -> \"{item[2]}\"")

    print(f"\n3. Extremely Short Chunks (<35 chars): {len(short_chunks)}")
    for item in short_chunks[:10]:
        print(f"   [Chunk #{item[0]} | Meta: {item[2]}] Text: \"{item[1]}\"")

    print(f"\n4. OCR / Glyphic Inversion Typos: {len(ocr_typo_errors)}")
    for item in ocr_typo_errors[:10]:
        print(f"   [Chunk #{item[0]}] Found typo '{item[1]}' in \"{item[2]}\"")

def main():
    for domain, filepath in FILES.items():
        audit_file(domain, filepath)

if __name__ == "__main__":
    main()
