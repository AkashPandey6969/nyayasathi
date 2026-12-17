import json
import os
import re
import shutil
import sys

if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

CRIMINAL_FILE = os.path.join(OUTPUT_DIR, "criminal_chunks.json")
FAMILY_FILE = os.path.join(OUTPUT_DIR, "family_chunks.json")
LAND_FILE = os.path.join(OUTPUT_DIR, "land_chunks.json")

COMMON_TYPOS = [
    (r"मािुनसुकै", "मा जुनसुकै"),
    (r"बमोम्िम", "बमोजिम"),
    (r"लेम्खएको", "लेखिएको"),
    (r"ललइएको", "लिएको"),
    (r"भएिापलन", "भएतापनि"),
    (r"भएिा", "भएमा"),
    (r"पामलका", "पालिका"),
    (r"गाउाँ", "गाउँ"),
    (r"कसूरिन्क", "कसूरजन्य"),
    (r"लन न्त्रणमा", "नियन्त्रणमा"),
    (r"लनयन्त्रण", "नियन्त्रण"),
    (r"अलभोिन", "अभियोग"),
    (r"ददशान्िर", "दिशान्तर"),
    (r"प्रचललि", "प्रचलित"),
    (r"सम्पशत्त", "सम्पत्ति"),
    (r"उन्नशत्त", "उन्नति"),
    (r"िोहीयानी", "मोहीयानी"),
    (r"िोही", "मोही"),
    (r"किाई", "कमाई"),
    (r"जग्गािा", "जग्गामा"),
    (r"बिोशजि", "बमोजिम"),
    (r"तोङ्गकएको", "तोकिएको"),
    (r"तोङ्गकए", "तोकिए"),
    (r"मनष्कािन", "निष्कासन"),
    (r"आदेि", "आदेश"),
    (r"संिोधन", "संशोधन"),
    (r"िारेज", "खारेज"),
    (r"बुिाएन", "बुझाएन"),
    (r"बुिाउन", "बुझाउन"),
    (r"साि्यन", "सामर्थ्य")
]

def clean_text_typos(text):
    for pattern, repl in COMMON_TYPOS:
        text = re.sub(pattern, repl, text)
    return text

# 1. FIX CRIMINAL CHUNKS (Specifically Dafa 194 and broken splits)
def fix_criminal():
    print("\n--- Repairing Criminal Chunks ---")
    with open(CRIMINAL_FILE, 'r', encoding='utf-8') as f:
        chunks = json.load(f)

    new_chunks = []
    i = 0
    merged_count = 0

    while i < len(chunks):
        c = chunks[i]
        text = c.get("text", "").strip()

        # Check for Dafa 194 split
        if "दफा १९४." in text and text.endswith("(१) दफा"):
            if i + 1 < len(chunks):
                next_c = chunks[i + 1]
                next_text = next_c.get("text", "").strip()
                # Remove duplicated prefix in next chunk if present
                clean_next_text = re.sub(r"^दफा\s*[०-९0-9\.]+\s*", "", next_text)
                merged_text = text + " १९१ वा १९२ " + clean_next_text
                c["text"] = clean_text_typos(merged_text)
                c["metadata"]["section_number"] = "दफा १९४."
                new_chunks.append(c)
                print(f"✅ Successfully healed Dafa 194! (Merged chunk #{i} and #{i+1})")
                i += 2
                merged_count += 1
                continue

        # General typo cleanup
        c["text"] = clean_text_typos(text)
        new_chunks.append(c)
        i += 1

    with open(CRIMINAL_FILE, 'w', encoding='utf-8') as f:
        json.dump(new_chunks, f, ensure_ascii=False, indent=2)
    print(f"Criminal corpus updated: {len(new_chunks)} chunks.")

# 2. FIX FAMILY CHUNKS
def fix_family():
    print("\n--- Repairing Family Chunks ---")
    with open(FAMILY_FILE, 'r', encoding='utf-8') as f:
        chunks = json.load(f)

    fixed_chunks = []
    modified_count = 0
    for c in chunks:
        orig = c.get("text", "")
        cleaned = clean_text_typos(orig)
        if cleaned != orig:
            modified_count += 1
        c["text"] = cleaned
        fixed_chunks.append(c)

    with open(FAMILY_FILE, 'w', encoding='utf-8') as f:
        json.dump(fixed_chunks, f, ensure_ascii=False, indent=2)
    print(f"Family corpus updated: {modified_count} chunks repaired with OCR typo fixes.")

# 3. FIX LAND CHUNKS
def fix_land():
    print("\n--- Repairing Land Chunks ---")
    with open(LAND_FILE, 'r', encoding='utf-8') as f:
        chunks = json.load(f)

    fixed_chunks = []
    modified_count = 0
    for c in chunks:
        orig = c.get("text", "")
        cleaned = clean_text_typos(orig)
        if cleaned != orig:
            modified_count += 1
        c["text"] = cleaned
        fixed_chunks.append(c)

    with open(LAND_FILE, 'w', encoding='utf-8') as f:
        json.dump(fixed_chunks, f, ensure_ascii=False, indent=2)
    print(f"Land corpus updated: {modified_count} chunks repaired with OCR typo fixes.")

if __name__ == "__main__":
    fix_criminal()
    fix_family()
    fix_land()
    print("\n🎉 ALL CORPORA REPAIRS COMPLETED SUCCESSFULLY!")
