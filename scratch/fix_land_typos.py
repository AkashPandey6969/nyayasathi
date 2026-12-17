import json
import re
import shutil
import os
import sys

if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

LAND_FILE = os.path.join(os.path.dirname(os.path.dirname(__file__)), "output", "land_chunks.json")
BACKUP_FILE = os.path.join(os.path.dirname(os.path.dirname(__file__)), "output", "land_chunks.json.bak")

# Create a safe backup first
if not os.path.exists(BACKUP_FILE):
    shutil.copyfile(LAND_FILE, BACKUP_FILE)
    print(f"Created backup: {BACKUP_FILE}")

with open(LAND_FILE, 'r', encoding='utf-8') as f:
    chunks = json.load(f)

print(f"Total chunks loaded: {len(chunks)}")

# Dictionary of high-confidence OCR/ligature repairs
TYPO_REPLACEMENTS = [
    # Mohi and Mohiyani
    (r"िोहीयानी", "मोहीयानी"),
    (r"\bिोही\b", "मोही"),
    (r"िोही", "मोही"),
    (r"निजकोमोहीयानी", "निजको मोहीयानी"),
    (r"जग्गावालालेमोहीलाई", "जग्गावालाले मोहीलाई"),
    (r"जग्गावालालेमोही", "जग्गावालाले मोही"),
    (r"रिोहीको", "र मोहीको"),
    (r"रिोही", "र मोही"),
    (r"निजोोहीयानी", "निजको मोहीयानी"),
    (r"निजकोिोहीयानी", "निजको मोहीयानी"),
    (r"बाहेकिोहीले", "बाहेक मोहीले"),
    (r"बाहेकिोही", "बाहेक मोही"),
    (r"त्यस्तोिोहीलाई", "त्यस्तो मोहीलाई"),
    (r"त्यस्तोिोही", "त्यस्तो मोही"),
    
    # Common verbs & prepositions
    (r"किाई", "कमाई"),
    (r"जग्गािा", "जग्गामा"),
    (r"बिोशजि", "बमोजिम"),
    (r"बमोशजि", "बमोजिम"),
    (r"भएिा", "भएमा"),
    (r"आगािी", "आगामी"),
    (r"चाङ्गहने", "चाहिने"),
    (r"बाङ्गहरको", "बाहिरको"),
    (r"बाङ्गहर", "बाहिर"),
    (r"साि्यनभन्दा", "सामर्थ्यभन्दा"),
    (r"साि्यन", "सामर्थ्य"),
    (r"िनामसव", "मनासिब"),
    (r"मनामसव", "मनासिब"),
    (r"सिामप्त", "समाप्ति"),
    (r"उजूर\s*ददएिा", "उजूर दिएमा"),
    (r"ददएिा", "दिएमा"),
    (r"तोङ्गकएको", "तोकिएको"),
    (r"तोङ्गकए", "तोकिए"),
    (r"मनष्कािन", "निष्कासन"),
    (r"आदेि", "आदेश"),
    (r"संिोधनद्वारािारेज", "संशोधनद्वारा खारेज"),
    (r"द्वारािारेज", "द्वारा खारेज"),
    (r"संिोधन", "संशोधन"),
    (r"िारेज", "खारेज"),
    (r"बुिाएन", "बुझाएन"),
    (r"बुिाउन", "बुझाउन"),
    
    # Property and Administration
    (r"सम्पशत्त", "सम्पत्ति"),
    (r"उन्नशत्तको", "उन्नतिका"),
    (r"उन्नशत्त", "उन्नति"),
    (r"मनमिशत्त", "निमित्त"),
    (r"गाउाँपामलका", "गाउँपालिका"),
    (r"गाउँपामलका", "गाउँपालिका"),
    (r"नगरपामलका", "नगरपालिका"),
    (r"पामलका", "पालिका"),
    (r"मबगो", "बिगो"),
    (r"मबग्रेको", "बिग्रेको"),
    (r"मलंदाको", "लिँदाको"),
    (r"मलंदा", "लिँदा"),
    (r"मलने", "लिने"),
    (r"मलन", "लिन"),
    
    # Vowel sign normalization
    (r"हुाँदैन", "हुँदैन"),
    (r"हुाँदा", "हुँदा"),
    (r"बााँडफााँड", "बाँडफाँड"),
    (r"बााँड", "बाँड"),
    (r"साँग", "सँग"),
    (r"गाउाँ", "गाउँ"),
    (r"ठाउाँ", "ठाउँ"),
    (r"नाउाँ", "नाउँ"),
    (r"पाउाँ", "पाउँ"),
    (r"जाउाँ", "जाउँ"),
    
    # Broken spacing
    (r"जग्गावालालेिोहीलाई", "जग्गावालाले मोहीलाई"),
    (r"बीउिोहीले", "बीउ मोहीले")
]

# Metadata Act name cleanups
ACT_NAME_MAPPINGS = {
    "6.भम_समबनध_ऐन_२०२१": "भूमिसम्बन्धी ऐन, २०२१",
    "land acqusition acr 034": "जग्गा प्राप्ति ऐन, २०३४"
}

total_text_modifications = 0
total_meta_modifications = 0

for chunk in chunks:
    text = chunk.get("text", "")
    original_text = text
    
    for pattern, repl in TYPO_REPLACEMENTS:
        text = re.sub(pattern, repl, text)
        
    if text != original_text:
        chunk["text"] = text
        total_text_modifications += 1
        
    meta = chunk.get("metadata", {})
    act = meta.get("act_name", "")
    if act in ACT_NAME_MAPPINGS:
        meta["act_name"] = ACT_NAME_MAPPINGS[act]
        total_meta_modifications += 1

print(f"Chunks with text typos repaired: {total_text_modifications}")
print(f"Chunks with act_name normalized: {total_meta_modifications}")

# Verify line 1903 (Dafa 9.4) repair
for c in chunks:
    if "हक टुट्ने" in c.get("text", ""):
        print("\n--- SAMPLE REPAIRED CHUNK ---")
        print(c["text"])
        print("Metadata:", c.get("metadata"))
        break

# Write back to land_chunks.json
with open(LAND_FILE, 'w', encoding='utf-8') as f:
    json.dump(chunks, f, ensure_ascii=False, indent=2)

print("\nSuccessfully updated output/land_chunks.json with repaired Nepali text!")
