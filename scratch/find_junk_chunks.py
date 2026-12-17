import json
import sys
import os
import re

if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")

for fn in ['criminal_chunks.json', 'family_chunks.json', 'land_chunks.json']:
    filepath = os.path.join(OUTPUT_DIR, fn)
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    print(f"\n=== {fn} (Total: {len(data)}) ===")
    junk_indices = []
    for i, c in enumerate(data):
        t = c.get('text', '').strip()
        # Case 1: Just 'दफा X.' or 'दफा X'
        if re.match(r'^दफा\s*[\d०-९]+[क-ह]?\.?\s*$', t):
            junk_indices.append((i, "solitary_section_header", t))
        # Case 2: Just 'परिच्छेद...' (< 45 chars)
        elif t.startswith('परिच्छेद') and len(t) < 45:
            junk_indices.append((i, "solitary_chapter_header", t))
        # Case 3: Junk short (< 25 chars)
        elif len(t) < 25:
            junk_indices.append((i, "too_short_junk", t))
            
    print(f"Found {len(junk_indices)} junk/header-only chunks:")
    for idx, reason, text in junk_indices:
        print(f"   [{idx}] ({reason}): '{text}'")
