import json
import os
import sys
import re

if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")

EXTRA_REPLACEMENTS = {
    'घटेिा': 'घटेमा',
    'गरेिा': 'गरेमा',
    'भएिा': 'भएमा',
    'नसकेिा': 'नसकेमा',
    'भनीिा': 'भनेमा',
    'नागररक': 'नागरिक',
    'प्रमतकूलताले': 'प्रतिकूलताले',
    'गदान': 'गर्दा',
    'प्रुयाउन': 'पुर्याउन',
    'प्रुयाउने': 'पुर्याउने',
}

for fn in ['criminal_chunks.json', 'family_chunks.json', 'land_chunks.json']:
    filepath = os.path.join(OUTPUT_DIR, fn)
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    cleaned = []
    dropped = 0
    for c in data:
        t = c.get('text', '').strip()
        # Drop solitary section numbers or dot strings
        if len(t) < 20 and (re.match(r'^दफा\s*[\d०-९]+[क-ह]?\.?\s*$', t) or '।।' in t or '..' in t):
            dropped += 1
            continue
            
        for k, v in EXTRA_REPLACEMENTS.items():
            t = t.replace(k, v)
            
        c['text'] = t
        cleaned.append(c)
        
    print(f"{fn}: Original {len(data)}, dropped {dropped} empty/junk stubs, final {len(cleaned)}")
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(cleaned, f, ensure_ascii=False, indent=2)

print("✅ Final corpora polish complete!")
