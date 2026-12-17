"""
Comprehensive Nepali OCR Typo Corrector for Family & Domestic Violence Corpora
Cleans garbled font/OCR ligatures in output/family_chunks.json
"""

import os
import sys
import json
import re

if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

FAMILY_PATH = os.path.join("output", "family_chunks.json")

# Dictionary of high-frequency OCR/font mappings
DEV_TYPO_MAP = {
    r'बमोक्तजमको': 'बमोजिमको',
    r'बमोक्तजमुनेछ': 'बमोजिम हुनेछ',
    r'बमोक्तजम': 'बमोजिम',
    r'देक्तखएमा': 'देखिएमा',
    r'पीमडले': 'पीडितले',
    r'पीमडिलाई': 'पीडितलाई',
    r'पीमडिको': 'पीडितको',
    r'पीमडि': 'पीडित',
    r'पीडकिथा': 'पीडक तथा',
    r'प्र री': 'प्रहरी',
    r'कायानलय': 'कार्यालय',
    r'स्थानीयि': 'स्थानीय तह',
    r'मेलममलाप': 'मेलमिलाप',
    r'गराइदर्दनु': 'गराइदिनु',
    r'िमिपूर्मिन दर्लाइदर्द्ने': 'क्षतिपूर्ति भराइदिने',
    r'िमिपूर्मिन': 'क्षतिपूर्ति',
    r'मिपूर्मिनिराइददर्न': 'क्षतिपूर्ति भराइदिन',
    r'दर्लाइदर्द्ने': 'भराईदिने',
    r'प्रकृमि': 'प्रकृति',
    r'रमथनकिथा': 'आर्थिक तथा',
    r'सामाक्तजकैमसयि': 'सामाजिक हैसियत',
    r'समिलाई': 'समेतलाई',
    r'हिचार गरी': 'विचार गरी',
    r'अर्दालिले': 'अदालतले',
    r'माहफकको': 'माफिकको',
    r'िन्त नाले': 'भन्नाले',
    r'दर्दएको': 'दिएको',
    r'सम्बन्तध': 'सम्बन्ध',
    r'िएको': 'भएको',
    r'अको': 'अर्को',
    r'यािना': 'यातना',
    r'पछन': 'पर्छ',
    r'हििा': 'विवाह',
    r'मिन्त न': 'भिन्न',
    r'पमि': 'पति',
    r'प् नी': 'पत्नी',
    r'कुटहपट': 'कुटपिट',
    r'सिंशोधन': 'संशोधन',
    r'गनन': 'गर्न',
    r'सािनजमनक': 'सार्वजनिक',
    r'सेिा': 'सेवा',
    r'प्रक्षा': 'प्रशासन',
    r'प्रिधन': 'प्रवर्धन',
    r'ह िंसा': 'हिंसा',
    r'क्तझहकएको': 'झिकिएको',
    r'सिंशोमधि': 'संशोधित',
    r'सिंरक्षण अमध': 'संरक्षण अधिकारी',
    r'सेिा कोष': 'सेवा कोष',
    r'व्यिस्थापन': 'व्यवस्थापन',
    r'सञ्चालनिोहकए': 'सञ्चालन तोकिए',
    r'जोडी': 'जोडी',
    r'अिंश': 'अंश',
    r'कसूरजन्या न': 'कसूरजन्य कार्य',
    r'प्राप्ि': 'प्राप्त',
    r'उम्ललम्खि': 'उल्लिखित',
    r'प्रहिा': 'प्रक्रिया',
    r'िोहकएको': 'तोकिएको',
    r'िोहकए': 'तोकिए',
    r'स ऐन': 'यस ऐन',
    r'अन्िगनि': 'अन्तर्गत',
    r'अन्तगनत': 'अन्तर्गत',
    r'बाल अदालि': 'बाल अदालत'
}

def clean_family_corpus():
    with open(FAMILY_PATH, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    print(f"Loaded {len(chunks)} family chunks.")
    cleaned_count = 0

    for c in chunks:
        orig = c["text"]
        modified = orig
        for pattern, replacement in DEV_TYPO_MAP.items():
            if re.search(pattern, modified):
                modified = re.sub(pattern, replacement, modified)
        
        if modified != orig:
            c["text"] = modified
            cleaned_count += 1

    print(f"Cleaned {cleaned_count} corrupted chunks in family corpus.")

    # Save backup and cleaned JSON
    backup_path = os.path.join("output", "family_chunks.json.bak")
    with open(backup_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    with open(FAMILY_PATH, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    print("Successfully saved cleaned chunks to output/family_chunks.json.")

if __name__ == "__main__":
    clean_family_corpus()
