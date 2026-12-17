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

# Complete dictionary of OCR typo corrections
TYPO_MAP = {
    # Land & Tenancy
    r'\bिोही\b': 'मोही',
    r'िोही': 'मोही',
    r'िोङ्गहयानी': 'मोहीयानी',
    r'िोहीयानी': 'मोहीयानी',
    r'किाई': 'कमाई',
    r'किाउने': 'कमाउने',
    r'जग्गािा': 'जग्गामा',
    r'सम्पशत्त': 'सम्पत्ति',
    r'गाउाँपामलका': 'गाउँपालिका',
    r'गाउँपामलका': 'गाउँपालिका',
    r'नगरपामलका': 'नगरपालिका',
    r'मबगो': 'बिगो',
    r'उन्नशत्त': 'उन्नति',
    r'मनमिशत्त': 'निमित्त',
    r'मािुनसुकै': 'मा जुनसुकै',
    r'बमोम्िम': 'बमोजिम',
    r'बमोशजि': 'बमोजिम',
    r'लेम्खएको': 'लेखिएको',
    r'अदालतिा': 'अदालतमा',
    r'व्यशि': 'व्यक्ति',
    r'िोल': 'मोल',
    r'जवजनस्ती': 'जबरजस्ती',
    r'घवजनस्ती': 'जबरजस्ती',
    r'शिकेिा': 'झिकेमा',
    r'मनयिहरु': 'नियमहरू',
    r'काििा': 'काममा',
    r'रहेसम्ि': 'रहेसम्म',
    r'लामग': 'लागि',
    r'अमभलेख': 'अभिलेख',
    r'मछमेकी': 'छिमेकी',
    r'शजम्मा': 'जिम्मा',
    r'शजिीदारी': 'जिमिन्दारी',
    r'क्षमतपूमतन': 'क्षतिपूर्ति',
    r'मबक्री': 'बिक्री',
    
    # Evidence & Criminal
    r'अमभयुक्त': 'अभियुक्त',
    r'सहअमभयुक्त': 'सह-अभियुक्त',
    r'अिस्थामा': 'अवस्थामा',
    r'सचेि': 'सचेत',
    r'गदाय': 'गर्दा',
    r'दागिा': 'दागमा',
    r'लगायि': 'लगायत',
    r'हफरादपरमा': 'फिरादपत्रमा',
    r'प्रमाखण': 'प्रमाणित',
    r'त्यस्िो': 'त्यस्तो',
    r'साधारणिाररख': 'साधारण तारिख',
    
    # Family & Children
    r'बालबाललका': 'बालबालिका',
    r'अलधकार': 'अधिकार',
    r'उललङ्घन': 'उल्लङ्घन',
    r'हवरूद्धको': 'विरुद्धको',
    r'बालगृि': 'बालगृह',
    r'समािसेवी': 'समाजसेवी',
    r'म्िलला': 'जिल्ला',
    r'न्ााधीश': 'न्यायाधीश',
    r'न्ा ': 'न्याय ',
    
    # Common Headers
    r'प्रारशम्भक': 'प्रारम्भिक',
    r'प्रारत्तम्भक': 'प्रारम्भिक',
    r'प्रारखम्भक': 'प्रारम्भिक',
    r'प्रारम्म्भक': 'प्रारम्भिक',
}

ACT_NAME_MAP = {
    # Criminal
    'parmad': 'प्रमाण ऐन, २०३१',
    'मुलुकी-अपराध-संहिता-ऐन-२०७४': 'मुलुकी अपराध संहिता ऐन, २०७४',
    # Family
    '15.घरेलु हिंसा (कसूर र सजाय) ऐन, २०६६_vq6r3kv': 'घरेलु हिंसा (कसूर र सजाय) ऐन, २०६६',
    "children's act 075": 'बालबालिका सम्बन्धी ऐन, २०७५',
    'मुलुकी_देवानी_(संहिता) ऐन,_२०७४': 'मुलुकी देवानी संहिता ऐन, २०७४',
    # Land
    'land revenue act 034': 'मालपोत ऐन, २०३४',
    'भूमिसम्बन्धी ऐन, २०२१': 'भूमिसम्बन्धी ऐन, २०२१',
    'जग्गा प्राप्ति ऐन, २०३४': 'जग्गा प्राप्ति ऐन, २०३४'
}

def clean_text(text: str) -> str:
    for typo, correction in TYPO_MAP.items():
        text = re.sub(typo, correction, text)
    return text

def clean_chunks(data, domain):
    cleaned = []
    i = 0
    n = len(data)
    
    while i < n:
        item = data[i]
        text = item.get("text", "").strip()
        meta = item.get("metadata", {})
        
        # 1. Clean act_name
        current_act = meta.get("act_name", "")
        if current_act in ACT_NAME_MAP:
            meta["act_name"] = ACT_NAME_MAP[current_act]
            
        # 2. Text typo cleaning
        text = clean_text(text)
        
        # 3. Check for solitary dummy section header (e.g. 'दफा १९४.' or 'दफा ३८.')
        # If this chunk is just 'दफा X.' and next chunk also starts with 'दफा X.', skip this dummy chunk!
        sec_num_match = re.match(r'^(दफा\s*[\d०-९]+[क-ह]?\.?)\s*$', text)
        if sec_num_match and i + 1 < n:
            next_text = data[i+1].get("text", "").strip()
            sec_num = sec_num_match.group(1).rstrip('.')
            if next_text.startswith(sec_num):
                # Duplicate empty section header stub, skip it!
                print(f"[{domain}] Pruning duplicate empty stub at index {i}: '{text}'")
                i += 1
                continue
                
        # 4. Check for solitary chapter header (e.g. 'परिच्छेद–३ सम्बन्ध विच्छेद सम्बन्धी व्यवस्था')
        # Prepend it to the next chunk so it doesn't form an empty attractor chunk
        if text.startswith("परिच्छेद") and len(text) < 60 and meta.get("section_number") is None and i + 1 < n:
            next_item = data[i+1]
            next_item["text"] = f"{text}\n\n" + next_item.get("text", "")
            next_meta = next_item.get("metadata", {})
            if not next_meta.get("chapter"):
                next_meta["chapter"] = text.split()[0]
            print(f"[{domain}] Merging solitary chapter header at index {i}: '{text}' into chunk {i+1}")
            i += 1
            continue
            
        # 5. Check for table fragment / junk short chunk (e.g. 'दफा २५. रोपनी।' or 'दफा ९. ३) ..')
        if len(text) < 20 and (".." in text or "रोपनी" in text or re.match(r'^दफा\s*[\d०-९]+\.\s*[०-९क-ह]\)\s*\.?$', text)):
            # If previous chunk exists, append to previous chunk
            if cleaned:
                cleaned[-1]["text"] = cleaned[-1]["text"] + " " + text
                print(f"[{domain}] Merging table fragment at index {i}: '{text}' with preceding chunk")
                i += 1
                continue
            else:
                i += 1
                continue
                
        item["text"] = text
        item["metadata"] = meta
        cleaned.append(item)
        i += 1
        
    return cleaned

def process_file(filename, domain):
    filepath = os.path.join(OUTPUT_DIR, filename)
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    print(f"\nProcessing {filename} (Original: {len(data)} chunks)...")
    cleaned = clean_chunks(data, domain)
    print(f"Cleaned {filename}: {len(cleaned)} chunks remaining.")
    
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(cleaned, f, ensure_ascii=False, indent=2)
    print(f"✅ Saved cleaned {filename}")

if __name__ == "__main__":
    process_file("criminal_chunks.json", "criminal")
    process_file("family_chunks.json", "family")
    process_file("land_chunks.json", "land")
