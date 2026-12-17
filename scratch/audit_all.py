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
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")

KNOWN_OCR_TYPOS = [
    r'िोही', r'किाई', r'जग्गािा', r'सम्पशत्त', r'गाउाँपामलका', r'नगरपामलका', r'मबगो', 
    r'उन्नशत्त', r'मनमिशत्त', r'मािुनसुकै', r'बमोम्िम', r'लेम्खएको', r'मछमेकी', r'अमभलेख',
    r'अमभयुक्त', r'अदालतिा', r'बमोशजि', r'शजम्मा', r'िमब', r'किब'
]

DANGLING_ENDINGS = [
    r'दफा\s*$', r'बमोजिमको\s*$', r'अनुसार\s*:\s*$', r'\bवा\s*$', r'\bर\s*$', r'\bभने\s*$', r'\bतर\s*$'
]

def audit_json_file(filename):
    filepath = os.path.join(OUTPUT_DIR, filename)
    print(f"\n==================================================")
    print(f"AUDITING FILE: {filename}")
    print(f"==================================================")
    
    if not os.path.exists(filepath):
        print(f"❌ File not found: {filepath}")
        return
        
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    print(f"Total chunks: {len(data)}")
    
    # Check 1: Solitary headers / very short chunks (< 25 characters)
    short_chunks = []
    for idx, item in enumerate(data):
        text = item.get("text", "").strip()
        if len(text) < 25:
            short_chunks.append((idx, text))
            
    print(f"🔍 Chunks < 25 chars (possible isolated headers): {len(short_chunks)}")
    for idx, t in short_chunks[:10]:
        print(f"   [Chunk #{idx}]: '{t}'")
        
    # Check 2: Dangling / abruptly truncated endings
    dangling_chunks = []
    for idx, item in enumerate(data):
        text = item.get("text", "").strip()
        for pat in DANGLING_ENDINGS:
            if re.search(pat, text):
                dangling_chunks.append((idx, pat, text[-40:]))
                break
                
    print(f"🔍 Chunks with dangling/truncated endings: {len(dangling_chunks)}")
    for idx, pat, tail in dangling_chunks[:10]:
        print(f"   [Chunk #{idx}] (pattern {pat}): '...{tail}'")
        
    # Check 3: Known OCR garbles
    typo_hits = {}
    for idx, item in enumerate(data):
        text = item.get("text", "")
        for typo in KNOWN_OCR_TYPOS:
            matches = re.findall(typo, text)
            if matches:
                typo_hits[typo] = typo_hits.get(typo, 0) + len(matches)
                
    print(f"🔍 Known OCR Typos Detected:")
    if typo_hits:
        for typo, count in typo_hits.items():
            print(f"   - '{typo}': {count} occurrences")
    else:
        print("   ✅ Clean! No known OCR typo patterns detected.")
        
    # Check 4: Metadata integrity
    acts = set(item.get("metadata", {}).get("act_name") for item in data)
    print(f"📋 Unique Act Names in metadata: {acts}")
    missing_meta = []
    for idx, item in enumerate(data):
        meta = item.get("metadata", {})
        if not meta.get("act_name") or not meta.get("section_number"):
            missing_meta.append((idx, meta))
            
    print(f"🔍 Chunks with incomplete metadata (missing act_name or section_number): {len(missing_meta)}")
    for idx, m in missing_meta[:5]:
        print(f"   [Chunk #{idx}]: {m}")
        
    return len(short_chunks), len(dangling_chunks), len(missing_meta)

def audit_chroma():
    print(f"\n==================================================")
    print(f"AUDITING CHROMADB COLLECTIONS")
    print(f"==================================================")
    try:
        from langchain_chroma import Chroma
        from embedding import get_embedding_model
        
        db_path = os.path.join(PROJECT_ROOT, "chroma_db_data")
        embeddings = get_embedding_model()
        
        for dom in ["criminal", "family", "land"]:
            col_name = f"nyayasathi_{dom}"
            col = Chroma(collection_name=col_name, embedding_function=embeddings, persist_directory=db_path)
            count = col._collection.count()
            print(f"📦 Collection '{col_name}': {count} documents stored in ChromaDB.")
            
            # Query Dafa 194 specifically in criminal
            if dom == "criminal":
                results = col.similarity_search("दफा १९४ कुटपिट वा अङ्गभङ्ग सजाय", k=2)
                print(f"   🔎 Test search in '{col_name}' for Dafa 194:")
                for r in results:
                    meta = r.metadata
                    print(f"      - Sec: {meta.get('section_number')}, Act: {meta.get('act_name')}")
                    print(f"        Content preview: {r.page_content[:120]}...")
    except Exception as e:
        print(f"❌ Error checking ChromaDB: {e}")

if __name__ == "__main__":
    audit_json_file("criminal_chunks.json")
    audit_json_file("family_chunks.json")
    audit_json_file("land_chunks.json")
    audit_chroma()
