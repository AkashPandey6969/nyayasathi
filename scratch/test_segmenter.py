import re
import json
import os

PART_RE = re.compile(r"^(भाग\s+[०-९0-9क-ह]+)")
CHAPTER_RE = re.compile(r"^(पर[रि]च्छेद\s*[-–]?\s*[०-९0-9क-ह]+)")
SECTION_RE = re.compile(r"^(दफा\s+[०-९0-9]+[क-ह]?\.?)")
SUBSECTION_RE = re.compile(r"^(उपदफा\s*\([०-९0-9]+\))")
CLAUSE_RE = re.compile(r"^(खण्ड\s*\([क-हअ-औ\u093f]\u094D?\))")

# Catch inline markers that might have been merged
INLINE_MARKER_RE = re.compile(
    r"("
    r"भाग\s+[०-९0-9क-ह]+"
    r"|पर[रि]च्छेद\s*[-–]?\s*[०-९0-9क-ह]+"
    r"|दफा\s+[०-९0-9]+[क-ह]?\.?"
    r"|उपदफा\s*\([०-९0-9]+\)"
    r"|खण्ड\s*\([क-हअ-औ\u093f]\u094D?\)"
    r")"
)

def segment_text(text):
    tokens = INLINE_MARKER_RE.split(text)
    
    chunks = []
    
    current_part = None
    current_chapter = None
    current_section = None
    current_subsection = None
    current_clause = None
    
    current_text = []
    
    def flush_chunk():
        if current_text:
            text_str = "".join(current_text).strip()
            if text_str:
                chunks.append({
                    "text": text_str,
                    "metadata": {
                        "part": current_part,
                        "chapter": current_chapter,
                        "section": current_section,
                        "sub_section": current_subsection,
                        "clause": current_clause
                    }
                })
            current_text.clear()

    for token in tokens:
        if not token:
            continue
            
        token_stripped = token.strip()
        
        if PART_RE.match(token_stripped):
            flush_chunk()
            current_part = token_stripped
            current_chapter = None
            current_section = None
            current_subsection = None
            current_clause = None
            current_text.append(token)
            
        elif CHAPTER_RE.match(token_stripped):
            flush_chunk()
            current_chapter = token_stripped
            current_section = None
            current_subsection = None
            current_clause = None
            current_text.append(token)
            
        elif SECTION_RE.match(token_stripped):
            flush_chunk()
            current_section = token_stripped
            current_subsection = None
            current_clause = None
            current_text.append(token)
            
        elif SUBSECTION_RE.match(token_stripped):
            flush_chunk()
            current_subsection = token_stripped
            current_clause = None
            current_text.append(token)
            
        elif CLAUSE_RE.match(token_stripped):
            flush_chunk()
            current_clause = token_stripped
            current_text.append(token)
            
        else:
            current_text.append(token)
            
    flush_chunk()
    return chunks

if __name__ == "__main__":
    base = r"c:\Users\sande\OneDrive\Desktop\dataset"
    with open(os.path.join(base, "children's act 075_cleaned.txt"), encoding="utf-8") as f:
        text = f.read()
        
    chunks = segment_text(text)
    
    out_path = os.path.join(base, "scratch", "test_segmentation_output.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(chunks[:50], f, ensure_ascii=False, indent=2)
    print(f"Wrote {len(chunks)} chunks, dumped first 50 to {out_path}")
