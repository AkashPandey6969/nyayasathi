import os
import re
import json
import unicodedata
from transformers import AutoTokenizer

# Initialize tokenizer for exact token counting
TOKENIZER = AutoTokenizer.from_pretrained('intfloat/multilingual-e5-large')

# Regex for structural markers
CHAPTER_RE = re.compile(r"^(पर[रि]च्छेद\s*[-–]?\s*[०-९0-9क-ह]+)")
SECTION_RE = re.compile(r"^(दफा\s+[०-९0-9]+[क-ह]?\.?)")

# Regex for splitting on structural boundaries
# We split on Chapter and Section to avoid chunks crossing these boundaries.
STRUCT_MARKER_RE = re.compile(
    r"(?m)^("
    r"पर[रि]च्छेद\s*[-–]?\s*[०-९0-9क-ह]+"
    r"|दफा\s+[०-९0-9]+[क-ह]?\.?"
    r")"
)

# Regex for splitting sentences (Devanagari danda, period, question mark)
SENTENCE_SPLIT_RE = re.compile(r'(?<=[।.?])\s+')

def exact_tokens(text):
    return len(TOKENIZER.encode(text))

def chunk_text_by_tokens(text, max_tokens=500, overlap=50):
    sentences = SENTENCE_SPLIT_RE.split(text)
    chunks = []
    
    current_chunk_sentences = []
    current_token_count = 0
    
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
            
        sentence_tokens = exact_tokens(sentence)
        
        # If adding this sentence exceeds max_tokens AND we already have sentences
        if current_token_count + sentence_tokens > max_tokens and current_chunk_sentences:
            # Finalize current chunk
            chunks.append(" ".join(current_chunk_sentences))
            
            # Start new chunk with overlap
            # Backtrack sentences until we get ~overlap tokens
            overlap_sentences = []
            overlap_tokens = 0
            for prev_sentence in reversed(current_chunk_sentences):
                prev_tokens = exact_tokens(prev_sentence)
                if overlap_tokens + prev_tokens > overlap and overlap_sentences:
                    break
                overlap_sentences.insert(0, prev_sentence)
                overlap_tokens += prev_tokens
                
            current_chunk_sentences = overlap_sentences
            current_chunk_sentences.append(sentence)
            current_token_count = overlap_tokens + sentence_tokens
        else:
            current_chunk_sentences.append(sentence)
            current_token_count += sentence_tokens
            
    if current_chunk_sentences:
        chunks.append(" ".join(current_chunk_sentences))
        
    return chunks

def extract_sections(text):
    # 1. NFC Normalization
    text = unicodedata.normalize('NFC', text)
    
    tokens = STRUCT_MARKER_RE.split(text)
    
    sections = []
    current_chapter = None
    current_section = None
    current_text = []
    
    def flush_section():
        if current_text:
            text_str = "".join(current_text).strip()
            if text_str:
                sections.append({
                    "text": text_str,
                    "chapter": current_chapter,
                    "section_number": current_section
                })
            current_text.clear()

    for token in tokens:
        if not token:
            continue
            
        token_stripped = token.strip()
        
        if CHAPTER_RE.match(token_stripped):
            flush_section()
            current_chapter = token_stripped
            current_section = None
            current_text.append(token)
            
        elif SECTION_RE.match(token_stripped):
            flush_section()
            current_section = token_stripped
            current_text.append(token)
            
        else:
            current_text.append(token)
            
    flush_section()
    return sections

def process_corpus(data_dir, output_dir):
    domains = ["criminal", "family", "land"]
    
    os.makedirs(output_dir, exist_ok=True)
    
    summary_log = {
        "criminal": {"total_chunks": 0, "total_length": 0, "failed_sections": 0},
        "family": {"total_chunks": 0, "total_length": 0, "failed_sections": 0},
        "land": {"total_chunks": 0, "total_length": 0, "failed_sections": 0}
    }
    
    for domain in domains:
        domain_path = os.path.join(data_dir, domain)
        if not os.path.exists(domain_path):
            continue
            
        domain_chunks = []
        
        for filename in os.listdir(domain_path):
            if not filename.endswith(".txt"):
                continue
                
            act_name = filename.replace("_cleaned.txt", "").replace(".txt", "")
            filepath = os.path.join(domain_path, filename)
            
            with open(filepath, "r", encoding="utf-8") as f:
                text = f.read()
                
            sections = extract_sections(text)
            
            for sec in sections:
                if not sec["text"]:
                    continue
                    
                # If section text is too long, chunk it
                # We use 500 tokens to stay under the 512 token limit
                try:
                    text_chunks = chunk_text_by_tokens(sec["text"], max_tokens=500, overlap=50)
                    
                    # Detect language for metadata
                    is_english_doc = sec["text"].lower().count(' the ') > 2 or sec["text"].lower().count(' and ') > 2
                    language_code = "en" if is_english_doc else "ne"
                    
                    for chunk_text in text_chunks:
                        domain_chunks.append({
                            "text": chunk_text,
                            "metadata": {
                                "domain": domain,
                                "act_name": act_name,
                                "chapter": sec["chapter"],
                                "section_number": sec["section_number"],
                                "language": language_code
                            }
                        })
                        summary_log[domain]["total_chunks"] += 1
                        summary_log[domain]["total_length"] += exact_tokens(chunk_text)
                except Exception as e:
                    summary_log[domain]["failed_sections"] += 1
                    print(f"Failed to chunk section {sec['section_number']} in {filename}: {e}")
                    
        # Write domain JSON
        out_filepath = os.path.join(output_dir, f"{domain}_chunks.json")
        with open(out_filepath, "w", encoding="utf-8") as f:
            json.dump(domain_chunks, f, ensure_ascii=False, indent=2)
            
    print("\n--- Summary Log ---")
    for domain in domains:
        stats = summary_log[domain]
        total_chunks = stats["total_chunks"]
        avg_len = stats["total_length"] / total_chunks if total_chunks > 0 else 0
        failed = stats["failed_sections"]
        
        print(f"Domain: {domain}")
        print(f"  Total Chunks: {total_chunks}")
        print(f"  Avg Chunk Length (words): {avg_len:.2f}")
        print(f"  Failed Sections: {failed}")
        print()

if __name__ == "__main__":
    base_dir = r"c:\Users\sande\OneDrive\Desktop\dataset"
    data_dir = os.path.join(base_dir, "data")
    output_dir = os.path.join(base_dir, "output")
    
    process_corpus(data_dir, output_dir)
