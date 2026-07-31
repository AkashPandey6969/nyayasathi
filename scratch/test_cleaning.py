import re
import unicodedata

PREETI_TO_UNI_DIGITS = {
    '!': '१', '@': '२', '#': '३', '$': '४', '%': '५',
    '^': '६', '&': '७', '*': '८', '(': '९', ')': '०',
    '1': '१', '2': '२', '3': '३', '4': '४', '5': '५',
    '6': '६', '7': '७', '8': '८', '9': '९', '0': '०'
}

PREETI_TO_UNI_CHARS = {
    's': 'क', 'v': 'ख', 'u': 'ग', '3': 'घ', 'ª': 'ङ',
    'r': 'च', '5': 'छ', 'h': 'ज', '`': 'ञ', '6': 'ट',
    '7': 'ठ', '8': 'ड', '9': 'ढ', '0': 'ण', 't': 'त',
    'y': 'थ', 'b': 'द', 'w': 'ध', 'g': 'न', 'k': 'प',
    'km': 'फ', 'a': 'ब', 'e': 'भ', 'd': 'म', 'o': 'य',
    'n': 'र'
}

# Footnote patterns including common OCR typos
FOOTNOTE_RE = re.compile(
    r"(?:"
    r"(?:द्वारा|िारा|द्धारा|द्घारा)\s*(?:थप|संशोध|संिोध|संशो|संिो|खारेज|रुपान्तर|रुपान्तिर|परिमार्जन|परिमार्जित|थहप|थपिए|संशोमधि)"
    r"|^(?:थप|सिंशोमधि|संशोधित|संशोधधत|संशोमधि|संिोमधत|थपिएको|थहपएको)[।.]?\s*$"
    r"|^द्रष्टव्य\s*:"
    r"|^रष्टव्य\s*:"
    r"|खारेज\s*ग(?:रि|r)?(?:ए|इ)?को"
    r"|खिहकएको"
    r"|^.*ऐन.*(?:द्वारा|िारा|द्धारा|द्घारा)\s*$"
    r"|संशोधन\s*ग(?:रि|r)?(?:ए|इ)?को\s*ऐन"
    r"|^यो\s+ऐन\s+सं[िi]ि्"
    r"|दोस्रो\s+संशोधनद्वारा\s+थहपएको"
    r"|दोस्रो\s+संिोधनद्वारा\s+संिोमधत"
    r"|केही\s+नेपाल\s+ऐन\s+संशोधन\s+गने\s+ऐन\s+२०७२िारा\s+संिोमधत"
    r"|दोस्रो\s+संशोधनद्वारा\s+संशोमधि"
    r"|लैहिक\s+समानिा\s+कायम\s+गनन\s+िथा\s+लैहिक\s+ह िंसा\s+अन्त्य\s+गनन"
    r")",
    re.IGNORECASE
)

# Isolated marker line pattern
ISOLATED_MARKER_RE = re.compile(
    r'^\s*(?:'
    r'[०-९0-9]+\.?'
    r'|\([०-९0-9क-हa-zA-Z]\)'
    r')\s*$'
)

# Structural starters for line matching
STRUCTURAL_START_RE = re.compile(
    r'^\s*(?:'
    r'(?:दफा\s+|उपदफा\s+|खण्ड\s+)?(?:[०-९0-9]+|[०-९0-9!@#$%^&*()]+)\s*[.=-]'
    r'|\([०-९0-9क-हa-zA-Z!@#$%^&*()_]+\)'
    r'|-[a-zA-Z0-9_!@#$%^&*()१-९]+_'
    r'|पररच्छेद|परिक्षेद|भाग|खण्ड|अनुसूची|दफा\b|उपदफा\b|प्रस्िावना\b|प्रस्तावना\b'
    r')'
)

# Sentence terminators
TERMINATOR_RE = re.compile(r'(?:[।?!]|(?<!\b[०-९a-zA-Z0-9])\.)\s*["”\'’]?\s*$')

def map_digits(s: str) -> str:
    return "".join(PREETI_TO_UNI_DIGITS.get(c, c) for c in s)

def map_char(c: str) -> str:
    return PREETI_TO_UNI_CHARS.get(c, c)

def remove_headers_footers(text: str) -> str:
    # Remove repeated Law Commission website pattern (with typos)
    text = re.sub(r"(?i)^\s*www\.lawcommis[si]+o?n\.gov\.np\s*$", "", text, flags=re.MULTILINE)
    # Remove page numbers (ASCII or Devanagari digits)
    text = re.sub(r"^\s*[0-9०-९]{1,4}\s*$", "", text, flags=re.MULTILINE)
    return text

def is_footnote_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if FOOTNOTE_RE.search(stripped):
        return True
    if stripped in {"थप।", "सिंशोमधि।", "संशोधित।", "थपिएको।", "थहपएको।"}:
        return True
    return False

def remove_footnotes(text: str) -> str:
    lines = text.splitlines()
    kept = []
    for line in lines:
        if is_footnote_line(line):
            continue
        # Drop heavily padded lines used for footnote alignment
        if len(line) - len(line.lstrip()) >= 20 and len(line.strip()) < 80:
            if FOOTNOTE_RE.search(line.strip()) or "द्वारा" in line or "िारा" in line or "द्धारा" in line:
                continue
        kept.append(line)
    return "\n".join(kept)

def normalize_preeti_markers(line: str) -> str:
    # 1. Preeti section marker starting a line: e.g. "!= " -> "१. "
    m = re.match(r"^\s*([!@#$%^&*()1-90]+)=\s*(.*)$", line)
    if m:
        num = map_digits(m.group(1))
        return f"{num}. {m.group(2)}"
        
    # 2. Preeti subsection starting a line: e.g. "-!_" -> "(१) "
    m = re.match(r"^\s*-([!@#$%^&*()1-90]+)_\s*(.*)$", line)
    if m:
        num = map_digits(m.group(1))
        return f"({num}) {m.group(2)}"
        
    # 3. Preeti clause starting a line: e.g. "-s_" -> "(क) "
    m = re.match(r"^\s*-([svu3ªr5h`6789atwbwgk]+)_\s*(.*)$", line)
    if m:
        char = map_char(m.group(1))
        return f"({char}) {m.group(2)}"
        
    return line

def fix_devanagari_spacing(text: str) -> str:
    combining = r"[\u0901-\u0903\u093A-\u094F\u094D\u0951-\u0957]"
    devanagari_char = r"[\u0900-\u097F]"
    
    prev = None
    while prev != text:
        prev = text
        text = re.sub(rf"({devanagari_char})\s+({combining})", r"\1\2", text)
        text = re.sub(rf"(\u094D)\s+({devanagari_char})", r"\1\2", text)

    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\s+([।])", r"\1", text)
    return text

def standardize_markers(text: str) -> str:
    # 1. Section numbers at start of line: e.g. "१. " -> "दफा १. "
    text = re.sub(r"(?m)^(?<!दफा\s)(?P<num>[०-९0-9]+)\.\s*", r"दफा \g<num>. ", text)
    
    # 2. Subsection markers: e.g. "(१)" -> "उपदफा (१)"
    # At start of line:
    text = re.sub(r"(?m)^(?<!उपदफा\s)\((?P<num>[०-९0-9]+)\)\s*", r"उपदफा (\g<num>) ", text)
    # Inline (anywhere else):
    text = re.sub(r"(?<!उपदफा\s)\((?P<num>[०-९0-9]+)\)", lambda m: f"उपदफा ({map_digits(m.group('num'))})", text)
    
    # 3. Clause markers: e.g. "(क)" -> "खण्ड (क)"
    # At start of line:
    text = re.sub(r"(?m)^(?<!खण्ड\s)\((?P<char>[क-हअ-औ\u093f]\u094D?)\)\s*", r"खण्ड (\g<char>) ", text)
    # Inline (anywhere else):
    text = re.sub(r"(?<!खण्ड\s)\((?P<char>[क-हअ-औ\u093f]\u094D?)\)", r"खण्ड (\g<char>)", text)
    
    return text

def clean_text_segment(text: str) -> str:
    # 1. NFC normalize
    text = unicodedata.normalize('NFC', text)
    
    # 2. Remove PUA characters globally
    text = re.sub(r"[\ue000-\uf8ff]", "", text)
    
    # 3. Remove headers/footers
    text = remove_headers_footers(text)
    
    # 4. Remove footnotes
    text = remove_footnotes(text)
    
    # 5. Pre-process lines (normalize Preeti markers to Devanagari)
    lines = text.splitlines()
    preprocessed_lines = []
    for line in lines:
        preprocessed_lines.append(normalize_preeti_markers(line))
        
    # 6. Merge broken line breaks
    merged_lines = []
    current_line = ""
    for line in preprocessed_lines:
        line_stripped = line.strip()
        if not line_stripped:
            if current_line:
                merged_lines.append(current_line)
                current_line = ""
            merged_lines.append("")
            continue
            
        if not current_line:
            current_line = line_stripped
            continue
            
        is_isolated = ISOLATED_MARKER_RE.match(current_line)
        starts_structurally = STRUCTURAL_START_RE.match(line_stripped)
        ends_with_terminator = TERMINATOR_RE.search(current_line)
        
        if is_isolated:
            current_line = current_line + " " + line_stripped
        elif starts_structurally:
            merged_lines.append(current_line)
            current_line = line_stripped
        elif ends_with_terminator:
            merged_lines.append(current_line)
            current_line = line_stripped
        else:
            current_line = current_line + " " + line_stripped
            
    if current_line:
        merged_lines.append(current_line)
        
    full_text = "\n".join(merged_lines)
    
    # 7. Standardize section/clause markers (citation anchors)
    full_text = standardize_markers(full_text)
    
    # 8. Fix Devanagari spacing
    full_text = fix_devanagari_spacing(full_text)
    
    # 9. Clean up whitespaces
    full_text = re.sub(r"\n{3,}", "\n\n", full_text)
    
    return full_text.strip() + "\n"

# Test children's act
with open("children's act 075.txt", encoding="utf-8") as f:
    sample = f.read()

segment = "\n".join(sample.splitlines()[:200])
cleaned = clean_text_segment(segment)

with open("scratch/test_output.txt", "w", encoding="utf-8") as f:
    f.write(cleaned)
