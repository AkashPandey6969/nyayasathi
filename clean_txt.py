"""Clean extracted Nepali legal .txt files (steps 1-4)."""
import os
import re
import sys
import unicodedata
import npttf2utf
from npttf2utf import FontMapper

_MAP_JSON = os.path.join(npttf2utf.__path__[0], 'map.json')
try:
    PREETI_MAPPER = FontMapper(_MAP_JSON)
except Exception:
    PREETI_MAPPER = None

def is_english(text: str) -> bool:
    """Heuristically determine if a text is primarily English."""
    text_lower = text.lower()
    en_words = [' the ', ' and ', ' of ', ' to ', ' in ']
    # If the text has a decent amount of common English words, assume it's English
    count = sum(text_lower.count(w) for w in en_words)
    return count > 5

# PDF export symbols / decorative markers to strip from line starts
SYMBOL_CHARS = set(
    "→←↑↓▪▫●○■□◆◇★☆▲△▼▽"
    "\uf0b2\uf0b3\uf0b7\uf0b8\uf0d8\uf0e0\uf0e7\uf0e8\uf0e9\uf0f0"
    "\uf020\uf02a\uf02b\uf02c\uf02d\uf02e\uf02f\uf030\uf031\uf032"
    "\uf033\uf034\uf035\uf036\uf037\uf038\uf039\uf03a\uf03b\uf03c"
    "\uf03d\uf03e\uf03f\uf040\uf041\uf042\uf043\uf044\uf045\uf046"
    "\uf047\uf048\uf049\uf04a\uf04b\uf04c\uf04d\uf04e\uf04f\uf050"
    "\uf051\uf052\uf053\uf054\uf055\uf056\uf057\uf058\uf059\uf05a"
    "\uf05b\uf05c\uf05d\uf05e\uf05f\uf060\uf061\uf062\uf063\uf064"
    "\uf065\uf066\uf067\uf068\uf069\uf06a\uf06b\uf06c\uf06d\uf06e"
    "\uf06f\uf070\uf071\uf072\uf073\uf074\uf075\uf076\uf077\uf078"
    "\uf079\uf07a\uf07b\uf07c\uf07d\uf07e\uf07f\uf080\uf081\uf082"
    "\uf083\uf084\uf085\uf086\uf087\uf088\uf089\uf08a\uf08b\uf08c"
    "\uf08d\uf08e\uf08f\uf090\uf091\uf092\uf093\uf094\uf095\uf096"
    "\uf097\uf098\uf099\uf09a\uf09b\uf09c\uf09d\uf09e\uf09f\uf0a0"
    "\uf0a1\uf0a2\uf0a3\uf0a4\uf0a5\uf0a6\uf0a7\uf0a8\uf0a9\uf0aa"
    "\uf0ab\uf0ac\uf0ad\uf0ae\uf0af\uf0b0\uf0b1\uf0b4\uf0b5\uf0b6"
    "\uf0b9\uf0ba\uf0bb\uf0bc\uf0bd\uf0be\uf0bf\uf0c0\uf0c1\uf0c2"
    "\uf0c3\uf0c4\uf0c5\uf0c6\uf0c7\uf0c8\uf0c9\uf0ca\uf0cb\uf0cc"
    "\uf0cd\uf0ce\uf0cf\uf0d0\uf0d1\uf0d2\uf0d3\uf0d4\uf0d5\uf0d6"
    "\uf0d7\uf0d9\uf0da\uf0db\uf0dc\uf0dd\uf0de\uf0df\uf0e1\uf0e2"
    "\uf0e3\uf0e4\uf0e5\uf0e6\uf0ea\uf0eb\uf0ec\uf0ed\uf0ee\uf0ef"
    "\uf0f1\uf0f2\uf0f3\uf0f4\uf0f5\uf0f6\uf0f7\uf0f8\uf0f9\uf0fa"
    "\uf0fb\uf0fc\uf0fd\uf0fe\uf0ff"
)

SKIP_FILES = {
    "extraction_log.txt",
    "cleaning_log.txt",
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

# Isolated marker line pattern for layout reconstruction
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

def strip_decorative_symbols(text: str) -> str:
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            lines.append("")
            continue

        # Remove leading PDF symbol markers
        while stripped and (stripped[0] in SYMBOL_CHARS or ord(stripped[0]) >= 0xF000):
            stripped = stripped[1:].lstrip()

        # Remove trailing symbol markers and placeholder dots
        stripped = re.sub(r"[\.…]{5,}", "", stripped).strip()
        stripped = re.sub(r"[\uf020-\uf0ff]", "", stripped).strip()

        # Drop lines that are only symbols, dots, or placeholders
        core = re.sub(r"[\s\.…\-_→←↑↓▪▫●○■□◆◇★☆▲△▼▽]+", "", stripped)
        if not core:
            continue
        if re.fullmatch(r"[\.…\s\-_→]+", stripped):
            continue
        if re.fullmatch(r"\.{5,}", stripped):
            continue

        lines.append(stripped)
    return "\n".join(lines)

def normalize_preeti_markers(line: str) -> str:
    # 1. Preeti section marker starting a line: e.g. "!= " or "!)" -> "१. "
    m = re.match(r"^\s*([!@#$%^&*()]+)[.=-]?\s*(.*)$", line)
    if m:
        num = map_digits(m.group(1))
        # Only treat as section marker if it's 1-3 digits
        if len(num) <= 3:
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

def fix_ocr_typos(text: str) -> str:
    # Common Nepali OCR typos
    replacements = [
        (r"सिंशोधन", r"संशोधन"),
        (r"सिंशोमधि", r"संशोधित"),
        (r"संिोमधत", r"संशोधित"),
        (r"संशोधधत", r"संशोधित"),
        (r"गने\s+ऐन", r"गर्ने ऐन"),
        (r"गने\s+नेपाल", r"गर्ने नेपाल"),
        (r"मममि", r"मिति"),
        (r"\bकेी\b", r"केही"),
        (r"केी", r"केही"),
        (r"सिंहिधान", r"संविधान"),
        (r"िारा", r"द्वारा"),
        (r"द्धारा", r"द्वारा"),
        (r"द्घारा", r"द्वारा"),
        (r"ह िंसा", r"हिंसा"),
        (r"रुपान्तिर", r"रुपान्तर"),
        (r"थहपएको", r"थपिएको"),
        (r"परिमार्जित", r"परिमार्जित"), # Correct spelling is परिमार्जित, just ensuring no typo mapping
        (r"प्रथि", r"प्रथम"),
        (r"लालोिहर", r"लालमोहर"),
        (r"लालिोहर", r"लालमोहर"),
        (r"प्रकाशति", r"प्रकाशित"),
        
        # Land corpus specific (OCR misread `ि` as a preceding `ह` or `म` or `द` or `र` or `त्त`)
        (r"हवभाग", r"विभाग"), (r"हववरण", r"विवरण"), (r"हवशेष", r"विशेष"), (r"हवमभन्न", r"विभिन्न"),
        (r"हवतरण", r"वितरण"), (r"कायथहवमध", r"कार्यविधि"), (r"हवमध", r"विधि"), (r"हवपरीत", r"विपरीत"),
        (r"हवहवध", r"विविध"), (r"हवस्तार", r"विस्तार"), (r"हवक्रम", r"विक्रम"), (r"हववाद", r"विवाद"),
        (r"हवरोध", r"विरोध"), (r"हविीय", r"वित्तीय"), (r"हवषय", r"विषय"), (r"साहवक", r"साविक"),
        
        (r"मनवेदन", r"निवेदन"), (r"मनवेदक", r"निवेदक"), (r"मनयुक्त", r"नियुक्त"), (r"मनयन्रण", r"नियन्त्रण"),
        (r"स्थामनय", r"स्थानीय"), (r"मनधाथरण", r"निर्धारण"), (r"मनधाथररत", r"निर्धारित"), (r"मनरीिण", r"निरीक्षण"),
        (r"\bमनज", r"निज"), (r"मनदेशन", r"निर्देशन"), (r"मनष्कृय", r"निष्कृय"), (r"मनकास", r"निकास"),
        (r"मनकाल्ने", r"निकाल्ने"), (r"मनवारण", r"निवारण"), (r"मनणथय", r"निर्णय"), (r"मनयम", r"नियम"),
        (r"मनममि", r"निमित्त"), (r"मनजी", r"निजी"), 
        
        (r"त्तजल्ला", r"जिल्ला"), (r"त्तजममदार", r"जिमिदार"), (r"बमोत्तजम", r"बमोजिम"), (r"रत्तजिेशन", r"रजिष्ट्रेशन"),
        (r"मस्जीद", r"मस्जिद"), (r"\bत्तज\b", r"जि"),
        
        (r"पररच्छेद", r"परिच्छेद"), (r"पररभाषा", r"परिभाषा"), (r"पररणत", r"परिणत"), (r"सुपररवेिण", r"सुपरीवेक्षण"),
        (r"पररत्तस्थमत", r"परिस्थिति"), (r"पररचय", r"परिचय"), (r"मसलमसला", r"सिलसिला"),
        
        (r"गररने", r"गरिने"), (r"गररएको", r"गरिएको"), (r"गररएका", r"गरिएका"), (r"गररएमा", r"गरिएमा"), (r"गररददन", r"गरिदिन"),
        
        (r"ददई", r"दिई"), (r"ददने", r"दिने"), (r"ददएको", r"दिएको"), (r"ददएका", r"दिएका"), (r"ददएमा", r"दिएमा"),
        (r"ददन", r"दिन"), (r"ददंदा", r"दिंदा"), (r"तोहकदद", r"तोकिदि"),
        
        (r"मलन", r"लिन"), (r"मलने", r"लिने"), (r"मलई", r"लिई"), (r"मलनु", r"लिनु"), (r"मलएमा", r"लिएमा"),
        (r"मलखत", r"लिखत"), (r"नमलई", r"नलिई"), (r"बुत्तिमल", r"बुझिलि"), (r"लमलतपुर", r"ललितपुर"),
        
        (r"समममत", r"समिति"), (r"मममत", r"मिति"), (r"भूमम", r"भूमि"), (r"स्वाममत्व", r"स्वामित्व"),
        (r"ममन्हा", r"मिन्हा"), (r"ममलापर", r"मिलापत्र"), (r"प्राथममकता", r"प्राथमिकता"), (r"धममथक", r"धार्मिक"),
        (r"धाममथक", r"धार्मिक"),
        
        (r"स्वीकृमत", r"स्वीकृति"), (r"जमत", r"जति"), (r"त्यमत", r"त्यति"), (r"यमत", r"यति"), (r"कमत", r"कति"),
        (r"मतरो", r"तिरो"), (r"मतनुथ", r"तिर्नु"), (r"नमतरे", r"नतिरे"), (r"अनुममत", r"अनुमति"),
        (r"मतर", r"तिर"), (r"प्रमतशत", r"प्रतिशत"), (r"सहममत", r"सहमति"), (r"सम्ममत", r"सम्मति"),
        (r"मनामसब", r"मनासिब"), (r"मुनामसव", r"मुनासिब"),
        
        (r"पमछ", r"पछि"), (r"मभर", r"भित्र"), (r"अमभलेख", r"अभिलेख"), (r"मभड्न", r"भिड्न"),
        
        (r"मसफाररस", r"सिफारिस"), (r"मसफाररश", r"सिफारिस"), (r"हैमसयत", r"हैसियत"), (r"मसन्धुली", r"सिन्धुली"),
        (r"मसराहा", r"सिराहा"), (r"मसन्धुपाल्चोक", r"सिन्धुपाल्चोक"), (r"अमसना", r"असिना"),
        
        (r"अमधकार", r"अधिकार"), (r"अमधकारी", r"अधिकारी"), (r"प्राकृमतक", r"प्राकृतिक"), (r"बददथया", r"बर्दिया"),
        (r"धाददङ", r"धादिङ"), (r"मार", r"मात्र"), (r"कायाथलय", r"कार्यालय"), (r"पनेछ", r"पर्नेछ"),
        (r"बुिाउने", r"बुझाउने"), (r"स्मालपोत", r": मालपोत"), (r"रचमलत", r"प्रचलित"), (r"जररवाना", r"जरिबाना"),
        (r"जररबाना", r"जरिबाना"), (r"गने", r"गर्ने"), (r"पने", r"पर्ने"), (r"हकमसम", r"किसिम"),
        
        # क्ष misread as ि
        (r"िेर", r"क्षेत्र"), (r"िण", r"क्षण"), (r"रिा", r"रक्षा")
    ]
    for pattern, replacement in replacements:
        text = re.sub(pattern, replacement, text)
    return text

def fix_devanagari_spacing(text: str) -> str:
    combining = r"[\u0901-\u0903\u093A-\u094F\u094D\u0951-\u0957]"
    devanagari_char = r"[\u0900-\u097F]"
    
    prev = None
    while prev != text:
        prev = text
        text = re.sub(rf"({devanagari_char})\s+({combining})", r"\1\2", text)
        text = re.sub(rf"(\u094D)\s+({devanagari_char})", r"\1\2", text)

    # Collapse multiple spaces (keep single spaces between words)
    text = re.sub(r"[ \t]{2,}", " ", text)
    # Normalize spacing before danda
    text = re.sub(r"\s+([।])", r"\1", text)
    return text

def standardize_markers(text: str) -> str:
    # 1. Section numbers at start of line: e.g. "१. " or "१" -> "दफा १. " (up to 3 digits)
    text = re.sub(r"(?m)^(?<!दफा\s)(?<!र्दफा\s)(?P<num>[०-९0-9]{1,3})\.?(?:\s+|$)", r"दफा \g<num>. ", text)
    
    # 2. Subsection markers: e.g. "(१)" -> "उपदफा (१)"
    # At start of line:
    text = re.sub(r"(?m)^(?<!उपदफा\s)(?<!उपर्दफा\s)\((?P<num>[०-९0-9]+)\)\s*", r"उपदफा (\g<num>) ", text)
    # Inline (anywhere else):
    text = re.sub(r"(?<!उपदफा\s)(?<!उपर्दफा\s)\((?P<num>[०-९0-9]+)\)", lambda m: f"उपदफा ({map_digits(m.group('num'))})", text)
    
    # 3. Clause markers: e.g. "(क)" -> "खण्ड (क)"
    # At start of line:
    text = re.sub(r"(?m)^(?<!खण्ड\s)\((?P<char>[क-हअ-औ\u093f]\u094D?)\)\s*", r"खण्ड (\g<char>) ", text)
    # Inline (anywhere else):
    text = re.sub(r"(?<!खण्ड\s)\((?P<char>[क-हअ-औ\u093f]\u094D?)\)", r"खण्ड (\g<char>)", text)
    
    return text

def clean_text(text: str) -> str:
    # 1. NFC normalize
    text = unicodedata.normalize('NFC', text)
    
    # 2. Remove PUA characters globally
    text = re.sub(r"[\ue000-\uf8ff]", "", text)
    
    # 3. Remove headers/footers
    text = remove_headers_footers(text)
    
    # 4. Remove footnotes
    text = remove_footnotes(text)
    
    # 5. Strip decorative symbols
    text = strip_decorative_symbols(text)
    
    # 6. Pre-process lines (normalize Preeti markers to Devanagari)
    lines = text.splitlines()
    preprocessed_lines = []
    for line in lines:
        preprocessed_lines.append(normalize_preeti_markers(line))
        
    # 7. Merge broken line breaks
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
    
    # 8. Standardize section/clause markers (citation anchors)
    full_text = standardize_markers(full_text)
    
    # 9. Convert remaining Preeti strings to Unicode
    if PREETI_MAPPER:
        # Hide standard parentheses so they don't get mapped to ९ and ०
        full_text = full_text.replace('(', '\uE001').replace(')', '\uE002')
        tokens = re.split(r'(\s+)', full_text)
        new_tokens = []
        for t in tokens:
            if t.isspace() or not t:
                new_tokens.append(t)
                continue
            ascii_chars = len(re.findall(r'[a-zA-Z\[\]\{\}\\|\;\:\'\"\,\.\/\?\!\@\#\$\%\^\&\*\-\_\=\+0-9]', t))
            deva_chars = len(re.findall(r'[\u0900-\u097F]', t))
            if ascii_chars > deva_chars and ascii_chars > 0:
                if not re.fullmatch(r'(?i)(the|and|of|to|in|is|for|act|law|section|nepal|government)', t):
                    try:
                        t = PREETI_MAPPER.map_to_unicode(t, 'Preeti')
                    except Exception:
                        pass
            new_tokens.append(t)
        full_text = ''.join(new_tokens)
        # Restore standard parentheses
        full_text = full_text.replace('\uE001', '(').replace('\uE002', ')')
        
    # 10. Fix Devanagari spacing (merges stray vowels like "के ी" -> "केी")
    full_text = fix_devanagari_spacing(full_text)
    
    # Fix Nepali OCR typos (runs after spacing so it can match merged characters like "केी")
    full_text = fix_ocr_typos(full_text)
            
    # 11. Clean up whitespaces
    full_text = re.sub(r"\n{3,}", "\n\n", full_text)
    
    return full_text.strip() + "\n"

def main() -> None:
    base = os.path.dirname(os.path.abspath(__file__))
    os.chdir(base)

    txt_dir = os.path.join(base, "txt_files")
    data_dir = os.path.join(base, "data")
    
    # Map original files to their target directories
    file_mapping = {
        "parmad.txt": "criminal",
        "मुलुकी-अपराध-संहिता-ऐन-२०७४.txt": "criminal",
        "15.घरेलु हिंसा (कसूर र सजाय) ऐन, २०६६_vq6r3kv.txt": "family",
        "children's act 075.txt": "family",
        "मुलुकी_देवानी_(संहिता) ऐन,_२०७४.txt": "family",
        "6.भम_समबनध_ऐन_२०२१.txt": "land",
        "land acqusition acr 034.txt": "land",
        "land revenue act 034.txt": "land"
    }

    log_lines = []
    for filename, domain in file_mapping.items():
        in_path = os.path.join(txt_dir, filename)
        if not os.path.exists(in_path):
            print(f"Skipping {filename} (not found)")
            continue
            
        with open(in_path, encoding="utf-8") as f:
            raw = f.read()
            
        cleaned = clean_text(raw)
        
        out_name = f"{os.path.splitext(filename)[0]}_cleaned.txt"
        out_dir = os.path.join(data_dir, domain)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, out_name)
        
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(cleaned)
            
        log_lines.append(
            f"{filename} -> {domain}/{out_name} | raw={len(raw)} cleaned={len(cleaned)} "
            f"removed={len(raw) - len(cleaned)}"
        )

    log_path = os.path.join(base, "cleaning_log.txt")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines))

    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(log_lines))

if __name__ == "__main__":
    main()
