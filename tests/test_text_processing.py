import unicodedata
import re
import pytest
from segment_legal_text import segment_text, PART_RE, CHAPTER_RE, SECTION_RE, SUBSECTION_RE

def test_unicode_nfc_normalization():
    # Devanagari text with decomposed combining marks vs composed NFC
    raw_text = "कानुन र न्याय"
    nfd_text = unicodedata.normalize('NFD', raw_text)
    nfc_text = unicodedata.normalize('NFC', nfd_text)
    assert unicodedata.is_normalized('NFC', nfc_text)
    assert nfc_text == raw_text

def test_regex_section_marker_matching():
    # Dafa / Section matches
    assert SECTION_RE.match("दफा १५.") is not None
    assert SECTION_RE.match("दफा १५क.") is not None
    assert SECTION_RE.match("दफा २४२") is not None
    assert SECTION_RE.match("नियम १५") is None

def test_regex_chapter_marker_matching():
    # Parichhed / Chapter matches
    assert CHAPTER_RE.match("परिच्छेद ३") is not None
    assert CHAPTER_RE.match("पररच्छेद-४") is not None
    assert CHAPTER_RE.match("खण्ड १") is None

def test_regex_part_marker_matching():
    # Bhag / Part matches
    assert PART_RE.match("भाग १") is not None
    assert PART_RE.match("भाग २") is not None

def test_text_segmentation_structure():
    sample_legal_text = """
    भाग १ प्रारम्भिक
    परिच्छेद १ सामान्य व्यवस्था
    दफा १ संक्षिप्त नाम र प्रारम्भ: यो ऐन नेपालभर लागू हुनेछ।
    दफा २ परिभाषा: विषय वा प्रसङ्गले अर्को अर्थ नलागेमा यस ऐनमा।
    """
    chunks = segment_text(sample_legal_text)
    assert len(chunks) >= 2
    # Check that metadata section tags are populated
    sections = [c["metadata"]["section"] for c in chunks if c["metadata"].get("section")]
    assert any("दफा १" in s for s in sections)
    assert any("दफा २" in s for s in sections)
