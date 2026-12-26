"""Lightweight BM25 search index over offline Plain-English Search Cards (output/search_cards_en.json).

Additive & safe:
  - If output/search_cards_en.json does not exist yet (or ENABLE_SEARCH_CARDS=0), returns [].
  - Never modifies chroma_db_data/ or output/*_chunks.json.
  - Maps matched card keys back to the OFFICIAL Nepali chunk text for grounding & citation.
"""
from __future__ import annotations

import json
import math
import os
import re
import threading
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
CARDS_PATH = ROOT / "output" / "search_cards_en.json"

_LOCK = threading.Lock()
_LOADED_MTIME: float = -1.0
_CARDS: List[Dict[str, Any]] = []
_BM25 = None
_CHUNK_TEXT_LOOKUP: Dict[tuple[str, int], str] = {}
_CHUNK_META_LOOKUP: Dict[tuple[str, int], Dict[str, Any]] = {}

_EN_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "to", "of", "in",
    "on", "at", "by", "for", "with", "about", "into", "from", "as", "and", "or",
    "but", "if", "then", "else", "that", "this", "these", "those", "it", "its",
    "my", "your", "his", "her", "our", "their", "me", "him", "us", "them", "i",
    "you", "he", "she", "we", "they", "what", "which", "who", "whom", "can", "will",
    "shall", "should", "would", "could", "do", "does", "did", "have", "has", "had",
    "not", "no", "so", "any", "all", "some", "someone", "anyone", "person", "people",
}


def _tokenize_en(text: str) -> List[str]:
    toks = re.findall(r"[a-z0-9]+", (text or "").lower())
    out = []
    for t in toks:
        if t in _EN_STOPWORDS or len(t) <= 1:
            continue
        # Light stemming for common everyday English variants ("built/building", "stole/stolen", etc.)
        if len(t) > 5 and t.endswith("ing"):
            t = t[:-3]
        elif len(t) > 4 and t.endswith("ed"):
            t = t[:-2]
        elif len(t) > 4 and t.endswith("es"):
            t = t[:-2]
        elif len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]
        out.append(t)
    return out


class _SimpleBM25:
    """Zero-dependency pure-Python Okapi BM25 scorer over tokenized English search cards."""

    def __init__(self, corpus_tokens: List[List[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.n_docs = len(corpus_tokens)
        self.doc_freqs: List[Counter] = [Counter(doc) for doc in corpus_tokens]
        self.doc_lens: List[int] = [len(doc) for doc in corpus_tokens]
        self.avgdl = (sum(self.doc_lens) / self.n_docs) if self.n_docs else 1.0
        df: Counter = Counter()
        for cnt in self.doc_freqs:
            for term in cnt:
                df[term] += 1
        self.idf: Dict[str, float] = {
            term: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def get_scores(self, query_tokens: List[str]) -> List[float]:
        scores = [0.0] * self.n_docs
        if not query_tokens:
            return scores
        for i, cnt in enumerate(self.doc_freqs):
            dl = self.doc_lens[i]
            denom_norm = self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
            s = 0.0
            for qt in query_tokens:
                tf = cnt.get(qt)
                if tf:
                    s += self.idf.get(qt, 0.0) * (tf * (self.k1 + 1.0)) / (tf + denom_norm)
            scores[i] = s
        return scores


def _ensure_loaded() -> bool:
    global _LOADED_MTIME, _CARDS, _BM25, _CHUNK_TEXT_LOOKUP, _CHUNK_META_LOOKUP
    if not CARDS_PATH.exists():
        return False
    mtime = CARDS_PATH.stat().st_mtime
    if _BM25 is not None and mtime == _LOADED_MTIME:
        return True

    with _LOCK:
        if _BM25 is not None and mtime == _LOADED_MTIME:
            return True
        try:
            cards = json.loads(CARDS_PATH.read_text(encoding="utf-8"))
            if not isinstance(cards, list) or not cards:
                return False

            # Build official Nepali chunk text/meta lookup once per load
            text_lu: Dict[tuple[str, int], str] = {}
            meta_lu: Dict[tuple[str, int], Dict[str, Any]] = {}
            for d in ("criminal", "family", "land"):
                cpath = ROOT / "output" / f"{d}_chunks.json"
                if cpath.exists():
                    raw = json.loads(cpath.read_text(encoding="utf-8"))
                    for i, ch in enumerate(raw):
                        text_lu[(d, i)] = (ch.get("text") or "").strip()
                        meta_lu[(d, i)] = ch.get("metadata") or {}

            corpus_tokens = []
            valid_cards = []
            for c in cards:
                d = (c.get("domain") or "").lower()
                idx = c.get("chunk_index")
                if (d, idx) not in text_lu:
                    continue
                # Weight title x2 and keywords x2 so everyday English queries hit precisely
                title = c.get("title") or ""
                summary = c.get("summary") or ""
                kws = " ".join(c.get("keywords") or [])
                doc_text = f"{title} {title} {kws} {kws} {summary}"
                corpus_tokens.append(_tokenize_en(doc_text))
                valid_cards.append(c)

            if not valid_cards:
                return False

            _CARDS = valid_cards
            _CHUNK_TEXT_LOOKUP = text_lu
            _CHUNK_META_LOOKUP = meta_lu
            _BM25 = _SimpleBM25(corpus_tokens)
            _LOADED_MTIME = mtime
            print(f"Loaded {len(_CARDS)} Plain-English Search Cards.")
            return True
        except Exception as exc:
            print(f"Search cards unavailable ({exc}); skipping card index.")
            return False


def search_english_cards(
    query: str,
    domains: Optional[List[str]] = None,
    top_k: int = 20,
) -> List[Dict[str, Any]]:
    """Returns top-k OFFICIAL Nepali chunks matched via their Plain-English Search Cards."""
    if not _ensure_loaded():
        return []
    q_toks = _tokenize_en(query)
    if not q_toks:
        return []

    allowed = {d.lower() for d in domains} if domains else None
    scores = _BM25.get_scores(q_toks)
    ranked_idxs = sorted(range(len(scores)), key=lambda i: -scores[i])

    out: List[Dict[str, Any]] = []
    for i in ranked_idxs:
        sc = float(scores[i])
        if sc <= 0.0:
            break
        card = _CARDS[i]
        d = (card.get("domain") or "").lower()
        if allowed and d not in allowed:
            continue
        idx = card.get("chunk_index")
        ne_text = _CHUNK_TEXT_LOOKUP.get((d, idx), "")
        meta = _CHUNK_META_LOOKUP.get((d, idx), {})
        if not ne_text:
            continue
        out.append({
            "text": ne_text,
            "metadata": meta,
            "card_score": round(sc, 4),
            "card_title": card.get("title"),
            "card_summary": card.get("summary"),
        })
        if len(out) >= top_k:
            break
    return out
