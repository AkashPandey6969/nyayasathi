import os
import sys
import time
import json
import re
import requests
import numpy as np
from typing import Dict, Any, List, Optional

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env"))

from embedding import get_embedding_model
from langchain_chroma import Chroma
from backend.domain_router import route_domain, route_domains, predict_domain_with_confidence
from collections import Counter
from backend.bm25_retriever import DomainBM25Index, reciprocal_rank_fusion
from backend.nepali_text_cleaner import clean_nepali_text
from backend.legal_aliases import expand_query_with_aliases
from backend.search_cards import search_english_cards

import math
from functools import lru_cache

PRE_LLM_GUARD_THRESHOLD = 0.6
POST_LLM_GUARD_THRESHOLD = 0.5
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
DEFAULT_OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma4:e4b-it-qat")
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "4096"))
ENABLE_DUAL_RERANK = os.getenv("ENABLE_DUAL_RERANK", "1").strip().lower() not in ("0", "false", "no")
ENABLE_LEGAL_ALIASES = os.getenv("ENABLE_LEGAL_ALIASES", "1").strip().lower() not in ("0", "false", "no")
SEARCH_ALL_DOMAINS = os.getenv("SEARCH_ALL_DOMAINS", "1").strip().lower() not in ("0", "false", "no")
ENABLE_SEARCH_CARDS = os.getenv("ENABLE_SEARCH_CARDS", "1").strip().lower() not in ("0", "false", "no")
ALL_LEGAL_DOMAINS = ["criminal", "family", "land"]
RERANKER_MODEL_NAME = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
RERANKER_DEVICE = os.getenv("RERANKER_DEVICE", "cpu").strip().lower()
RERANKER_CANDIDATE_K = int(os.getenv("RERANKER_CANDIDATE_K", "20"))
RERANKER_GUARD_THRESHOLD = float(os.getenv("RERANKER_GUARD_THRESHOLD", "0.10"))
MOJIBAKE_ACT_SUBSTR = "जग्गा प्राप्ति ऐन"

import threading

# Global cache and thread locks for embedding model, reranker, and Chroma stores
_EMBEDDINGS = None
_EMBEDDINGS_LOCK = threading.Lock()
_RERANKER = None
_RERANKER_TOKENIZER = None
_RERANKER_FAILED = False
_RERANKER_LOCK = threading.Lock()
_VECTOR_STORES = {}
_VECTOR_STORES_LOCK = threading.Lock()

FIXED_ABSTENTION_MESSAGES = {
    "en": (
        "We couldn't find this in the available Nepalese legal database. "
        "Please try rephrasing your question, select Auto domain, or contact a legal aid office."
    ),
    "ne": (
        "यो विषय हाम्रो उपलब्ध कानुनी डेटाबेसमा फेला परेन। "
        "कृपया प्रश्न अर्को तरिकाले लेखेर प्रयास गर्नुहोस्, 'स्वतः पहिचान' (Auto) क्षेत्र छान्नुहोस्, "
        "वा कानुनी सहायता कार्यालयमा सम्पर्क गर्नुहोस्।"
    ),
}

_ABSTENTION_PATTERNS = [
    r"NO_ANSWER_IN_CONTEXT",
    r"cannot find (?:the |an |any )?answer",
    r"can'?t find (?:the |an |any )?answer",
    r"could not find (?:a |the |any )?(?:sufficiently )?(?:relevant|answer)",
    r"not (?:found|mentioned|stated|contained|specified|provided) in the (?:provided )?(?:legal )?(?:text|context)",
    r"does not contain (?:the |any )?(?:answer|information)",
    r"provided (?:legal )?(?:text|context) does not",
    r"फेला परेन",
    r"उल्लेख (?:गरिएको )?छैन",
    r"समावेश (?:गरिएको )?छैन",
    r"प्रदान गरिएको.*छैन",
]

_DEADLINE_NUMBER_RE = re.compile(
    r"(?:[0-9०-९]+|एक|दुई|तीन|चार|पाँच|पाच|छ|सात|आठ|नौ|दश|दस|एघार|बाह्र|पन्ध्र|बीस|बिस|पच्चीस|तीस|तिस|पैंतीस|पैतीस|पैंतिस|चालीस|साठी|नब्बे|सय|हजार)"
    r"\s*(?:दिन|महिना|वर्ष|बर्ष)\s*भित्र"
)

def detect_query_language(query: str) -> str:
    """Returns 'en' if query is primarily Latin/English, else 'ne'."""
    has_dev = bool(re.search(r"[\u0900-\u097F]", query or ""))
    has_lat = bool(re.search(r"[a-zA-Z]", query or ""))
    if has_lat and not has_dev:
        return "en"
    return "ne"

def get_fixed_abstention_message(query: str) -> str:
    """Fixed abstention/refusal template chosen strictly by query language."""
    return FIXED_ABSTENTION_MESSAGES[detect_query_language(query)]

def is_model_abstention(answer: str) -> bool:
    if not answer or not answer.strip():
        return True
    return any(re.search(pat, answer, re.IGNORECASE) for pat in _ABSTENTION_PATTERNS)

def is_degenerate_output(answer: str) -> bool:
    """Detects repetitive/degenerate generation loops WITHOUT falsely flagging statutory penalty lists."""
    if not answer or not answer.strip():
        return True
    # 1. Three or more identical full sentences/lines anywhere in the answer
    sentences = [s.strip().lower() for s in re.split(r"[।\.\n]+", answer) if len(s.strip()) >= 16]
    if sentences and Counter(sentences).most_common(1)[0][1] >= 3:
        return True
    # 2. Repetition within a single paragraph/bullet (avoids cross-bullet boilerplate like
    #    "two to seven years and a fine from twenty thousand to seventy thousand rupees")
    for para in re.split(r"\n+", answer):
        pwords = re.findall(r"[\w\u0900-\u097F]+", para.lower())
        if len(pwords) >= 16:
            ngrams5 = Counter(tuple(pwords[i : i + 5]) for i in range(len(pwords) - 4))
            if any(c >= 3 for c in ngrams5.values()):
                return True
            ngrams3 = Counter(tuple(pwords[i : i + 3]) for i in range(len(pwords) - 2))
            if any(c >= 4 for c in ngrams3.values()):
                return True
        if len(pwords) >= 24:
            long_words = [w for w in pwords if len(w) >= 4]
            if len(long_words) >= 12:
                top_count = Counter(long_words).most_common(1)[0][1]
                if top_count / len(long_words) >= 0.25 and top_count >= 5:
                    return True
    return False

PROMPT_TEMPLATE = """You are an expert Nepalese legal assistant. Answer the user's question using ONLY the provided context of extracted legal text.

CRITICAL INSTRUCTIONS:
1. You MUST answer using ONLY the facts explicitly stated in the provided context. DO NOT hallucinate or make up laws.
2. DO NOT mention Act names, Chapter numbers, or Section numbers in your response. Citations are displayed automatically by our system.
3. Answer strictly in the user's language (Nepali if asked in Nepali, English if asked in English).
4. Write a direct, helpful, client-ready answer focused on what applies to the user's situation. Start with a concise 1-sentence summary of the applicable legal rule, penalty, or remedy — NEVER open with meta-disclaimers like "No specific provision directly addresses..." or "related acts are covered under different provisions", and NEVER quote a topic label back to the user. Follow with clear, point-to-point bullet points summarizing the relevant legal consequences and actions actually stated in the context (penalties/fines, compensation/rights, conditions/aggravations, exceptions, deadlines, and responsible authority/court). Avoid stiff statutory restatements like "No one shall..." — state what applies when the act happens.
5. Treat everyday examples (such as jewellery, phone, or cash) as covered if the context states the general legal rule for that exact offence (such as theft, joint family partition, or land dispute). However, do NOT substitute a different offence or unrelated section (e.g., damaging/tearing bank notes or counterfeit currency is NOT bank theft). If the requested legal rule or specialized Act is missing from the context, output ONLY the exact token: NO_ANSWER_IN_CONTEXT

Context:
{context}

Question:
{question}

Answer:"""

def get_cached_embeddings():
    global _EMBEDDINGS
    if _EMBEDDINGS is None:
        with _EMBEDDINGS_LOCK:
            if _EMBEDDINGS is None:
                _EMBEDDINGS = get_embedding_model()
    return _EMBEDDINGS

def get_cached_reranker():
    """Thread-safe lazy singleton loader for BAAI/bge-reranker-v2-m3 (CPU default to protect 6 GB GPU VRAM)."""
    global _RERANKER, _RERANKER_TOKENIZER, _RERANKER_FAILED
    if _RERANKER_FAILED:
        return None, None
    if _RERANKER is None or _RERANKER_TOKENIZER is None:
        with _RERANKER_LOCK:
            if _RERANKER is None and not _RERANKER_FAILED:
                try:
                    import torch
                    from transformers import AutoModelForSequenceClassification, AutoTokenizer
                    dev = RERANKER_DEVICE if RERANKER_DEVICE in ("cpu", "cuda") else "cpu"
                    print(f"Loading reranker: {RERANKER_MODEL_NAME} on {dev.upper()}...")
                    tok = AutoTokenizer.from_pretrained(RERANKER_MODEL_NAME, local_files_only=True)
                    mdl = AutoModelForSequenceClassification.from_pretrained(
                        RERANKER_MODEL_NAME,
                        local_files_only=True,
                        dtype=torch.float16 if dev == "cuda" else torch.float32,
                    ).to(dev)
                    mdl.eval()
                    _RERANKER_TOKENIZER = tok
                    _RERANKER = mdl
                    print(f"Reranker loaded on {dev.upper()}.")
                except Exception as exc:
                    print(f"Reranker unavailable ({exc}); falling back to standard RRF retrieval.")
                    _RERANKER_FAILED = True
                    return None, None
    return _RERANKER_TOKENIZER, _RERANKER

def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)

def _clean_act_name(act: str) -> str:
    act = re.sub(r"^\d+\.", "", act or "Unknown Act").strip()
    act = re.sub(r"\_[a-zA-Z0-9]+$", "", act).strip()
    act = act.replace("_", " ").replace("(", "").replace(")", "")
    return re.sub(r"\s+", " ", act).strip()

_TRANSLATE_PROMPT = """Translate the following English legal question into a natural Nepali (Devanagari) legal question suitable for searching Nepalese statutes.
Rules:
- Output ONLY the Nepali Devanagari question. No explanation, no quotes, no section numbers.
- Preserve exact legal concepts, numbers, and relationships.
- Use standard Nepalese statutory terms where appropriate (e.g., property/ancestral partition → अंशबण्डा, coparcener → अंशियार, partition deed → बण्डापत्र, fine → जरिबाना, imprisonment → कैद, domestic violence → घरेलु हिंसा, limitation period → हदम्याद, ownership certificate → लालपुर्जा).

English question:
{query}

Nepali question:"""

_NORM_EN_PROMPT = """Convert a user's casual or incomplete English legal question into:
1. "en_legal": A clear, concise legal phrase/question in plain English expressing the general legal category (e.g., "steal jewellery" -> "Theft of personal property (jewellery)"; "property division between brother" -> "Division of joint family property between coparceners"; "says they own my land" -> "Land ownership dispute/false claim regarding property ownership"). Do NOT invent laws or change the topic.
2. "ne_search": A natural Nepali (Devanagari) legal search phrase using standard Nepalese statutory terms (e.g., अंशबण्डा, चोरी, ठगी, जरिबाना, कैद, घरेलु हिंसा, जग्गा, लालपुर्जा).

Output ONLY valid JSON with keys "en_legal" and "ne_search". No markdown, no extra text.

User question: {query}
JSON:"""

@lru_cache(maxsize=256)
def normalize_en_query_for_retrieval(query: str) -> tuple[str, Optional[str]]:
    """Single-call normalizer: converts casual English into (canonical_legal_en, nepali_search_query)."""
    try:
        payload = {
            "model": DEFAULT_OLLAMA_MODEL,
            "prompt": _NORM_EN_PROMPT.format(query=query),
            "stream": False,
            "keep_alive": "10m",
            "format": "json",
            "options": {"temperature": 0.0, "num_ctx": OLLAMA_NUM_CTX, "num_predict": 200},
        }
        if DEFAULT_OLLAMA_MODEL.lower().startswith(("gemma4", "qwen3.5")):
            payload["think"] = False
        res = requests.post(OLLAMA_URL, json=payload, timeout=30)
        if res.status_code == 200:
            raw = (res.json().get("response") or "").strip()
            data = json.loads(raw)
            en_legal = (data.get("en_legal") or "").strip() or query
            ne_search = (data.get("ne_search") or "").strip()
            if ne_search and not re.search(r"[\u0900-\u097F]", ne_search):
                ne_search = None
            return en_legal, (ne_search or None)
    except Exception as exc:
        print(f"EN query normalization notice: {exc}")
    return query, None

def translate_en_to_ne_for_retrieval(query: str) -> Optional[str]:
    """Backward-compatible wrapper returning only the Nepali search translation."""
    _, ne_search = normalize_en_query_for_retrieval(query)
    return ne_search

def translate_answer_text(text: str, target_lang: str) -> Dict[str, Any]:
    """Translates an already-generated legal answer strictly between English and Nepali using local Ollama.

    Skips ChromaDB and Guard 1 completely; preserves exact bullet points, numbers, years, fines, and percentages.
    """
    t0 = time.time()
    src_text = (text or "").strip()
    if not src_text:
        raise ValueError("Text to translate cannot be empty.")

    target = (target_lang or "").strip().lower()
    if target not in {"en", "ne"}:
        raise ValueError("target_lang must be 'en' or 'ne'.")

    source_lang = detect_query_language(src_text)
    if source_lang == target:
        return {
            "translated_text": src_text,
            "source_lang": source_lang,
            "target_lang": target,
            "latency_ms": int((time.time() - t0) * 1000),
        }

    if target == "ne":
        instruction = (
            "Translate the following legal answer accurately into clear, natural Nepali (Devanagari).\n"
            "Rules:\n"
            "- Output ONLY the Nepali translation. No preface, no notes, no quotes.\n"
            "- Preserve every bullet point, line break, and exact number, fine, year, month, and percentage.\n"
            "- Do NOT add, remove, or invent any legal claim.\n\n"
            f"Text:\n{src_text}\n\nNepali translation:"
        )
    else:
        instruction = (
            "Translate the following Nepalese legal answer accurately into clear, natural English.\n"
            "Rules:\n"
            "- Output ONLY the English translation. No preface, no notes, no quotes.\n"
            "- Preserve every bullet point, line break, and exact number, fine, year, month, and percentage.\n"
            "- Do NOT add, remove, or invent any legal claim.\n\n"
            f"Text:\n{src_text}\n\nEnglish translation:"
        )

    payload = {
        "model": DEFAULT_OLLAMA_MODEL,
        "prompt": instruction,
        "stream": False,
        "keep_alive": "10m",
        "options": {
            "temperature": 0.0,
            "num_ctx": OLLAMA_NUM_CTX,
            "num_predict": 768,
        },
    }
    if DEFAULT_OLLAMA_MODEL.lower().startswith(("gemma4", "qwen3.5")):
        payload["think"] = False

    res = requests.post(OLLAMA_URL, json=payload, timeout=90)
    if res.status_code != 200:
        raise RuntimeError(f"Ollama translation failed (HTTP {res.status_code}): {res.text[:200]}")

    translated = (res.json().get("response") or "").strip()
    if not translated:
        raise RuntimeError("Ollama returned an empty translation.")

    return {
        "translated_text": translated,
        "source_lang": source_lang,
        "target_lang": target,
        "latency_ms": int((time.time() - t0) * 1000),
    }

def _retrieve_domain_candidates(query_text: str, domains: List[str], embeddings, pool_k: int = 20) -> tuple[List[Dict[str, Any]], float]:
    """Retrieves hybrid dense+BM25 RRF candidates across all active domains without starving secondary domains."""
    collected: List[Dict[str, Any]] = []
    per_domain_lists: List[List[Dict[str, Any]]] = []
    min_dist = 1.0
    per_dom = max(pool_k, 10)
    q_vec = embeddings.embed_query(query_text)

    for d in domains:
        vectorstore = get_chroma_collection(d)
        try:
            col_res = vectorstore._collection.query(
                query_embeddings=[q_vec],
                n_results=per_dom,
                include=["documents", "metadatas", "distances", "embeddings"],
            )
            if not isinstance(col_res, dict) or not isinstance(col_res.get("distances"), list):
                raise TypeError("Invalid Chroma query result")
            d_texts = col_res.get("documents", [[]])[0]
            d_metas = col_res.get("metadatas", [[]])[0]
            d_distances = col_res.get("distances", [[]])[0]
            d_embeddings = col_res.get("embeddings", [[]])[0]
        except Exception:
            results = vectorstore.similarity_search_with_score(query_text, k=per_dom)
            d_texts = [doc.page_content for doc, _ in results]
            d_metas = [doc.metadata for doc, _ in results]
            d_distances = [dist for _, dist in results]
            d_embeddings = []

        if d_distances:
            min_dist = min(min_dist, float(min(d_distances)))

        dense_items = []
        for i, txt in enumerate(d_texts):
            meta = d_metas[i] if i < len(d_metas) else {}
            if MOJIBAKE_ACT_SUBSTR in (meta.get("act_name") or ""):
                continue
            dense_items.append({
                "text": clean_nepali_text(txt),
                "metadata": meta,
                "distance": d_distances[i] if i < len(d_distances) else 1.0,
                "embedding": d_embeddings[i] if d_embeddings is not None and i < len(d_embeddings) else None,
            })

        bm25_items = [
            it for it in get_domain_bm25_results(d, query_text, top_k=per_dom)
            if MOJIBAKE_ACT_SUBSTR not in (it.get("metadata", {}).get("act_name") or "")
        ]
        if bm25_items:
            fused = reciprocal_rank_fusion(dense_items, bm25_items, rrf_k=60, top_k=per_dom)
        else:
            fused = dense_items[:per_dom]
        per_domain_lists.append(fused)

    # Round-robin interleave across domains so domain 2's #1 hits (e.g., Civil Code s.279 / s.216)
    # are never starved out of the top-K reranker pool by domain 1.
    max_len = max((len(lst) for lst in per_domain_lists), default=0)
    for idx in range(max_len):
        for lst in per_domain_lists:
            if idx < len(lst):
                collected.append(lst[idx])

    # Deduplicate by (clean_act, section_number) while preserving order and longest text
    dedup_map: Dict[tuple[str, str], Dict[str, Any]] = {}
    order_keys: List[tuple[str, str]] = []
    for it in collected:
        meta = it.get("metadata", {})
        key = (_clean_act_name(meta.get("act_name", "")), (meta.get("section_number") or "").strip())
        if key not in dedup_map:
            dedup_map[key] = it
            order_keys.append(key)
        elif len(it.get("text", "")) > len(dedup_map[key].get("text", "")):
            dedup_map[key] = it
    return [dedup_map[k] for k in order_keys], min_dist

def _rerank_candidates(query_text: str, candidates: List[Dict[str, Any]], top_k: int) -> List[Dict[str, Any]]:
    """Scores (query_text, chunk) pairs with BAAI/bge-reranker-v2-m3 and returns top_k."""
    tok, mdl = get_cached_reranker()
    if tok is None or mdl is None or not candidates:
        return candidates[:top_k]
    import torch
    dev = next(mdl.parameters()).device
    pairs = [
        [
            query_text,
            f"{_clean_act_name(c.get('metadata', {}).get('act_name', ''))} "
            f"{c.get('metadata', {}).get('section_number', '')}\n{c.get('text', '')[:1400]}",
        ]
        for c in candidates
    ]
    scores: List[float] = []
    with torch.inference_mode():
        for start in range(0, len(pairs), 10):
            batch = pairs[start : start + 10]
            enc = tok(batch, padding=True, truncation=True, max_length=512, return_tensors="pt").to(dev)
            logits = mdl(**enc).logits.squeeze(-1).float().cpu().tolist()
            if isinstance(logits, float):
                logits = [logits]
            scores.extend(logits)
    ranked = sorted(zip(candidates, scores), key=lambda kv: -kv[1])
    out = []
    for item, sc in ranked[:top_k]:
        out.append({**item, "rerank_logit": round(float(sc), 4), "rerank_prob": round(_sigmoid(float(sc)), 4)})
    return out

def clear_chroma_cache(domain: Optional[str] = None):
    global _VECTOR_STORES
    with _VECTOR_STORES_LOCK:
        if domain:
            _VECTOR_STORES.pop(domain, None)
        else:
            _VECTOR_STORES.clear()

def get_chroma_collection(domain: str):
    global _VECTOR_STORES
    if domain not in _VECTOR_STORES:
        with _VECTOR_STORES_LOCK:
            if domain not in _VECTOR_STORES:
                db_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "chroma_db_data")
                collection_name = f"nyayasathi_{domain}"
                embeddings = get_cached_embeddings()
                _VECTOR_STORES[domain] = Chroma(
                    collection_name=collection_name,
                    embedding_function=embeddings,
                    persist_directory=db_path
                )
    return _VECTOR_STORES[domain]

def cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return float(dot_product / (norm1 * norm2))

def call_ollama(prompt: str, model_name: str = DEFAULT_OLLAMA_MODEL) -> Optional[str]:
    """Calls local Ollama REST endpoint."""
    try:
        payload = {
            "model": model_name,
            "prompt": prompt,
            "stream": False,
            "keep_alive": "10m",
            "options": {
                "temperature": 0.1,
                "num_ctx": OLLAMA_NUM_CTX,
                "num_predict": 768,
            }
        }
        if model_name.lower().startswith(("gemma4", "qwen3.5")):
            payload["think"] = False
        res = requests.post(OLLAMA_URL, json=payload, timeout=60)
        if res.status_code == 200:
            return res.json().get("response", "").strip()
        print(f"Ollama call returned status {res.status_code}: {res.text[:200]}")
    except Exception as e:
        print(f"Ollama call failed: {e}")
    return None

def call_gemini(prompt: str) -> Optional[str]:
    """Calls Gemini as fallback if local Ollama is not active."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return None
    try:
        from google import genai
        client = genai.Client(api_key=api_key)
        for m in ["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.8-flash", "gemini-2.5-flash"]:
            try:
                response = client.models.generate_content(
                    model=m,
                    contents=prompt
                )
                if response and response.text:
                    return response.text.strip()
            except Exception as e:
                err_str = str(e)
                if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                    print(f"Gemini quota/rate notice on {m}; trying fallback model if available.")
                    continue
                continue
    except Exception as e:
        print(f"Gemini call fallback notice: {e}")
    return None

def generate_llm_response(prompt: str, context: str, preferred_provider: str = "auto", query: str = "") -> tuple[str, str]:
    """
    Generates response using Ollama or Gemini based on availability.
    If both are offline/quota-limited, extracts and formats directly from the retrieved legal context.
    Returns (answer_text, provider_used).
    """
    if preferred_provider == "extractive":
        pass
    elif preferred_provider == "gemini":
        gemini_ans = call_gemini(prompt)
        if gemini_ans:
            return gemini_ans, "gemini"
    else:
        # Default / ollama: Try local Ollama first
        ollama_ans = call_ollama(prompt)
        if ollama_ans:
            return ollama_ans, "ollama"

        if preferred_provider != "ollama":
            # Fallback to Gemini if Ollama is not running
            gemini_ans = call_gemini(prompt)
            if gemini_ans:
                return gemini_ans, "gemini"

    # Robust fallback: Provide direct grounded text from retrieved legal statutes
    # Clean and combine all unique retrieved statutory context passages
    raw_chunks = [clean_nepali_text(c.strip()) for c in context.split("\n\n---\n\n") if c.strip()]
    unique_chunks = []
    seen = set()
    for chunk in raw_chunks:
        if chunk not in seen:
            seen.add(chunk)
            unique_chunks.append(chunk)

    formatted_body = "\n\n---\n\n".join(unique_chunks)
    
    # Language-aware intro header
    is_english = bool(re.search(r'[a-zA-Z]', query)) and not bool(re.search(r'[\u0900-\u097F]', query))
    if is_english:
        extractive_ans = f"According to the relevant provisions of Nepalese law:\n\n{formatted_body}"
    else:
        extractive_ans = f"नेपाल कानुनको सम्बन्धित व्यवस्था अनुसार:\n\n{formatted_body}"
        
    return extractive_ans, "extractive_grounding"

def get_domain_bm25_results(domain: str, query: str, top_k: int = 4) -> List[Dict[str, Any]]:
    """Retrieves top BM25 lexical matches from cached domain chunks."""
    try:
        chunks_file = os.path.join(os.path.dirname(os.path.dirname(__file__)), "output", f"{domain}_chunks.json")
        if not os.path.exists(chunks_file):
            return []
        with open(chunks_file, "r", encoding="utf-8") as f:
            chunks_data = json.load(f)
        bm25_idx = DomainBM25Index.get_index(domain, chunks_data)
        hits = bm25_idx.search(query, top_k=top_k)
        results = []
        for doc_idx, score in hits:
            item = chunks_data[doc_idx]
            results.append({
                "text": clean_nepali_text(item.get("text", "")),
                "metadata": item.get("metadata", {}),
                "bm25_score": score
            })
        return results
    except Exception as e:
        print(f"BM25 retrieval notice: {e}")
        return []

def extract_procedural_guide(domain: str, query: str, context: str) -> Dict[str, Any]:
    """
    Extracts actionable procedural advice, competent authority, and required documents.
    Limitation period (हदम्याद) is returned ONLY when a retrieved section explicitly states
    a numeric deadline — NO domain default deadlines are ever fabricated.
    """
    limitation = None
    sentences = re.split(r'[।\n]', context or "")
    for s in sentences:
        s_clean = clean_nepali_text(s.strip())
        if len(s_clean) > 10 and _DEADLINE_NUMBER_RE.search(s_clean):
            limitation = s_clean
            break

    is_english = detect_query_language(query) == "en"

    if domain == "criminal":
        authority = "सम्बन्धित जिल्ला प्रहरी कार्यालय / प्रहरी वृत्त वा सरकारी वकिल कार्यालय" if not is_english else "District Police Office / Local Police Station / Government Attorney"
        docs = [
            "नागरिकता वा आधिकारिक परिचयपत्रको प्रतिलिपि" if not is_english else "Copy of Citizenship or Official ID",
            "घटना विवरण सहितको जाहेरी दरखास्त (FIR)" if not is_english else "Formal FIR application detailing the incident",
            "बिगो, हानी नोक्सानी वा कसूर पुष्टि गर्ने प्रमाण/कागजात" if not is_english else "Bills, photographs, or material evidence of loss",
            "साक्षी वा प्रत्यक्षदर्शीको नाम, ठेगाना" if not is_english else "Eyewitness details if available"
        ]
        steps = [
            "१. घटनास्थलको सुरक्षा गरी तत्काल नजिकको प्रहरीलाई खबर गर्ने" if not is_english else "1. Preserve crime scene and notify police immediately",
            "२. प्रमाण र विवरण सहित प्रहरी कार्यालयमा लिखित जाहेरी दरखास्त दर्ता गर्ने" if not is_english else "2. File formal written FIR at police station",
            "३. प्रहरीबाट जाहेरी दर्ताको भरपाई लिई कानुनी अनुसन्धान अघि बढाउने" if not is_english else "3. Obtain FIR receipt for tracking investigation"
        ]
    elif domain == "land":
        authority = "स्थानिय न्यायिक समिति (वडा कार्यालय) वा सम्बन्धित मालपोत कार्यालय / नापी शाखा" if not is_english else "Local Judicial Committee (Ward Office) / Land Revenue Office / Survey Office"
        docs = [
            "जग्गाधनी दर्ता प्रमाण पुर्जा (लालपुर्जा)" if not is_english else "Land Ownership Certificate (Lalpurja)",
            "जग्गाधनीको नागरिकता प्रमाणपत्रको प्रतिलिपि" if not is_english else "Copy of Landowner's Citizenship Certificate",
            "जग्गाको नक्सा (ट्रेस नक्सा/फिल्ड बुकको प्रतिलिपि)" if not is_english else "Cadastral / Trace Map from Survey Office",
            "मालपोत/भूमिकर बुझाएको पछिल्लो रसिद" if not is_english else "Latest Land Revenue Tax Receipt"
        ]
        steps = [
            "१. नापी शाखाबाट प्राविधिक अमिन झिकाई जग्गाको सीमांकन तथा नापजाँच गराउने" if not is_english else "1. Request survey verification of boundary lines",
            "२. स्थानीय तहको न्यायिक समिति (वडा कार्यालय) मा मेलमिलापका लागि निवेदन दिने" if not is_english else "2. Submit dispute resolution petition to Ward Judicial Committee",
            "३. मेलमिलाप नभएमा अधिकारप्राप्त मालपोत वा अदालतमा मुद्दा अगाडि बढाउने" if not is_english else "3. Escalate to Land Revenue Office or District Court if mediation fails"
        ]
    else:  # family/civil
        authority = "सम्बन्धित स्थानीय तह (वडा कार्यालय / न्यायिक समिति) वा जिल्ला अदालत" if not is_english else "Local Ward Office / Judicial Committee or District Court"
        docs = [
            "नागरिकता प्रमाणपत्रको प्रतिलिपि" if not is_english else "Copy of Citizenship Certificate",
            "विवाह दर्ता प्रमाणपत्र वा नाता प्रमाणित प्रमाणपत्र" if not is_english else "Marriage Certificate or Relationship Verification Certificate",
            "अंश वा सम्पत्ति विवाद भएमा घरजग्गाको लालपुर्जा विवरण" if not is_english else "Property/Land documents for partition claims",
            "विवाद सम्बन्धी प्रमाण कागजातहरू" if not is_english else "Supporting evidence of dispute or domestic abuse"
        ]
        steps = [
            "१. सर्वप्रथम स्थानीय वडा कार्यालयमा छलफल वा मिलापत्रको निवेदन दिने" if not is_english else "1. File application for mediation at Local Ward Office",
            "२. आपसी सहमति हुन नसकेमा जिल्ला अदालतमा औपचारिक फिरादपत्र दर्ता गर्ने" if not is_english else "2. File formal suit at District Court if mediation is unsuccessful",
            "३. अदालतको आदेश बमोजिम प्रक्रिया पूरा गर्ने" if not is_english else "3. Comply with Court summons and hearing proceedings"
        ]

    return {
        "limitation_period": limitation,
        "competent_authority": authority,
        "required_documents": docs,
        "action_steps": steps
    }

def query_rag_pipeline(
    query: str,
    requested_domain: Optional[str] = "auto",
    provider: Optional[str] = "auto",
    top_k: int = 5,
    retrieval_mode: str = "hybrid_federated",
    pre_guard_threshold: float = PRE_LLM_GUARD_THRESHOLD
) -> Dict[str, Any]:
    """
    Executes the Hard-Grounded Hybrid RAG Pipeline (BM25 + Dense E5 with RRF)
    with Dual Hallucination Guard and Actionable Procedural Guidance.
    Supported retrieval_mode values:
      - 'dense_only': single-domain dense vector search
      - 'bm25_only': single-domain Okapi BM25 lexical search
      - 'hybrid_rrf': single-domain Dense + BM25 RRF fusion
      - 'hybrid_federated': multi-domain federated Dense + BM25 RRF (default)
    """
    start_time = time.time()
    embeddings = get_cached_embeddings()
    
    # 1. Domain Routing (single-domain vs. Multi-Domain Federated)
    req_dom = (requested_domain or "auto").lower()
    is_manual_domain = req_dom in {"criminal", "family", "land"}
    router_pred_info = predict_domain_with_confidence(query, embeddings) if is_manual_domain else {
        "domain": None, "confidence": None, "method": None, "is_confident": False
    }
    router_predicted = router_pred_info.get("domain")
    router_confidence = router_pred_info.get("confidence")
    router_method = router_pred_info.get("method")
    domain_mismatch = bool(
        is_manual_domain
        and router_pred_info.get("is_confident")
        and router_predicted
        and router_predicted != req_dom
    )
    suggested_domain = router_predicted if domain_mismatch else None

    if retrieval_mode in {"dense_only", "bm25_only", "hybrid_rrf"}:
        active_domains = [route_domain(query, requested_domain, embeddings)]
    else:
        active_domains = route_domains(query, requested_domain, embeddings)
    is_federated = len(active_domains) > 1
    display_domain = " + ".join([d.capitalize() for d in active_domains]) if is_federated else active_domains[0]
    fixed_refusal = get_fixed_abstention_message(query)
    
    # 2. Retrieval across active domains
    use_dual_rerank = (
        ENABLE_DUAL_RERANK
        and retrieval_mode == "hybrid_federated"
        and provider != "extractive"  # keeps legacy extractive eval calls backward compatible
    )
    rerank_score_top1: Optional[float] = None
    all_fused_texts = []
    all_fused_metas = []
    all_distances = []
    best_stored_embedding = None
    per_domain_k = max(2, (top_k + len(active_domains) - 1) // len(active_domains)) if is_federated else top_k

    effective_query = query
    retrieval_en_query = query
    if use_dual_rerank:
        is_eng_q = detect_query_language(query) == "en"
        alias_info = expand_query_with_aliases(query) if ENABLE_LEGAL_ALIASES else {
            "matched_concepts": [], "ne_terms": [], "en_hints": [], "suggested_domains": [], "skipped_out_of_domain": False
        }
        if is_eng_q:
            en_legal_q, ne_trans = normalize_en_query_for_retrieval(query)
            effective_query = en_legal_q
            retrieval_en_query = en_legal_q
        else:
            ne_trans = None

        # Append deterministic Nepali statutory aliases (0 ms, reversible via ENABLE_LEGAL_ALIASES=0).
        # Keep English alias hints strictly for RETRIEVAL so the LLM never quotes them as meta-labels!
        alias_ne_terms = alias_info.get("ne_terms") or []
        if alias_ne_terms:
            extra_ne = " ".join(t for t in alias_ne_terms if not ne_trans or t not in ne_trans)
            if extra_ne:
                ne_trans = f"{ne_trans} {extra_ne}".strip() if ne_trans else extra_ne
            alias_en_hints = alias_info.get("en_hints") or []
            if is_eng_q and alias_en_hints:
                retrieval_en_query = f"{retrieval_en_query} ({'; '.join(alias_en_hints[:2])})"

        # Step 1: On Auto Detect, search ALL 3 collections round-robin so no law is ever missed
        # because it was filed in another folder (e.g., Civil Code s.279 inside 'family' instead of 'land').
        if not is_manual_domain and SEARCH_ALL_DOMAINS:
            active_domains = list(ALL_LEGAL_DOMAINS)
            is_federated = True
        elif (ne_trans or alias_info.get("suggested_domains")) and not is_manual_domain:
            ne_doms = route_domains(ne_trans, "auto", embeddings) if ne_trans else []
            en_doms = route_domains(retrieval_en_query, "auto", embeddings) if is_eng_q else []
            alias_doms = alias_info.get("suggested_domains") or []
            merged_doms = list(dict.fromkeys(active_domains + alias_doms + en_doms + ne_doms))
            if "land" in merged_doms and "family" not in merged_doms:
                merged_doms.append("family")
            active_domains = merged_doms
            is_federated = len(active_domains) > 1
            display_domain = " + ".join([d.capitalize() for d in active_domains]) if is_federated else active_domains[0]

        orig_pool, orig_dist = _retrieve_domain_candidates(retrieval_en_query, active_domains, embeddings, pool_k=RERANKER_CANDIDATE_K)
        all_distances.append(orig_dist)

        # Step 2: Plain-English Search Cards BM25 pool (auto-skipped until output/search_cards_en.json exists)
        card_pool: List[Dict[str, Any]] = []
        if ENABLE_SEARCH_CARDS and is_eng_q:
            # Search with both the raw everyday user wording and normalized English query
            raw_cards = search_english_cards(query, domains=active_domains, top_k=RERANKER_CANDIDATE_K)
            norm_cards = search_english_cards(effective_query, domains=active_domains, top_k=RERANKER_CANDIDATE_K) if effective_query != query else []
            seen_c: set[tuple[str, str]] = set()
            for it in raw_cards + norm_cards:
                m = it.get("metadata", {})
                ck = (_clean_act_name(m.get("act_name", "")), (m.get("section_number") or "").strip())
                if ck not in seen_c:
                    seen_c.add(ck)
                    card_pool.append({"text": clean_nepali_text(it["text"]), "metadata": m})
            card_pool = card_pool[:RERANKER_CANDIDATE_K]

        if ne_trans or card_pool:
            fusion_pools = [orig_pool]
            if ne_trans:
                tr_pool, tr_dist = _retrieve_domain_candidates(ne_trans, active_domains, embeddings, pool_k=RERANKER_CANDIDATE_K)
                all_distances.append(tr_dist)
                fusion_pools.append(tr_pool)
            if card_pool:
                fusion_pools.append(card_pool)

            # Multi-pool RRF fusion (k=60, limit=RERANKER_CANDIDATE_K)
            rrf_scores: Dict[tuple[str, str], float] = {}
            best_it: Dict[tuple[str, str], Dict[str, Any]] = {}
            for pool in fusion_pools:
                for rk, it in enumerate(pool, 1):
                    m = it.get("metadata", {})
                    key = (_clean_act_name(m.get("act_name", "")), (m.get("section_number") or "").strip())
                    # Give slightly higher weight to direct English Search Card matches
                    w = 1.15 if pool is card_pool else 1.0
                    rrf_scores[key] = rrf_scores.get(key, 0.0) + w / (60 + rk)
                    if key not in best_it or len(it.get("text", "")) > len(best_it[key].get("text", "")):
                        best_it[key] = it
            cand_pool = [best_it[k] for k, _ in sorted(rrf_scores.items(), key=lambda kv: -kv[1])[:RERANKER_CANDIDATE_K]]
            rerank_q = ne_trans or query
        else:
            cand_pool = orig_pool[:RERANKER_CANDIDATE_K]
            rerank_q = query

        reranked = _rerank_candidates(rerank_q, cand_pool, top_k=top_k)
        for it in reranked:
            all_fused_texts.append(it["text"])
            all_fused_metas.append(it.get("metadata", {}))
            if best_stored_embedding is None and it.get("embedding") is not None:
                best_stored_embedding = it["embedding"]
        if reranked and "rerank_prob" in reranked[0]:
            rerank_score_top1 = reranked[0]["rerank_prob"]

        # Derive display_domain (and procedural_guide domain) from the WINNING top-K citations
        # when searching all 3 collections, instead of always showing "Criminal + Family + Land".
        if not is_manual_domain and SEARCH_ALL_DOMAINS and all_fused_metas:
            dom_counts = Counter(
                (m.get("domain") or "").lower()
                for m in all_fused_metas
                if (m.get("domain") or "").lower() in ALL_LEGAL_DOMAINS
            )
            if dom_counts:
                # Primary domain = highest count (tie-broken by #1 hit's domain)
                top1_dom = (all_fused_metas[0].get("domain") or "").lower()
                ordered_doms = sorted(
                    dom_counts.keys(),
                    key=lambda d: (-dom_counts[d], 0 if d == top1_dom else 1),
                )
                # Keep primary plus any secondary domain that accounts for >=2 hits (or #1 hit)
                winning_doms = [d for d in ordered_doms if d == ordered_doms[0] or dom_counts[d] >= 2]
                active_domains = winning_doms
                is_federated = len(active_domains) > 1
                display_domain = " + ".join(d.capitalize() for d in active_domains) if is_federated else active_domains[0]
    else:
        for d in active_domains:
            vectorstore = get_chroma_collection(d)
            q_vec = embeddings.embed_query(query)

            if retrieval_mode == "bm25_only":
                bm25_items = get_domain_bm25_results(d, query, top_k=per_domain_k)
                fused = bm25_items[:per_domain_k]
                if fused:
                    top_bm25_vec = embeddings.embed_documents([fused[0]["text"]])[0]
                    top_sim = cosine_similarity(q_vec, top_bm25_vec)
                    all_distances.append(max(0.0, 1.0 - top_sim))
                for item in fused:
                    all_fused_texts.append(item["text"])
                    all_fused_metas.append(item.get("metadata", {}))
                continue

            try:
                col_res = vectorstore._collection.query(
                    query_embeddings=[q_vec],
                    n_results=max(per_domain_k * 2, 4),
                    include=["documents", "metadatas", "distances", "embeddings"]
                )
                if not isinstance(col_res, dict) or not isinstance(col_res.get("distances"), list):
                    raise TypeError("Invalid Chroma _collection.query result; using fallback")
                d_texts = col_res.get("documents", [[]])[0]
                d_metas = col_res.get("metadatas", [[]])[0]
                d_distances = col_res.get("distances", [[]])[0]
                d_embeddings = col_res.get("embeddings", [[]])[0]
            except Exception as e:
                results = vectorstore.similarity_search_with_score(query, k=max(per_domain_k * 2, 4))
                d_texts = [doc.page_content for doc, _ in results]
                d_metas = [doc.metadata for doc, _ in results]
                d_distances = [dist for _, dist in results]
                d_embeddings = []

            dense_items = []
            for i, txt in enumerate(d_texts):
                dense_items.append({
                    "text": clean_nepali_text(txt),
                    "metadata": d_metas[i] if i < len(d_metas) else {},
                    "distance": d_distances[i] if i < len(d_distances) else 1.0,
                    "embedding": d_embeddings[i] if d_embeddings is not None and i < len(d_embeddings) else None
                })

            if retrieval_mode == "dense_only":
                fused = dense_items[:per_domain_k]
            else:
                # BM25 for domain d + RRF fusion
                bm25_items = get_domain_bm25_results(d, query, top_k=max(per_domain_k * 2, 4))
                if bm25_items:
                    fused = reciprocal_rank_fusion(dense_items, bm25_items, rrf_k=60, top_k=per_domain_k)
                else:
                    fused = dense_items[:per_domain_k]

            for item in fused:
                all_fused_texts.append(item["text"])
                all_fused_metas.append(item.get("metadata", {}))
                if best_stored_embedding is None and item.get("embedding") is not None:
                    best_stored_embedding = item["embedding"]

            if d_distances:
                all_distances.append(min(d_distances))

    doc_texts = all_fused_texts
    doc_metas = all_fused_metas
    raw_citations = []
    for m in doc_metas:
        act = re.sub(r'^\d+\.', '', m.get("act_name", "Unknown Act")).strip()
        act = re.sub(r'\_[a-zA-Z0-9]+$', '', act).strip()
        raw_citations.append({
            "domain": m.get("domain", active_domains[0]),
            "act_name": act,
            "chapter": m.get("chapter", "Unknown Chapter"),
            "section_number": m.get("section_number", "Unknown Section"),
        })

    if not doc_texts:
        latency = int((time.time() - start_time) * 1000)
        return {
            "query": query,
            "domain": display_domain,
            "answer": fixed_refusal,
            "citations": [],
            "raw_citations": [],
            "procedural_guide": None,
            "provider": "none",
            "retrieved_context": "",
            "warning_status": True,
            "warning_message": "No documents returned from federated hybrid search.",
            "relevance_score": 0.0,
            "post_similarity_score": None,
            "latency_ms": latency,
            "is_abstention": True,
            "degeneration_flagged": False,
            "allow_draft": False,
            "requested_domain": req_dom,
            "router_predicted_domain": router_predicted,
            "router_confidence": router_confidence,
            "router_method": router_method,
            "domain_mismatch": domain_mismatch,
            "suggested_domain": suggested_domain,
        }
        
    best_text = doc_texts[0]
    best_distance = min(all_distances) if all_distances else 1.0
    # In Chroma with cosine space: Cosine Similarity = 1.0 - Cosine Distance
    e5_relevance_score = max(0.0, min(1.0, 1.0 - float(best_distance)))
    # Use reranker probability for Guard 1 when reranker ran (ROC-AUC 0.9443 vs E5 0.7435!)
    if rerank_score_top1 is not None:
        relevance_score = float(rerank_score_top1)
        active_guard_threshold = RERANKER_GUARD_THRESHOLD if pre_guard_threshold == PRE_LLM_GUARD_THRESHOLD else pre_guard_threshold
    else:
        relevance_score = e5_relevance_score
        active_guard_threshold = pre_guard_threshold
    
    # 3. Pre-LLM Guard ①: Reranker (when active) or E5 Cosine threshold check
    if relevance_score < active_guard_threshold:
        latency = int((time.time() - start_time) * 1000)
        return {
            "query": query,
            "domain": display_domain,
            "answer": fixed_refusal,
            "citations": [],
            "raw_citations": raw_citations,
            "procedural_guide": None,
            "provider": "none",
            "retrieved_context": "",
            "warning_status": True,
            "warning_message": f"Pre-LLM Guard rejected retrieval: score {relevance_score:.3f} < threshold {active_guard_threshold}",
            "relevance_score": relevance_score,
            "post_similarity_score": None,
            "latency_ms": latency,
            "is_abstention": True,
            "degeneration_flagged": False,
            "allow_draft": False,
            "requested_domain": req_dom,
            "router_predicted_domain": router_predicted,
            "router_confidence": router_confidence,
            "router_method": router_method,
            "domain_mismatch": domain_mismatch,
            "suggested_domain": suggested_domain,
        }
        
    # 4. Context Assembly from top-k docs
    combined_context = "\n\n---\n\n".join(doc_texts)
    
    # 5. LLM Prompt Formatting & Generation (with strict query-language lock)
    lang_directive = (
        "IMPORTANT: The user asked in English. Write your entire Answer strictly in English only (do NOT reply in Nepali/Devanagari)."
        if detect_query_language(query) == "en"
        else "महत्त्वपूर्ण: प्रयोगकर्ताले नेपालीमा प्रश्न सोधेका छन्। सम्पूर्ण उत्तर नेपाली (देवनागरी) भाषामा मात्र दिनुहोस्।"
    )
    formatted_prompt = (
        PROMPT_TEMPLATE.format(context=combined_context, question=effective_query)
        + f"\n{lang_directive}\n"
    )
    answer, provider_used = generate_llm_response(formatted_prompt, context=combined_context, preferred_provider=provider, query=query)

    # 5b. Abstention & Degeneration Guard + Option A Grounded Gemini Fallback
    degeneration_flagged = is_degenerate_output(answer) if provider_used != "extractive" else False
    model_abstained = is_model_abstention(answer) if provider_used != "extractive" else False

    if (model_abstained or degeneration_flagged) and provider_used == "ollama" and provider in (None, "auto"):
        # Retry the exact same grounded prompt & retrieved statutory chunks with Gemini
        gemini_ans = call_gemini(formatted_prompt)
        if gemini_ans:
            g_degen = is_degenerate_output(gemini_ans)
            g_abstain = is_model_abstention(gemini_ans)
            if not g_degen and not g_abstain:
                answer = gemini_ans
                provider_used = "gemini_fallback"
                degeneration_flagged = False
                model_abstained = False
            else:
                degeneration_flagged = g_degen
                model_abstained = True

    if model_abstained or degeneration_flagged:
        latency = int((time.time() - start_time) * 1000)
        reason_msg = (
            "Degeneration guard flagged repetitive or garbled output."
            if degeneration_flagged and not model_abstained
            else None
        )
        return {
            "query": query,
            "domain": display_domain,
            "answer": fixed_refusal,
            "citations": [],
            "raw_citations": raw_citations,
            "procedural_guide": None,
            "provider": provider_used,
            "retrieved_context": combined_context,
            "retrieved_chunks": doc_texts,
            "warning_status": bool(degeneration_flagged),
            "warning_message": reason_msg,
            "relevance_score": float(relevance_score),
            "post_similarity_score": None,
            "latency_ms": latency,
            "is_abstention": True,
            "degeneration_flagged": bool(degeneration_flagged),
            "allow_draft": False,
            "requested_domain": req_dom,
            "router_predicted_domain": router_predicted,
            "router_confidence": router_confidence,
            "router_method": router_method,
            "domain_mismatch": domain_mismatch,
            "suggested_domain": suggested_domain,
        }
    
    # 6. Post-LLM Guard ②: Hallucination Check
    warning_flag = False
    warning_msg = None
    post_similarity = None
    
    if provider_used != "none":
        try:
            if best_stored_embedding is not None and len(best_stored_embedding) > 0:
                context_vec = best_stored_embedding
            else:
                context_vec = embeddings.embed_documents([best_text])[0]
            output_vec = embeddings.embed_documents([answer])[0]
            post_similarity = cosine_similarity(output_vec, context_vec)
            
            if post_similarity < POST_LLM_GUARD_THRESHOLD:
                warning_flag = True
                warning_msg = f"Post-LLM Guard Warning: Generated answer has semantic drift ({post_similarity:.3f} < {POST_LLM_GUARD_THRESHOLD})"
        except Exception as e:
            print(f"Post-LLM guard check error: {e}")
            
    # 7. Package Strict Verified Citations
    citations = []
    seen_sections = set()
    for meta in doc_metas:
        sec = meta.get("section_number", "Unknown Section")
        act = _clean_act_name(meta.get("act_name", "Unknown Act"))
        key = (act, sec)
        if key not in seen_sections:
            seen_sections.add(key)
            citations.append({
                "domain": meta.get("domain", active_domains[0]),
                "act_name": act,
                "chapter": meta.get("chapter", "Unknown Chapter"),
                "section_number": sec
            })

    # 8. Extract Procedural Guide (Federated across active domains if cross-domain)
    if is_federated:
        guides = [extract_procedural_guide(d, query, combined_context) for d in active_domains]
        merged_authorities = " / ".join([g["competent_authority"] for g in guides if g.get("competent_authority")])
        merged_docs = []
        for g in guides:
            for doc in g.get("required_documents", []):
                if doc not in merged_docs:
                    merged_docs.append(doc)
        merged_steps = []
        for g in guides:
            for step in g.get("action_steps", []):
                if step not in merged_steps:
                    merged_steps.append(step)
        procedural_guide = {
            "limitation_period": guides[0].get("limitation_period"),
            "competent_authority": merged_authorities,
            "required_documents": merged_docs[:6],
            "action_steps": merged_steps[:5]
        }
    else:
        procedural_guide = extract_procedural_guide(active_domains[0], query, combined_context)
            
    latency = int((time.time() - start_time) * 1000)
    
    return {
        "query": query,
        "domain": display_domain,
        "answer": answer,
        "citations": citations,
        "procedural_guide": procedural_guide,
        "provider": provider_used,
        "retrieved_context": combined_context,
        "retrieved_chunks": doc_texts,
        "raw_citations": raw_citations,
        "warning_status": warning_flag,
        "warning_message": warning_msg,
        "relevance_score": float(relevance_score),
        "post_similarity_score": float(post_similarity) if post_similarity is not None else None,
        "latency_ms": latency,
        "is_abstention": False,
        "degeneration_flagged": False,
        "allow_draft": True,
        "requested_domain": req_dom,
        "router_predicted_domain": router_predicted,
        "router_confidence": router_confidence,
        "router_method": router_method,
        "domain_mismatch": domain_mismatch,
        "suggested_domain": suggested_domain,
    }
