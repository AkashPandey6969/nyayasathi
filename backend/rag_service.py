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
load_dotenv()

from embedding import get_embedding_model
from langchain_chroma import Chroma
from backend.domain_router import route_domain

from backend.nepali_text_cleaner import clean_nepali_text

PRE_LLM_GUARD_THRESHOLD = 0.6
POST_LLM_GUARD_THRESHOLD = 0.5
OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_OLLAMA_MODEL = "llama3.1"

import threading

# Global cache and thread locks for embedding model and Chroma stores
_EMBEDDINGS = None
_EMBEDDINGS_LOCK = threading.Lock()
_VECTOR_STORES = {}
_VECTOR_STORES_LOCK = threading.Lock()

PROMPT_TEMPLATE = """You are an expert Nepalese legal assistant. You are given a context of extracted legal text to answer the user's question.

CRITICAL INSTRUCTIONS:
1. You MUST answer the question using ONLY the provided context.
2. DO NOT hallucinate or make up laws.
3. DO NOT mention Act names, Chapter numbers, or Section (दफा) numbers in your response. Citations will be provided automatically by our system. Just explain the legal concept and answer accurately in the user's language (Nepali if asked in Nepali, English if asked in English).
4. If the context does not contain the answer, say "I cannot find the answer in the provided legal text."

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
            "options": {
                "temperature": 0.1
            }
        }
        res = requests.post(OLLAMA_URL, json=payload, timeout=60)
        if res.status_code == 200:
            return res.json().get("response", "").strip()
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
        for m in ["gemini-3.5-flash-lite", "gemini-flash-latest", "gemini-3.5-flash", "gemini-3.8-flash"]:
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
                    print("Gemini API daily quota reached. Falling back to grounded statute extraction.")
                    return None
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
    if preferred_provider == "gemini":
        gemini_ans = call_gemini(prompt)
        if gemini_ans:
            return gemini_ans, "gemini"

    # Default: Try local Ollama first
    ollama_ans = call_ollama(prompt)
    if ollama_ans:
        return ollama_ans, "ollama"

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

def query_rag_pipeline(
    query: str,
    requested_domain: Optional[str] = "auto",
    provider: Optional[str] = "auto",
    top_k: int = 2
) -> Dict[str, Any]:
    """
    Executes the Hard-Grounded RAG Pipeline with Dual Hallucination Guard.
    """
    start_time = time.time()
    embeddings = get_cached_embeddings()
    
    # 1. Domain Routing
    domain = route_domain(query, requested_domain, embeddings)
    
    # 2. Retrieval from Domain Collection
    vectorstore = get_chroma_collection(domain)
    q_vec = embeddings.embed_query(query)

    try:
        col_res = vectorstore._collection.query(
            query_embeddings=[q_vec],
            n_results=top_k,
            include=["documents", "metadatas", "distances", "embeddings"]
        )
        doc_texts = col_res.get("documents", [[]])[0]
        doc_metas = col_res.get("metadatas", [[]])[0]
        distances = col_res.get("distances", [[]])[0]
        stored_embeddings = col_res.get("embeddings", [[]])[0]
    except Exception as e:
        results = vectorstore.similarity_search_with_score(query, k=top_k)
        doc_texts = [d.page_content for d, _ in results]
        doc_metas = [d.metadata for d, _ in results]
        distances = [dist for _, dist in results]
        stored_embeddings = []
    
    # Sanitize all retrieved texts on the fly against OCR / Preeti artifacts
    doc_texts = [clean_nepali_text(t) for t in doc_texts]

    if not doc_texts:
        latency = int((time.time() - start_time) * 1000)
        return {
            "query": query,
            "domain": domain,
            "answer": "कुनै पनि सम्बन्धित कानुनी व्यवस्था फेला परेन। (No relevant legal context found in the database.)",
            "citations": [],
            "warning_status": True,
            "warning_message": "No documents returned from vector search.",
            "relevance_score": 0.0,
            "post_similarity_score": None,
            "latency_ms": latency
        }
        
    best_text = doc_texts[0]
    best_meta = doc_metas[0]
    best_distance = distances[0]
    # In Chroma with cosine space: Cosine Similarity = 1.0 - Cosine Distance
    relevance_score = max(0.0, min(1.0, 1.0 - float(best_distance)))
    
    # 3. Pre-LLM Guard ①: Cosine threshold check (relevance_score >= 0.60)
    if relevance_score < PRE_LLM_GUARD_THRESHOLD:
        latency = int((time.time() - start_time) * 1000)
        return {
            "query": query,
            "domain": domain,
            "answer": "माफ गर्नुहोस्, तपाईँको प्रश्नसँग मिल्दो भरपर्दो कानुनी दफा फेला परेन। (Could not find a sufficiently relevant legal section for this query.)",
            "citations": [],
            "warning_status": True,
            "warning_message": f"Pre-LLM Guard rejected retrieval: relevance score {relevance_score:.3f} < threshold {PRE_LLM_GUARD_THRESHOLD}",
            "relevance_score": relevance_score,
            "post_similarity_score": None,
            "latency_ms": latency
        }
        
    # 4. Context Assembly from top-k docs
    combined_context = "\n\n---\n\n".join(doc_texts)
    
    # 5. LLM Prompt Formatting & Generation
    formatted_prompt = PROMPT_TEMPLATE.format(context=combined_context, question=query)
    answer, provider_used = generate_llm_response(formatted_prompt, context=combined_context, preferred_provider=provider, query=query)
    
    # 6. Post-LLM Guard ②: Hallucination Check
    warning_flag = False
    warning_msg = None
    post_similarity = None
    
    if provider_used != "none":
        try:
            # Optimize: Use precomputed context embedding from Chroma directly (cuts CPU re-embedding latency by >50%)
            if stored_embeddings is not None and len(stored_embeddings) > 0:
                context_vec = stored_embeddings[0]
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
        act = meta.get("act_name", "Unknown Act")
        # Clean prefix numbers and trailing hash suffixes if present
        act = re.sub(r'^\d+\.', '', act).strip()
        act = re.sub(r'\_[a-zA-Z0-9]+$', '', act).strip()
        key = (act, sec)
        if key not in seen_sections:
            seen_sections.add(key)
            citations.append({
                "domain": meta.get("domain", domain),
                "act_name": act,
                "chapter": meta.get("chapter", "Unknown Chapter"),
                "section_number": sec
            })
            
    latency = int((time.time() - start_time) * 1000)
    
    return {
        "query": query,
        "domain": domain,
        "answer": answer,
        "citations": citations,
        "provider": provider_used,
        "warning_status": warning_flag,
        "warning_message": warning_msg,
        "relevance_score": float(relevance_score),
        "post_similarity_score": float(post_similarity) if post_similarity is not None else None,
        "latency_ms": latency
    }
