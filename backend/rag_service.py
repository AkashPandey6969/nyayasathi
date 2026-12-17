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
from backend.domain_router import route_domain, route_domains
from backend.bm25_retriever import DomainBM25Index, reciprocal_rank_fusion
from backend.nepali_text_cleaner import clean_nepali_text

PRE_LLM_GUARD_THRESHOLD = 0.6
POST_LLM_GUARD_THRESHOLD = 0.5
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
DEFAULT_OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")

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
                "temperature": 0.1,
                "num_predict": 512
            }
        }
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
    Extracts actionable procedural advice, limitation period (हदम्याद),
    competent authority, and required documents.
    """
    limitation = None
    sentences = re.split(r'[।\n]', context)
    for s in sentences:
        s_clean = clean_nepali_text(s.strip())
        if ("हदम्याद" in s_clean or "दिनभित्र" in s_clean or "महिनाभित्र" in s_clean) and len(s_clean) > 10:
            limitation = s_clean
            break

    is_english = bool(re.search(r'[a-zA-Z]', query)) and not bool(re.search(r'[\u0900-\u097F]', query))

    if domain == "criminal":
        default_limitation = "गम्भीर फौजदारी कसूरमा हदम्याद नलाग्ने; अन्यमा सामान्यतया घटना थाहा पाएको ३ देखि ६ महिनाभित्र जाहेरी दिनुपर्ने व्यवस्था छ।" if not is_english else "Generally within 3 to 6 months of incident discovery; no limitation on serious heinous crimes."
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
        default_limitation = "जग्गा मिचेको वा सीमा विवाद उत्पन्न भएको मितिले सामान्यतया ३५ दिनदेखि ६ महिनाभित्र उजुरी गर्नुपर्ने।" if not is_english else "Generally within 35 days to 6 months from boundary violation."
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
        default_limitation = "सम्बन्धविच्छेद तथा पारिवारिक विवादमा सामान्यतया ३ महिनादेखि २ वर्षभित्र कानुन बमोजिम प्रक्रिया सुरु गर्नुपर्ने।" if not is_english else "Generally 3 months to 2 years depending on partition/divorce dispute."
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
        "limitation_period": limitation or default_limitation,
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
    if retrieval_mode in {"dense_only", "bm25_only", "hybrid_rrf"}:
        active_domains = [route_domain(query, requested_domain, embeddings)]
    else:
        active_domains = route_domains(query, requested_domain, embeddings)
    is_federated = len(active_domains) > 1
    display_domain = " + ".join([d.capitalize() for d in active_domains]) if is_federated else active_domains[0]
    
    # 2. Retrieval across active domains
    all_fused_texts = []
    all_fused_metas = []
    all_distances = []
    best_stored_embedding = None
    per_domain_k = max(2, (top_k + len(active_domains) - 1) // len(active_domains)) if is_federated else top_k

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
            "answer": "कुनै पनि सम्बन्धित कानुनी व्यवस्था फेला परेन। (No relevant legal context found in the database.)",
            "citations": [],
            "raw_citations": [],
            "procedural_guide": None,
            "provider": "none",
            "retrieved_context": "",
            "warning_status": True,
            "warning_message": "No documents returned from federated hybrid search.",
            "relevance_score": 0.0,
            "post_similarity_score": None,
            "latency_ms": latency
        }
        
    best_text = doc_texts[0]
    best_distance = min(all_distances) if all_distances else 1.0
    # In Chroma with cosine space: Cosine Similarity = 1.0 - Cosine Distance
    relevance_score = max(0.0, min(1.0, 1.0 - float(best_distance)))
    
    # 3. Pre-LLM Guard ①: Cosine threshold check (relevance_score >= pre_guard_threshold)
    if relevance_score < pre_guard_threshold:
        latency = int((time.time() - start_time) * 1000)
        return {
            "query": query,
            "domain": display_domain,
            "answer": "माफ गर्नुहोस्, तपाईँको प्रश्नसँग मिल्दो भरपर्दो कानुनी दफा फेला परेन। (Could not find a sufficiently relevant legal section for this query.)",
            "citations": [],
            "raw_citations": raw_citations,
            "procedural_guide": None,
            "provider": "none",
            "retrieved_context": "",
            "warning_status": True,
            "warning_message": f"Pre-LLM Guard rejected retrieval: relevance score {relevance_score:.3f} < threshold {pre_guard_threshold}",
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
        act = meta.get("act_name", "Unknown Act")
        # Clean prefix numbers and trailing hash suffixes if present
        act = re.sub(r'^\d+\.', '', act).strip()
        act = re.sub(r'\_[a-zA-Z0-9]+$', '', act).strip()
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
        "latency_ms": latency
    }
