import os
import json
import numpy as np
from langchain_chroma import Chroma
from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate
from embedding import get_embedding_model
from typing import Dict, Any, List

# Define thresholds based on the report
PRE_LLM_GUARD_THRESHOLD = 0.6
POST_LLM_GUARD_THRESHOLD = 0.5

# Define the local LLM model (can be qwen2.5 or llama3.1 as per report)
OLLAMA_MODEL = "llama3.1"

# 1. Strict System Prompt (The Secret Sauce to kill fake citations)
PROMPT_TEMPLATE = """You are an expert Nepalese legal assistant. You are given a context of extracted legal text to answer the user's question.

CRITICAL INSTRUCTIONS:
1. You MUST answer the question using ONLY the provided context.
2. DO NOT hallucinate or make up laws.
3. DO NOT mention Act names, Chapter numbers, or Section (दफा) numbers in your response. We will provide the citations automatically. Just explain the legal concept.
4. If the context does not contain the answer, say "I cannot find the answer in the provided legal text."

Context:
{context}

Question:
{question}

Answer:"""

prompt = PromptTemplate(
    template=PROMPT_TEMPLATE,
    input_variables=["context", "question"]
)

def get_chroma_collection(domain: str, embeddings):
    """Loads the specific ChromaDB collection for the given domain."""
    db_path = os.path.join(os.path.dirname(__file__), "chroma_db_data")
    collection_name = f"nyayasathi_{domain}"
    
    # We initialize the Chroma vectorstore
    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=db_path
    )
    return vectorstore

def cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
    """Calculate cosine similarity between two vectors."""
    dot_product = np.dot(vec1, vec2)
    norm_vec1 = np.linalg.norm(vec1)
    norm_vec2 = np.linalg.norm(vec2)
    return dot_product / (norm_vec1 * norm_vec2)

def generate_answer(query: str, domain: str) -> Dict[str, Any]:
    """
    Executes the Hard-Grounded RAG Pipeline.
    """
    print(f"\n--- Processing Query: '{query}' in Domain: '{domain}' ---")
    
    # 1. Initialize Models
    embeddings = get_embedding_model()
    llm = Ollama(model=OLLAMA_MODEL, temperature=0.1) # low temp for legal accuracy
    
    # 2. Semantic Retrieval
    print(f"Retrieving from {domain} collection...")
    vectorstore = get_chroma_collection(domain, embeddings)
    
    # Perform similarity search with score
    results = vectorstore.similarity_search_with_relevance_scores(query, k=1)
    
    if not results:
         return {
            "answer": "No relevant legal context found in the database.",
            "citations": [],
            "warning_status": True,
            "error": "No results returned."
        }
    
    best_doc, relevance_score = results[0]
    
    # 3. PRE-LLM GUARD (Relevance Check)
    print(f"Pre-LLM Guard Check. Relevance Score: {relevance_score:.3f}")
    if relevance_score < PRE_LLM_GUARD_THRESHOLD:
        print("❌ Pre-LLM Guard Failed. Context is not relevant enough.")
        return {
            "answer": "I'm sorry, I could not find a highly relevant law to answer your question.",
            "citations": [],
            "warning_status": True,
            "error": f"Pre-LLM Guard rejected. Score: {relevance_score:.3f} < {PRE_LLM_GUARD_THRESHOLD}"
        }
    print("✅ Pre-LLM Guard Passed.")

    # 4. Context Assembly
    context_text = best_doc.page_content
    metadata = best_doc.metadata
    
    # 5. LLM Generation
    print(f"Generating semantic answer via LLM ({OLLAMA_MODEL})...")
    formatted_prompt = prompt.format(context=context_text, question=query)
    
    try:
        llm_output = llm.invoke(formatted_prompt)
    except Exception as e:
        return {
            "answer": "Error connecting to local Ollama LLM. Make sure Ollama is running.",
            "citations": [],
            "warning_status": True,
            "error": str(e)
        }
    
    # 6. POST-LLM GUARD (Hallucination Check)
    print("Running Post-LLM Guard...")
    # Embed the context text and LLM output to compare semantic drift
    context_vector = embeddings.embed_documents([context_text])[0]
    output_vector = embeddings.embed_documents([llm_output])[0]
    
    post_similarity = cosine_similarity(output_vector, context_vector)
    print(f"Post-LLM Similarity Score: {post_similarity:.3f}")
    
    warning_flag = False
    if post_similarity < POST_LLM_GUARD_THRESHOLD:
         print("⚠️ Post-LLM Guard Failed. Output may have drifted from context.")
         warning_flag = True
    else:
         print("✅ Post-LLM Guard Passed.")

    # 7. HARD METADATA PACKAGING
    # We stripped citations from the LLM via prompting. Now we provide the hard, guaranteed facts.
    citation_object = {
        "domain": metadata.get("domain", "Unknown"),
        "act_name": metadata.get("act_name", "Unknown Act"),
        "chapter": metadata.get("chapter", "Unknown Chapter"),
        "section_number": metadata.get("section_number", "Unknown Section")
    }

    final_response = {
        "answer": llm_output.strip(),
        "citations": [citation_object],
        "warning_status": warning_flag
    }
    
    return final_response

if __name__ == "__main__":
    # Test Query
    test_q = "What is the punishment for theft?"
    
    print("Initiating test query...")
    response = generate_answer(query=test_q, domain="criminal")
    print("\n--- FINAL JSON RESPONSE FOR FRONTEND ---")
    print(json.dumps(response, indent=2, ensure_ascii=False))
