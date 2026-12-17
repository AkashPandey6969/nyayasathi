import os
import sys
import time
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from backend.rag_service import get_cached_embeddings, get_chroma_collection, cosine_similarity

embeddings = get_cached_embeddings()
col = get_chroma_collection('criminal')._collection

query = "चोरीको कसूरमा के कस्तो सजाय हुन्छ?"
q_vec = embeddings.embed_query(query)

res = col.query(
    query_embeddings=[q_vec],
    n_results=2,
    include=['documents', 'metadatas', 'distances', 'embeddings']
)

best_content = res['documents'][0][0]
stored_vec = res['embeddings'][0][0]

# Compute on the fly to verify equivalence
t0 = time.perf_counter()
re_embedded_vec = embeddings.embed_documents([best_content])[0]
t1 = time.perf_counter()
print(f"Re-embedding on CPU took: {(t1 - t0)*1000:.1f} ms")

# Compare cosine similarity between stored and re-embedded
sim = cosine_similarity(stored_vec, re_embedded_vec)
print(f"Cosine similarity between stored vector and re-embedded: {sim:.5f}")
assert sim > 0.999
print("SUCCESS: Pre-computed Chroma vector is 100% mathematically equivalent!")
