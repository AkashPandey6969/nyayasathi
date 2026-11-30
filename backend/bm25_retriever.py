import math
import re
from typing import List, Dict, Any, Tuple

class SimpleBM25:
    """
    Zero-dependency pure-Python implementation of Okapi BM25 with Devanagari & English tokenization.
    Ideal for legal statute number matching and terminology retrieval.
    """
    def __init__(self, documents: List[str], metadatas: List[Dict[str, Any]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.documents = documents
        self.metadatas = metadatas
        self.corpus_size = len(documents)
        self.doc_lengths = []
        self.avg_doc_len = 0.0
        self.doc_term_freqs = []
        self.df = {}  # Document frequency for each term
        self.idf = {} # Precomputed inverse document frequency

        self._build_index()

    def _tokenize(self, text: str) -> List[str]:
        """Tokenizes text supporting Devanagari, English, and digits."""
        text = text.lower()
        # Extract unicode words and numbers
        tokens = re.findall(r'[\u0900-\u097F\w]+', text)
        return tokens

    def _build_index(self):
        total_len = 0
        for doc in self.documents:
            tokens = self._tokenize(doc)
            doc_len = len(tokens)
            self.doc_lengths.append(doc_len)
            total_len += doc_len

            # Calculate term frequencies for this doc
            tf = {}
            for t in tokens:
                tf[t] = tf.get(t, 0) + 1
            self.doc_term_freqs.append(tf)

            # Update document frequency
            for t in tf.keys():
                self.df[t] = self.df.get(t, 0) + 1

        self.avg_doc_len = (total_len / self.corpus_size) if self.corpus_size > 0 else 1.0

        # Precompute IDF using standard BM25 formula
        for term, freq in self.df.items():
            # Standard Okapi BM25 idf with floor at 0.0
            idf_val = math.log((self.corpus_size - freq + 0.5) / (freq + 0.5) + 1.0)
            self.idf[term] = max(0.01, idf_val)

    def search(self, query: str, top_k: int = 5) -> List[Tuple[int, float]]:
        """
        Scores documents against query. Returns list of (doc_index, score) sorted descending.
        """
        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []

        scores = [0.0] * self.corpus_size
        for term in query_tokens:
            if term not in self.idf:
                continue
            term_idf = self.idf[term]
            for doc_idx, tf_dict in enumerate(self.doc_term_freqs):
                if term in tf_dict:
                    freq = tf_dict[term]
                    doc_len = self.doc_lengths[doc_idx]
                    numerator = freq * (self.k1 + 1.0)
                    denominator = freq + self.k1 * (1.0 - self.b + self.b * (doc_len / self.avg_doc_len))
                    scores[doc_idx] += term_idf * (numerator / denominator)

        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        return [(idx, score) for idx, score in ranked[:top_k] if score > 0]


class DomainBM25Index:
    """
    Manages per-domain BM25 indices loaded from output/*_chunks.json.
    """
    _instances: Dict[str, SimpleBM25] = {}

    @classmethod
    def get_index(cls, domain: str, chunks_data: List[Dict[str, Any]]) -> SimpleBM25:
        if domain not in cls._instances:
            docs = []
            metas = []
            for item in chunks_data:
                # Augment text with section number and act name for heightened lexical relevance
                meta = item.get("metadata", {})
                act = meta.get("act_name", "")
                sec = meta.get("section_number", "")
                text = item.get("text", "")
                augmented_text = f"{act} {sec} {text}"
                docs.append(augmented_text)
                metas.append(meta)
            cls._instances[domain] = SimpleBM25(docs, metas)
        return cls._instances[domain]


def reciprocal_rank_fusion(
    dense_results: List[Dict[str, Any]], 
    bm25_results: List[Dict[str, Any]], 
    rrf_k: int = 60,
    top_k: int = 3
) -> List[Dict[str, Any]]:
    """
    Merges dense and lexical results using standard Reciprocal Rank Fusion (RRF).
    Score(d) = sum(1 / (k + rank_i(d)))
    """
    rrf_scores = {}
    doc_registry = {}

    # Rank dense results (rank starts at 1)
    for rank, item in enumerate(dense_results, start=1):
        doc_id = item.get("id") or item["text"][:100]
        doc_registry[doc_id] = item
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (1.0 / (rrf_k + rank))

    # Rank BM25 results
    for rank, item in enumerate(bm25_results, start=1):
        doc_id = item.get("id") or item["text"][:100]
        if doc_id not in doc_registry:
            doc_registry[doc_id] = item
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (1.0 / (rrf_k + rank))

    # Sort descending by fused RRF score
    sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    fused = []
    for doc_id, score in sorted_docs[:top_k]:
        item = dict(doc_registry[doc_id])
        item["rrf_score"] = score
        fused.append(item)

    return fused
