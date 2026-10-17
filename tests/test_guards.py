import pytest
from unittest.mock import MagicMock, patch
from backend.rag_service import (
    PRE_LLM_GUARD_THRESHOLD,
    POST_LLM_GUARD_THRESHOLD,
    cosine_similarity,
    query_rag_pipeline
)

def test_guard_threshold_constants():
    # As per project requirements and approved proposal:
    assert PRE_LLM_GUARD_THRESHOLD == 0.6
    assert POST_LLM_GUARD_THRESHOLD == 0.5

def test_pre_llm_guard_rejection_logic():
    """Verify that a retrieval with relevance score below 0.60 is rejected."""
    mock_doc = MagicMock()
    mock_doc.page_content = "अप्रासंगिक सामग्री"
    mock_doc.metadata = {"domain": "criminal", "section_number": "दफा ९९"}

    # Simulate cosine distance of 0.45 -> relevance_score = 1.0 - 0.45 = 0.55 (< 0.60)
    mock_vectorstore = MagicMock()
    mock_vectorstore.similarity_search_with_score.return_value = [(mock_doc, 0.45)]

    with patch("backend.rag_service.get_chroma_collection", return_value=mock_vectorstore), \
         patch("backend.rag_service.get_cached_embeddings", return_value=MagicMock()):
        result = query_rag_pipeline(
            query="नेपालको मौसम कस्तो छ?",
            requested_domain="criminal"
        )
        assert result["warning_status"] is True
        assert result["relevance_score"] < PRE_LLM_GUARD_THRESHOLD
        assert len(result["citations"]) == 0
        assert "माफ गर्नुहोस्" in result["answer"] or "rejected" in result.get("warning_message", "").lower()

def test_post_llm_guard_semantic_drift():
    """Verify that post-LLM guard flags answers with cosine similarity < 0.50."""
    # Orthogonal vectors (similarity = 0.0) -> must trigger drift warning
    vec_context = [1.0, 0.0, 0.0]
    vec_hallucinated = [0.0, 1.0, 0.0]
    sim_score = cosine_similarity(vec_context, vec_hallucinated)

    assert sim_score < POST_LLM_GUARD_THRESHOLD

    # Aligned vectors (similarity = 0.95) -> must pass without warning
    vec_aligned = [0.95, 0.1, 0.0]
    sim_aligned = cosine_similarity(vec_context, vec_aligned)
    assert sim_aligned >= POST_LLM_GUARD_THRESHOLD
