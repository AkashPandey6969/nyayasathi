import sys
import os
import json

# Add project root
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from backend.bm25_retriever import SimpleBM25, DomainBM25Index, reciprocal_rank_fusion
from backend.draft_generator import generate_legal_draft
from backend.rag_service import extract_procedural_guide, get_domain_bm25_results

def test_bm25_index():
    print("--- 1. Testing BM25 Lexical Index ---")
    chunks_file = os.path.join("output", "criminal_chunks.json")
    with open(chunks_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    idx = DomainBM25Index.get_index("criminal", data)
    hits = idx.search("दफा २४१", top_k=3)
    assert len(hits) > 0, "BM25 should return hits"
    top_meta = idx.metadatas[hits[0][0]]
    print(f"BM25 Direct Section 241 Search Hit: {top_meta.get('section_number')}, Score: {hits[0][1]:.3f}")
    assert "२४१" in top_meta.get("section_number", ""), "Expected section 241"
    
    # Also test mixed query
    mixed_hits = idx.search("दफा २४१ चोरीको कसूर", top_k=3)
    matched_sections = [idx.metadatas[h[0]].get("section_number") for h in mixed_hits]
    print(f"BM25 Mixed Query Top Sections: {matched_sections}")
    assert any("२४१" in str(s) for s in matched_sections), "Section 241 must be in top BM25 results"
    print("✓ BM25 index test passed!")

def test_reciprocal_rank_fusion():
    print("\n--- 2. Testing Reciprocal Rank Fusion (RRF) ---")
    dense_items = [
        {"id": "doc1", "text": "चोरी सम्बन्धी कसूर", "metadata": {"section_number": "दफा २४०"}},
        {"id": "doc2", "text": "दफा २४१ अनुसार चोरी", "metadata": {"section_number": "दफा २४१"}}
    ]
    bm25_items = [
        {"id": "doc2", "text": "दफा २४१ अनुसार चोरी", "metadata": {"section_number": "दफा २४१"}},
        {"id": "doc3", "text": "डाँका सम्बन्धी", "metadata": {"section_number": "दफा २४४"}}
    ]
    fused = reciprocal_rank_fusion(dense_items, bm25_items, rrf_k=60, top_k=2)
    print(f"Top fused doc ID: {fused[0]['id']} with RRF Score: {fused[0]['rrf_score']:.5f}")
    assert fused[0]["id"] == "doc2", "doc2 appeared in both dense and BM25 and should rank first!"
    print("✓ Reciprocal Rank Fusion test passed!")

def test_procedural_guide():
    print("\n--- 3. Testing Procedural Action Guide Extraction ---")
    guide = extract_procedural_guide(
        domain="criminal",
        query="मेरो मोटरसाइकल चोरी भयो",
        context="मुलुकी अपराध संहिताको दफा २४१ अनुसार चोरीको कसूरमा ३ वर्षसम्म कैद हुन्छ। घटना भएको ३ महिनाभित्र जाहेरी दिनुपर्छ।"
    )
    print(f"Authority: {guide['competent_authority']}")
    print(f"Limitation: {guide['limitation_period']}")
    print(f"Required Docs: {guide['required_documents'][:2]}")
    assert guide['competent_authority'] is not None
    assert len(guide['required_documents']) > 0
    assert len(guide['action_steps']) > 0
    print("✓ Procedural guide test passed!")

def test_draft_generator():
    print("\n--- 4. Testing Legal Petition / FIR Draft Generator ---")
    draft = generate_legal_draft(
        query="घरमा ताल्चा फोडेर धनमाल चोरी भयो",
        domain="criminal",
        draft_type="fir",
        applicant_name="राम बहादुर श्रेष्ठ",
        respondent_name="अज्ञात व्यक्ति",
        citations=[{"act_name": "मुलुकी अपराध संहिता, २०७४", "section_number": "दफा २४१"}]
    )
    print(f"Draft Title: {draft['draft_title']}")
    print(f"Target Authority: {draft['target_authority']}")
    print(f"Statutory Grounds: {draft['statutory_grounds']}")
    assert "प्रहरी" in draft['target_authority']
    assert "दफा २४१" in draft['statutory_grounds'][0]
    assert "राम बहादुर श्रेष्ठ" in draft['draft_text']
    print("✓ Draft generator test passed!")

    print("\n--- 5. Testing Ward Dispute Petition Draft ---")
    ward_draft = generate_legal_draft(
        query="छिमेकीले मेरो जग्गाको साँध मिचेर पर्खाल लगायो",
        domain="land",
        draft_type="ward_petition",
        applicant_name="सीता देवी",
        respondent_name="हरि प्रसाद",
        citations=[{"act_name": "भूमिसम्बन्धी ऐन, २०२१", "section_number": "दफा ३०"}]
    )
    print(f"Ward Draft Title: {ward_draft['draft_title']}")
    print(f"Target Authority: {ward_draft['target_authority']}")
    assert "न्यायिक समिति" in ward_draft['target_authority']
    assert "सीता देवी" in ward_draft['draft_text']
    print("✓ Ward petition test passed!")

if __name__ == "__main__":
    test_bm25_index()
    test_reciprocal_rank_fusion()
    test_procedural_guide()
    test_draft_generator()
    print("\n==========================================")
    print("🎉 ALL PHASE 8 CORE MODULE TESTS PASSED!")
    print("==========================================")
