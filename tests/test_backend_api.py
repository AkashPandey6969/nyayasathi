import pytest
from fastapi.testclient import TestClient
from backend.app import app

client = TestClient(app)

def test_api_status():
    res = client.get("/api/status")
    assert res.status_code == 200
    data = res.json()
    assert data["project"] == "NyayaSathi"
    assert data["status"] == "online"

def test_api_health():
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "healthy"
    assert "chroma_collections" in data
    # Ensure all 3 domains are present in health check
    assert "criminal" in data["chroma_collections"]
    assert "family" in data["chroma_collections"]
    assert "land" in data["chroma_collections"]

def test_api_domains():
    res = client.get("/api/domains")
    assert res.status_code == 200
    domains = res.json()
    domain_ids = [d["id"] for d in domains]
    assert "auto" in domain_ids
    assert "criminal" in domain_ids
    assert "family" in domain_ids
    assert "land" in domain_ids

def test_chat_empty_query_rejected():
    res = client.post("/api/chat", json={"query": "   ", "domain": "auto"})
    assert res.status_code == 400
    assert "cannot be empty" in res.json()["detail"].lower()

def test_chat_valid_query_and_session_logging():
    payload = {
        "query": "चोरीको कसूरमा के कस्तो सजाय हुन्छ?",
        "domain": "criminal",
        "provider": "auto"
    }
    res = client.post("/api/chat", json=payload)
    assert res.status_code == 200
    data = res.json()

    assert "query_id" in data
    assert "session_id" in data
    assert data["domain"] == "criminal"
    assert isinstance(data["answer"], str)
    assert len(data["answer"]) > 0
    assert isinstance(data["citations"], list)
    assert isinstance(data["relevance_score"], float)
    assert 0.0 <= data["relevance_score"] <= 1.0
    assert isinstance(data["latency_ms"], int)
    assert data["latency_ms"] >= 0

    query_id = data["query_id"]
    session_id = data["session_id"]

    # Test feedback submission for this query
    fb_res = client.post("/api/feedback", json={
        "query_id": query_id,
        "rating": 1,
        "comment": "Accurate statutory citation"
    })
    assert fb_res.status_code == 200
    assert fb_res.json()["status"] == "success"

    # Test invalid feedback rating
    bad_fb = client.post("/api/feedback", json={
        "query_id": query_id,
        "rating": 5, # invalid, only 1 or -1 allowed
        "comment": "Bad rating"
    })
    assert bad_fb.status_code == 400

    # Test history retrieval
    hist_res = client.get(f"/api/history/{session_id}")
    assert hist_res.status_code == 200
    hist_data = hist_res.json()
    assert hist_data["session_id"] == session_id
    assert len(hist_data["messages"]) >= 1
    assert hist_data["messages"][0]["query_id"] == query_id
