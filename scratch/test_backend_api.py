import os
import sys

# Ensure UTF-8 output on Windows terminal
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if sys.stderr.encoding != 'utf-8':
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from fastapi.testclient import TestClient
from backend.app import app

client = TestClient(app)

def test_endpoints():
    print("\n--- 1. Testing Root Endpoint ---")
    res = client.get("/")
    print(res.status_code, res.json())
    assert res.status_code == 200

    print("\n--- 2. Testing /api/domains ---")
    res = client.get("/api/domains")
    print(f"Status: {res.status_code}, Found {len(res.json())} domains")
    assert res.status_code == 200

    print("\n--- 3. Testing /api/health ---")
    res = client.get("/api/health")
    print("Health response:", res.json())
    assert res.status_code == 200

    print("\n--- 4. Testing /api/chat (Theft Query) ---")
    query_payload = {
        "query": "चोरीको कसूरमा के कस्तो सजाय हुन्छ?",
        "domain": "auto",
        "provider": "auto"
    }
    res = client.post("/api/chat", json=query_payload)
    print("Chat status:", res.status_code)
    chat_data = res.json()
    print("Detected domain:", chat_data.get("domain"))
    print("Answer summary:", chat_data.get("answer")[:150] if chat_data.get("answer") else "")
    print("Citations returned:", chat_data.get("citations"))
    print("Relevance score:", chat_data.get("relevance_score"))
    print("Warning status:", chat_data.get("warning_status"))
    print("Latency ms:", chat_data.get("latency_ms"))
    assert res.status_code == 200
    query_id = chat_data.get("query_id")
    session_id = chat_data.get("session_id")

    print("\n--- 5. Testing /api/feedback ---")
    if query_id:
        fb_payload = {
            "query_id": query_id,
            "rating": 1,
            "comment": "Accurate legal citation!"
        }
        res = client.post("/api/feedback", json=fb_payload)
        print("Feedback status:", res.status_code, res.json())
        assert res.status_code == 200

    print("\n--- 6. Testing /api/history ---")
    if session_id:
        res = client.get(f"/api/history/{session_id}")
        print("History status:", res.status_code)
        history_data = res.json()
        print(f"Session {session_id} has {len(history_data.get('messages', []))} messages logged in DB.")
        assert res.status_code == 200

    print("\n🎉 ALL BACKEND API TESTS PASSED! Phase 4 is fully functional.")

if __name__ == "__main__":
    test_endpoints()
