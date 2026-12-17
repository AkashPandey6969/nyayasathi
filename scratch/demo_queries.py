import os
import sys
import json

# Ensure UTF-8 output on Windows terminal
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if sys.stderr.encoding != 'utf-8':
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from fastapi.testclient import TestClient
from backend.app import app

client = TestClient(app)

examples = [
    {
        "title": "Example 1: Criminal Law Query (Theft Punishment in Nepali)",
        "payload": {
            "query": "चोरी गर्दा के कस्तो सजाय हुन्छ?",
            "domain": "auto"
        }
    },
    {
        "title": "Example 2: Family Law Query (Divorce Process in Nepali)",
        "payload": {
            "query": "पति र पत्नी बीच सम्बन्धविच्छेद गर्ने कानुनी प्रक्रिया के हो?",
            "domain": "auto"
        }
    },
    {
        "title": "Example 3: Land Law Query (Land Registration in English)",
        "payload": {
            "query": "How is land registration and Mohiyani rights handled under the Land Act?",
            "domain": "auto"
        }
    },
    {
        "title": "Example 4: Irrelevant Non-Legal Query (Testing Pre-LLM Guard ①)",
        "payload": {
            "query": "How do I make chocolate chip cookies at home?",
            "domain": "auto"
        }
    }
]

def run_demos():
    print("=" * 65)
    print("      NYAYASATHI RAG BACKEND PIPELINE — LIVE EXAMPLES")
    print("=" * 65)

    for ex in examples:
        print(f"\n>>> {ex['title']}")
        print(f"User Query: \"{ex['payload']['query']}\"")
        res = client.post("/api/chat", json=ex["payload"])
        data = res.json()
        
        print("\n--- JSON RESPONSE ---")
        print(json.dumps(data, indent=2, ensure_ascii=False))
        print("-" * 65)

if __name__ == "__main__":
    run_demos()
