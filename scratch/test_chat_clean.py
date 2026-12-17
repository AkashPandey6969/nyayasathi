import requests
import json
import sys

if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

payload = {
    "query": "मेरो जमिन मा अरुले कब्जा गरियो के गर्ने",
    "domain": "land"
}

print("Sending request to http://127.0.0.1:8000/api/chat ...")
r = requests.post("http://127.0.0.1:8000/api/chat", json=payload, timeout=90)
print(f"Status Code: {r.status_code}")
if r.status_code == 200:
    res = r.json()
    print("\n--- ANSWER ---")
    print(res.get("answer"))
    print("\n--- CITATIONS ---")
    print(json.dumps(res.get("citations"), ensure_ascii=False, indent=2))
    print("\n--- RELEVANCE SCORE ---")
    print(res.get("relevance_score"))
else:
    print(r.text)
