import sys
import os

# Add project root
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from backend.domain_router import route_domains

def test_federated_routing():
    print("=== Testing Multi-Domain Query Federation Routing ===")
    
    test_cases = [
        {
            "query": "चोरीको कसूरमा के कस्तो सजाय हुन्छ?",
            "expected_domains": ["criminal"],
            "desc": "Single Domain: Criminal"
        },
        {
            "query": "मोही हक टुट्ने कानुनी आधार के के हुन्?",
            "expected_domains": ["land"],
            "desc": "Single Domain: Land"
        },
        {
            "query": "पति र पत्नी बीच सम्बन्धविच्छेद गर्ने कानुनी प्रक्रिया के हो?",
            "expected_domains": ["family"],
            "desc": "Single Domain: Family"
        },
        {
            "query": "नक्कली लालपुर्जा बनाएर जग्गा ठगी गर्दा के सजाय हुन्छ र जग्गा कसरी फिर्ता पाउने?",
            "expected_domains": ["criminal", "land"],
            "desc": "Cross-Domain: Criminal (Fraud/Forgery) + Land (Lalpurja)"
        },
        {
            "query": "श्रीमान्ले घरेलु हिंसा गरी कुटपिट गरेमा सम्बन्धविच्छेद र अंश कसरी लिने?",
            "expected_domains": ["family", "criminal"],
            "desc": "Cross-Domain: Family (Divorce/Partition) + Criminal (Assault/Battery)"
        }
    ]
    
    for case in test_cases:
        routed = route_domains(case["query"], requested_domain="auto")
        print(f"\n[Test] {case['desc']}")
        print(f"Query: {case['query']}")
        print(f"Routed Domains: {routed}")
        
        for exp in case["expected_domains"]:
            assert exp in routed, f"Expected {exp} in routed domains {routed}"
        print("✓ Passed!")

    print("\n==========================================")
    print("🎉 MULTI-DOMAIN FEDERATION ROUTER VERIFIED!")
    print("==========================================")

if __name__ == "__main__":
    test_federated_routing()
