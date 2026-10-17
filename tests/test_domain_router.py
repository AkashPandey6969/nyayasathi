import pytest
from backend.domain_router import classify_by_keywords, route_domain, cosine_similarity

def test_classify_by_keywords_nepali_criminal():
    assert classify_by_keywords("चोरीको कसूरमा के सजाय हुन्छ?") == "criminal"
    assert classify_by_keywords("ज्यान मार्ने उद्योगमा कस्तो कारबाही हुन्छ?") == "criminal"
    assert classify_by_keywords("ठगी मुद्दामा प्रहरीमा कसरी जाहेरी दिने?") == "criminal"

def test_classify_by_keywords_nepali_family():
    assert classify_by_keywords("सम्बन्धविच्छेदको लागि अदालतमा के गर्नुपर्छ?") == "family"
    assert classify_by_keywords("पारपाचुके र अंशबण्डाको नियम के छ?") == "family"
    assert classify_by_keywords("घरेलु हिंसा भएमा कहाँ उजुरी गर्ने?") == "family"

def test_classify_by_keywords_nepali_land():
    assert classify_by_keywords("जग्गाको लालपुर्जा कसरी निकाल्ने?") == "land"
    assert classify_by_keywords("कित्ताकाट र मालपोत दर्ता सम्बन्धी नियम") == "land"
    assert classify_by_keywords("मोही हक सम्बन्धी कानुनी व्यवस्था के छ?") == "land"

def test_classify_by_keywords_english():
    assert classify_by_keywords("What is the punishment for murder?") == "criminal"
    assert classify_by_keywords("How to file a divorce petition in Nepal?") == "family"
    assert classify_by_keywords("What is the procedure for land registration and lalpurja?") == "land"

def test_route_domain_explicit_override():
    assert route_domain("How to register land?", requested_domain="criminal") == "criminal"
    assert route_domain("What is theft?", requested_domain="land") == "land"
    assert route_domain("Divorce rules", requested_domain="family") == "family"

def test_route_domain_auto_fallback():
    # If auto, should use keyword classification
    assert route_domain("चोरी कसूर", requested_domain="auto") == "criminal"
    assert route_domain("अंशबण्डा", requested_domain="auto") == "family"
    assert route_domain("कित्ताकाट", requested_domain="auto") == "land"

def test_cosine_similarity_math():
    v1 = [1.0, 0.0, 0.0]
    v2 = [1.0, 0.0, 0.0]
    v3 = [0.0, 1.0, 0.0]
    v_zero = [0.0, 0.0, 0.0]

    # Identical vectors should have similarity 1.0
    assert pytest.approx(cosine_similarity(v1, v2), 0.001) == 1.0
    # Orthogonal vectors should have similarity 0.0
    assert pytest.approx(cosine_similarity(v1, v3), 0.001) == 0.0
    # Zero vectors should safely return 0.0 without ZeroDivisionError
    assert cosine_similarity(v1, v_zero) == 0.0
