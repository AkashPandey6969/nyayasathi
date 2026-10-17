import re
from typing import Optional, List, Dict
import numpy as np

# Domain anchor keywords for fast and reliable heuristic classification in Nepali & English
DOMAIN_KEYWORDS = {
    "criminal": [
        "theft", "murder", "kill", "robbery", "fraud", "cheat", "rape", "assault", "crime",
        "imprisonment", "fine", "bail", "arrest", "police", "fir", "punishment", "evidence", "witness",
        "चोरी", "ज्यान", "हत्या", "डाँका", "ठगी", "बलात्कार", "जबरजस्ती", "कुटपिट", "सजाय",
        "कैद", "जरिवाना", "धरौटी", "पक्राउ", "प्रहरी", "जाहेरी", "फौजदारी", "कसूर", "अपराध",
        "प्रमाण", "साक्षी"
    ],
    "family": [
        "divorce", "marriage", "wife", "husband", "child", "custody", "adoption", "domestic violence",
        "maintenance", "alimony", "inheritance", "property division", "parent", "guardian",
        "सम्बन्धविच्छेद", "पारपाचुके", "विवाह", "पति", "पत्नी", "श्रीमती", "श्रीमान्", "छोरा", "छोरी",
        "बालबालिका", "धर्मपुत्र", "घरेलु हिंसा", "खानलाउन", "पालनपोषण", "अंश", "अंशबण्डा", "अपुताली",
        "संरक्षक"
    ],
    "land": [
        "land", "property", "lalpurja", "plot", "boundary", "tenant", "tenancy", "mohi", "revenue",
        "registration", "acquisition", "compensation", "guthi", "ceiling", "survey", "encroachment", "possession", "trespass",
        "जग्गा", "मालपोत", "लालपुर्जा", "कित्ता", "कित्ताकाट", "सिमाना", "मोही", "मोहियानी",
        "जग्गाधनी", "दर्ता", "अधिग्रहण", "मुआब्जा", "गुठी", "हदबन्दी", "नापी", "जमीन", "घरजग्गा",
        "कब्जा", "अतिक्रमण", "खिचोला", "भोगचलन", "मिचाहा"
    ]
}

# Domain descriptions for semantic similarity fallback
DOMAIN_DESCRIPTIONS = {
    "criminal": "फौजदारी कानुन, अपराध, कसूर, ज्यान मार्ने, चोरी, ठगी, सजाय, जरिवाना र प्रमाण सम्बन्धी व्यवस्था",
    "family": "पारिवारिक कानुन, विवाह, सम्बन्धविच्छेद, बालबालिका, घरेलु हिंसा, अंशबण्डा र अपुताली सम्बन्धी व्यवस्था",
    "land": "भूमिसम्बन्धी कानुन, जग्गा दर्ता, मालपोत, लालपुर्जा, कित्ताकाट, मोहियानी र जग्गा अधिग्रहण सम्बन्धी व्यवस्था"
}

def classify_by_keywords(query: str) -> Optional[str]:
    """Scores query against known domain keywords."""
    query_lower = query.lower()
    scores = {"criminal": 0, "family": 0, "land": 0}
    
    for domain, keywords in DOMAIN_KEYWORDS.items():
        for kw in keywords:
            if kw in query_lower:
                scores[domain] += 1
                
    max_score = max(scores.values())
    if max_score > 0:
        # Check if there is a distinct winner
        top_domains = [d for d, s in scores.items() if s == max_score]
        if len(top_domains) == 1:
            return top_domains[0]
            
    return None

def cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return float(dot_product / (norm1 * norm2))

def classify_by_embeddings(query: str, embedding_model) -> str:
    """Classifies query by finding cosine similarity with domain anchors."""
    query_vector = embedding_model.embed_query(query)
    
    best_domain = "criminal"
    best_sim = -1.0
    
    for domain, desc in DOMAIN_DESCRIPTIONS.items():
        desc_vector = embedding_model.embed_documents([desc])[0]
        sim = cosine_similarity(query_vector, desc_vector)
        if sim > best_sim:
            best_sim = sim
            best_domain = domain
            
    return best_domain

def route_domain(query: str, requested_domain: Optional[str] = "auto", embedding_model=None) -> str:
    """
    Determines the target domain ('criminal', 'family', or 'land').
    If requested_domain is explicitly valid, returns it.
    Otherwise uses keyword heuristic + embedding fallback.
    """
    valid_domains = {"criminal", "family", "land"}
    
    if requested_domain and requested_domain.lower() in valid_domains:
        return requested_domain.lower()
        
    # Heuristic check
    keyword_match = classify_by_keywords(query)
    if keyword_match:
        return keyword_match
        
    # Semantic embedding check if model is provided
    if embedding_model:
        try:
            return classify_by_embeddings(query, embedding_model)
        except Exception as e:
            print(f"Embedding classification fallback error: {e}")
            
    return "criminal"
