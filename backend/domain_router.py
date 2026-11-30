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

def classify_federated_keywords(query: str) -> List[str]:
    """
    Scores query against known domain keywords and detects cross-domain intersections.
    Returns a list of 1 or 2 relevant domains.
    """
    query_lower = query.lower()
    scores = {"criminal": 0, "family": 0, "land": 0}
    
    for domain, keywords in DOMAIN_KEYWORDS.items():
        for kw in keywords:
            if kw in query_lower:
                scores[domain] += 1
                
    matched = [(d, s) for d, s in scores.items() if s > 0]
    if not matched:
        return []
        
    matched.sort(key=lambda x: x[1], reverse=True)
    
    # If secondary domain has at least 1 keyword and top domain has <= 4 keywords, federate!
    if len(matched) >= 2 and matched[1][1] >= 1 and matched[0][1] <= 4:
        return [matched[0][0], matched[1][0]]
        
    return [matched[0][0]]

def classify_federated_embeddings(query: str, embedding_model) -> List[str]:
    """Classifies query by finding cosine similarity with domain anchors and federating close ties."""
    query_vector = embedding_model.embed_query(query)
    
    sims = []
    for domain, desc in DOMAIN_DESCRIPTIONS.items():
        desc_vector = embedding_model.embed_documents([desc])[0]
        sim = cosine_similarity(query_vector, desc_vector)
        sims.append((domain, sim))
        
    sims.sort(key=lambda x: x[1], reverse=True)
    
    top_domain, top_sim = sims[0]
    second_domain, second_sim = sims[1]
    
    # If top 2 domains have close semantic similarity (diff <= 0.05) and second_sim >= 0.60
    if (top_sim - second_sim) <= 0.05 and second_sim >= 0.60:
        return [top_domain, second_domain]
        
    return [top_domain]

def route_domains(query: str, requested_domain: Optional[str] = "auto", embedding_model=None) -> List[str]:
    """
    Determines the target domain(s) ('criminal', 'family', and/or 'land')
    for Multi-Domain Query Federation.
    """
    valid_domains = {"criminal", "family", "land"}
    
    if requested_domain and requested_domain.lower() in valid_domains:
        return [requested_domain.lower()]
        
    # Heuristic multi-domain check
    keyword_matches = classify_federated_keywords(query)
    if keyword_matches:
        return keyword_matches
        
    # Semantic embedding check if model is provided
    if embedding_model:
        try:
            return classify_federated_embeddings(query, embedding_model)
        except Exception as e:
            print(f"Embedding classification fallback error: {e}")
            
    return ["criminal"]

def route_domain(query: str, requested_domain: Optional[str] = "auto", embedding_model=None) -> str:
    """Backward compatibility wrapper returning primary domain string."""
    domains = route_domains(query, requested_domain, embedding_model)
    return domains[0]
