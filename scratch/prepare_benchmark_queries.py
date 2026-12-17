import sys
import json

sys.stdout.reconfigure(encoding='utf-8')

def find_sections(domain, act_substr, keyword):
    chunks = json.load(open(f"output/{domain}_chunks.json", encoding="utf-8"))
    matches = []
    for c in chunks:
        act = c["metadata"].get("act_name", "")
        sec = c["metadata"].get("section_number", "")
        text = c["text"]
        if act_substr in act and keyword in text:
            matches.append((sec, act, text[:120]))
    return matches[:3]

print("--- Criminal Checks ---")
print("Theft (चोरी):", find_sections("criminal", "अपराध संहिता", "चोरी"))
print("Attempted Murder (ज्यान मार्ने उद्योग):", find_sections("criminal", "अपराध संहिता", "ज्यान मार्ने"))
print("Fraud (ठगी):", find_sections("criminal", "अपराध संहिता", "ठगी"))
print("Evidence Admissibility (प्रमाण):", find_sections("criminal", "प्रमाण", "प्रमाण"))

print("\n--- Family Checks ---")
print("Divorce (सम्बन्धविच्छेद):", find_sections("family", "देवानी संहिता", "सम्बन्धविच्छेद"))
print("Partition (अंशबण्डा):", find_sections("family", "देवानी संहिता", "अंश"))
print("Children (संरक्षक / बालबालिका):", find_sections("family", "बालबालिका", "संरक्षक"))
print("Domestic Violence (घरेलु हिंसा):", find_sections("family", "घरेलु हिंसा", "घरेलु हिंसा"))

print("\n--- Land Checks ---")
print("Tenancy (मोही):", find_sections("land", "भूमिसम्बन्धी", "मोही"))
print("Land Ceiling (हदबन्दी):", find_sections("land", "भूमिसम्बन्धी", "हदबन्दी"))
print("Land Registration (दर्ता / स्रेस्ता):", find_sections("land", "मालपोत", "दर्ता"))
print("Land Acquisition (मुआब्जा / प्राप्ति):", find_sections("land", "प्राप्ति", "मुआब्जा"))
