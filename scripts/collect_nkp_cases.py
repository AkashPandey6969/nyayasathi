"""Collect and classify NKP Supreme Court decisions by case type (no party names saved).
Run: pip install requests beautifulsoup4 && python collect_nkp_cases.py
Check nkp.gov.np's terms first. Re-running starts over and overwrites the CSV."""
import csv, random, re, time
import requests
from bs4 import BeautifulSoup

PER_DOMAIN = 100
MAX_PAGES = 4000
DELAY = 2.0
ID_RANGE = range(1, 10001)

# Checked in order against the case type. Extend after reviewing unmatched_types.csv
DOMAINS = {
    "land": ["जग्गा", "मोही", "मालपोत", "दर्ता", "लिखत", "निखनाई", "निखनाइ", "साँध", "घरबाटो", "हदबन्दी", "गुठी"],
    "family": ["अंश", "सम्बन्ध विच्छेद", "माना चामल", "नाता", "अपुताली", "विवाह", "बहुविवाह",
               "घरेलु हिंसा", "धर्मपुत्र", "बकसपत्र", "बाल"],
    "criminal": ["ज्यान", "करणी", "चोरी", "डाँका", "लागू औषध", "ठगी", "कुटपिट", "अपहरण",
                 "किर्ते", "जालसाज", "बेचबिखन", "हातहतियार", "आगलागी"],
}
# Exceptions where the generic word would give the wrong domain
OVERRIDES = {"नागरिकता": None, "विवाह दर्ता": "family", "जन्म दर्ता": "family", "बालविवाह": "criminal"}

def classify(case_type):
    for word, domain in OVERRIDES.items():
        if word in case_type:
            return domain
    for domain, words in DOMAINS.items():
        if any(w in case_type for w in words):
            return domain
    return None

def parse(html):
    text = BeautifulSoup(html, "html.parser").get_text("\n")
    head = re.search(r"निर्णय\s*नं\.?\s*([०-९0-9]+)\s*[-–—]\s*([^\n]+)", text)
    if not head:
        return None
    def field(pattern):
        m = re.search(pattern, text)
        return m.group(1).strip() if m else ""
    return {
        "decision_no": head.group(1),
        "case_type": head.group(2).strip(),
        "year_bs": field(r"साल\s*[:：]?\s*([०-९0-9]{4})"),
        "decision_date": field(r"फैसला\s*मिति\s*[:：]?\s*([०-९0-9/.\-]+)"),
        "bench": field(r"(पूर्ण इजलास|संयुक्त इजलास|बृहत् पूर्ण इजलास|संवैधानिक इजलास)"),
    }

def main():
    ids = list(ID_RANGE)
    random.seed(42)
    random.shuffle(ids)
    counts = dict.fromkeys(DOMAINS, 0)
    unmatched, seen, errors = {}, set(), 0
    fields = ["domain", "decision_no", "case_type", "year_bs", "decision_date", "bench", "url", "verified"]
    session = requests.Session()
    session.headers["User-Agent"] = "NyayaSathi student research project"
    with open("nkp_cases.csv", "w", newline="", encoding="utf-8-sig") as f:
        out = csv.DictWriter(f, fieldnames=fields)
        out.writeheader()
        for n, i in enumerate(ids[:MAX_PAGES], 1):
            if all(c >= PER_DOMAIN for c in counts.values()):
                break
            url = f"https://nkp.gov.np/full_detail/{i}"
            time.sleep(DELAY)
            try:
                r = session.get(url, timeout=30)
                if r.status_code in (403, 429):
                    print("The site is refusing requests. Stopping.")
                    break
                r.raise_for_status()
                errors = 0
            except requests.RequestException as e:
                errors += 1
                print("skip", url, e)
                if errors >= 10:
                    break
                continue
            r.encoding = "utf-8"
            case = parse(r.text)
            if not case or case["decision_no"] in seen:
                continue
            seen.add(case["decision_no"])
            domain = classify(case["case_type"])
            if domain is None:
                unmatched[case["case_type"]] = unmatched.get(case["case_type"], 0) + 1
            elif counts[domain] < PER_DOMAIN:
                counts[domain] += 1
                out.writerow({"domain": domain, **case, "url": url, "verified": ""})
                f.flush()
            if n % 50 == 0:
                print(n, "pages", counts)
    with open("unmatched_types.csv", "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows(sorted(unmatched.items(), key=lambda x: -x[1]))
    print("Done", counts)

if __name__ == "__main__":
    main()
