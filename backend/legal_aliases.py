"""Deterministic everyday-English / Nepali-English / typo -> Nepali statutory alias bridge.

Purpose:
  Ordinary users rarely write textbook legal terms (e.g., "brother no give land share"
  instead of "अंशबण्डा", or "took my gold chain" instead of "चोरी"). This module maps
  common everyday words, romanized Nepali legal words, and frequent misspellings to the
  exact Nepali statutory terms used in the corpus — with 0 ms overhead, zero LLM
  hallucination, and a one-line kill switch (ENABLE_LEGAL_ALIASES=0).

Safety:
  Explicit out-of-domain terms (VAT, income tax, banking offences, labour act, visa,
  immigration, company act, constitution) are NOT expanded into unrelated domestic laws,
  so hard negatives stay accurately rejected by the retrieval + abstention guards.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List


# Queries mentioning specialized legal areas NOT in the NyayaSathi corpus should NOT
# be rewritten into unrelated Criminal/Family/Land concepts.
_OUT_OF_DOMAIN_PATTERNS = [
    r"\bvat\b",
    r"value\s+added\s+tax",
    r"income\s+tax",
    r"\btax\s+(?:return|penalty|rate|evasion|filing|audit|refund|late)\b",
    r"\bbank(?:ing)?\s+(?:theft|fraud|offen[cs]e|scam|loan\s+default|cheque\s+bounce|hack)\b",
    r"\bcheque\s+bounce\b",
    r"\bcheck\s+bounce\b",
    r"\bcredit\s+card\b",
    r"\bmaternity\s+leave\b",
    r"\bovertime\b",
    r"\bminimum\s+wage\b",
    r"\blabou?r\s+act\b",
    r"\bprovident\s+fund\b",
    r"\bemployment\s+contract\b",
    r"\bcompany\s+(?:act|registration|shareholder|board|director|dividend|liquidation)\b",
    r"\bimmigration\b",
    r"\bvisa\b",
    r"\bpassport\b",
    r"\bdeport(?:ed|ation)?\b",
    r"\bwork\s+permit\b",
    r"\bconstitution(?:al)?\b",
    r"\bwrit\s+petition\b",
    r"\bfundamental\s+right\b",
    r"\bsupreme\s+court\s+jurisdiction\b",
    r"\bremand\b",
    r"\bbail\s+bond\b",
]

# Each rule: (concept_id, domains, regex_patterns, nepali_terms, english_label)
_ALIAS_RULES: List[tuple[str, List[str], List[str], List[str], str]] = [
    # ---------- FAMILY / CIVIL LAW ----------
    (
        "property_partition",
        ["family", "land"],
        [
            r"\b(?:brother|brothers|sibling|siblings|sister|sisters|son|sons|family|father|parent|parents|coparcener|coparceners|heir|heirs)\b.{0,35}\b(?:share|part|portion|divide|division|split|partit?ion|partion|property|ancestral|land|house|inheritance|ansha)\b",
            r"\b(?:divide|division|split|partit?ion|partion|share)\b.{0,35}\b(?:property|proprety|ancestral|family|land|house|brother|brothers|sister|siblings|father)\b",
            r"\bansha\s*banda\b",
            r"\banshabanda\b",
            r"\bbandapatra\b",
            r"\banshiyar\b",
            r"\bjoint\s+family\s+property\b",
            r"\bancestral\s+property\b",
            r"\bproperty\s+(?:division|share|partit?ion|partion|split)\b",
            r"\bfamily\s+(?:property|share)\b",
        ],
        ["अंशबण्डा", "अंशियार", "बण्डापत्र", "सगोलको सम्पत्ति"],
        "division of joint family / ancestral property (coparcenary partition)",
    ),
    (
        "divorce",
        ["family"],
        [
            r"\bdivor[cs]e\b",
            r"\bdivorse\b",
            r"\bseparate?\s+(?:from\s+)?(?:husband|wife|spouse)\b",
            r"\bend\s+(?:my\s+)?marri?age\b",
            r"\bleave\s+(?:my\s+)?(?:husband|wife)\b",
            r"\btalak\b",
            r"\bsambandha\s*bi?chh?ed\b",
        ],
        ["सम्बन्ध विच्छेद", "पति", "पत्नी"],
        "divorce and dissolution of marriage",
    ),
    (
        "alimony_maintenance",
        ["family"],
        [
            r"\balimony\b",
            r"\bmaintenance\b",
            r"\bchild\s+support\b",
            r"\bmana\s*chamal\b",
            r"\bhusband\s+(?:not|no|won'?t)\s+(?:give|pay|support|feed)\b",
            r"\bexpense[s]?\s+(?:for|from)\s+(?:wife|child|children|husband)\b",
        ],
        ["माना चामल", "भरणपोषण", "खर्च"],
        "maintenance, alimony, and financial support",
    ),
    (
        "domestic_violence",
        ["family", "criminal"],
        [
            r"\bdom[ae]stic\s+(?:viol[ae]nce|abuse)\b",
            r"\b(?:husband|wife|in[-\s]?laws?|father|mother|family)\b.{0,25}\b(?:beat|beats|beating|hit|hits|slap|slapped|kick|punch|abuse|torture|harass|hurt|threat)\b",
            r"\b(?:beat|beats|beating|hit|hits|slap|slapped|torture|abuse)\b.{0,25}\b(?:wife|husband|me|woman|daughter|family)\b",
            r"\bgharelu\s*hinsa\b",
            r"\bdowry\b",
            r"\bdaijo\b",
        ],
        ["घरेलु हिंसा", "कसूर", "सजाय", "क्षतिपूर्ति"],
        "domestic violence offence and punishment",
    ),
    (
        "marriage_polygamy",
        ["family", "criminal"],
        [
            r"\bsecond\s+marri?age\b",
            r"\bmarry?\s+(?:again|another|twice|two)\b",
            r"\bpolygamy\b",
            r"\bbigamy\b",
            r"\bbahu\s*bi?waha?\b",
            r"\bchild\s+marri?age\b",
            r"\bunder\s*age\s+marri?age\b",
            r"\bminimum\s+(?:age|years?)\s+(?:for|to)\s+marry?\b",
            r"\bmarriage\s+(?:age|registration)\b",
            r"\bbal\s*bi?waha?\b",
        ],
        ["विवाह", "बहुविवाह", "बालविवाह", "विवाह दर्ता"],
        "marriage, marriage age, child marriage, or polygamy",
    ),
    (
        "child_rights_custody",
        ["family"],
        [
            r"\bchild\s+(?:custody|rights?|protection|abuse|neglect|labor|labour)\b",
            r"\bcustody\s+of\s+(?:child|children|kid|kids|son|daughter)\b",
            r"\bwho\s+(?:gets?|keeps?)\s+(?:the\s+)?(?:child|children|kid|kids|baby)\b",
            r"\badopt(?:ion|ed|ing)?\b",
            r"\bdharmaputra\b",
            r"\bbalbalika\b",
        ],
        ["बालबालिका", "संरक्षण", "संरक्षक", "धर्मपुत्र", "अभिभावक"],
        "child rights, custody, protection, and adoption",
    ),
    (
        "inheritance_will",
        ["family"],
        [
            r"\binherit(?:ance|ed|ing)?\b",
            r"\baputali\b",
            r"\bwill\s+(?:paper|document|property)\b",
            r"\bdead\s+(?:father|mother|husband|parent|relative)\b.{0,25}\b(?:property|land|house|money)\b",
            r"\bpassed\s+away\b.{0,25}\b(?:property|land|house)\b",
            r"\bsuccession\b",
        ],
        ["अपुताली", "उत्तराधिकार", "हकवाला"],
        "inheritance and succession of deceased person's property",
    ),
    (
        "loan_debt_contract_rent",
        ["family"],
        [
            r"\b(?:borrow|borrowed|lend|lent|loan|debt|money\s+back|return\s+money|not\s+pay(?:ing)?\s+back)\b",
            r"\btamasuk\b",
            r"\blenden\b",
            r"\brent(?:al|er)?\b",
            r"\blandlord\b",
            r"\btenant\b",
            r"\bhouse\s+rent\b",
            r"\bghar\s*bhada\b",
            r"\bkick(?:ed)?\s+me\s+out\b",
            r"\bcontract\s+(?:break|breach|cancel|violate)\b",
            r"\bkarar\b",
        ],
        ["लेनदेन", "ऋण", "करार", "घरबहाल", "भाडा"],
        "loan, debt recovery, contract, or house rent",
    ),
    # ---------- CRIMINAL LAW ----------
    (
        "theft_stealing",
        ["criminal"],
        [
            r"\b(?:stole|stolen|steal|stealing|steals|theft|thief|theif|shoplift|pickpocket|snatch(?:ed|ing)?)\b",
            r"\b(?:took|take|taken|grabbed)\b.{0,20}\b(?:my|his|her|our|someone'?s)\b.{0,20}\b(?:gold|jewel+e?ry|jwellery|ring|chain|necklace|money|cash|phone|mobile|laptop|bike|motorcycle|scooter|bag|wallet|watch|car|property|things|item|items)\b",
            r"\bchori\b",
            r"\bjewel+e?ry\b",
            r"\bjwellery\b",
        ],
        ["चोरी", "चल सम्पत्ति", "चोरी गरेमा हुने सजाय"],
        "theft of movable/personal property and punishment",
    ),
    (
        "robbery_burglary",
        ["criminal"],
        [
            r"\b(?:rob|robbed|robbery|robber|dacoit|dacoity|daka|burgla?r|burglary|house\s*break(?:ing)?|loot(?:ed|ing)?|lutpit|mugged)\b",
            r"\bbreak\s+(?:into|in)\s+(?:my\s+)?(?:house|home|room|shop)\b",
            r"\bnakabajani\b",
        ],
        ["डाँका", "नकवजनी चोरी", "लुटपिट"],
        "robbery, dacoity, or housebreaking burglary",
    ),
    (
        "fraud_cheating",
        ["criminal"],
        [
            r"\b(?:cheat|cheated|cheating|cheater|scam|scammed|scammer|fraud|frad|deceive|deceived|trick|tricked|fake\s+promise|con\s+man|thagi|dhoka)\b",
            r"\bfake\s+(?:job|agent|scheme|deal|paper)\b",
        ],
        ["ठगी", "धोका", "बेइमानी"],
        "cheating, fraud, and deception",
    ),
    (
        "assault_injury",
        ["criminal"],
        [
            r"\b(?:assault|beat\s+up|beaten|kutpit|fight|fighting|attack(?:s|ed|ing)?|stab(?:s|bed|bing)?|knife|knifed|blade|chhura|chaku|slash(?:ed|ing)?|cut\s+me|slap(?:s|ped)?|punch(?:es|ed)?|broke\s+(?:my\s+)?(?:hand|leg|arm|bone|nose|teeth)|injur(?:e|ed|y|ies))\b",
            r"\bhit\s+(?:me|him|her|someone)\b",
        ],
        ["कुटपिट", "अङ्गभङ्ग", "चोटपटक", "ज्यान मार्ने उद्योग"],
        "assault, stabbing, grievous hurt, or attempted murder",
    ),
    (
        "rape_sexual_offence",
        ["criminal"],
        [
            r"\b(?:rape|raped|sexual\s+(?:assault|abuse|harass(?:ment)?)|molest|modesty|jabarjasti\s*karani|karani)\b",
            r"\btouch(?:ed|ing)?\s+(?:me\s+)?inappropriately\b",
        ],
        ["जबर्जस्ती करणी", "यौन दुर्व्यवहार"],
        "sexual assault, rape, or sexual harassment",
    ),
    (
        "defamation_insult",
        ["criminal"],
        [
            r"\b(?:defam(?:e|ation|ed)|insult|insulted|slander|libel|false\s+accusation|bad\s+name|gali|beijjati|character\s+assassination|rumo(?:u)?r)\b",
            r"\bspread(?:ing)?\s+(?:lies|fake\s+news)\b",
        ],
        ["गाली बेइज्जती", "बेइज्जती", "झुठ्ठा आरोप"],
        "defamation, insult, or false accusation",
    ),
    (
        "forgery_fake_doc",
        ["criminal"],
        [
            r"\b(?:forg(?:e|ed|ery)|fake\s+(?:document|doc|signature|sign|certificate|paper|id|citizenship|stamp)|kirte|counterfeit\s+document)\b",
        ],
        ["किरते", "लिखत", "नक्कली"],
        "forgery of documents or signatures",
    ),
    (
        "murder_homicide_suicide",
        ["criminal"],
        [
            r"\b(?:murder|murdered|kill|killed|killing|homicide|attempt\s+to\s+(?:kill|murder)|kartabya\s*jyan|poison(?:ed)?|suicide|self\s*harm)\b",
        ],
        ["कर्तव्य ज्यान", "ज्यान मार्ने उद्योग", "आत्महत्या दुरुत्साहन"],
        "murder, attempt to kill, or abetment of suicide",
    ),
    (
        "kidnapping_threat_extortion",
        ["criminal"],
        [
            r"\b(?:kidnap|kidnapped|kidnapping|abduct|abducted|hostage|apaharan|blackmail|extort(?:ion)?|ransom|threaten|threatened|death\s+threat)\b",
        ],
        ["अपहरण", "शरीर बन्धक", "आपराधिक लाभ", "त्रास"],
        "kidnapping, hostage-taking, extortion, or threats",
    ),
    (
        "expired_medicine_adulteration",
        ["criminal"],
        [
            r"\b(?:expired|expire|old)\s+(?:medicine|medicines|drug|drugs|tablet|food)\b",
            r"\badulterat(?:ed|ion)\b",
            r"\bmisawat\b",
            r"\bfake\s+(?:medicine|food)\b",
        ],
        ["म्याद नाघेको औषधि", "मिसावट", "बिक्री वितरण"],
        "selling expired medicine or adulterated food/drugs",
    ),
    (
        "water_environment_pollution",
        ["criminal"],
        [
            r"\b(?:pollut(?:e|ed|ing|ion)|contaminat(?:e|ed|ing|ion)|dirty|poison(?:ed)?)\b.{0,25}\b(?:water|river|well|tap|drinking|air|environment|dhara|pani)\b",
            r"\b(?:water|river|environment)\b.{0,20}\b(?:pollut|contaminat|dirty)\b",
        ],
        ["पानी दुषित", "वातावरण प्रदुषित", "खानेपानी"],
        "polluting public drinking water or the environment",
    ),
    (
        "evidence_witness",
        ["criminal"],
        [
            r"\b(?:evidence|proof|witness|sakshi|praman|confession|hearsay|court\s+proof)\b",
        ],
        ["प्रमाण", "साक्षी", "बयान"],
        "evidence, proof, and witness rules",
    ),
    (
        "caste_discrimination",
        ["criminal"],
        [
            r"\b(?:caste|untouchab(?:le|ility)|dalit|chhuwachhut|discriminat(?:e|ion))\b",
        ],
        ["छुवाछुत", "भेदभाव", "जातिपाति"],
        "caste-based discrimination or untouchability",
    ),
    (
        "property_damage_arson",
        ["criminal"],
        [
            r"\b(?:burn(?:ed|t|ing)?|fire|arson|aagjani|destroy(?:ed)?|damage(?:d)?|break|broke|vandaliz(?:e|ed))\b.{0,25}\b(?:house|home|car|bike|shop|crop|property|wall|fence)\b",
        ],
        ["आगजनी", "तोडफोड", "क्षति", "नोक्सानी"],
        "arson or intentional property damage",
    ),
    # ---------- LAND LAW ----------
    (
        "land_registration_lalpurja",
        ["land"],
        [
            r"\b(?:lal\s*purja|lalpurja|land\s+(?:paper|papers|certificate|title|deed|registration|ownership|transfer|sell|sale|buy|buying|name\s+change|pass)|malpot|jagga\s*dhani|jaggadhani)\b",
        ],
        ["लालपुर्जा", "जग्गाधनी", "दर्ता", "मालपोत", "नामसारी"],
        "land registration, lalpurja, ownership certificate, and land transfer",
    ),
    (
        "land_boundary_survey",
        ["land", "family"],
        [
            r"\b(?:bounda?ry|boundry|border|survey|napi|map|naksa|kitta|measure(?:ment)?|amin|window|balcony|setback)\b.{0,25}\b(?:land|jagga|plot|field|house|neighbour|neighbor)?\b",
            r"\b(?:land|plot|field)\s+(?:map|measurement|survey|line|kitta|bounda?ry|boundry)\b",
        ],
        ["नापी", "सिमाना", "नक्सा", "कित्ता", "सीमांकन", "झ्याल"],
        "land boundary, survey, map, plot measurement, or setback rules",
    ),
    (
        "unauthorized_house_on_land",
        ["family", "land"],
        [
            r"\b(?:buil[dt]|building|construct(?:ed|ing)?|made|make|put|erect(?:ed)?)\b.{0,25}\b(?:house|home|building|room|shop|hut|structure)\b.{0,25}\b(?:on\s+)?(?:my\s+)?(?:land|jagga|plot|field|property)\b",
            r"\b(?:house|building|structure)\b.{0,20}\bon\s+(?:my\s+)?(?:land|jagga|plot|property)\b",
        ],
        ["सहमति नलिई अर्काको जग्गामा घर बनाउन नहुने", "घर भत्काई"],
        "building a house or structure on another person's land without written consent",
    ),
    (
        "land_dispute_encroachment",
        ["land", "family"],
        [
            r"\b(?:says?|claim(?:s|ed|ing)?|pretend(?:s|ed)?)\b.{0,25}\b(?:own|owns|belong|theirs?|his|her)\b.{0,20}\b(?:my\s+)?(?:land|jagga|plot|field|property|house)\b",
            r"\b(?:encroach(?:ed|ment)?|grab(?:bed)?|occup(?:y|ied)|capture(?:d)?|take\s+over|trespass(?:ed|ing)?)\b.{0,25}\b(?:my\s+)?(?:land|jagga|plot|field|road|path|property)\b",
            r"\b(?:land|jagga)\s+(?:dispute|fight|problem|issue|case|claim|encroachment)\b",
            r"\b(?:neighbour|neighbor)\b.{0,25}\b(?:land|jagga|wall|fence|boundary|boundry|road|path|bato|house|window)\b",
            r"\b(?:block(?:ed|ing)?|stop(?:ped)?|close(?:d)?)\b.{0,20}\b(?:road|path|way|bato|access)\b",
        ],
        ["अतिक्रमण", "खिचोला", "स्वामित्व", "भोगचलन", "बाटो निकास"],
        "land encroachment, property dispute, or right-of-way",
    ),
    (
        "land_tenant_ceiling_mohi",
        ["land"],
        [
            r"\b(?:mohi|mohiyani|land\s+ceiling|hadbandi|tenant\s+(?:right|rights|share)|till(?:er|ing)\s+land|sharecrop(?:per)?)\b",
        ],
        ["मोही", "मोहियानी", "हदबन्दी", "जग्गावाला"],
        "tenancy rights (Mohiyani) and land ceiling rules",
    ),
]


def expand_query_with_aliases(query: str) -> Dict[str, Any]:
    """Match a user query against everyday/broken-English aliases and return search hints.

    Returns dict with keys:
      - matched_concepts: list[str]
      - ne_terms: list[str]         (unique Nepali statutory search keywords)
      - en_hints: list[str]         (concise plain-English legal concept descriptions)
      - suggested_domains: list[str]
      - skipped_out_of_domain: bool
    """
    q = (query or "").strip()
    if not q:
        return {
            "matched_concepts": [],
            "ne_terms": [],
            "en_hints": [],
            "suggested_domains": [],
            "skipped_out_of_domain": False,
        }

    q_low = q.lower()
    for pat in _OUT_OF_DOMAIN_PATTERNS:
        if re.search(pat, q_low):
            return {
                "matched_concepts": [],
                "ne_terms": [],
                "en_hints": [],
                "suggested_domains": [],
                "skipped_out_of_domain": True,
            }

    matched_concepts: List[str] = []
    ne_terms: List[str] = []
    en_hints: List[str] = []
    suggested_domains: List[str] = []

    for cid, domains, patterns, nterms, en_label in _ALIAS_RULES:
        if any(re.search(pat, q_low) for pat in patterns):
            matched_concepts.append(cid)
            for term in nterms:
                if term not in ne_terms:
                    ne_terms.append(term)
            if en_label not in en_hints:
                en_hints.append(en_label)
            for d in domains:
                if d not in suggested_domains:
                    suggested_domains.append(d)

    return {
        "matched_concepts": matched_concepts,
        "ne_terms": ne_terms,
        "en_hints": en_hints,
        "suggested_domains": suggested_domains,
        "skipped_out_of_domain": False,
    }
