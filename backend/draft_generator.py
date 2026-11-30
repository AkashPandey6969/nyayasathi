import os
import re
from typing import List, Dict, Any, Optional
from datetime import datetime

DRAFT_FIR_TEMPLATE = """श्रीमान् कार्यालय प्रमुखज्यू,
जिल्ला प्रहरी परिसर / प्रहरी वृत्त,
[प्रहरी कार्यालयको स्थान/जिल्ला]।

विषय: जाहेरी दरखास्त सम्बन्धमा ।

निवेदक / जाहेरवाला:
नाम/थर: {applicant_name}
ठेगाना: [ठेगाना, जिल्ला, वडा नं.]
सम्पर्क नं.: [फोन नम्बर] | नागरिकता नं.: [नागरिकता नम्बर]

विरुद्ध

विपक्षी / प्रतिवादी:
नाम/थर: {respondent_name}
ठेगाना: [विपक्षीको ठेगाना, जिल्ला, वडा नं.]

म निवेदक देहाय बमोजिमको व्यहोराको जाहेरी दरखास्त पेश गर्दछु:

१. घटनाको विवरण:
मिति २०८... साल ... महिना ... गते अन्दाजी ... बजेको समयमा {incident_summary}। उक्त कार्यबाट म निवेदकलाई गम्भीर अन्याय, क्षति तथा पीडा पुग्न गएको छ।

२. कानुनी आधार तथा दफाहरू:
विपक्षीको उक्त कार्य नेपाल कानुन, विशेष गरी {statutory_citations} बमोजिम कसूरजन्य अपराध भएको स्पष्ट छ।

३. मागदावी (प्रार्थना):
अतः विपक्षीलाई तुरुन्त पक्राउ गरी खोजतलास र निष्पक्ष अनुसन्धान गरी उल्लिखित कानुनी दफा बमोजिम हदैसम्मको हदैसम्म सजाय गरी पाऊँ र कानुन बमोजिम मेरो बिगो/क्षतिपूर्ति समेत दिलाई भराई पाऊँ भनी यो जाहेरी दरखास्त पेश गरेको छु। यसमा लेखिएको व्यहोरा साँचो हो, झुठ्ठा ठहरे कानुन बमोजिम सहुँला बुझाउँला।

संलग्न प्रमाण कागजातहरू:
१. नागरिकताको प्रतिलिपि - १ प्रति
२. घटना सम्बन्धी प्रमाण/कागजातहरू

जाहेरवाला / निवेदक:
दस्तखत: ______________________
मिति: {current_date}
"""

DRAFT_WARD_PETITION_TEMPLATE = """श्रीमान् संयोजकज्यू,
स्थानिय न्यायिक समिति / वडा कार्यालय,
[... नगरपालिका / गाउँपालिका], वडा नं. [...]।

विषय: विवाद निरुपण तथा मिलापत्र गराई पाऊँ भन्ने निवेदन ।

निवेदक:
नाम/थर: {applicant_name}
ठेगाना: [ठेगाना, वडा नं.] | सम्पर्क नं.: [फोन नम्बर]

विरुद्ध

विपक्षी:
नाम/थर: {respondent_name}
ठेगाना: [विपक्षीको ठेगाना, वडा नं.]

म निवेदक स्थानीय सरकार सञ्चालन ऐन, २०७४ को दफा ४७ तथा सम्बन्धित कानुन बमोजिम देहायको व्यहोराको निवेदन पेश गर्दछु:

१. विवादको संक्षिप्त विवरण:
{incident_summary}। यस सम्बन्धमा मैले विपक्षीसँग आपसी समझदारीमा कुरा मिलाउन खोज्दा विपक्षीले नमानेको हुँदा यो विवाद उत्पन्न हुन गएको हो।

२. कानुनी व्यवस्था:
उक्त विवादका सम्बन्धमा नेपाल कानुन तथा {statutory_citations} अनुसार न्यायिक समितिबाटै छलफल र निरुपण हुनुपर्ने विषय हो।

३. मागदावी:
अतः विपक्षीलाई न्यायिक समितिमा झिकाई छलफल गराई कानुन बमोजिम दुवै पक्ष बीच निष्पक्ष मिलापत्र गराई पाऊँ, मिलापत्र हुन नसकेमा कानुन अनुसार आवश्यक निर्णय/कारबाही अगाडि बढाई पाऊँ भनी यो निवेदन पेश गरेको छु।

निवेदक:
दस्तखत: ______________________
मिति: {current_date}
"""

def generate_legal_draft(
    query: str,
    domain: str = "auto",
    draft_type: str = "auto",
    applicant_name: str = "[निवेदकको नाम]",
    respondent_name: str = "[विपक्षीको नाम]",
    incident_details: Optional[str] = None,
    citations: Optional[List[Dict[str, Any]]] = None
) -> Dict[str, Any]:
    """
    Generates a structured Nepalese legal petition or FIR draft.
    """
    citations = citations or []
    current_date = datetime.now().strftime("%Y/%m/%d")

    # Format citation statutory grounds
    citation_texts = []
    for c in citations:
        act = c.get("act_name", "नेपाल कानुन")
        sec = c.get("section_number", "")
        if sec:
            citation_texts.append(f"{act} को {sec}")
        else:
            citation_texts.append(act)

    if not citation_texts:
        if domain == "criminal":
            citation_texts.append("मुलुकी अपराध संहिता ऐन, २०७४")
        elif domain == "land":
            citation_texts.append("भूमिसम्बन्धी ऐन, २०२१ तथा स्थानीय सरकार सञ्चालन ऐन, २०७४")
        else:
            citation_texts.append("मुलुकी देवानी संहिता ऐन, २०७४")

    statutory_grounds_str = ", ".join(citation_texts)

    # Determine draft type
    chosen_type = draft_type
    if chosen_type == "auto":
        if domain == "criminal":
            chosen_type = "fir"
        else:
            chosen_type = "ward_petition"

    incident_summary = incident_details or query or "उल्लिखित घटना तथा विवादको विषय"

    if chosen_type == "fir":
        draft_text = DRAFT_FIR_TEMPLATE.format(
            applicant_name=applicant_name,
            respondent_name=respondent_name,
            incident_summary=incident_summary,
            statutory_citations=statutory_grounds_str,
            current_date=current_date
        )
        return {
            "draft_title": "प्रहरी जाहेरी दरखास्त (FIR Draft)",
            "draft_type": "fir",
            "target_authority": "सम्बन्धित जिल्ला प्रहरी कार्यालय / प्रहरी वृत्त",
            "statutory_grounds": citation_texts,
            "draft_text": draft_text.strip()
        }
    else:
        draft_text = DRAFT_WARD_PETITION_TEMPLATE.format(
            applicant_name=applicant_name,
            respondent_name=respondent_name,
            incident_summary=incident_summary,
            statutory_citations=statutory_grounds_str,
            current_date=current_date
        )
        return {
            "draft_title": "स्थानिय न्यायिक समिति / वडा निवेदन (Dispute Resolution Petition)",
            "draft_type": "ward_petition",
            "target_authority": "स्थानिय न्यायिक समिति (गाउँपालिका/नगरपालिका/वडा कार्यालय)",
            "statutory_grounds": citation_texts,
            "draft_text": draft_text.strip()
        }
