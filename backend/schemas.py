from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any

class Citation(BaseModel):
    domain: str
    act_name: str
    chapter: Optional[str] = "Unknown Chapter"
    section_number: Optional[str] = "Unknown Section"

class ProceduralGuide(BaseModel):
    limitation_period: Optional[str] = None
    competent_authority: Optional[str] = None
    required_documents: List[str] = []
    action_steps: List[str] = []

class ChatRequest(BaseModel):
    query: str = Field(..., description="The legal question in Nepali or English")
    domain: Optional[str] = Field("auto", description="Domain: 'criminal', 'family', 'land', or 'auto'")
    session_id: Optional[str] = Field(None, description="Optional conversation session ID")
    provider: Optional[str] = Field("auto", description="LLM provider: 'ollama', 'gemini', or 'auto'")

class ChatResponse(BaseModel):
    query_id: Optional[int] = None
    session_id: str
    query: str
    domain: str
    answer: str
    citations: List[Citation]
    procedural_guide: Optional[ProceduralGuide] = None
    warning_status: bool = False
    warning_message: Optional[str] = None
    relevance_score: Optional[float] = None
    post_similarity_score: Optional[float] = None
    latency_ms: int
    is_abstention: bool = False
    degeneration_flagged: bool = False
    allow_draft: bool = True
    requested_domain: Optional[str] = "auto"
    router_predicted_domain: Optional[str] = None
    router_confidence: Optional[float] = None
    domain_mismatch: bool = False
    suggested_domain: Optional[str] = None

class FeedbackRequest(BaseModel):
    query_id: int = Field(..., description="The query ID from ChatResponse")
    rating: int = Field(..., description="1 for thumbs up, -1 for thumbs down")
    comment: Optional[str] = Field(None, description="Optional user comment")

class FeedbackResponse(BaseModel):
    status: str
    message: str

class MessageHistoryItem(BaseModel):
    query_id: int
    query: str
    answer: str
    domain: str
    citations: List[Citation]
    created_at: str

class SessionHistoryResponse(BaseModel):
    session_id: str
    messages: List[MessageHistoryItem]

class DraftRequest(BaseModel):
    query: str = Field(..., description="The user query or context")
    domain: Optional[str] = Field("auto", description="Domain: criminal, family, land, auto")
    draft_type: Optional[str] = Field("auto", description="Draft type: 'fir' (जाहेरी), 'ward_petition' (न्यायिक समिति/वडा निवेदन), or 'auto'")
    applicant_name: Optional[str] = "[निवेदकको नाम, ठेगाना]"
    respondent_name: Optional[str] = "[विपक्षीको नाम, ठेगाना]"
    incident_details: Optional[str] = None
    citations: Optional[List[Citation]] = []

class DraftResponse(BaseModel):
    draft_title: str
    draft_type: str
    target_authority: str
    statutory_grounds: List[str]
    draft_text: str

class TranslateRequest(BaseModel):
    text: str = Field(..., description="Exact assistant answer text to translate")
    target_lang: str = Field(..., description="Target language: 'ne' (Nepali) or 'en' (English)")

class TranslateResponse(BaseModel):
    translated_text: str
    source_lang: str
    target_lang: str
    latency_ms: int
