from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any

class Citation(BaseModel):
    domain: str
    act_name: str
    chapter: Optional[str] = "Unknown Chapter"
    section_number: Optional[str] = "Unknown Section"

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
    warning_status: bool = False
    warning_message: Optional[str] = None
    relevance_score: Optional[float] = None
    post_similarity_score: Optional[float] = None
    latency_ms: int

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
