import os
import sys
import uuid
from typing import List, Dict, Any
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
load_dotenv()

from backend.schemas import (
    ChatRequest, ChatResponse,
    FeedbackRequest, FeedbackResponse,
    SessionHistoryResponse, MessageHistoryItem, Citation,
    DraftRequest, DraftResponse, ProceduralGuide,
    TranslateRequest, TranslateResponse
)
from backend.database import log_query, log_domain_override, save_feedback, get_session_history, get_stats
from backend.rag_service import query_rag_pipeline, get_chroma_collection, translate_answer_text
from backend.draft_generator import generate_legal_draft

app = FastAPI(
    title="NyayaSathi Legal Assistant API",
    description="Domain-Based Legal Assistant in the Context of Nepal (TU IOE BCT FYP)",
    version="1.0.0"
)

# Enable CORS for Frontend development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from backend.database import init_db

DIST_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend", "dist")
if os.path.exists(DIST_DIR):
    assets_dir = os.path.join(DIST_DIR, "assets")
    if os.path.exists(assets_dir):
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

@app.on_event("startup")
def on_startup():
    init_db()
    # Safely warm up embedding model on startup
    from backend.rag_service import get_cached_embeddings
    get_cached_embeddings()

@app.get("/")
def read_root():
    index_file = os.path.join(DIST_DIR, "index.html")
    if os.path.exists(index_file):
        return FileResponse(
            index_file,
            headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
        )
    return {
        "project": "NyayaSathi",
        "description": "Bilingual Nepalese Legal Assistant RAG API",
        "status": "online",
        "version": "1.0.0",
        "docs_url": "/docs"
    }

@app.get("/favicon.svg")
def get_favicon():
    f = os.path.join(DIST_DIR, "favicon.svg")
    if os.path.exists(f):
        return FileResponse(f)
    raise HTTPException(status_code=404, detail="Favicon not found")

@app.get("/icons.svg")
def get_icons():
    f = os.path.join(DIST_DIR, "icons.svg")
    if os.path.exists(f):
        return FileResponse(f)
    raise HTTPException(status_code=404, detail="Icons not found")

@app.get("/api/status")
def api_status():
    return {
        "project": "NyayaSathi",
        "description": "Bilingual Nepalese Legal Assistant RAG API",
        "status": "online",
        "version": "1.0.0",
        "docs_url": "/docs"
    }

@app.get("/api/health")
def health_check():
    """Checks the health of ChromaDB collections and DB statistics."""
    stats = get_stats()
    collection_status = {}
    for d in ["criminal", "family", "land"]:
        try:
            col = get_chroma_collection(d)
            collection_status[d] = col._collection.count()
        except Exception as e:
            collection_status[d] = f"error: {str(e)}"
            
    return {
        "status": "healthy",
        "chroma_collections": collection_status,
        "database_stats": stats
    }

@app.get("/api/domains")
def get_supported_domains():
    """Returns available domains and their descriptions."""
    return [
        {
            "id": "auto",
            "name_en": "Auto Detect",
            "name_np": "स्वतः पहिचान",
            "description": "Automatically routes your question to the relevant legal domain."
        },
        {
            "id": "criminal",
            "name_en": "Criminal Law",
            "name_np": "फौजदारी कानुन",
            "description": "Offenses, theft, fraud, violence, punishments, police procedures, and evidence."
        },
        {
            "id": "family",
            "name_en": "Family & Civil Law",
            "name_np": "पारिवारिक तथा देवानी कानुन",
            "description": "Marriage, divorce, child custody, domestic violence, and property partition."
        },
        {
            "id": "land",
            "name_en": "Land Law",
            "name_np": "भूमिसम्बन्धी कानुन",
            "description": "Land registration, land revenue, Mohiyani, land acquisition, and boundary rights."
        }
    ]

@app.post("/api/chat", response_model=ChatResponse)
def chat_endpoint(request: ChatRequest):
    """
    Main RAG query endpoint.
    - Routes domain
    - Searches vector store
    - Enforces Dual Hallucination Guard
    - Generates grounded answer
    - Packages guaranteed citations
    - Logs session to SQLite
    """
    if not request.query.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Query string cannot be empty."
        )
        
    session_id = request.session_id or str(uuid.uuid4())
    
    # Run the core RAG pipeline
    result = query_rag_pipeline(
        query=request.query,
        requested_domain=request.domain,
        provider=request.provider
    )
    
    # Log query to database for evaluation & history
    query_id = log_query(
        session_id=session_id,
        query=result["query"],
        domain=result["domain"],
        answer=result["answer"],
        citations=result["citations"],
        relevance_score=result["relevance_score"],
        post_similarity_score=result["post_similarity_score"],
        warning_status=result["warning_status"],
        warning_message=result["warning_message"],
        latency_ms=result["latency_ms"]
    )
    
    # Log manual-domain override against router prediction for disagreement tracking
    req_dom = (request.domain or "auto").lower()
    if req_dom in {"criminal", "family", "land"}:
        router_pred = result.get("router_predicted_domain")
        log_domain_override(
            query_id=query_id,
            session_id=session_id,
            query=result["query"],
            manual_domain=req_dom,
            router_predicted_domain=router_pred,
            router_confidence=result.get("router_confidence"),
            router_method=result.get("router_method"),
            disagreed=bool(router_pred and router_pred != req_dom),
        )
    
    citations_models = [Citation(**c) for c in result["citations"]]
    guide_model = ProceduralGuide(**result["procedural_guide"]) if result.get("procedural_guide") else None
    
    return ChatResponse(
        query_id=query_id,
        session_id=session_id,
        query=result["query"],
        domain=result["domain"],
        answer=result["answer"],
        citations=citations_models,
        procedural_guide=guide_model,
        warning_status=result["warning_status"],
        warning_message=result["warning_message"],
        relevance_score=result["relevance_score"],
        post_similarity_score=result["post_similarity_score"],
        latency_ms=result["latency_ms"],
        is_abstention=bool(result.get("is_abstention", False)),
        degeneration_flagged=bool(result.get("degeneration_flagged", False)),
        allow_draft=bool(result.get("allow_draft", not result.get("is_abstention", False))),
        requested_domain=req_dom,
        router_predicted_domain=result.get("router_predicted_domain"),
        router_confidence=result.get("router_confidence"),
        domain_mismatch=bool(result.get("domain_mismatch", False)),
        suggested_domain=result.get("suggested_domain"),
    )

@app.post("/api/translate", response_model=TranslateResponse)
def translate_endpoint(request: TranslateRequest):
    """Translates an existing assistant answer between English and Nepali locally without re-running RAG."""
    if not request.text.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Text to translate cannot be empty."
        )
    if request.target_lang.strip().lower() not in {"en", "ne"}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="target_lang must be 'en' or 'ne'."
        )
    try:
        result = translate_answer_text(request.text, request.target_lang)
        return TranslateResponse(**result)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Translation failed: {str(e)}"
        )

@app.post("/api/generate_draft", response_model=DraftResponse)
def create_draft(request: DraftRequest):
    """
    Generates structured Nepalese legal petition or FIR draft based on statutory grounds.
    """
    citations_data = [c.dict() for c in request.citations] if request.citations else []
    draft = generate_legal_draft(
        query=request.query,
        domain=request.domain or "auto",
        draft_type=request.draft_type or "auto",
        applicant_name=request.applicant_name or "[निवेदकको नाम]",
        respondent_name=request.respondent_name or "[विपक्षीको नाम]",
        incident_details=request.incident_details,
        citations=citations_data
    )
    return DraftResponse(**draft)

@app.post("/api/feedback", response_model=FeedbackResponse)
def submit_feedback(feedback: FeedbackRequest):
    """
    Submits evaluation feedback (👍 = 1, 👎 = -1) with optional comment.
    Used for Phase 7 benchmark metrics (Citation Accuracy & Legal Validity).
    """
    if feedback.rating not in [1, -1]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Rating must be 1 (positive) or -1 (negative)."
        )
        
    try:
        save_feedback(
            query_id=feedback.query_id,
            rating=feedback.rating,
            comment=feedback.comment
        )
        return FeedbackResponse(
            status="success",
            message="Feedback recorded successfully. Thank you!"
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to record feedback: {str(e)}"
        )

@app.get("/api/history/{session_id}", response_model=SessionHistoryResponse)
def get_history(session_id: str):
    """Retrieves all past exchanges for a given session."""
    raw_history = get_session_history(session_id)
    formatted_messages = []
    for item in raw_history:
        formatted_messages.append(MessageHistoryItem(
            query_id=item["query_id"],
            query=item["query"],
            answer=item["answer"],
            domain=item["domain"],
            citations=[Citation(**c) for c in item["citations"]],
            created_at=item["created_at"]
        ))
    return SessionHistoryResponse(session_id=session_id, messages=formatted_messages)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.app:app", host="0.0.0.0", port=8000, reload=True)
