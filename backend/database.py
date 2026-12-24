import sqlite3
import json
import os
from datetime import datetime
from typing import Optional, List, Dict, Any

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "nyayasathi.db")

def get_connection():
    """Returns a SQLite connection with dictionary row formatting."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Initializes the database schema if tables do not exist."""
    conn = get_connection()
    cursor = conn.cursor()
    
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS sessions (
        session_id TEXT PRIMARY KEY,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)
    
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS query_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL,
        query TEXT NOT NULL,
        domain TEXT NOT NULL,
        answer TEXT NOT NULL,
        citations_json TEXT NOT NULL,
        relevance_score REAL,
        post_similarity_score REAL,
        warning_status INTEGER DEFAULT 0,
        warning_message TEXT,
        latency_ms INTEGER,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (session_id) REFERENCES sessions (session_id)
    )
    """)
    
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS feedback (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        query_id INTEGER NOT NULL,
        rating INTEGER NOT NULL,
        comment TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (query_id) REFERENCES query_logs (id)
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS domain_override_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        query_id INTEGER,
        session_id TEXT NOT NULL,
        query TEXT NOT NULL,
        manual_domain TEXT NOT NULL,
        router_predicted_domain TEXT,
        router_confidence REAL,
        router_method TEXT,
        disagreed INTEGER NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (query_id) REFERENCES query_logs (id)
    )
    """)
    
    conn.commit()
    conn.close()

def log_query(
    session_id: str,
    query: str,
    domain: str,
    answer: str,
    citations: List[Dict[str, Any]],
    relevance_score: Optional[float],
    post_similarity_score: Optional[float],
    warning_status: bool,
    warning_message: Optional[str],
    latency_ms: int
) -> int:
    """Logs a query execution record and returns the query_id."""
    conn = get_connection()
    cursor = conn.cursor()
    
    # Ensure session exists
    cursor.execute("INSERT OR IGNORE INTO sessions (session_id) VALUES (?)", (session_id,))
    
    cursor.execute("""
    INSERT INTO query_logs (
        session_id, query, domain, answer, citations_json,
        relevance_score, post_similarity_score, warning_status, warning_message, latency_ms
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        session_id,
        query,
        domain,
        answer,
        json.dumps(citations, ensure_ascii=False),
        relevance_score,
        post_similarity_score,
        1 if warning_status else 0,
        warning_message,
        latency_ms
    ))
    
    query_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return query_id

def save_feedback(query_id: int, rating: int, comment: Optional[str] = None):
    """Saves user rating (+1 or -1) and optional comment for a query."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
    INSERT INTO feedback (query_id, rating, comment)
    VALUES (?, ?, ?)
    """, (query_id, rating, comment))
    conn.commit()
    conn.close()

def get_session_history(session_id: str) -> List[Dict[str, Any]]:
    """Retrieves all past queries and responses for a given session."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
    SELECT id, query, answer, domain, citations_json, created_at
    FROM query_logs
    WHERE session_id = ?
    ORDER BY created_at ASC
    """, (session_id,))
    
    rows = cursor.fetchall()
    history = []
    for r in rows:
        citations = json.loads(r["citations_json"]) if r["citations_json"] else []
        history.append({
            "query_id": r["id"],
            "query": r["query"],
            "answer": r["answer"],
            "domain": r["domain"],
            "citations": citations,
            "created_at": str(r["created_at"])
        })
    conn.close()
    return history

def log_domain_override(
    query_id: Optional[int],
    session_id: str,
    query: str,
    manual_domain: str,
    router_predicted_domain: Optional[str],
    router_confidence: Optional[float],
    router_method: Optional[str],
    disagreed: bool,
) -> int:
    """Logs every manual domain selection alongside the router's prediction."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("INSERT OR IGNORE INTO sessions (session_id) VALUES (?)", (session_id,))
    cursor.execute(
        """
        INSERT INTO domain_override_logs (
            query_id, session_id, query, manual_domain,
            router_predicted_domain, router_confidence, router_method, disagreed
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            query_id,
            session_id,
            query,
            manual_domain,
            router_predicted_domain,
            router_confidence,
            router_method,
            1 if disagreed else 0,
        ),
    )
    row_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return row_id

def get_stats() -> Dict[str, Any]:
    """Returns database summary statistics for admin/health checks."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM query_logs")
    total_queries = cursor.fetchone()[0]
    
    cursor.execute("SELECT COUNT(*) FROM feedback WHERE rating = 1")
    positive_feedback = cursor.fetchone()[0]
    
    cursor.execute("SELECT COUNT(*) FROM feedback WHERE rating = -1")
    negative_feedback = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM domain_override_logs")
    manual_overrides = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM domain_override_logs WHERE disagreed = 1")
    manual_disagreements = cursor.fetchone()[0]
    
    conn.close()
    return {
        "total_queries": total_queries,
        "positive_feedback": positive_feedback,
        "negative_feedback": negative_feedback,
        "manual_overrides": manual_overrides,
        "manual_disagreements": manual_disagreements,
        "manual_disagreement_rate": round(manual_disagreements / manual_overrides, 4) if manual_overrides else 0.0,
    }

# Initialize on import
init_db()
