# Phase 6 — Integration & Latency Profiling Report

### NyayaSathi: Domain-Based Legal Assistant in Context of Nepal

## 1. Automated Test Suite Results
- **Framework:** `pytest 9.1` with `pytest-asyncio` and `FastAPI TestClient`
- **Total Test Cases:** 20
- **Passed:** 20 (100% Pass Rate)
- **Failed:** 0

### Coverage Areas:
1. **Domain Router Heuristics:** Keyword extraction across Devanagari and English for Criminal, Family, and Land law.
2. **Dual Hallucination Guards:** Pre-LLM relevance threshold ($\ge 0.60$) and Post-LLM semantic similarity check ($< 0.50$).
3. **FastAPI Endpoints:** `/api/status`, `/api/health`, `/api/domains`, `/api/chat`, `/api/feedback`, and `/api/history/{id}`.
4. **Devanagari Normalization:** Unicode NFC verification and structural section boundary parsing.

## 2. Latency & Dual-Guard Performance Profiling

| Component | Mean Latency (ms) | Median Latency (ms) | Role in System |
|---|---|---|---|
| **Chroma Retrieval** | 727.3 ms | 512.5 ms | Multilingual E5 vector search across domain collection |
| **LLM Generation** | 4096.0 ms | 4104.4 ms | Local Ollama / Grounded statutory generation |
| **Guard ② (Post-LLM)** | 2927.0 ms | 2675.5 ms | Context-output re-embedding cosine check |
| **Total Pipeline** | **7750.4 ms** | **7310.0 ms** | **End-to-End response time** |

## 3. Engineering Insights & Guard Overhead Analysis
- Guard ② re-embedding check accounts for approximately **37.8%** of total response latency.
- Pre-LLM Guard ① successfully rejected out-of-domain non-legal queries with zero LLM computation waste, saving inference compute.
- All citations returned contained verified Act names, Chapters, and Section (दफा) numbers from the underlying corpus.
