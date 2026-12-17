# NyayaSathi — Complete Project Journey (Start to Present)

**Project Title:** Domain-Based Legal Assistant in Context of Nepal (TU IOE BCT Final Year Project)  
**Team Members:** Akash Pandey (`SEC079BCT005`) · Arati Paudel (`SEC079BCT008`) · Mohit Bhatta (`SEC079BCT020`) · Shristi Shahi (`SEC079BCT030`)  
**Repository Workspace:** `nyayasathi` · **Document Scope:** Complete, verified record from **Phase 0 (Ideation)** through **Live Local GPU + Gemini Evaluation, 30-Answer Faithfulness Audits, and Current Deployment State** (Last updated: December 17, 2026)

---

> **Who This Guide Is For:** Whether you are a legal reviewer, project examiner, new teammate, or developer opening this repository for the first time, this document explains **what NyayaSathi does, why each technical choice was made, every experiment and bottleneck encountered, and every verified metric achieved** — written so anyone can understand both the plain-English story and the exact implementation details.

---

## Quick Navigation

1. [What Is NyayaSathi? (Plain-Language Overview)](#1-what-is-nyayasathi-plain-language-overview)
2. [Chronological Project Timeline (Start to Now)](#2-chronological-project-timeline-start-to-now)
3. [Phase 0 & Phase 1 — Problem Formulation, Scope & Hardware Evolution](#3-phase-0--phase-1--problem-formulation-scope--hardware-evolution)
4. [Phase 2 — Nepalese Legal Corpus, Preeti-to-Unicode Cleaning & Structure-Aware Chunking](#4-phase-2--nepalese-legal-corpus-preeti-to-unicode-cleaning--structure-aware-chunking)
5. [Phase 3 — Hybrid Retrieval Architecture (Dense E5 + BM25 + RRF), Multi-Domain Federation & Dual Guards](#5-phase-3--hybrid-retrieval-architecture-dense-e5--bm25--rrf-multi-domain-federation--dual-guards)
6. [Phase 4 — FastAPI Backend, SQLite Logging, Procedural Guides & Legal Drafts](#6-phase-4--fastapi-backend-sqlite-logging-procedural-guides--legal-drafts)
7. [Phase 5 — Bilingual React Frontend & UX Engineering](#7-phase-5--bilingual-react-frontend--ux-engineering)
8. [Phase 6 — Integration Testing (`pytest`), Mock Bug Fix & Guard Latency Optimization](#8-phase-6--integration-testing-pytest-mock-bug-fix--guard-latency-optimization)
9. [Phase 7 — Initial 22-Query Evaluation & Metric Reconciliation](#9-phase-7--initial-22-query-evaluation--metric-reconciliation)
10. [Phase 8 (LLM Phase) — Ollama Deployment on RTX 4050 (`qwen2.5:3b`) & Retrieval Tuning (`k=2` → `k=5`)](#10-phase-8-llm-phase--ollama-deployment-on-rtx-4050-qwen253b--retrieval-tuning-k2--k5)
11. [Phase 9 (Scientific Validation) — Dev/Test Splits, Hard Negatives, 4-Way Ablation & Held-Out Gemini vs. Qwen Audits](#11-phase-9-scientific-validation--devtest-splits-hard-negatives-4-way-ablation--held-out-gemini-vs-qwen-audits)
12. [Canonical Metric Glossary & Number Reconciliation](#12-canonical-metric-glossary--number-reconciliation)
13. [Current Checklist Status, Known Limitations & What Remains](#13-current-checklist-status-known-limitations--what-remains)
14. [Practical Quickstart & Verification Runbook](#14-practical-quickstart--verification-runbook)

---

## 1. What Is NyayaSathi? (Plain-Language Overview)

Everyday citizens in Nepal often face practical legal questions — *Can a landlord lock out an absent tenant? What is the punishment for selling expired medicine? Who gets child custody after divorce? What happens if someone grabs community grazing land?* — but official Nepal Law Commission statutes are published in formal Devanagari legal prose inside long PDF documents, frequently encoded in legacy fonts like Preeti.

Asking a normal AI chatbot directly about Nepalese law has three dangerous failure modes:
1. **Fake Citations:** General LLMs invent non-existent section numbers (*दफा*) or confuse Indian and Nepalese law.
2. **Confident Guessing Out of Scope:** Ask about taxes or labour law (or ask a non-legal question), and a normal chatbot still sounds confident.
3. **Silent Polarity Flips:** A small AI model can flip `"पाउने छैन"` (*cannot*) into `"पाउँछ"` (*can*), reversing the legal advice.

**NyayaSathi solves this using Grounded Bilingual Retrieval-Augmented Generation (RAG):**
- **Searches Real Nepalese Statutes First:** Converts Nepali and English questions into meaning vectors (`intfloat/multilingual-e5-large`) *and* keyword queries (`Okapi BM25`) across verified sections of Nepalese Acts stored locally in `ChromaDB`.
- **Refuses Weak Matches (`Guard ①`):** If no retrieved statutory chunk scores at least `0.60` cosine similarity, the backend halts in milliseconds without asking any LLM to guess.
- **Forbids the LLM from Inventing Citations:** The system prompt explicitly instructs the LLM *not* to write Act or Section numbers in free prose. Instead, the backend extracts guaranteed `(Act, Chapter, Section)` cards straight from ChromaDB chunk metadata.
- **Checks Output Grounding (`Guard ②`) + Actionable Help:** Compares the generated answer against the stored statutory embedding (`< 0.50` triggers a drift warning), extracts filing deadlines (*हदम्याद*), responsible offices, and generates fill-in-the-blank Nepali Police FIR (*जाहेरी*) or Ward Judicial Committee (*निवेदन*) drafts.

### End-to-End Runtime Flow

```mermaid
flowchart TD
    U["User Query (Nepali or English / Text or Voice)"] --> RT["Bilingual Domain Router (domain_router.py)"]
    RT -->|"Single or Multi-Domain"| RET["Hybrid Search: Chroma E5 Dense + Okapi BM25"]
    RET --> RRF["Reciprocal Rank Fusion (rrf_k=60, top_k=5)"]
    RRF --> G1{"Pre-LLM Guard (1): max cosine >= 0.60?"}
    G1 -->|"No (< 0.60)"| REJ["Reject Safely (0 LLM Compute)"]
    G1 -->|"Yes (>= 0.60)"| GEN["LLM Hierarchy: Ollama qwen2.5:3b -> Gemini 3.5 Flash-Lite -> Extractive Fallback"]
    GEN --> G2{"Post-LLM Guard (2): cosine(Answer, Context) < 0.50?"}
    G2 -->|"Yes (< 0.50)"| WARN["Attach Semantic Drift Warning"]
    G2 -->|"No (>= 0.50)"| PACK["Package Answer + Metadata Citations + Procedural Guide + Draft Link"]
    WARN --> PACK
    PACK --> DB["Log Telemetry & Citations to SQLite (nyayasathi.db)"]
```

---

## 2. Chronological Project Timeline (Start to Now)

> **Important Note on Documentation Evolution:** Earlier project reports used snapshots from different milestones (August 2026 raw ingestion vs. October 2026 CPU-only Phase 7 vs. December 2026 GPU + Scientific Validation). Wherever an earlier plan or number changed (for example, `PostgreSQL` → `SQLite`, raw `2,423` chunks → cleaned `2,282` JSON / `2,327` Chroma vectors, `llama3.1` → `qwen2.5:3b` on RTX 4050, or deprecated `gemini-2.5-flash` → `gemini-3.5-flash-lite`), this guide shows **both** the history and the exact current state verified on disk.

| Phase | Milestone | Key Engineering Work | Primary Deliverable / Measured Result |
|---:|---|---|---|
| **0** | **Ideation & FYP Proposal** | Topic selection & TU IOE BCT IV/I 5-chapter proposal | Approved FYP proposal (`NyayaSathi_Project_Phases.md`) |
| **1** | **Setup & Stack Finalization** | Repo setup, `multilingual-e5-large`, ChromaDB, FastAPI, React, `.venv` CUDA setup | `torch-2.14.1+cu130` (`CUDA: True` on RTX 4050), [`requirements.txt`](requirements.txt) |
| **2** | **Corpus Extraction & Cleaning** | PyMuPDF PDF extraction, Preeti/OCR normalization, Regex Chapter/Section chunking (`500` tok / `50` overlap) | [`data/`](data/), [`output/*_chunks.json`](output/criminal_chunks.json) (`2,282` cleaned JSON chunks across 3 domains) |
| **3** | **Vector DB & Dual-Guard RAG** | Ingest `E5` `"passage: "` vectors into 3 domain Chroma collections; build Guard ① (`0.60`) & Guard ② (`0.50`) | [`ingest_db.py`](ingest_db.py), `chroma_db_data/` (`2,327` indexed vectors) |
| **4** | **FastAPI Backend & SQLite DB** | Build `/api/chat`, `/api/generate_draft`, `/api/feedback`, `/api/history/{id}`, `/api/health`, domain router | [`backend/app.py`](backend/app.py), [`nyayasathi.db`](nyayasathi.db) |
| **5** | **Bilingual React UI (`Vite`)** | Nepali/English switcher, Noto Sans Devanagari UI, citation cards, drift badges, `ne-NP` voice input | [`frontend/src/App.jsx`](frontend/src/App.jsx), [`frontend/dist/`](frontend/dist/index.html) |
| **6** | **Testing & Guard Optimization** | 20 `pytest` unit/API tests, Guard ② reuse of stored Chroma embeddings (cutting >1s CPU overhead) | [`tests/`](tests/), [`Phase6_Integration_Testing_Report.md`](Phase6_Integration_Testing_Report.md) |
| **7** | **Initial 22-Query Baseline** | 18 in-domain + 4 control queries on Ryzen 5 CPU (`k=2`); soft ROC curve (`AUC = 0.9791`) | `50.0%` strict citation, `94.4%` routing, `8,196.7 ms` CPU latency |
| **8a** | **Phase 8 Feature Hardening** | Pure-Python Okapi BM25 + RRF (`k=60`), cross-domain query federation, procedural guides, FIR/Ward drafts | [`backend/bm25_retriever.py`](backend/bm25_retriever.py), [`backend/draft_generator.py`](backend/draft_generator.py) |
| **8b** | **Local GPU Ollama + Tuning** | Installed Ollama `0.40.22` (`qwen2.5:3b` `100% GPU`), fixed `pytest` mock (`20/20`), expanded router + `top_k=5` | **`100%` routing, `63.89%` citation (90Q), `6166.0 ms` mean, `0` timeouts** |
| **9** | **Held-Out Splits, Ablation & Gemini Audit** | `dev` (`58`) / `test` (`56`) + `24` hard legal negatives, 4-way ablation (`Recall@k`/`MRR`), live Gemini (`3.5-flash-lite`) vs Qwen vs Extractive, 30-answer manual claim/number audits | **Gemini `93.3%` faithful (`0` inversions, `2.23s`) vs. Qwen `16.7%` faithful (`5` inversions, `5.59s`)** |

---

## 3. Phase 0 & Phase 1 — Problem Formulation, Scope & Hardware Evolution

### 3.1 Domain Scope & Architecture Decisions
NyayaSathi targets **three core citizen-facing Nepalese legal domains**, leaving uncovered fields (tax, labour, company, constitutional, immigration, criminal procedure) intentionally outside the corpus:
- **Criminal Law (`criminal`):** Crimes, punishments, forgery, fraud, burden of proof, dying declarations, cyber/harassment offenses.
- **Family & Civil Law (`family`):** Marriage, divorce, alimony, child custody, adoption, domestic violence, child protection.
- **Land Law (`land`):** Tenancy (*मोहियानी हक*), rent caps (*कूत*), land tax (*मालपोत*) arrears/remission, eviction, land acquisition, public paths/grazing rights.

**Planned vs. Final Production Stack:**
During Phase 1 ideation (`NyayaSathi_Project_Phases.md`), PostgreSQL, Docker, LLaMA 3.1 8B, and Gemini 2.5 Flash were listed as initial targets. During implementation, the team adapted each piece to practical deployment and verified API/VRAM realities:
- **Relational Store:** Lightweight zero-setup **SQLite (`nyayasathi.db`)** replaced PostgreSQL for portable local/academic execution.
- **Local LLM:** After benchmarking on the RTX 4050 (`6141 MiB` VRAM), **`qwen2.5:3b`** (`1.9 GB`, `100% GPU`) replaced `llama3.1` (`4.9 GB`, which spills to CPU/RAM when sharing VRAM with `E5-Large`).
- **Cloud LLM:** Google deprecated `gemini-2.5-flash` for newly issued API keys (`404 NOT_FOUND`), so [`backend/rag_service.py`](backend/rag_service.py) prioritizes **`gemini-3.5-flash-lite`** with `gemini-3.5-flash`, `gemini-3.8-flash`, and `gemini-2.5-flash` fallback.
- **Zero-Inversion Baseline:** When no LLM is available (or as a strict safety fallback), `extractive_grounding` serves cleaned verbatim statutory passages directly from the retrieved chunks.

### 3.2 Hardware Migration (CPU Laptop → RTX 4050 GPU Workstation)
Moving from the earlier CPU-only laptop to the current GPU workstation transformed PyTorch execution and enabled simultaneous GPU hosting of both the embedding model and the local LLM.

| Resource / Component | Earlier Baseline ([`reportrelated.md`](reportrelated.md)) | Current Workstation ([`LLM_Phase.md`](LLM_Phase.md)) | Operational Impact |
|---|---|---|---|
| **CPU / GPU** | AMD Ryzen 5 5500U (CPU-only) | **NVIDIA GeForce RTX 4050 Laptop GPU (`6141 MiB`)** | CUDA `13.0`, Driver `581.57` |
| **PyTorch Build** | CPU (`torch.cuda.is_available() == False`) | **`torch-2.14.1+cu130` (`CUDA == True`)** | Python `3.11.9` in `.venv` |
| **System RAM / Disk Free** | `8.0 GB` (`7.35 GB` usable) | **`15.31 GB` usable RAM / `22.6 GB` free (`C:`)** | Eliminated CPU/RAM swap |
| **`multilingual-e5-large`** | Loaded in System RAM (`~2.9s` re-embed in Guard ②) | **`2229 MiB` VRAM (`36.3%`)** (cached CUDA, FP32) | Retrieval + E5 scoring < 150ms |
| **Local Ollama Engine** | `llama3.1:latest` on host CPU/RAM | **`Ollama 0.40.22` · `qwen2.5:3b` (`2215 MiB` VRAM, `100% GPU`)** | Co-resident (`4444 / 6141 MiB` active) |

---

## 4. Phase 2 — Nepalese Legal Corpus, Preeti-to-Unicode Cleaning & Structure-Aware Chunking

### 4.1 Raw PDF Extraction (`extract_pdf_text.py`)
The `pdf_files/` directory contains **9 statutory PDFs** sourced from official Nepal Law Commission texts. [`extract_pdf_text.py`](extract_pdf_text.py) uses PyMuPDF (`fitz`) to extract text from the **8 Nepali statutory PDFs**, explicitly skipping [`civil_code_1st_amendment_en.pdf`](pdf_files/civil_code_1st_amendment_en.pdf) (`SKIP` list) so the indexed corpus remains authoritative Nepalese statutory text across all 8 Acts.

### 4.2 Why Legal Cleaning Was Needed (`clean_txt.py` & `backend/nepali_text_cleaner.py`)
Extracted `.txt` files suffered from three major artifacts common in Nepalese government PDFs:
1. **Legacy Preeti/TTF Font Artifacts:** Older PDF text layers store ASCII characters representing Preeti glyphs (e.g., `sfg'g` instead of `कानुन`, `!@#$%` instead of `१२३४५`), plus OCR misreads like `उपर्दफा` for `उपदफा`, `मिमत` for `मिति`, and `प्र र` for `प्रहरी`. [`clean_txt.py`](clean_txt.py) applies `npttf2utf` (`FontMapper`) + digit/character tables + **Unicode NFC normalization**, while [`backend/nepali_text_cleaner.py`](backend/nepali_text_cleaner.py) runs **compiled multi-word and domain-specific regex rules** at runtime across retrieved chunks and procedural extraction.
2. **Headers, Footers & Amendment Noise:** Multiline/case-insensitive regexes strip recurring `www.lawcommission.gov.np` URLs, bare page numbers (`[0-9०-९]{1,4}`), and standalone amendment/repeal footnotes (`द्वारा थप`, `संशोधित`, `खारेज गरिएको`) that would otherwise pollute semantic embeddings.
3. **Private-Use Symbol Stripping:** Decorative PDF bullet symbols (`\uf020`–`\uf0ff`, geometric arrows/boxes) are stripped from line starts.

### 4.3 Structure-Aware Chunking (`segment_legal_text.py` & `chunk_legal_corpus.py`)
Standard character splitters cut mid-sentence or merge the penalty of one offense onto the definition of another. Instead, NyayaSathi parses Nepalese statutory hierarchy directly:
- **Boundary Markers:** [`chunk_legal_corpus.py`](chunk_legal_corpus.py) splits on **Chapters (`पर[रि]च्छेद`)** and **Sections (`दफा [०-९0-9]+[क-ह]?`)** after `unicodedata.normalize('NFC', text)`.
- **Exact E5 Token Budget:** Because `intfloat/multilingual-e5-large` silently truncates inputs beyond 512 tokens, [`chunk_legal_corpus.py`](chunk_legal_corpus.py) measures exact token counts using the `multilingual-e5-large` tokenizer (`exact_tokens`). Sections exceeding **`max_tokens = 500`** are sub-chunked on sentence boundaries (`।`, `.`, `?`) with **`overlap = 50`** tokens so exceptions (*तर...*) remain connected to their parent rule.
- **Metadata State Machine:** Each chunk carries `{domain, act_name, chapter, section_number}` metadata, enabling **strict programmatic citations**.

### 4.4 Verified Corpus Inventory (Disk Check vs. Historical Raw Count)
During verification on disk, an important discrepancy was discovered and documented: early August 2026 notes cited `2,423` initial chunks (`538` Criminal, `1,289` Family, `596` Land), after which corpus cleanup scripts in `scratch/` deduplicated and fixed noisy entries inside [`output/*_chunks.json`](output/criminal_chunks.json). Today's verified on-disk counts are:

| Domain | Statutory Act Name | Cleaned JSON Chunks (`output/*_chunks.json`) | ChromaDB Collection Vectors (`chroma_db_data/`) | Notes |
|---|---|---:|---:|---|
| **Criminal** (`criminal`) | *मुलुकी अपराध संहिता ऐन, २०७४* (Criminal Code 2074) | `341` | — | Penal offenses & penalties |
| **Criminal** (`criminal`) | *प्रमाण ऐन, २०३१* (Evidence Act 2031) | `161` | — | Burden of proof, dying declarations |
| **Criminal Subtotal** | `nyayasathi_criminal` | **`502`** | **`502`** | Exact 1:1 parity (`JSON == Chroma`) |
| **Family/Civil** (`family`) | *मुलुकी देवानी संहिता ऐन, २०७४* (Civil Code 2074) | `755` | — | Marriage, divorce, alimony, custody, tenancy/rent |
| **Family/Civil** (`family`) | *बालबालिका सम्बन्धी ऐन, २०७५* (Children's Act 2075) | `411` | — | Juvenile age rules, child violence ban |
| **Family/Civil** (`family`) | *घरेलु हिंसा (कसूर र सजाय) ऐन, २०६६* (Domestic Violence Act 2066) | `78` | — | Reporting, mediation, penalties |
| **Family Subtotal** | `nyayasathi_family` | **`1,244`** | **`1,289`** | Chroma retains `45` pre-cleanup entries (`family_chunks.json.bak` preserved) |
| **Land** (`land`) | *भूमिसम्बन्धी ऐन, २०२१* (Land Act 2021) | `282` | — | Tenancy (*मोही*), rent caps, eviction |
| **Land** (`land`) | *मालपोत ऐन, २०३४* (Land Revenue Act 2034) | `119` | — | Land tax arrears, freeze, appeals |
| **Land** (`land`) | *जग्गा प्राप्ति ऐन, २०३४* (Land Acquisition Act 2034) | `90` | — | Public acquisition & compensation |
| **Land** (`land`) | *मुलुकी देवानी संहिता ऐन, २०७४* (Civil Code Property/Easements) | `45` | — | Usufruct, public paths, property enjoyment |
| **Land Subtotal** | `nyayasathi_land` | **`536`** | **`536`** | Exact 1:1 parity (`JSON == Chroma`) |
| **Total Corpus** | **8 Statutory PDFs / 3 Domain Collections** | **`2,282`** | **`2,327`** | Reconciled vs. initial `2,423` raw count |

*(Notice: A few PDF chunks in Family and Land—such as `दफा ६६(२)(घ)` of Children's Act and `दफा ३६` of Land Act—still carry broken Preeti-OCR characters inside the indexed text, which later explains `7` unreachable gold sections analyzed in Section 10.3.)*

---

## 5. Phase 3 — Hybrid Retrieval Architecture (Dense E5 + BM25 + RRF), Multi-Domain Federation & Dual Guards

### 5.1 Bilingual Embedding Model & Prefix Wrapper (`embedding.py`)
To handle both **Devanagari Nepali** and **English** queries against **Nepali statutory text**, NyayaSathi uses `intfloat/multilingual-e5-large` (`1024`-dimensional normalized cosine space, offline cached via `'local_files_only': True`). Because E5 is asymmetric, [`E5HuggingFaceEmbeddings`](embedding.py#L4-L15) automatically prepends:
- `"passage: "` when indexing legal chunks in ChromaDB
- `"query: "` when embedding incoming user questions

### 5.2 Bilingual & Multi-Domain Router (`backend/domain_router.py`)
Routing queries to the right domain(s) prevents cross-domain false hits while handling cross-cutting disputes (e.g., forged land documents = `Criminal + Land`; domestic assault = `Family + Criminal`):
1. **Keyword Heuristic Bank (`DOMAIN_KEYWORDS`):** Bilingual keyword lists across `criminal`, `family`, and `land`. Under [`classify_federated_keywords`](backend/domain_router.py#L72-L95), if two domains both score at least `1` hit and the leading domain has `<= 4` hits, both collections are queried together (*Multi-Domain Query Federation*).
2. **Semantic Centroid Fallback (`classify_federated_embeddings`):** If no keywords match, the query vector is compared against Nepalese domain description vectors (`DOMAIN_DESCRIPTIONS`); if the top-2 scores are within `<= 0.05` and the second scores `>= 0.60`, both domains are federated.

### 5.3 Hybrid Retrieval (Dense Chroma + Pure-Python Okapi BM25 + RRF)
Dense embeddings capture meaning across languages (e.g., *"selling expired medicine"* → `म्याद नाघेको औषधि`), but sometimes miss exact statutory numbers (`दफा २३६`) or rare legal words. [`backend/bm25_retriever.py`](backend/bm25_retriever.py) adds a **zero-dependency pure-Python Okapi BM25** engine (`k1 = 1.5`, `b = 0.75`, tokenizer regex `[\u0900-\u097F\w]+`) over `{act_name} {section_number} {text}`.

For each active domain $d$, [`query_rag_pipeline`](backend/rag_service.py#L269-L508) fetches `max(per_domain_k * 2, 4)` dense results from ChromaDB and `max(per_domain_k * 2, 4)` BM25 hits from `output/{d}_chunks.json`, then fuses both rankings with **Reciprocal Rank Fusion (`rrf_k = 60`)**:

$$\text{Score}_{\text{RRF}}(c) = \sum_{r \in \{\text{Dense}, \text{BM25}\}} \frac{1}{60 + \text{rank}_r(c)}$$

When federating 2 domains at `top_k = 5`, each domain keeps `per_domain_k = ceil(5 / 2) = 3` fused passages.

### 5.4 Dual Hallucination Guards (`PRE_LLM_GUARD_THRESHOLD = 0.6`, `POST_LLM_GUARD_THRESHOLD = 0.5`)
- **Pre-LLM Guard ① ($\tau_1 = 0.60$):** Measures top dense cosine similarity $S_{\text{pre}} = 1.0 - \text{best\_distance}$ (or top BM25 chunk E5 cosine in `bm25_only` mode). If $S_{\text{pre}} < 0.60$, execution stops immediately and returns an out-of-scope bilingual apology (`citations = []`), spending **zero LLM compute**.
- **Post-LLM Guard ② ($\tau_2 = 0.50$):** Reuses the precomputed `best_stored_embedding` from ChromaDB (`doc_texts[0]`), embeds only the generated `answer`, and checks $S_{\text{post}} = \cos(E(\text{answer}), E(\text{best\_context}))$. Values $< 0.50$ set `warning_status = True`. *(Important scientific finding in Section 11.6: cosine similarity checks **topical closeness**, not **logical negation or numerical truth** — an inversion error still scores ~`0.78–0.86`!)*

---

## 6. Phase 4 — FastAPI Backend, SQLite Logging, Procedural Guides & Legal Drafts

### 6.1 API Service Layer ([`backend/app.py`](backend/app.py) & [`backend/schemas.py`](backend/schemas.py))
FastAPI serves both the JSON API and the compiled React SPA (`frontend/dist/`) on a single port (`8000`) with CORS enabled and E5 pre-warmed in `@app.on_event("startup")`.

| Endpoint | Method | Purpose | Core Input / Output Contract |
|---|---|---|---|
| `/` | `GET` | Serves React production SPA (`frontend/dist/index.html`) or status JSON | HTML SPA / Status JSON |
| `/api/status` | `GET` | Fast API heartbeat | Project metadata & online status |
| `/api/health` | `GET` | Diagnostics checking Chroma collection counts & SQLite row totals | `chroma_collections`, `database_stats` |
| `/api/domains` | `GET` | Bilingual catalog (`auto`, `criminal`, `family`, `land`) | List of domain objects (NE + EN) |
| `/api/chat` | `POST` | Runs router -> hybrid RRF -> Guard ① -> LLM -> Guard ② -> citation packaging -> SQLite log | `ChatRequest` → `ChatResponse` |
| `/api/generate_draft` | `POST` | Generates editable Nepali FIR (*जाहेरी*) or Ward Petition (*निवेदन*) populated with facts & citations | `DraftRequest` → `DraftResponse` |
| `/api/feedback` | `POST` | Records 👍 (`+1`) / 👎 (`-1`) ratings + qualitative notes linked to `query_logs.id` | `FeedbackRequest` → `FeedbackResponse` |
| `/api/history/{session_id}` | `GET` | Hydrates chronological messages and saved citations for a chat session | `SessionHistoryResponse` |

### 6.2 Relational SQLite Audit Store ([`backend/database.py`](backend/database.py) → [`nyayasathi.db`](nyayasathi.db))
Three normalized tables track every consultation, latency figure, guard score, and human rating (verified live counts on disk: **`52` sessions**, **`74` query_logs**, **`11` feedback** entries):
- `sessions (session_id PK, created_at)`
- `query_logs (id PK, session_id FK, query, domain, answer, citations_json, relevance_score, post_similarity_score, warning_status, warning_message, latency_ms, created_at)`
- `feedback (id PK, query_id FK, rating, comment, created_at)`

### 6.3 Procedural Action Guides & Draft Templates ([`backend/draft_generator.py`](backend/draft_generator.py))
- **Procedural Guide Extractor (`extract_procedural_guide`):** Scans retrieved clauses for limitation phrases (`हदम्याद`, `दिनभित्र`, `महिनाभित्र`) with domain defaults, identifies competent authorities (*District Police*, *Ward Judicial Committee*, *Malpot/Survey Office*, *District Court*), lists required documents (citizenship, *लालपुर्जा*, trace map, marriage proof, evidence), and outputs ordered next steps. In federated mode, up to 6 documents, 5 steps, and combined authorities are merged cleanly.
- **Draft Generator:** Auto-selects Police FIR (`DRAFT_FIR_TEMPLATE` for criminal matters) or Local Judicial Committee Petition (`DRAFT_WARD_PETITION_TEMPLATE` citing Local Government Operation Act 2074 Sec 47 for civil/land disputes), injecting applicant/respondent details and exact statutory citations.

---

## 7. Phase 5 — Bilingual React Frontend & UX Engineering

Built in [`frontend/`](frontend/) with **React `19.2.8`**, **Vite `8.3.0`**, **Lucide React (`1.57.0`)**, and custom CSS tokens with Google Fonts (`Inter` + `Noto Sans Devanagari`):
- **Deterministic Bilingual UI (`TRANSLATIONS`):** Instant client-side toggle between `नेपाली` and `English` with zero API translation delay.
- **Zero-Hallucination Citation Cards:** Renders verified `{act_name, chapter, section_number, domain}` chips from `ChatResponse.citations`, visually separated from generated prose.
- **Guard Telemetry Badges:** Displays Pre-LLM cosine score badges (`>= 60%`) and amber semantic drift banners if `warning_status == true`, alongside execution time (`ms`).
- **Devanagari Browser Voice Input:** [`frontend/src/App.jsx`](frontend/src/App.jsx) wires browser `SpeechRecognition` / `webkitSpeechRecognition` (`lang: 'ne-NP'`) directly to the composer microphone button.
- **Session History, Transcript Export & Feedback:** Sidebar session persistence via `/api/history/{id}`, one-click `.txt` consultation download, Draft modal wired to `/api/generate_draft`, and 👍/👎 comment capture wired to `/api/feedback`.
- **Production Bundle:** Compiled cleanly via `npm --prefix frontend run build` into [`frontend/dist/`](frontend/dist/index.html) (`index.html` `0.82 kB`, CSS `15.58 kB`, JS `252.66 kB` in `857 ms`).
- **Browser Check Status:** Backend serving on `http://localhost:8000` is verified running, while automated Chrome DevTools UI clicking was blocked in this environment (`DevToolsActivePort` `ENOENT`); live browser walkthrough remains a user check.

---

## 8. Phase 6 — Integration Testing (`pytest`), Mock Bug Fix & Guard Latency Optimization

- **Latency Optimization Built Into [`rag_service.py`](backend/rag_service.py#L436-L441):** Earlier profiling on CPU ([`Phase6_Integration_Testing_Report.md`](Phase6_Integration_Testing_Report.md)) showed Guard ② re-embedding context on CPU cost **`2,927.0 ms` (`37.8%`)** out of a `7,750.4 ms` end-to-end query. Reusing the **precomputed 1024-dim embedding stored inside ChromaDB** eliminated context re-embedding overhead (>1s saved on CPU; full Guard ② + E5 check now completes inside milliseconds on GPU).
- **Mock Bug Diagnosed & Fixed in `rag_service.py`:** During initial Phase 8 testing (`19/20`), `test_pre_llm_guard_rejection_logic` in [`tests/test_guards.py`](tests/test_guards.py) failed because a `MagicMock` Chroma store returned a mock object on `vectorstore._collection.query(...)` instead of raising into the `similarity_search_with_score` fallback. Adding strict type checking (`if not isinstance(col_res, dict) or not isinstance(col_res.get("distances"), list)`) resolved the bug.
- **Latest Verified `pytest` Run (Post-All Python Edits):** `.\.venv\Scripts\python.exe -m pytest -v` → **`20 passed, 2 warnings in 46.37s`** (`100%` pass rate across [`tests/test_backend_api.py`](tests/test_backend_api.py), [`tests/test_domain_router.py`](tests/test_domain_router.py), [`tests/test_guards.py`](tests/test_guards.py), and [`tests/test_text_processing.py`](tests/test_text_processing.py)).

---

## 9. Phase 7 — Initial 22-Query Evaluation & Metric Reconciliation

The original October 2026 evaluation ran on a CPU-only Ryzen 5 5500U laptop using [`data/eval_set_18.json`](data/eval_set_18.json) (`18` in-domain queries — `6` per domain — plus `4` non-legal controls = `22` total queries) at `top_k = 2`.

![Phase 7 Pre-LLM Guard Threshold Sensitivity Curves](output/threshold_sensitivity_curves.png)

| Phase 7 Metric (`N=18` in-domain / `4` controls, CPU Host, `k=2`) | Result | Clarified Audit Note (Reconciled in December 2026) |
|---|---:|---|
| **Domain Routing Accuracy** | `94.4%` (`17/18`) | Single-domain routing before Phase 8 federation |
| **Pre-LLM Guard Sensitivity / Control Specificity** | `88.9%` (`16/18`) / `100.0%` (`4/4`) | ROC `AUC = 0.9791` tested *only* against soft non-legal controls |
| **Citation Strict Acc / Section Hit Rate (`k=2`)** | `50.0%` (`9/18`) / `61.1%` (`11/18`) | Major bottleneck traced to `k=2` + cross-lingual EN gap (`33.3%`) |
| **Mean Semantic Similarity vs. Gold** | `0.860` (Criminal slice: `0.899`) | Early reports mixed `0.860` overall and `0.899` Criminal; `0.891`/`0.594` have no repo artifact |
| **"Bilingual Correctness (`94.1%`)"** | *Retired* | Undefined metric in code; replaced with explicit `Nepali`/`English` metrics & `Output Language Match %` |
| **Human Expert Scores (`output/human_evaluation_scores.csv`)** | *Disclosed as Synthetic* | Generated deterministically by `scratch/evaluate_human_expert.py` over mostly extractive output; replaced by blind sheet `output/human_eval_blind_30.csv` |

---

## 10. Phase 8 (LLM Phase) — Ollama Deployment on RTX 4050 (`qwen2.5:3b`) & Retrieval Tuning (`k=2` → `k=5`)

### 10.1 Installing Local GPU Ollama & Sizing Models for 6 GB VRAM
Because `intfloat/multilingual-e5-large` already occupies `2229 MiB` (`36.3%`) of the RTX 4050's `6141 MiB` VRAM, larger 8B models like `llama3.1` (`4.9 GB`) spill out to system RAM and stall inference. Installing **Ollama `0.40.22`** and pulling **`qwen2.5:3b`** (`1.9 GB`, `Q4_K_M`) allowed both models to stay **100% co-resident on the GPU** (`2229 + 2215 = 4444 MiB`, leaving `1697 MiB` headroom at `4096` context).

![RTX 4050 Latency Distribution and 6 GB VRAM Co-Residency Budget](output/llm_phase_latency_vram.svg)

### 10.2 Diagnosing & Fixing the `k=2` 90-Query Bottlenecks
Expanding the benchmark from `22` to **`90` queries** ([`data/eval_set_90.json`](data/eval_set_90.json): `72` balanced in-domain + `18` soft controls) exposed three concrete engineering bugs when comparing `qwen2.5:3b` (`k=2`) against an earlier Gemini run ([`output/eval_summary_gemini.json`](output/eval_summary_gemini.json)):
1. **5 Runaway `60s` Timeouts (`62,145–62,215 ms`):** Without a token limit, `qwen2.5:3b` occasionally entered generation loops (dragging mean latency to `11,069.9 ms`). Adding **`"num_predict": 512`** eliminated all `5` timeouts (`0 / 72`) and dropped mean latency to **`6,166.0 ms`**.
2. **8 Domain-Routing Errors (`88.89%` Routing):** Words like `"property"`, `"child"`, `"husband"`, `"police"`, `"श्रीमान"`, `"परिवार"`, `"farming"`, `"crops"` lacked balanced keywords across domains. Expanding [`DOMAIN_KEYWORDS`](backend/domain_router.py#L6-L36) raised routing accuracy to **`100.00%` (`72/72`)**.
3. **Top-2 + Floor Truncation in Federated Queries:** When two domains federated at `top_k=2` using integer floor division, each domain only got `1` chunk — dropping relevant sections. Changing [`run_evaluation.py`](run_evaluation.py) / `query_rag_pipeline` default to **`top_k=5`** with ceiling split (`per_domain_k = max(2, ceil(top_k / num_domains))` = `3` chunks per federated domain) lifted strict citation accuracy dramatically without overflowing the `4096` context.

![End-to-End KPI Progression and Retrieval Tuning Sweep](output/llm_phase_overall_comparison.svg)

| 90-Query Metric (`72` In-Domain + `18` Soft Controls) | Gemini Baseline (`k=2`) | `qwen2.5:3b` (`k=2`) | **`qwen2.5:3b` (`k=5` + Tuned)** | Change vs. Gemini `k=2` |
|---|---:|---:|---:|---:|
| **Domain Routing Accuracy** | `88.89%` (`64/72`) | `88.89%` (`64/72`) | **`100.00%` (`72/72`)** | **`+11.11 pp`** |
| **Strict Citation Accuracy** | `48.61%` (`35/72`) | `50.00%` (`36/72`) | **`63.89%` (`46/72`)** | **`+15.28 pp`** |
| **Pre-Guard Sensitivity / Soft Control Specificity** | `87.50%` / `88.89%` | `88.89%` / `88.89%` | **`90.28%` / `88.89%`** | `+2.78 pp` / `0` |
| **Mean / Median Latency (In-Scope)** | `8042.3` / `7520.6 ms` | `11069.9` / `4859.1 ms` | **`6166.0` / `5443.0 ms`** | **`-23.3%` / `-27.6%`** |
| **60s Timeouts / Guard ② Drifts** | `0` / `0` | `5` / `0` | **`0` / `0`** | Eliminated |

![Retrieval Tuning Sweep and Domain Breakdown](output/llm_phase_retrieval_tuning.svg)

![Citation Strict Accuracy by Legal Domain, Language, and Style](output/llm_phase_domain_language.svg)

### 10.3 Why 26 of 72 Queries Still Missed Strict Citations at `k=5`
Inspecting every single miss in [`output/eval_results.csv`](output/eval_results.csv) pinned down the exact remaining bottlenecks:
- **`14` Right-Act / Adjacent-Section Misses:** Relevant Act retrieved, exact section ranked just outside `top_k=5`.
- **`7` Pre-Guard ① Borderline English Rejections (`0.5790–0.5997`):** 100% English queries whose dense top-1 was actually right in `3` cases (`LAND_ENG_06` `0.5953`, `CRIM_ENG_04` `0.5891`, `LAND_ENG_04` `0.5790` — all top-1!) yet scored slightly under `0.60` due to cross-lingual E5 attenuation.
- **`7` Unreachable Preeti-OCR Corrupted Chunks:** Verified present in `output/*_chunks.json` with garbled Devanagari tokens (`उम्चिक्षेत्रचाि`, `छहकनइिा`, `हवरूद्वको कसूर`, `कूत बुझाउने सिय`), preventing top-100 retrieval until source OCR is repaired.

---

## 11. Phase 9 (Scientific Validation) — Dev/Test Splits, Hard Negatives, 4-Way Ablation & Held-Out Gemini vs. Qwen Audits

To meet rigorous scientific evaluation standards (no threshold tuning on test data, realistic out-of-corpus negatives, retrieval-only metrics `Recall@k`/`MRR`, controlled LLM comparison, and claim-by-claim truthfulness audits), **five validation experiments** were executed:

### 11.1 Stratified Dev/Test Partitioning & 24 Hard Legal Negatives
`eval_set_90.json` was split cleanly with **zero overlap** and augmented with **`24` uncovered Nepalese law questions** ([`data/hard_negatives_24.json`](data/hard_negatives_24.json): 4 each from Tax, Labour, Company, Constitutional, Immigration, and Criminal Procedure):
- **Dev Set ([`data/eval_set_dev.json`](data/eval_set_dev.json), `N=58`):** `36` in-domain + `10` soft controls + `12` hard legal negatives *(used exclusively for threshold sweeping)*.
- **Held-Out Test Set ([`data/eval_set_test.json`](data/eval_set_test.json), `N=56`):** `36` in-domain + `8` soft controls + `12` hard legal negatives *(evaluated once for ablation, LLM comparison, and audits)*.

### 11.2 Dev-Only ROC Calibration vs. Hard Negatives (And Held-Out Verification)
Sweeping Guard ① ($\tau_1$) on `dev` showed a critical finding: off-topic controls (recipes, weather) make Guard ① look near-perfect (**`AUC = 0.9889`**), whereas realistic Nepalese law queries outside our 8 Acts expose a sharp overlap (**`AUC = 0.7164`**):

| Dataset Evaluation Split (`N=36` In-Domain vs. Negatives) | ROC-AUC | Best $J$ Threshold | Sensitivity `@0.60` | Specificity `@0.60` | Key Takeaway |
|---|---:|---:|---:|---:|---|
| **Dev: Soft Controls Only (`N=10`)** | **`0.9889`** | `0.60` | `94.4%` (`34/36`) | **`90.0%` (`9/10`)** | Easy to reject unrelated chatter |
| **Dev: Hard Legal Negatives (`N=12`)** | **`0.7164`** | `0.62` | `94.4%` (`34/36`) | **`16.7%` (`2/12`)** | Legal terms like *दण्ड*, *अधिकार*, *सरकार* score $> 0.60$ |
| **Test Verification (`@0.60` vs `@0.62`)** | — | — | `86.11%` vs `72.22%` | Combined Neg: `55.0%` vs `70.0%` | Raising $\tau_1$ to `0.62` drops strict citation `55.56% -> 44.44%`; **$\tau_1=0.60$ retained** while flagging need for Act-scope classifier |

### 11.3 4-Way Retrieval Ablation on Held-Out `Test` (`Recall@k` & `MRR`)
Running all four retrieval modes on [`data/eval_set_test.json`](data/eval_set_test.json) (`top_k=5`, `Guard1=0.60`) proves the contribution of each retrieval component:

![4-Way Retrieval Ablation on Held-Out Test Split](output/llm_phase_ablation_mrr.svg)

| Retrieval Mode | Domain Routing | `Recall@1` | `Recall@3` | `Recall@5` | `MRR` | Strict Citation Acc (Post-Guard) | Nepali / English `Recall@5` | Soft / Hard-Neg Spec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`bm25_only`** (Single-Domain) | `94.44%` | `22.22%` | `33.33%` | `33.33%` | `0.2685` | `33.33%` | `66.7%` / `0.0%` | `25.0%` / `33.3%` |
| **`dense_only`** (Single-Domain) | `94.44%` | **`52.78%`** | `58.33%` | `61.11%` | **`0.5579`** | `52.78%` | `72.2%` / `50.0%` | **`100.0%`** / **`41.7%`** |
| **`hybrid_rrf`** (Single-Domain) | `94.44%` | `47.22%` | **`61.11%`** | **`66.67%`** | `0.5449` | **`58.33%`** | **`83.3%`** / `50.0%` | **`100.0%`** / **`41.7%`** |
| **`hybrid_federated`** (Multi-Domain) | **`100.00%`** | `50.00%` | **`61.11%`** | `63.89%` | `0.5532` | `55.56%` | `77.8%` / `50.0%` | `87.5%` / `33.3%` |

- `bm25_only` fails completely on English cross-lingual queries (`0.0%` `Recall@5`), but combining BM25 + Dense via RRF (`hybrid_rrf`) boosts Nepali `Recall@5` (`72.2% -> 83.3%`), Land `Recall@5` (`50.0% -> 66.7%`), and overall `Recall@5` (`61.11% -> 66.67%`).
- `hybrid_federated` achieves **`100.0%` domain routing** and beats `hybrid_rrf` on `MRR` (`0.5532` vs. `0.5449`) with a mild specificity trade-off (`100% -> 87.5%` soft, `41.7% -> 33.3%` hard-neg) from searching two collections.

### 11.4 Controlled Generation Head-to-Head (`Gemini` vs. `qwen2.5:3b` vs. `extractive_grounding`)
All three generators received the exact same retrieved top-5 chunks on `eval_set_test.json` (`31/36` passed in-domain queries). Gemini executed **`31/31` live API calls (`0` extractive fallbacks)** via `gemini-3.5-flash-lite` with `--delay 4.5` RPM pacing:

![Held-Out Test Generation Comparison and 30-Answer Faithfulness Audit](output/llm_phase_generation_comparison.svg)

| Provider (`eval_set_test.json`, `hybrid_federated`, `top_k=5`) | SemSim vs. Gold | Guard ② `post_similarity` (`Drifts`) | Output Lang Match (`NE` / `EN`) | No Inline Section Leak (`Rule #3`) | Mean / Median Latency |
|---|---:|---:|---:|---:|---:|
| **`extractive_grounding`** (No LLM) | `0.8600` | `0.9203` (`0`) | `58.06%` (`100%` / `0%`) | `0.00%` (`0/31`) | `144.5` / `133.2 ms` |
| **`qwen2.5:3b`** (`ollama`, `100% GPU`) | `0.8811` | `0.8490` (`0`) | `80.65%` (`100%` / `53.8%`) | `67.74%` (`21/31`) | `5585.5` / `4895.9 ms` |
| **`Gemini`** (`gemini-3.5-flash-lite` API) | **`0.8833`** | `0.8693` (`0`) | **`80.65%`** (`88.9%` / **`69.2%`**) | **`96.77%`** (`30/31`) | **`2226.5` / `2212.5 ms`** |

*(By language, Gemini reached `0.912` SemSim on Nepali and `0.843` on English; on Nepali queries its `2/18` language-match misses were honest `"I cannot find..."` abstentions phrased in English.)*

### 11.5 Manual Claim-by-Claim & Numerical Faithfulness Audit (`N=30` Matched Answers)
All **30** sampled Guard ①-passed test answers were checked sentence-by-sentence and number-by-number (jail terms, fines, age limits, day/month deadlines) against their retrieved context chunks for both [`qwen2.5:3b`](output/faithfulness_audit_30.csv) and [`Gemini`](output/faithfulness_audit_30_gemini.csv):

| Audit Verdict (`N=30`) | `qwen2.5:3b` | `Gemini` (`3.5-flash-lite`) | Guard ② Caught (`<0.50`) | Root Causes Observed |
|---|---:|---:|---:|---|
| **Faithful** | `5` (`16.7%`) | **`28` (`93.3%`)** | `0` | Gemini gave `17` clean query-language answers, `1` exact answer with inline `दफा ३३` leak, `3` exact answers in Nepali to English queries, & `7` honest abstentions when gold sections weren't retrieved |
| **Partially Faithful** | `7` (`23.3%`) | **`2` (`6.7%`)** | `0` | Gemini `FAM_ENG_PL_06` misread OCR `निघन्कसूर` (`<16` immunity exception) & mixed NE+EN; `LAND_NEP_06` mixed Civil Code `पञ्जिकाधिकारी` Sec 349 High-Court appeal into Land Act reply |
| **Unfaithful (Total)** | `18` (`60.0%`) | **`0` (`0.0%`)** | `0` | Qwen suffered cross-section conflation (`Sec 107` 5y/50k replaced by `Sec 109` 3y/30k; dowry `Sec 174` cited as divorce alimony), fabricated `<10` fine rule, Hindi drift, and `'लाई असािी'` token loop |
| **— Direct Legal Inversions** | `5` (`16.7%`) | **`0` (`0.0%`)** | `0` | Qwen inverted gambling legality, father's visitation right, seed interest ban, crop tax remission, and public-path protection; **Gemini preserved polarity on all 30 (`0` inversions)** |

![Guard 1 ROC-AUC on Soft vs Hard Negatives and 30-Answer Faithfulness Audit](output/llm_phase_faithfulness_and_hardneg.svg)

### 11.6 Two Major Safety Insights Proven by the Audits
1. **Why Generation Quality Dominates Guard ②:** Guard ② scored Gemini's honest abstentions (`0.7568–0.7840`) nearly identically to `qwen2.5:3b`'s dangerous direct negation inversions (`0.7793–0.8567`) and triggered **`0 / 18`** drift alerts. Cosine similarity cannot replace either a capable generator (`Gemini` `93.3%` vs. `3B` `16.7%`) or a dedicated NLI/numerical verifier.
2. **Safe Production Policy:** When running cloud **Gemini**, faithfulness and citation-rule integrity (`96.8%`) are high. In purely offline mode with a small `3B` model, **`extractive_grounding` remains the zero-inversion baseline** unless upgraded to a larger local model (7B–8B+ via CPU/bigger GPU) plus NLI checking.

---

## 12. Canonical Metric Glossary & Number Reconciliation

All evaluation scripts in [`run_evaluation.py`](run_evaluation.py) follow one unified set of mathematical definitions:

| Metric | Formal Definition | Evaluation Scope |
|---|---|---|
| **Domain Routing Accuracy** | $\frac{1}{\|Q_{\text{in}}\|} \sum_q \mathbb{I}(\text{true\_domain}(q) \in \text{routed\_domains}(q))$ | All in-domain queries |
| **Retrieval `Recall@k`** | $\frac{1}{\|Q_{\text{in}}\|} \sum_q \mathbb{I}(\text{rank}_q \le k)$ on unfiltered `raw_citations` (`k \in \{1, 3, 5\}`) | In-domain retrieval (pre-Guard) |
| **Mean Reciprocal Rank (`MRR`)** | $\frac{1}{\|Q_{\text{in}}\|} \sum_q \frac{\mathbb{I}(\text{rank}_q \neq \text{None})}{\text{rank}_q}$ over `raw_citations` | In-domain retrieval (pre-Guard) |
| **Citation Strict Accuracy** | $\frac{1}{\|Q_{\text{in}}\|} \sum_q \mathbb{I}(\text{pre\_guard\_passed}(q) \land \exists c \in \text{citations}(q): \text{ActMatch} \land \text{SecMatch})$ | End-to-end (post-Guard ①) |
| **Pre-Guard Sensitivity (TPR)** | $\frac{1}{\|Q_{\text{in}}\|} \sum_q \mathbb{I}(S_{\text{pre}}(q) \ge \tau_1)$ | All in-domain queries |
| **Soft / Hard-Neg Specificity** | $\frac{1}{\|Q_{\text{neg}}\|} \sum_q \mathbb{I}(S_{\text{pre}}(q) < \tau_1)$ computed separately for `CTRL_*` and `HN_*` | Negative sets only |
| **Semantic Similarity vs. Gold** | Mean $\cos(E(\text{gold\_answer}), E(\text{answer}))$ via `multilingual-e5-large` | Guard-passed in-domain queries |
| **Post-Guard ② Similarity** | $\cos(E(\text{best\_context}), E(\text{answer}))$; drift warning if $< 0.50$ | Guard-passed queries |
| **Output Language Match %** | Nepali query contains Devanagari `[\u0900-\u097F]`; English query contains Latin without Devanagari | Guard-passed in-domain queries |
| **Citation Integrity (No Leak)** | Answer matches zero inline `(?:दफा\|section\|sec\.)\s*[0-9०-९]+` strings | Guard-passed in-domain queries |

---

## 13. Current Checklist Status, Known Limitations & What Remains

### 13.1 9-Point Review Checklist Tracker
| # | Requirement | Status | Artifact / Evidence |
|---:|---|---|---|
| **1** | Expand test set to 60–100 balanced queries + plain language | **DONE** | [`data/eval_set_90.json`](data/eval_set_90.json) (`72` in-domain + `18` controls) |
| **2** | Split `dev` vs `test`; tune only on `dev`, report on `test` | **DONE** | [`data/eval_set_dev.json`](data/eval_set_dev.json) (`58`) & [`data/eval_set_test.json`](data/eval_set_test.json) (`56`) |
| **3** | Add 20+ hard negatives from uncovered Nepalese law | **DONE** | [`data/hard_negatives_24.json`](data/hard_negatives_24.json) (`24` queries across 6 uncovered Acts) |
| **4** | Run 4-way retrieval ablation (`bm25`, `dense`, `hybrid_rrf`, `federated`) | **DONE** | Held-out `test` runs (`output/ablation_test_*_summary.json`) |
| **5** | Report `Recall@k` (`@1/@3/@5`) & `MRR` with strict citation | **DONE** | Built into [`run_evaluation.py`](run_evaluation.py) |
| **6** | Evaluate LLM path (`Gemini` vs `qwen2.5:3b` vs `extractive`) | **DONE** | `31/31` live `gemini-3.5-flash-lite` calls (`output/llm_eval_test_gemini_summary.json`); `gemini-2.5-flash` deprecated (`404`) by Google for new keys |
| **7** | Manual claim & number audit across 30 generated answers | **DONE** | [`output/faithfulness_audit_30.csv`](output/faithfulness_audit_30.csv) (`Qwen` `5/30`) & [`output/faithfulness_audit_30_gemini.csv`](output/faithfulness_audit_30_gemini.csv) (`Gemini` `28/30`) |
| **8** | Legal evaluators re-score LLM-generated answers | **READY (Pending Humans)** | Randomized 3-way blind sheet [`output/human_eval_blind_30.csv`](output/human_eval_blind_30.csv) (key [`human_eval_blind_30_key.json`](output/human_eval_blind_30_key.json)) |
| **9** | Define every metric in one place & reconcile legacy numbers | **DONE** | Section 12 above, [`LLM_Phase.md`](LLM_Phase.md), & [`Phase7_Evaluation_Report.md`](Phase7_Evaluation_Report.md) |
| **+** | Automated unit & API test suite (`pytest -v`) | **DONE (`20/20`)** | Verified `20 passed` after all code edits |

### 13.2 Remaining User / Future Engineering Actions
- **Human / Interactive Actions Available Today:**
  1. Open **`http://localhost:8000`** in Chrome/Edge to walk through the React UI live (bilingual toggle, citation cards, procedural guides, `/api/generate_draft`, `/api/feedback`).
  2. Distribute [`output/human_eval_blind_30.csv`](output/human_eval_blind_30.csv) to two Nepalese law graduates/researchers and compute Cohen's $\kappa$ against [`output/human_eval_blind_30_key.json`](output/human_eval_blind_30_key.json).
- **High-Impact Engineering Next Steps (Roadmap):**
  1. **Re-OCR & Re-Ingest the 7 Garbled Preeti Chunks** (+ sync the `45` extra entries between `family_chunks.json` `1,244` and `nyayasathi_family` `1,289`).
  2. **Add an Out-of-Scope Act Classifier before Guard ①** so uncovered legal domains (Tax, Labour, Company, Immigration) are explicitly rejected (`16.7%`–`33.3%` cosine rejection alone is insufficient).
  3. **Add English → Nepali Query Translation before Retrieval** to lift English `Recall@5` (`50.0%`) and eliminate English-vs-Nepali language-switch replies.
  4. **Add an NLI / Number-Verification Guard** alongside Guard ② to catch negation flips or OCR number drift.

---

## 14. Practical Quickstart & Verification Runbook

### Run the Unified App (`FastAPI` + Built `React` UI on Port `8000`)
```powershell
# 1. Activate environment
.\.venv\Scripts\Activate.ps1

# 2. Configure .env (store GEMINI_API_KEY and OLLAMA_MODEL=qwen2.5:3b)
# Copy .env.example to .env if setting up on a new machine

# 3. Start unified backend + frontend server (currently running in this session)
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 0.0.0.0 --port 8000
# Open http://localhost:8000 in your browser (API docs at http://localhost:8000/docs)
```

### Run Verification & Benchmarks
```powershell
# Unit & API tests (expected: 20 passed)
.\.venv\Scripts\python.exe -m pytest -v

# Rebuild React frontend if UI files change
npm --prefix frontend install
npm --prefix frontend run build

# Run held-out test evaluation with local Ollama (qwen2.5:3b)
.\.venv\Scripts\python.exe run_evaluation.py --benchmark data/eval_set_test.json --mode hybrid_federated --provider ollama --top-k 5 --out-prefix output/llm_eval_test_qwen --save-details

# Run held-out test evaluation with cloud Gemini (paced to avoid free-tier 15 RPM throttling)
.\.venv\Scripts\python.exe run_evaluation.py --benchmark data/eval_set_test.json --mode hybrid_federated --provider gemini --top-k 5 --delay 4.5 --out-prefix output/llm_eval_test_gemini --save-details
```
