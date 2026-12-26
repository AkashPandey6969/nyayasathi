# NyayaSathi — Domain-Based Bilingual Legal Assistant for Nepal

**NyayaSathi** is a local-first, bilingual (**Nepali** and **English**) Retrieval-Augmented Generation (RAG) legal assistant covering **Criminal Law**, **Family & Civil Law**, and **Land Law** in Nepal. Users can ask legal questions in everyday Nepali or English and receive clear, point-to-point answers backed by verified **Act, Chapter, and Section** citations drawn directly from official Nepal Law Commission statutes.

> **Disclaimer:** NyayaSathi is an educational and informational tool developed as a Bachelor in Computer Engineering (BCT) Final Year Project at Sagarmatha Engineering College (Tribhuvan University, IOE). It is **not** a substitute for formal advice from a licensed advocate.

---

## Key Features

- **Bilingual Q&A (Nepali & English):** Automatically detects query language and answers in the same language with a dynamic language-lock directive.
- **All-Domain Round-Robin Retrieval (`Auto Detect`):** Searches all three ChromaDB collections (`criminal`, `family`, `land`) round-robin so cross-listed provisions (such as property sections of the Civil Code stored under `family`) are never missed, deriving the displayed domain badge from the winning citations.
- **Hybrid Retrieval + Cross-Encoder Reranking (`F_dual_rerank`):** Combines:
  - `intfloat/multilingual-e5-large` dense semantic vectors (1024-d)
  - Custom pure-Python **Okapi BM25** lexical search on Nepali statutes
  - **2,192 Plain-English Search Cards** (`output/search_cards_en.json`, `16 ms` avg lookup) so casual English matches official Nepali chunks directly
  - Deterministic **25-topic legal alias bridge** (`backend/legal_aliases.py`) for everyday wording, romanized Nepali (`anshabanda`, `chori`, `lalpurja`), and common typos
  - Single-call EN→NE query normalization/translation via local `gemma4:e4b-it-qat`
  - **Reciprocal Rank Fusion (`k = 60`)** + **`BAAI/bge-reranker-v2-m3`** (`top-20 → top-5`)
- **Hard Citation Grounding & Hallucination Guards:**
  - The LLM is forbidden from generating Act/Chapter/Section numbers; citations are injected deterministically from retrieved metadata.
  - **Guard ① (Pre-LLM):** BGE cross-encoder sigmoid probability threshold (`0.10`, `ROC-AUC = 0.9443`).
  - **Guard ② (Post-LLM):** E5 cosine similarity drift check (`0.50`).
  - Fixed EN/NE refusal templates (never model-generated), paragraph-scoped degeneration loop guard, zero fabricated domain deadlines, manual-domain mismatch suggestions, and SQLite override logging.
  - Optional **Option A Grounded Gemini Fallback** when the local LLM abstains or fails.
- **1-Click Local Answer Translation:** `POST /api/translate` translates any displayed answer between English and Nepali locally (`~3–5 s`) via a button next to `Copy` **or** by typing follow-ups like *"translate to Nepali"* / *"नेपालीमा भन"* — keeping the exact citations attached.
- **Practical Legal UI (`React 19 + Vite 8`):**
  - Verified citation cards & procedural roadmap (authority, documents, steps, and real statutory deadlines only when present in text)
  - **FIR (`जाहेरी`) / Ward Judicial Committee Petition** draft generator modal
  - Official **Nepal Emergency Helplines** strip with clickable `tel:` links (**Police `100` • Women Helpline `1145` • Child Helpline `1098`**)
  - Browser-native **Listen / Read Aloud (`सुन्नुहोस्`)** TTS & voice microphone input
  - Session history, 👍/👎 feedback logging, and transcript export

---

## System Architecture

```mermaid
flowchart TD
    U["User Query (Nepali / English / Voice)"] --> L["Language Detection"]
    L --> N["EN Query Normalizer + 25-Topic Alias Bridge"]
    N --> R1["ChromaDB Dense (multilingual-e5-large)"]
    N --> R2["Nepali Okapi BM25"]
    N --> R3["2,192 Plain-English Search Cards BM25"]
    R1 --> F["All-Domain Round-Robin + RRF Fusion (k=60)<br/>(filters 90 Preeti-scrambled chunks)"]
    R2 --> F
    R3 --> F
    F --> RR["Cross-Encoder Reranker<br/>BAAI/bge-reranker-v2-m3 (top-20 → top-5)"]
    RR --> G1{"Guard ①<br/>prob ≥ 0.10?"}
    G1 -- No --> REF["Fixed EN/NE Refusal Template<br/>(no citations / no draft button)"]
    G1 -- Yes --> LLM["Local LLM via Ollama<br/>gemma4:e4b-it-qat (100% GPU)"]
    LLM --> DG{"Abstention /<br/>Loop Guard"}
    DG -- Triggered --> REF
    DG -- Pass --> G2["Guard ② (Post-LLM Drift ≥ 0.50)<br/>+ Hard Metadata Citation Injection"]
    G2 --> UI["React UI: Answer, Citations, Roadmap,<br/>Translate, Listen/TTS, Draft FIR, Helplines"]
```

---

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Backend** | Python `3.11.9`, FastAPI `0.168.1`, Uvicorn `0.58.0`, Pydantic `2.14.4` |
| **Vector Store** | ChromaDB `1.5.9` (`langchain-chroma 1.2.0`) |
| **Relational DB** | SQLite (`nyayasathi.db`: `query_logs`, `feedback`, `domain_override_logs`) |
| **Embeddings & Reranker** | `intfloat/multilingual-e5-large`, `BAAI/bge-reranker-v2-m3` (CPU runtime to preserve GPU VRAM) |
| **Lexical Search** | Custom zero-dependency pure-Python Okapi BM25 (`k1=1.5`, `b=0.75`) |
| **Local LLM Runtime** | Ollama `0.40.25` — default **`gemma4:e4b-it-qat`** (`num_ctx=4096`, 100% GPU) |
| **ML Libraries** | PyTorch `2.14.1+cu130`, Transformers `5.27.1`, Sentence-Transformers `6.3.0` |
| **Frontend** | React `19.2.8`, Vite `8.3.4`, `lucide-react 1.57.0`, custom CSS (`Node.js v26.15.1`) |
| **Testing & Audit** | `pytest 9.2.0`, `openpyxl 3.1.5` |

---

## Legal Corpus Summary

All source documents come from the **Nepal Law Commission**:

| Domain | Statute | Clean Chunks | Search Cards | Notes |
| :--- | :--- | ---: | ---: | :--- |
| Criminal | Criminal Code (*Muluki Aparadh Sanhita*), 2074 | 341 | 341 | Clean Unicode |
| Criminal | Evidence Act (*Praman Ain*), 2031 | 161 | 161 | Clean Unicode |
| Family / Civil | Civil Code (*Muluki Dewani Sanhita*), 2074 | 755 | 755 | Includes property/land sections (`s.216`, `s.277`, `s.279`, `s.280`) |
| Family / Civil | Children's Act, 2075 | 411 | 411 | Clean Unicode |
| Family / Civil | Domestic Violence Act, 2066 | 78 | 78 | Known OCR errors in `dafa 13` / `dafa 9` |
| Land | Land Act (*Bhumisambandhi Ain*), 2021 | 282 | 282 | Clean Unicode |
| Land | Land Revenue Act (*Malpot Ain*), 2034 | 119 | 119 | Clean Unicode |
| Land | Civil Code property subset | 45 | 45 | Overlaps Civil Code (`+45` in Chroma `family`: `1,289`) |
| Land | Land Acquisition Act, 2034 | 90 *(filtered)* | 0 | Preeti-scrambled text excluded at runtime |
| **Total** | **8 Statutes** | **2,282** *(2,327 in Chroma)* | **2,192** | `0` Search Card generation errors |

---

## Verified Benchmark Results

> *Note:* Automated retrieval, similarity, and flag metrics are **proxy metrics** and do not replace human legal faithfulness verification. A 90-answer blind human audit package is included in `experiments/blind_audit_90/`.

### Retrieval Upgrade (`data/eval_set_180.json`, 180 Non-Overlapping Queries)

The `F_dual_rerank` configuration was selected using these same 180 queries, so treat its scores as development-set results, not held-out performance.

| Config | R@1 | R@3 | R@5 | MRR | EN R@5 | NE R@5 | Crim R@5 | Fam R@5 | Land R@5 | AUC (RR) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prod Baseline (`top_k=5`) | 47.2% | 59.4% | 68.3% | 0.5453 | 55.6% | 81.1% | 80.0% | 48.3% | 76.7% | — |
| **`F_dual_rerank` (Upgraded)** | **76.1%** | **84.4%** | **85.0%** | **0.8014** | **78.9%** | **91.1%** | **88.3%** | **76.7%** | **90.0%** | **0.9443** |
| **Gain** | **+28.9** | **+25.0** | **+16.7** | **+0.2561** | **+23.3** | **+10.0** | **+8.3** | **+28.4** | **+13.3** | — |

### 4 Local LLMs Compared (`eval_set_180.json`, Identical Frozen Prompts, RTX 4050 6 GB)

| Model | GPU % | Median (s) | Mean Gold Sim | Lang Match | Inline Sec Leak | Ungrounded # | Truncated | Rep. Loops |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`gemma4:e4b-it-qat` ★** | **100%** | **1.49** | **0.9226** | **96.7%** | **1.7%** | **0.0%** | **0.6%** | **0** |
| `qwen3.5:9b` | 54.3% | 26.61 | 0.9213 | 91.7% | 22.8% | 4.4% | 1.7% | 0 |
| `qwen3.5:4b` | 100% | 2.90 | 0.9101 | 77.8% | 14.4% | 6.1% | 1.7% | 0 |
| `qwen2.5:3b` | 100% | 3.71 | 0.8725 | 69.4% | 21.7% | 1.1% | 30.6% | 24 |

### Guard ① Calibration (`RERANKER_GUARD_THRESHOLD = 0.10`, `n = 177`)

- **In-domain retrieval hits kept (`n = 153`):** `151 / 153` (**`98.7%`**)
- **Hard legal negatives rejected (`n = 24`):** `21 / 24` (**`87.5%`**) *(vs. legacy E5 cosine `0.60`: `4.2%–25.0%`)*
- **Binary Guard ① Metrics:** Accuracy **`97.2%`**, Precision **`98.1%`**, Recall **`98.7%`**, F1 **`98.4%`**

Full reports:
- [`NyayaSathi_4_Model_Comparison_Report.pdf`](NyayaSathi_4_Model_Comparison_Report.pdf)
- [`experiments/eval_180_comparison/REPORT_180.md`](experiments/eval_180_comparison/REPORT_180.md)
- [`experiments/retrieval_upgrades/ABLATION_REPORT.md`](experiments/retrieval_upgrades/ABLATION_REPORT.md)

---

## Quick Start (Local Windows / PowerShell)

### 1. Clone & Python Environment
```powershell
git clone https://github.com/AkashPandey6969/nyayasathi.git
cd nyayasathi
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Local Models (Ollama + HuggingFace)
Install [Ollama](https://ollama.com/) and pull the selected local model:
```powershell
ollama pull gemma4:e4b-it-qat
```
Both search models are loaded from the local cache only, so download them once before the first run:
```powershell
python -c "from huggingface_hub import snapshot_download as d; d('intfloat/multilingual-e5-large'); d('BAAI/bge-reranker-v2-m3')"
```

### 3. Environment Configuration (`.env`)
Create a `.env` file in the project root (never commit it):
```env
OLLAMA_MODEL=gemma4:e4b-it-qat
OLLAMA_NUM_CTX=4096
EMBEDDING_DEVICE=cpu
RERANKER_DEVICE=cpu
ENABLE_DUAL_RERANK=1
ENABLE_LEGAL_ALIASES=1
SEARCH_ALL_DOMAINS=1
ENABLE_SEARCH_CARDS=1
RERANKER_GUARD_THRESHOLD=0.10
# Optional fallback (leave blank for 100% offline use)
GEMINI_API_KEY=
```

### 4. Build the React Frontend (Requires Node.js ≥ 20.19 / 22 LTS)
```powershell
cd frontend
npm install
npm run build
cd ..
```

### 5. Run Locally
In terminal 1 (if Ollama isn't already running as a service):
```powershell
ollama serve
```
In terminal 2:
```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```
Open **http://127.0.0.1:8000** in your browser. *(Tip: keep browser auto-translate turned off on `127.0.0.1:8000` so Nepali citations stay accurate.)*

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/api/chat` | Main bilingual RAG query endpoint with citations, roadmap, and guard metadata |
| `POST` | `/api/translate` | Local `EN ↔ NE` translation of an existing answer (skips retrieval) |
| `POST` | `/api/generate_draft` | Generates FIR or Ward Judicial Committee petition drafts |
| `POST` | `/api/feedback` | Records user 👍 (`1`) / 👎 (`-1`) feedback and comments |
| `GET` | `/api/history/{session_id}` | Fetches persisted session messages from SQLite |
| `GET` | `/api/domains` | Lists supported legal domains |
| `GET` | `/api/health` | Health check with ChromaDB collection counts and SQLite stats |

---

## Testing & Useful Scripts

```powershell
# Run automated backend tests (20/20 passing)
.\.venv\Scripts\python.exe -m pytest -q

# Rebuild/resume Plain-English Search Cards offline (additive — never modifies ChromaDB)
.\.venv\Scripts\python.exe scripts\build_search_cards.py --limit 5   # smoke test
.\.venv\Scripts\python.exe scripts\build_search_cards.py             # full resumable run
```

---

## Repository Structure

```text
nyayasathi/
├── backend/
│   ├── app.py                  # FastAPI server & static UI hosting
│   ├── rag_service.py          # Core hybrid RAG, reranker, guards & local translator
│   ├── domain_router.py        # Keyword + embedding domain router w/ confidence
│   ├── bm25_retriever.py       # Pure-Python Okapi BM25 & RRF for Nepali statutes
│   ├── legal_aliases.py        # 25-topic everyday/typo/romanized alias bridge
│   ├── search_cards.py         # Pure-Python BM25 retriever for English Search Cards
│   ├── draft_generator.py      # FIR & Ward Petition draft generator
│   ├── database.py             # SQLite persistence & override logging
│   └── schemas.py              # Pydantic API schemas
├── frontend/                   # React 19 + Vite 8 bilingual web interface
├── scripts/
│   └── build_search_cards.py   # Offline resumable Search Card generator
├── output/
│   └── search_cards_en.json    # 2,192 Plain-English Search Cards
├── data/                       # Cleaned legal texts & evaluation sets
├── experiments/
│   ├── eval_180_comparison/    # 180-query 4-LLM benchmark, charts & PDF builder
│   ├── retrieval_upgrades/     # Ablation scripts, charts & report
│   └── blind_audit_90/         # 90-answer blind human audit sheets & scorer
├── tests/                      # pytest unit & integration tests
├── embedding.py                # cached intfloat/multilingual-e5-large loader
└── NyayaSathi_4_Model_Comparison_Report.pdf
```

---

## Known Limitations & Planned Work

- **Source text defects:** Replace `घरेलु हिंसा (कसूर र सजाय) ऐन, २०६६` (OCR errors in penalty clauses) and `जग्गा प्राप्ति ऐन, २०३४` (90 Preeti-scrambled chunks) with clean Unicode copies and re-index.
- **Informal English / slang edge cases:** Very informal phrases (e.g., `"land mafia"`) can still fall below the Nepali-only Guard ① threshold (`0.10`); scoring directly on English Search Cards and adding clickable *"Did you mean...?"* chips are planned.
- **Latency on 6 GB VRAM:** Running embeddings and reranker on CPU preserves VRAM for `gemma4` (`~1.8 GiB` free), resulting in `~16–35 s` end-to-end latency locally (LLM generation itself is `~1.5 s`).
- **Evaluation pending:** Held-out `data/eval_set_test.json` remains untouched for final evaluation, alongside manual verification / blind audit scoring.
- **Future scope:** Criminal Procedure Code 2074, Supreme Court judgment case-similarity search, streaming responses, and Docker packaging.

---

## Team

- **Akash Pandey** (`SEC079BCT005`)
- **Arati Paudel** (`SEC079BCT008`)
- **Mohit Bhatta** (`SEC079BCT020`)
- **Shristi Shahi** (`SEC079BCT030`)

*Department of Electronics and Computer Engineering, Sagarmatha Engineering College (Tribhuvan University, IOE), Sanepa, Lalitpur, Nepal.*
