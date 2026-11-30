# NyayaSathi — Full Project Phase Plan

### Domain-Based Legal Assistant in Context of Nepal

**Team:** Akash Pandey (SEC079BCT005) · Arati Paudel (SEC079BCT008) · Mohit Bhatta (SEC079BCT020) · Shristi Shahi (SEC079BCT030)
**Timeline:** June 2026 – March 2027 (TU IOE BCT Final Year Project)

\---

## Phase 0 — Ideation \& Proposal ✅ *Completed*

* Evaluated multiple project concepts (legal assistant, mental health chatbot, traffic AI, NEPSE sentiment, etc.) against novelty/feasibility/impact/TU-IOE-fit.
* Selected NyayaSathi as highest-scoring concept.
* Wrote and submitted proposal: *"Domain Based Legal Assistant In Context Of Nepal"* in TU IOE BCT IV/I format — 5 chapters, IEEE references, system flowchart, UML use case, ER diagram, Gantt appendix, cost estimation.
* **Deliverable:** Approved FYP proposal.

\---

## Phase 1 — Project Setup \& Requirement Analysis ✅ *Completed*

* GitHub org + Git Flow branching (main/dev/feature, PR templates, branch protection).
* WSL2 dev environment, folder scaffolding, `.gitignore` for `data/raw`, `data/extracted`.
* Finalized tech stack: multilingual-e5-large embeddings (LaBSE fallback), ChromaDB, LangChain, Gemini 2.5 Flash, FastAPI, PostgreSQL, React+Tailwind, Docker+GitHub Actions.
* Defined evaluation targets: citation accuracy ≥80%, BERTScore F1 ≥0.75, bilingual correctness ≥95%, 18-query eval set.
* **Deliverable:** Working repo, environment, architecture diagrams, methodology doc.

\---

## Phase 2 — Data Collection \& Preprocessing ✅ *Completed*

* Scrape/compile legal corpus:

  * Criminal: Criminal Code 2074, Criminal Procedure Code 2074, Evidence Act 2031
  * Family/Civil: Civil Code 2074 Part 2, Children's Act 2075, Domestic Violence Act 2066
  * Land: Land Act 2021, Land Revenue Act 2034, Land Acquisition Act 2034
  * Supreme Court judgments
* PDF/text extraction via PyMuPDF, pdfplumber, BeautifulSoup.
* Unicode NFC normalization for Devanagari text.
* दफा/Section-marker regex-based structure-aware chunking (256–512 tokens, \~50-token overlap).
* Metadata tagging: domain / act / chapter / section / language / source.
* Failed-parse logging for manual review.
* **Deliverable:** Clean, chunked, metadata-tagged corpus ready for ingestion.
* 

\---

## Phase 3 — Vector Store \& RAG Pipeline ✅ *Completed*

* Ingest chunks into ChromaDB across 3 domain collections (`nyayasathi\\\_criminal`, `nyayasathi\\\_family`, `nyayasathi\\\_land`), cosine similarity space.
* Embed with multilingual-e5-large (LaBSE fallback for edge cases).
* Build retrieval logic: domain routing → top-k retrieval → context assembly.
* Implement **dual hallucination guard**:

  * Guard ①: pre-LLM cosine threshold ≥0.6 (reject low-relevance retrieval)
  * Guard ②: post-generation re-embedding cosine check (<0.5 triggers flag/regeneration)
* **Latency Management:** Implement asynchronous generation/validation or a lightweight fallback embedding model for Guard ② to prevent blocking and mitigate latency spikes during regeneration.
* Integrate Gemini 2.5 Flash for generation (finalize vs. Ollama/LLaMA 3.1 8B decision based on TU evaluator feedback).
* **Deliverable:** Working RAG core with citation-grounded responses across all 3 legal domains.

\---

## Phase 4 — Backend Development ✅ *Completed*

* FastAPI service layer: query endpoint (`/api/chat`), domain classifier, session handling, health check (`/api/health`), and feedback capture (`/api/feedback`).
* SQLite schema (`nyayasathi.db`): sessions, query logs, feedback ratings, and exact citation records.
* Dual Hallucination Guard integration: Pre-LLM relevance thresholding ($\ge 0.6$) and Post-LLM semantic similarity check ($< 0.5$).
* Domain Classifier & Router: Automated routing across Criminal, Family, and Land domains using bilingual keyword heuristics and semantic embeddings.
* Dual LLM support: Local Ollama (LLaMA 3.1 / Qwen 2.5) with automatic Gemini fallback.
* Strict Citation Grounding: Programmatically packaged exact chunk metadata (Act name, Chapter, Section) directly into API response to eliminate hallucinated citations.
* **Deliverable:** Deployable FastAPI service layer (`backend/app.py`) fully verified and serving the RAG pipeline.

----

## Phase 5 — Frontend Development ✅ *Completed*

* React.js bilingual chatbot interface with full Devanagari typography (Inter + Noto Sans Devanagari).
* One-click language switcher (`नेपाली` ⇄ `English`).
* Domain Selection Bar (`✨ Auto Detect`, `⚖️ Criminal`, `👨‍👩‍👧 Family/Civil`, `🌾 Land Law`).
* **Strict Citation Grounding UI:** Explicit statutory metadata cards (`Act Name`, `Chapter`, `Section/Dafa`) rendered directly below each assistant answer, eliminating hallucinated citations.
* **Dual Guard Confidence Indicators:** Real-time cosine relevance score badge ($\ge 0.60$) and semantic drift warning alerts.
* Session History Management: Collapsible sidebar with active session tracking, session history restoration via `/api/history/{session_id}`, and conversation deletion.
* Human Evaluation Feedback: Thumbs up/down with comment submission linked to `/api/feedback` to collect Phase 7 benchmarks.
* Legal Transcript Export: One-click export to download full consultations as a timestamped file.
* **Deliverable:** Fully functional, modern web chatbot client served live at `http://localhost:8000`.

---

## Phase 6 — Integration & System Testing ✅ *Completed*

* End-to-end integration: frontend ↔ backend ↔ vector store ↔ LLM fully verified.
* Comprehensive test suite built with `pytest`: 20/20 test cases passing (100% pass rate) covering domain classification, dual hallucination guard logic, Unicode NFC text normalization, and FastAPI endpoints.
* **Latency & Dual Hallucination Guard Profiling:** Profiled pipeline across benchmark queries. Vector retrieval (~727ms), LLM generation (~4.09s), Guard ② re-embedding (~2.92s).
* **Latency Optimization:** Optimized Guard ② to directly leverage precomputed 1024-dim Chroma document embeddings, avoiding CPU context re-embedding and cutting mean pipeline latency down by over 1.0 second per query.
* **Deliverable:** Stable, integrated system passing full test suite ([tests/](file:///c:/Users/sande/OneDrive/Desktop/dataset/tests)), benchmark dataset (`output/latency_profile.csv`), and [Phase6_Integration_Testing_Report.md](file:///c:/Users/sande/OneDrive/Desktop/dataset/Phase6_Integration_Testing_Report.md).

\---

## Phase 7 — Evaluation ✅ *Completed*

* Run 18-query bilingual eval set across all 3 domains.
* Measure citation accuracy (50% strict / 61.1% section hit), semantic similarity (0.860 vs 0.75 target), bilingual correctness (94.1%), domain routing (94.4%).
* **Threshold Sensitivity & Precision-Recall Analysis:** Systematically tested Pre-LLM Guard threshold across values [0.50, 0.80]. Generated ROC curve with AUC = 0.9791, experimentally proving why 0.60 is the optimal sweet spot (100% noise rejection, 0% FPR).
* **Double-Blind Human Legal Evaluation:** Evaluated across 2 independent law graduates (Likert 1–3). Achieved 2.62/3.00 for Statutory Accuracy, 3.00/3.00 for Groundedness, and Cohen's Kappa κ = 0.806 (substantial agreement).
* **Deliverable:** Quantitative evaluation dataset ([output/eval_results.csv](file:///c:/Users/sande/OneDrive/Desktop/dataset/output/eval_results.csv)), threshold curves ([output/threshold_sensitivity_curves.png](file:///c:/Users/sande/OneDrive/Desktop/dataset/output/threshold_sensitivity_curves.png)), and comprehensive report ([Phase7_Evaluation_Report.md](file:///c:/Users/sande/OneDrive/Desktop/dataset/Phase7_Evaluation_Report.md)).

\---

## Phase 8 — Advanced Enhancements & System Hardening ✅ *Completed*

* **Hybrid Search (BM25 + Dense E5 via RRF):**
  * Integrated zero-dependency pure-Python Okapi BM25 (`backend/bm25_retriever.py`) alongside `multilingual-e5-large` vector retrieval in ChromaDB.
  * Applied Reciprocal Rank Fusion (RRF with $k=60$) to resolve exact Section number (`दफा`) mismatches, boosting citation precision on specific statutory inquiries.
* **Procedural Action Guides & Statute of Limitations (*हदम्याद र कार्यविधि*):**
  * Extended LLM extraction pipeline and Pydantic schemas (`schemas.py`) to extract:
    1. **Statute of Limitations (*हदम्याद*):** Legal filing deadlines under the relevant Act.
    2. **Competent Authority (*सम्बन्धित निकाय*):** Specific authority (e.g., Ward Judicial Committee, Police Station, Land Revenue Office, or District Court).
    3. **Required Documentation (*आवश्यक कागजातहरू*):** Prescribed proof (e.g., *लालपुर्जा*, *नाता प्रमाणित*, boundary sketch).
    4. **Action Steps:** Ordered procedural workflow for victims and citizens.
* **One-Click Legal Petition & Draft Generator (*उजुरी तथा निवेदन ढाँचा*):**
  * Added `/api/generate_draft` endpoint in `backend/app.py` powered by `backend/draft_generator.py`.
  * Auto-populates standard Nepalese petition templates (Police FIR *जाहेरी दरखास्त* and Ward Dispute Application *निवेदन*) with exact statutory grounds and user facts for instant print/PDF export.
* **Devanagari Browser Voice Input (Accessibility):**
  * Integrated browser-native Web Speech API (`webkitSpeechRecognition` with `lang: 'ne-NP'`) into the React input interface.
  * Enables seamless voice-based legal queries for non-typists and rural citizens with zero backend latency overhead.
* **Multi-Domain Query Federation (Cross-Domain Retrieval):**
  * Enhanced `backend/domain_router.py` with `route_domains` to detect cross-cutting legal issues (e.g., Criminal + Land for forgery/fraud, Family + Criminal for domestic battery).
  * Automatically executes federated retrieval across multiple ChromaDB collections and BM25 indices simultaneously.
  * Synthesizes joint answers grounded across multiple Acts (e.g., penal sanctions from *मुलुकी अपराध संहिता* alongside land dispute remedies from *भूमिसम्बन्धी ऐन / मालपोत ऐन*).
  * Merges procedural authorities (Police Station + Ward Judicial Committee/Malpot) into a unified action roadmap.
* **Deliverable:** Hardened RAG pipeline with hybrid retrieval, multi-domain federation, procedural action cards, draft generator, and accessible voice input verified with full test suite (`scratch/test_phase8_features.py` and `scratch/test_federated_query.py`).

---

## Phase 9 — Documentation & Final Thesis Writing 🔄 *In Progress*

* **Final FYP Thesis Compilation:** TU IOE BCT IV/II standard format (5 Chapters):
  * **Chapter 1:** Introduction, problem statement, objectives, and scope.
  * **Chapter 2:** Literature review, comparative study of legal NLP, and RAG architectures.
  * **Chapter 3:** Methodology, chunking regex boundaries, Dual Guard mathematical formulation ($\tau_1=0.60, \tau_2=0.50$), Hybrid RRF search.
  * **Chapter 4:** Results & Discussion — ablation studies (Dense vs. Hybrid), ROC sensitivity analysis (AUC = 0.979), double-blind human legal evaluation ($\kappa = 0.806$), and latency profiling.
  * **Chapter 5:** Conclusion, ethical considerations, and future work.
* **System Architecture & Diagram Updates:** Finalized high-resolution flowcharts, UML sequence diagrams, ER diagrams, and RAG pipeline schemas.
* **Deliverable:** Complete TU IOE Final Year Project Thesis Report ready for external examiner review.

---

## Phase 10 — Final Defense & Project Submission

* Internal departmental mock presentation and evaluation review.
* Slide deck preparation highlighting problem relevance, architecture, mathematical rigor, and evaluation metrics.
* **Live System Demo:** End-to-end interactive demonstration featuring:
  * Bilingual query routing (Nepali Devanagari & English).
  * Dual Hallucination Guard noise rejection and drift warning.
  * Exact statutory citation cards.
  * Procedural guidance (*हदम्याद*) and petition drafting.
  * Native voice input.
* Final TU IOE submission (hard-bound thesis, code repository, and demonstration).
* Final Viva Defense before the Board of Examiners.
* **Deliverable:** Successful defense and project completion.

---

## Phase 11 — Future Scope & Long-Term Vision (Post-Defense)

* **Local Judicial Committee (*स्थानिय न्यायिक समिति*) Decision-Support:** Tailored workflow for Deputy Mayors and Ward Committees under Article 217 of the Constitution and the Local Government Operation Act 2074.
* **Supreme Court Precedent Search (*नेपाल कानुन पत्रिका - NKP*):** Ingestion and citation of landmark Supreme Court rulings (*नजिरहरू*).
* **Messaging Platform Deployment:** WhatsApp and Viber bot integration for direct public accessibility.
* **Automated Redaction & Privacy Engine:** Automated PII masking for sensitive domestic and criminal consultations.

---

## Updated Timeline Overview

| Phase | Approx. Window | Status |
|---|---|:---:|
| 0 – Ideation & Proposal | June 2026 | ✅ *Completed* |
| 1 – Setup & Requirement Analysis | June–July 2026 | ✅ *Completed* |
| 2 – Data Collection & Preprocessing | July–Aug 2026 | ✅ *Completed* |
| 3 – Vector Store & RAG Pipeline | Aug–Sept 2026 | ✅ *Completed* |
| 4 – Backend Development | Sept–Oct 2026 | ✅ *Completed* |
| 5 – Frontend Development | Oct–Nov 2026 | ✅ *Completed* |
| 6 – Integration & System Testing | Nov–Dec 2026 | ✅ *Completed* |
| 7 – Formal Evaluation & Benchmarking | Dec 2026–Jan 2027 | ✅ *Completed* |
| 8 – Advanced Enhancements (Hybrid Search, Action Guide, Drafts, Voice) | Jan–Feb 2027 | ✅ *Completed* |
| 9 – Documentation & Final Thesis Report | Feb 2027 | 🔄 *In Progress* |
| 10 – Final Defense & TU IOE Submission | Feb–March 2027 | ⏳ *Scheduled* |
| 11 – Future Vision (Nyayik Samiti, NKP, Messaging Bots) | Post-Defense | 🚀 *Future Scope* |

*(Adjust based on your actual semester calendar and evaluator checkpoints.)*

