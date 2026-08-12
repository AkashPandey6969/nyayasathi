# NyayaSathi — Full Project Phase Plan
### Domain-Based Legal Assistant in Context of Nepal
**Team:** Akash Pandey (SEC079BCT005) · Arati Paudel (SEC079BCT008) · Mohit Bhatta (SEC079BCT020) · Shristi Shahi (SEC079BCT030)
**Timeline:** June 2026 – March 2027 (TU IOE BCT Final Year Project)

---

## Phase 0 — Ideation & Proposal ✅ *Completed*
- Evaluated multiple project concepts (legal assistant, mental health chatbot, traffic AI, NEPSE sentiment, etc.) against novelty/feasibility/impact/TU-IOE-fit.
- Selected NyayaSathi as highest-scoring concept.
- Wrote and submitted proposal: *"Domain Based Legal Assistant In Context Of Nepal"* in TU IOE BCT IV/I format — 5 chapters, IEEE references, system flowchart, UML use case, ER diagram, Gantt appendix, cost estimation.
- **Deliverable:** Approved FYP proposal.

---

## Phase 1 — Project Setup & Requirement Analysis ✅ *Completed*
- GitHub org + Git Flow branching (main/dev/feature, PR templates, branch protection).
- WSL2 dev environment, folder scaffolding, `.gitignore` for `data/raw`, `data/extracted`.
- Finalized tech stack: multilingual-e5-large embeddings (LaBSE fallback), ChromaDB, LangChain, Gemini 2.5 Flash, FastAPI, PostgreSQL, React+Tailwind, Docker+GitHub Actions.
- Defined evaluation targets: citation accuracy ≥80%, BERTScore F1 ≥0.75, bilingual correctness ≥95%, 18-query eval set.
- **Deliverable:** Working repo, environment, architecture diagrams, methodology doc.

---

## Phase 2 — Data Collection & Preprocessing ✅ *Completed*
- Scrape/compile legal corpus:
  - Criminal: Criminal Code 2074, Criminal Procedure Code 2074, Evidence Act 2031
  - Family/Civil: Civil Code 2074 Part 2, Children's Act 2075, Domestic Violence Act 2066
  - Land: Land Act 2021, Land Revenue Act 2034, Land Acquisition Act 2034
  - Supreme Court judgments
- PDF/text extraction via PyMuPDF, pdfplumber, BeautifulSoup.
- Unicode NFC normalization for Devanagari text.
- दफा/Section-marker regex-based structure-aware chunking (256–512 tokens, ~50-token overlap).
- Metadata tagging: domain / act / chapter / section / language / source.
- Failed-parse logging for manual review.
- **Deliverable:** Clean, chunked, metadata-tagged corpus ready for ingestion.
-

---

## Phase 3 — Vector Store & RAG Pipeline ✅ *Completed*
- Ingest chunks into ChromaDB across 3 domain collections (`nyayasathi_criminal`, `nyayasathi_family`, `nyayasathi_land`), cosine similarity space.
- Embed with multilingual-e5-large (LaBSE fallback for edge cases).
- Build retrieval logic: domain routing → top-k retrieval → context assembly.
- Implement **dual hallucination guard**:
  - Guard ①: pre-LLM cosine threshold ≥0.6 (reject low-relevance retrieval)
  - Guard ②: post-generation re-embedding cosine check (<0.5 triggers flag/regeneration)
- **Latency Management:** Implement asynchronous generation/validation or a lightweight fallback embedding model for Guard ② to prevent blocking and mitigate latency spikes during regeneration.
- Integrate Gemini 2.5 Flash for generation (finalize vs. Ollama/LLaMA 3.1 8B decision based on TU evaluator feedback).
- **Deliverable:** Working RAG core with citation-grounded responses across all 3 legal domains.

---

## Phase 4 — Backend Development 🔄 *In Progress (current focus)*
- FastAPI service layer: query endpoint, domain classifier, session handling.
- PostgreSQL schema: users, query logs, feedback, citation records.
- Auth (if needed), rate limiting, logging.
- Dockerize backend; set up GitHub Actions CI/CD.
- **Challenge - Nepali Language Generation:** Ensure strict system prompts (potentially testing Qwen 2.5 vs LLaMA) to prevent the local LLM from code-switching or hallucinating grammar in the low-resource Nepali context.
- **Challenge - Hardware/Memory Constraints:** Manage memory offloading (e.g., using 4-bit GGUF quantization) to run both `multilingual-e5-large` and the local LLM concurrently without triggering Out-Of-Memory (OOM) crashes on WSL2.
- **Challenge - Strict Citation Grounding:** Programmatically pass exact chunk metadata directly from the backend retrieval logic to the frontend to avoid LLM-hallucinated citations.
- **Deliverable:** Deployable backend API serving the RAG pipeline.

---

## Phase 5 — Frontend Development
- React.js + Tailwind bilingual chat interface (Nepali/English toggle).
- Citation display (act/section/source per answer).
- **Challenge - Strict Citation Grounding UI:** Ensure citations are rendered strictly from the backend's explicit metadata payload (Act, Chapter, Section), rather than parsing them from the LLM's generative text output, guaranteeing legal accuracy.
- Query history, feedback capture (thumbs up/down) for eval iteration.
- **Deliverable:** Usable web UI connected to backend.

---

## Phase 6 — Integration & System Testing
- End-to-end integration: frontend ↔ backend ↔ vector store ↔ LLM.
- Unit tests (chunking, retrieval, guard thresholds), integration tests (API), UI testing.
- Load/latency testing for response times, specifically profiling the dual hallucination guard overhead.
- **Challenge - Dual Hallucination Guard Latency:** Optimize FastAPI for asynchronous streaming and mitigate the massive latency spikes caused by the post-generation re-embedding check (Guard ②). Consider streaming partial drafts or using a lightweight fallback embedding model just for the guard.
- **Deliverable:** Stable, integrated system passing test suite.
-

---

## Phase 7 — Evaluation
- Run 18-query bilingual eval set across all 3 domains.
- Measure citation accuracy (≥80% target), BERTScore F1 (≥0.75 target), bilingual correctness (≥95% target).
- Human evaluation for legal correctness (ideally with a law student/advisor review).
- Error analysis on failed-parse and low-confidence-guard cases; iterate chunking/retrieval as needed.
- **Deliverable:** Evaluation report with quantitative results vs. targets.

---

## Phase 8 — Documentation & Report Writing
- Final FYP report: update methodology, add results/evaluation chapters, limitations, future work.
- Update system diagrams (flowchart, RAG pipeline, ER diagram) to reflect final implementation.
- Prepare user manual / API docs.
- **Deliverable:** Complete FYP report draft ready for internal review.

---

## Phase 9 — Final Defense & Submission
- Internal mock presentation/review.
- Prepare slides + live demo (bilingual queries across all 3 domains, showing citation grounding + guard behavior).
- Final TU IOE submission (report + code + demo).
- Viva/defense.
- **Deliverable:** Submitted FYP, successful defense.

---

## Suggested Timeline Overview

| Phase | Approx. Window |
|---|---|
| 0 – Proposal | June 2026 ✅ |
| 1 – Setup | June–July 2026 ✅ |
| 2 – Data Pipeline | July–Aug 2026 ✅ |
| 3 – RAG Pipeline | Aug–Sept 2026 ✅ |
| 4 – Backend | Sept–Oct 2026 🔄 |
| 5 – Frontend | Oct–Nov 2026 |
| 6 – Integration/Testing | Nov–Dec 2026 |
| 7 – Evaluation | Dec 2026–Jan 2027 |
| 8 – Documentation | Jan–Feb 2027 |
| 9 – Defense/Submission | Feb–March 2027 |

*(Adjust based on your actual semester calendar and evaluator checkpoints.)*
