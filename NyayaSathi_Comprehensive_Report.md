# NyayaSathi: Comprehensive Progress & Methodology Report
**Project Title:** Domain-Based Legal Assistant in Context of Nepal
**Team:** Akash Pandey, Arati Paudel, Mohit Bhatta, Shristi Shahi
**Date:** August 2026

---

## 1. Executive Summary
**NyayaSathi** is an advanced bilingual (Nepali/English) Retrieval-Augmented Generation (RAG) legal assistant designed specifically for the Nepalese legal system. This report details the comprehensive progress made to date, including the finalized local-first architecture, complex NLP preprocessing, and the successful ingestion of the entire legal corpus into a vector database.

### Project Status Overview
Currently, **Phase 1 (Project Setup & Architecture)**, **Phase 2 (Data Collection & NLP Preprocessing)**, and **Phase 3 (Vector Store Ingestion)** are fully **completed**, yielding a clean, metadata-tagged corpus of 2,423 legal chunks that have been successfully embedded and stored in the local ChromaDB. The project is now **in progress** on building **Phase 4 (RAG Pipeline & Backend Implementation)**, where the retrieval logic and local Ollama LLM integration will be constructed. Tasks that **will be done later** include **Phase 5 (Frontend User Interface)** and **Phase 6 (System Evaluation & Testing)** to validate accuracy against predefined legal benchmarks.

---

## 2. Phase 1: Project Setup & Architecture
The initial phase established a secure, privacy-focused environment tailored for handling sensitive legal documents.
- **LLM Transition:** Shifted from cloud-based APIs (Gemini) to **LLaMA 3.1 (8B) / Qwen 2.5 (7B)** via Ollama to ensure complete data privacy and local execution.
- **Embedding Model:** `intfloat/multilingual-e5-large` (Chosen for its superior cross-lingual semantic mapping between Nepali and English).
- **Database:** **ChromaDB** for high-performance vector retrieval.
- **Backend:** LangChain framework running on Python.

---

## 3. Phase 2: Data Collection & NLP Preprocessing
This phase focused on acquiring and intelligently structuring the raw legal texts.
- **Corpus Acquisition:** Digitized laws across three domains:
  - **Criminal:** Criminal Code 2074, Criminal Procedure Code, Evidence Act.
  - **Family:** Civil Code 2074 Part 2, Children's Act, Domestic Violence Act.
  - **Land:** Land Act 2021, Land Revenue Act, Land Acquisition Act.

### 3.1 Structural Parsing & Normalization Methodology
Unlike standard semantic chunking, legal texts require strict adherence to structural boundaries to maintain context.
- **Regex Boundary Detection:** Implemented custom logic to detect and split text exclusively by Nepalese legal markers: **Chapters (`पर[रि]च्छेद`)** and **Sections (`दफा`)**.
- **Normalization:** Applied **Unicode NFC Normalization** to resolve Devanagari font rendering issues and map legacy fonts (e.g., Preeti).
- **Metadata Tagging:** Every chunk was automatically tagged with its `domain`, `act_name`, `chapter`, and `section_number` to enable strict filtering during retrieval.

### 3.2 Chunking Algorithm
To optimize for the LLM's context window while preventing the loss of clauses spanning boundaries, a sliding window algorithm was used:
- **Target Size ($N$):** 450 tokens
- **Overlap ($O$):** 50 tokens
$$ \text{Chunk}_i = \text{Text}[i \times (N - O) : i \times (N - O) + N] $$

**Phase 2 Results:**
Our automated quality verification script confirmed the generation of **2,423 pristine chunks** (0 empty texts, 0 missing core metadata fields).
- Criminal: 538 chunks
- Family: 1,289 chunks
- Land: 596 chunks

---

## 4. Phase 3: Vector Store Ingestion (Recently Completed)
This phase involved converting the textual chunks into high-dimensional mathematical vectors and storing them for rapid retrieval.

### 4.1 Implementation Workflow
1. **Model Initialization (`embedding.py`):** Loaded `multilingual-e5-large` via the HuggingFace integration. We implemented a custom subclass to automatically prepend mandatory prefixes (`"passage: "` for indexing, `"query: "` for searching) to optimize the E5 model's performance.
2. **Database Population (`ingest_db.py`):** 
   - Initialized a persistent local ChromaDB instance (`chroma_db_data`).
   - Created three distinct collections to prevent cross-domain contamination during retrieval: `nyayasathi_criminal`, `nyayasathi_family`, and `nyayasathi_land`.
   - Processed the 2,423 JSON chunks in batches of 32 using CPU-based inference, successfully committing all data to the database.

---

## 5. Core Retrieval & Evaluation Mathematics
The system relies on rigorous mathematical foundations for both retrieval accuracy and safety.

### 5.1 Retrieval Metric: Cosine Similarity
When a user submits a query, it is embedded into a vector ($\mathbf{Q}$). ChromaDB retrieves the most relevant legal document vector ($\mathbf{D}$) by maximizing the Cosine Similarity:
$$ \text{Cosine Similarity} (Q, D) = \frac{\mathbf{Q} \cdot \mathbf{D}}{\|\mathbf{Q}\| \|\mathbf{D}\|} = \frac{\sum_{i=1}^{n} Q_i D_i}{\sqrt{\sum_{i=1}^{n} Q_i^2} \sqrt{\sum_{i=1}^{n} D_i^2}} $$
*(Where $n=1024$, the dimension of our chosen embedding model).*

### 5.2 Dual Hallucination Guard Mechanism
To ensure absolute legal accuracy, we defined strict similarity thresholds:
1. **Pre-LLM Guard:** If $\text{Cosine Similarity} (Q, D) < 0.6$, the system rejects the retrieval and informs the user that relevant law was not found, preventing the LLM from hallucinating.
2. **Post-LLM Guard:** The LLM's generated output is re-embedded and compared against the original context. If similarity $< 0.5$, the output is flagged for human review.

### 5.3 System Evaluation Metrics
The final system will be benchmarked against an 18-query evaluation set using:
- **Citation Accuracy Target (≥80%):**
  $$ \text{Accuracy} = \left( \frac{\text{Correct Citations}}{\text{Total Queries}} \right) \times 100 $$
- **BERTScore F1 Target (≥0.75):** To measure semantic equivalence against a human-expert baseline.
  $$ F_1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}} $$

---

## 6. Key Challenges & Innovations Overcome
During the development of Phases 1–3, the team successfully engineered solutions for several complex, domain-specific technical hurdles:

1. **Handling Devanagari & Legacy Fonts:** Nepalese legal texts often suffer from broken encodings and legacy font formatting (e.g., Preeti). We implemented strict **Unicode NFC Normalization** across the entire pipeline to resolve font-rendering issues and ensure accurate tokenization before the embedding phase.
2. **Context-Aware Legal Chunking:** Standard semantic chunking algorithms (like Langchain's RecursiveCharacterTextSplitter) blindly cut text, which destroys legal context by splitting clauses apart. We innovated by building a custom regex parser that strictly respects Nepalese legal boundaries—specifically **Chapters (`पर[रि]च्छेद`)** and **Sections (`दफा`)**—ensuring the LLM always receives full, unbroken legal thoughts.
3. **Model Prefix Engineering:** To achieve state-of-the-art multilingual semantic mapping, we selected the `intfloat/multilingual-e5-large` model. However, this model strictly requires input prefixing to differentiate between database ingestion (`"passage:"`) and user queries (`"query:"`). We engineered a custom Python subclass over Langchain's embedding pipeline to dynamically intercept and inject these prefixes, optimizing the model's performance without altering the core framework.

---

## 7. Next Steps (Phase 4 & 5)
With the vector database fully populated, the immediate next objectives are:
- **Retrieval Pipeline Assembly:** Write the router to direct user queries to the correct ChromaDB collection and fetch the top-k results.
- **LLM Integration:** Connect the retrieval pipeline to the local Ollama instance (LLaMA 3.1) to generate conversational answers.
- **FastAPI Backend:** Wrap the pipeline in a REST API for the frontend to consume.
