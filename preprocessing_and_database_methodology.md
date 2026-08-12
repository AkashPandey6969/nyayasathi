## 1. Data Preprocessing and Cleaning

The initial data extraction from PDF sources resulted in raw text files containing legacy encodings, PDF artifacts, and noise. A robust preprocessing pipeline was developed to ensure data quality before vectorization.

### 1.1 Font Normalization
A significant portion of older legal documents in Nepal utilizes legacy ASCII-mapped fonts (such as Preeti). Because modern Large Language Models (LLMs) and tokenizers are trained exclusively on Unicode, legacy fonts are interpreted as meaningless English strings (e.g., `sfg'g` instead of `कानुन`). We implemented a custom mapping script to convert all legacy Preeti characters into standard **UTF-8 Devanagari** and applied NFC (Normalization Form C) to ensure consistent byte representations across the corpus.

### 1.2 Noise and Artifact Removal
Legal PDFs frequently contain headers, footers (e.g., website watermarks), page numbers, and amendment footnotes (e.g., "थपिएको", "खारेज"). To remove these, we employed Regular Expressions (Regex) utilizing specific flags:
*   **Multiline Flag (`(?m)`):** Used to evaluate the start (`^`) and end (`$`) of every individual line, rather than just the beginning and end of the document.
*   **Ignore Case Flag (`(?i)`):** Used to capture all case variations of English watermarks (e.g., `www.lawcommission.gov.np`).
Removing these footnotes and artifacts was critical to preventing semantic disruption within the legal text chunks.

---

## 2. Structural Chunking and Metadata Injection

To optimize the text for Retrieval-Augmented Generation (RAG), the corpus was segmented into smaller chunks. Rather than using arbitrary character counts, we implemented a **Structure-Aware Chunking Strategy**.

### 2.1 Boundary-Preserving Segmentation
Using Regex with the Multiline flag, the pipeline scans the document and splits the text exclusively at natural legal boundaries, specifically Chapters (`परिच्छेद`) and Sections (`दफा`). This ensures that related legal clauses and exceptions remain grouped together, preserving the legal context.

### 2.2 Token Optimization
When a specific section exceeded the capacity of our embedding model, it was sub-chunked using a strict **500-token limit** with a 50-token overlap. This limit was chosen for three reasons:
1.  **Model Constraint:** The `multilingual-e5-large` model has a hard maximum sequence length of 512 tokens; anything larger is silently truncated.
2.  **Semantic Density:** Smaller chunks prevent "semantic dilution," ensuring the resulting vector represents a single, focused legal concept rather than a messy average of an entire chapter.
3.  **Hardware Constraints:** Feeding 500-token chunks into the context window of a locally hosted LLM (e.g., LLaMA 3.1) ensures the system remains within the memory limits of WSL2, preventing Out-Of-Memory (OOM) crashes during generation.

### 2.3 Metadata Injection for Strict Citation Grounding
As the text is chunked, a state-machine injects a JSON metadata dictionary into every chunk. This metadata tracks the `domain`, `act_name`, `chapter`, and `section_number`. By permanently attaching this metadata to the text, the FastAPI backend can programmatically pass the exact legal citation to the frontend, successfully preventing the LLM from hallucinating fake laws or section numbers.

---

## 3. Vector Database and Embedding Architecture

Once processed, the structured chunks are stored and indexed using **ChromaDB**, an open-source vector database. 

### 3.1 The Multilingual-E5-Large Model
We utilized `intfloat/multilingual-e5-large` to generate 1,024-dimensional vectors for each chunk. This model was explicitly chosen for its **cross-lingual capabilities**. Because it maps roughly 100 languages into the same semantic space, the Nepali word `कानुन` and the English word `Law` share near-identical mathematical representations. This allows users to query the database in English and accurately retrieve Nepali laws.
*   **Implementation Detail:** The E5 model requires specific text prefixes to function accurately. We implemented a custom LangChain wrapper (`E5HuggingFaceEmbeddings`) to automatically inject `"passage: "` before database chunks and `"query: "` before user queries.

### 3.2 Spatial Geometry and Cosine Similarity
Unlike relational databases (SQL) that rely on exact keyword matches, ChromaDB organizes data using spatial geometry. It plots the 1,024-dimensional vectors in space and uses **Cosine Similarity** to measure the angle between a user's query vector and the document vectors. To optimize this math, all embeddings were normalized to a length of 1.0 (`normalize_embeddings=True`). 
*   **Guard ① (Anti-Hallucination):** We established a strict pre-LLM Cosine Similarity threshold of `≥ 0.6`. If no retrieved vector meets this mathematical threshold, the system aborts the generation to prevent hallucinated answers based on irrelevant text.

### 3.3 Hybrid Search (Metadata Filtering)
To further improve retrieval accuracy and speed, the vectors are isolated into distinct domain collections (e.g., `nyayasathi_criminal`, `nyayasathi_family`). When querying the database, we use **Hybrid Search**—combining the mathematical Cosine Similarity search with hard metadata filtering (e.g., `WHERE domain == 'family'`). This guarantees that a query regarding a divorce settlement cannot accidentally retrieve mathematically similar text from a criminal or land act.
