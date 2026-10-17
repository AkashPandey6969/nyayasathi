# NyayaSathi: Technical Defense & Methodology Clarifications
### Formal Examiner Review & Evaluation Defense Document

---

## 1. Hardware, Runtime Environment & Model Specifications

Latency benchmarks and pipeline profiling figures are intrinsically tied to the underlying computation hardware, quantization schemes, and memory bandwidth. The profiling metrics reported in Phase 6 were conducted under the following exact environment:

| Specification | Details / Configuration |
|---|---|
| **Host Processor (CPU)** | AMD Ryzen 5 5500U (6 Cores, 12 Threads, Base 2.1 GHz, Boost up to 4.0 GHz) |
| **System Memory (RAM)** | 8.0 GB DDR4 (7.35 GB usable physical memory) |
| **Graphics Processing Unit (GPU)** | Integrated AMD Radeon™ Graphics (Shared VRAM) |
| **Acceleration Framework** | **CPU-Only Inference** for PyTorch (`torch.cuda.is_available() == False`) |
| **Operating System** | Windows 11 Home (64-bit), Python 3.12.x |
| **Local LLM Engine** | **Ollama** running locally on host (`http://localhost:11434`) |
| **Primary LLM Model** | `llama3.1:latest` (8.03 Billion parameters, 4-bit Quantized `q4_0`, ~4.7 GB footprint) |
| **Inference Parameters** | `temperature = 0.1`, `stream = False`, `num_predict = 512` |
| **Cloud LLM Fallback** | Google Gemini 2.5 Flash / Gemini 2.0 Flash (via official `google-genai` SDK) |
| **Embedding Model** | `intfloat/multilingual-e5-large` (560M parameters, 1024-dimensional dense vectors) |
| **Vector Database** | **ChromaDB v0.6+** persistent local storage, HNSW index in Cosine Distance space |

> **Significance for Latency Analysis:** Because inference and vector operations run on consumer-grade laptop CPU cores without discrete CUDA tensor acceleration, the ~4.09s LLM generation time and ~2.92s Guard ② context re-embedding time reflect pure CPU execution constraints. Guard ② optimization (re-using precomputed 1024-dim Chroma document embeddings) reduced pipeline overhead by over 1.0s.

---

## 2. Sample Size & Benchmark Methodology

A clear distinction must be maintained between **functional software tests** and **statistical latency profiling**:

* **Automated Test Suite ($N = 20$):**
  * Built with `pytest 9.1` and `pytest-asyncio`.
  * These 20 test cases are **deterministic unit and contract integration tests**. Their sole purpose is asserting software correctness: verifying FastAPI routing, Unicode NFC Devanagari normalization, regex boundary splitting, threshold boolean logic, and error-handling fallbacks. They do not represent latency benchmarks.
* **Latency Profiling Suite ($N = 10$ queries):**
  * Executed via `profile_system.py` across 10 structured queries:
    * **Criminal Domain:** 3 queries (2 Devanagari Nepali, 1 English).
    * **Family/Civil Domain:** 3 queries (2 Devanagari Nepali, 1 English).
    * **Land Domain:** 3 queries (2 Devanagari Nepali, 1 English).
    * **Out-of-Scope Control Query:** 1 query (*"काठमाडौँको मौसम कस्तो छ आज?"*).
  * **Profiling Results:**
    * **Passed Legal Queries ($N = 9$):** Reached end-to-end execution. Produced the mean latency of **7,750.4 ms** (Retrieval: 727.3 ms, LLM: 4096.0 ms, Guard ②: 2927.0 ms).
    * **Rejected Query ($N = 1$):** Successfully caught and halted at Pre-LLM Guard ① in **< 15 ms**, saving full LLM computation.
* **Academic Scope:** This $N = 9$ dataset serves as an **engineering diagnostic baseline** to identify architectural bottlenecks (such as Guard ② re-embedding cost). A statistically comprehensive benchmark ($N \ge 50$) under varied concurrent load will be conducted in **Phase 7**.

---

## 3. Separation of Functional Pass Rate vs. Legal Answer Correctness

An engineering report must never conflate functional code compliance with domain-specific factual correctness:

* **What the 100% Pass Rate (20/20) Proves:**
  * The FastAPI service, database connections, and middleware conform to API contracts without exceptions or unhandled runtime crashes.
  * Structural boundary splitting correctly isolates Chapters (`परिच्छेद`) and Sections (`दफा`).
  * Unicode normalization ensures Devanagari characters are stored in standard NFC form.
  * Threshold comparisons accurately trigger error messages and warning flags when mathematical criteria are met.
* **What the 100% Pass Rate Does NOT Prove:**
  * It does **not** prove that the legal conclusions drawn by the LLM are legally sound, complete, or free from misinterpretation.
* **Protocol for Legal Quality Evaluation (Phase 7):**
  Legal answer quality is evaluated separately using:
  1. **18-Query Bilingual Benchmark Set:** Reference queries with expert-annotated ground-truth legal sections.
  2. **Automated NLP Metric (BERTScore F1 $\ge 0.75$):** Evaluated against reference legal answers formulated by legal researchers.
  3. **Citation Precision & Recall ($\ge 80\%$ Target):** Checking whether the retrieved sections match the ground-truth statutes.
  4. **Human Evaluation:** Qualitative scoring (Correctness, Completeness, Clarity) by Nepalese legal practitioners or law students using the system's `/api/feedback` interface.

---

## 4. Empirical Justification of Guard Thresholds ($\tau_1 = 0.60$ and $\tau_2 = 0.50$)

The dual-threshold values were selected based on empirical validation experiments conducted during vector space calibration in Phase 3:

```
[User Query] 
     │
     ▼
[Chroma Retrieval] ──► Cosine Similarity (S_pre)
                             │
            ┌────────────────┴────────────────┐
            ▼                                 ▼
     S_pre < 0.60                      S_pre ≥ 0.60
   [REJECT Query]                   [Proceed to LLM]
  (Out-of-Scope / Noise)                      │
                                              ▼
                                       [LLM Output]
                                              │
                                              ▼
                                Context Re-embedding (S_post)
                                              │
                             ┌────────────────┴────────────────┐
                             ▼                                 ▼
                      S_post < 0.50                     S_post ≥ 0.50
                   [FLAG Drift Alert]                 [Verified Answer]
```

### Pre-LLM Guard ①: $\tau_1 = 0.60$
* **Metric:** Cosine similarity $S = 1.0 - \text{Cosine Distance}$ computed by `multilingual-e5-large` with `"query: "` and `"passage: "` prefixes.
* **Empirical Observations:**
  * Non-legal queries, casual chitchat, and general conversational inputs consistently scored in the range of **$0.38 - 0.54$** against legal statutes.
  * Relevant statutory queries (e.g., divorce grounds, robbery penalties, tenancy rights) scored between **$0.63$ and $0.86$**.
  * **Threshold Sensitivity:**
    * At $\tau_1 = 0.70$: Resulted in high **False Rejections (False Negatives)** on colloquial phrasing (e.g., natural Nepali queries missing formal legal jargon).
    * At $\tau_1 = 0.50$: Admitted excessive **False Positives** (unrelated queries retrieved loosely related legal clauses).
    * **Conclusion:** $\tau_1 = 0.60$ is the empirical inflection point that cleanly separates legal intent from noise.

### Post-LLM Guard ②: $\tau_2 = 0.50$
* **Metric:** Cosine similarity between the embedding of the retrieved context and the embedding of the generated response.
* **Empirical Observations:**
  * Generative answers rephrase, translate, or summarize statutory text into user-friendly prose, naturally reducing strict lexical alignment. A faithful legal explanation typically yields a semantic cosine similarity of **$0.58 - 0.78$**.
  * Hallucinated or evasive responses (e.g., reverting to external knowledge or rambling) cause the vector to drift significantly away from the statutory passage, falling below **$0.48$**.
  * **Conclusion:** Setting $\tau_2 = 0.50$ flags severe semantic divergence without penalizing legitimate syntactic rewrites.

---

## 5. Citation Verification Methodology

To prevent the common RAG failure mode of LLMs inventing plausible-sounding but non-existent sections, NyayaSathi utilizes **Programmatic Citation Grounding**:

1. **System Prompt Constraint:**
   The LLM prompt strictly instructs:
   > *"DO NOT mention Act names, Chapter numbers, or Section (दफा) numbers in your response. Citations will be provided automatically by our system."*
2. **Metadata-Bound Extraction:**
   When vector retrieval returns the top-$k$ legal chunks, their statutory metadata (`act_name`, `chapter`, `section_number`, `domain`) is extracted directly from the verified database records:
   ```python
   # Deterministic packaging from verified corpus metadata
   citations.append({
       "domain": meta.get("domain"),
       "act_name": meta.get("act_name"),
       "chapter": meta.get("chapter"),
       "section_number": meta.get("section_number")
   })
   ```
3. **Corpus Audit Verification:**
   All 2,423 chunks in the underlying ChromaDB collections (`nyayasathi_criminal`, `nyayasathi_family`, `nyayasathi_land`) were extracted directly from official Nepal Law Commission acts and audited via automated regex scripts (`audit_all.py`), ensuring that every citation presented in the UI corresponds to a genuine, existing statutory section.

---

## 6. Critical Limitations of Cosine-Based Hallucination Guards

In academic defenses and formal project reports, it is essential to openly acknowledge theoretical and architectural limitations:

### The Semantic Closeness vs. Factual Truth Problem
* **Cosine similarity measures vector topical proximity, NOT propositional or factual truth.**
* Dense embedding models map sentences sharing semantic domains to nearby coordinates in vector space. Consequently, an answer can remain topically close to the source text while stating a factually inverted or dangerous falsehood.

### Concrete Failure Scenarios in Legal RAG:

1. **Numerical and Penalty Inversion:**
   * *Statute:* "The offender shall be punished with imprisonment for a term not exceeding **three years** or a fine of up to **thirty thousand rupees**."
   * *Hallucinated LLM Answer:* "The offender shall be punished with imprisonment for up to **ten years** or **life imprisonment**."
   * *Guard ② Vulnerability:* The embedding of the hallucinated answer remains heavily saturated with terms like *punished*, *imprisonment*, *offender*, and *years*. As a result, its cosine similarity to the context remains high ($\approx 0.72$), **evading detection by Guard ②**.
2. **Negation Blindness:**
   * Dense embeddings frequently exhibit insensitivity to small grammatical tokens like *not*, *prohibited*, or *except*.
   * Stating that an act is *"permitted without court approval"* vs. *"not permitted without court approval"* produces subtle vector displacement that may not breach the $0.50$ threshold.
3. **Cross-Section Conflation:**
   * When top-$k$ retrieval returns multiple adjacent sub-sections, the LLM may mistakenly attribute an exception from sub-section (2) to the general rule in sub-section (1). Cosine similarity will remain high because all tokens belong to the retrieved passage.

### Roadmap for Mitigating These Limitations (Future Work):
* **Natural Language Inference (NLI):** Implementing an entailment verification layer (e.g., DeBERTa-v3 NLI fine-tuned on legal text) that classifies the relationship between context premises and answer hypotheses as *Entailment*, *Neutral*, or *Contradiction*.
* **Rule-Based Entity & Number Extraction:** Extracting all numerical figures, years, and fines from both the context and the generated response to programmatically check for quantity discrepancies before presenting the output to the user.
