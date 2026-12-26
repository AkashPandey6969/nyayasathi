# NyayaSathi — 180-Query Multi-Model Benchmark Report

**Generated (UTC):** `2026-12-19T15:15:45.844116+00:00`  
**Benchmark file:** `data/eval_set_180.json` (`180` new, non-overlapping queries: `60` criminal, `60` family, `60` land; `45` EN standard, `45` EN plain-language, `45` NE standard, `45` NE plain-language)  
**Retrieval setup (frozen once for all models):** `hybrid_federated`, `top_k=5`, Guard ① threshold = `0.6`  
**Generation settings (identical across models):** `temperature=0.1`, `seed=42`, `num_ctx=6144`, `num_predict=512`, `timeout=300s`, `think=False` (for `qwen3.5` / `gemma4`)  
**Hardware:** `NVIDIA GeForce RTX 4050 Laptop GPU` (`6,141 MiB` total / `5,921 MiB` free with E5 unloaded), `15.31 GiB` system RAM  

> **Important Methodological Note:** Semantic similarity, context post-similarity, inline section checks, and ungrounded-number flags are **automated proxy/review metrics**. They **do not replace human legal faithfulness auditing** (a stratified 30-query blind sheet `blind_audit_30_from_180.csv` with separate `blind_audit_key_30_from_180.json` is ready for human verification).

---

## 1. Retrieval Baseline on the 180 New Queries (Frozen Inputs)

Retrieval ran **once** so all 4 LLMs received **byte-identical** prompts and retrieved legal text.

| Slice | N | Routing Acc | Guard ① Pass | Recall@1 | Recall@3 | Recall@5 | MRR | Strict Hit (Prod) | Strict Hit (Raw) | Mean Rel. | Median Latency |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Overall** | 180 | 95.6% | 91.1% | 47.2% | 59.4% | 68.3% | 0.5453 | 66.1% | 68.3% | 0.6641 | 133 ms |
| Criminal | 60 | 96.7% | 96.7% | 63.3% | 71.7% | 80.0% | 0.6903 | 78.3% | 80.0% | 0.6687 | 136 ms |
| Family | 60 | 91.7% | 88.3% | 23.3% | 36.7% | 48.3% | 0.3231 | 48.3% | 48.3% | 0.6637 | 138 ms |
| Land | 60 | 98.3% | 88.3% | 55.0% | 70.0% | 76.7% | 0.6225 | 71.7% | 76.7% | 0.6599 | 128 ms |
| English | 90 | 93.3% | 83.3% | 37.8% | 46.7% | 55.6% | 0.4298 | 51.1% | 55.6% | 0.6409 | 120 ms |
| Nepali | 90 | 97.8% | 98.9% | 56.7% | 72.2% | 81.1% | 0.6607 | 81.1% | 81.1% | 0.6873 | 143 ms |
| Standard | 90 | 94.4% | 88.9% | 50.0% | 62.2% | 71.1% | 0.5780 | 67.8% | 71.1% | 0.6694 | 134 ms |
| Plain Language | 90 | 96.7% | 93.3% | 44.4% | 56.7% | 65.6% | 0.5126 | 64.4% | 65.6% | 0.6588 | 132 ms |

![Retrieval Baseline on 180 Queries](charts/01_retrieval_baseline_180.svg)

- **Failed Guard ① (`< 0.60`):** `16` / `180` queries
- **Routing misses:** `8` / `180` queries
- **Missed Recall@5:** `57` / `180` queries
- **Prompt length range:** `1605` – `8046` chars (context `788` – `7282` chars)

---

## 2. Overall LLM Comparison (All 180 Frozen Prompts)

| Model | Digest | Size (GiB) | GPU % | Cold Load | Median (s) | Mean (s) | P95 (s) | Tok/s | Mean Gold Sim | Mean Post-Sim | Lang Match | Inline Sec Leak | Ungrounded # | Abstain | Post-Guard Warn | Trunc | Err |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`qwen2.5:3b`** | `357c53fb65` | 2.16 | 100.0% | 12.4s | 3.71 | 4.36 | 7.72 | 77.1 | 0.8725 | 0.8705 | 69.4% | 21.7% | 1.1% | 10.6% | 0.0% | 30.6% | 0.0% |
| **`gemma4:e4b-it-qat`** | `ee66563712` | 2.92 | 100.0% | 10.1s | 1.49 | 1.95 | 4.63 | 52.7 | 0.9226 | 0.8481 | 96.7% | 1.7% | 0.0% | 13.9% | 0.0% | 0.6% | 0.0% |
| **`qwen3.5:4b`** | `d8b0f5e976` | 3.06 | 100.0% | 6.2s | 2.90 | 3.71 | 8.95 | 55.2 | 0.9101 | 0.8728 | 77.8% | 14.4% | 6.1% | 16.7% | 0.0% | 1.7% | 0.0% |
| **`qwen3.5:9b`** | `56671c2ab9` | 5.91 | 54.3% | 10.4s | 26.61 | 33.23 | 78.84 | 5.6 | 0.9213 | 0.8674 | 91.7% | 22.8% | 4.4% | 11.7% | 0.0% | 1.7% | 0.0% |

![Latency Comparison](charts/02_latency_comparison.svg)

![Semantic Similarity and Grounding](charts/03_semantic_similarity.svg)

![Automatic Quality and Policy Flags](charts/04_quality_flags_breakdown.svg)

![Memory and VRAM Profile](charts/06_memory_vram_profile.svg)

---

## 3. Exact Flag Counts (out of 180 Queries per Model)

| Model | Errors | Empty | Truncated | Thinking Leak | Lang Mismatch | Inline Sec Leak | Ungrounded # | Abstention | Repetition Loop | Post-Guard <0.50 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`qwen2.5:3b`** | 0 | 0 | 55 | 0 | 55 | 39 | 2 | 19 | 24 | 0 |
| **`gemma4:e4b-it-qat`** | 0 | 0 | 1 | 0 | 6 | 3 | 0 | 25 | 0 | 0 |
| **`qwen3.5:4b`** | 0 | 0 | 3 | 0 | 40 | 26 | 11 | 30 | 0 | 0 |
| **`qwen3.5:9b`** | 0 | 0 | 3 | 0 | 15 | 41 | 8 | 21 | 0 | 0 |

- **Raw language-mismatch root causes (inspected directly):**
  - `qwen2.5:3b` (`55/180`, all on English queries): replied in Nepali to English questions.
  - `qwen3.5:4b` (`40/180`, all on English queries): replied in Nepali to English questions.
  - `qwen3.5:9b` (`15/180`, all on English queries): replied in English with short inline Nepali terms.
  - `gemma4:e4b-it-qat` (`6/180`, all on Nepali queries): zero EN→NE flips; all 6 were Nepali queries returning the prompt's English abstention phrase verbatim.

---

## 4. Performance Breakdown by Language, Style & Domain

### 4.1 By Language (90 English / 90 Nepali)

| Model | Language | Gold Sim | Post-Sim | Lang Match | Inline Sec Leak | Ungrounded # | Abstain | Mean Prompt Tok | Max Prompt Tok | Mean Out Tok | Median (s) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen2.5:3b` | english | 0.8341 | 0.8586 | 38.9% | 15.6% | 1.1% | 21.1% | 2088.3 | 4926 | 300.4 | 6.39 |
| `qwen2.5:3b` | nepali | 0.9110 | 0.8824 | 100.0% | 27.8% | 1.1% | 0.0% | 3029.5 | 5805 | 252.9 | 3.65 |
| `gemma4:e4b-it-qat` | english | 0.9032 | 0.8201 | 100.0% | 0.0% | 0.0% | 20.0% | 1016.1 | 1941 | 66.0 | 1.27 |
| `gemma4:e4b-it-qat` | nepali | 0.9421 | 0.8761 | 93.3% | 3.3% | 0.0% | 7.8% | 1211.2 | 2466 | 98.5 | 1.70 |
| `qwen3.5:4b` | english | 0.8866 | 0.8514 | 55.6% | 13.3% | 7.8% | 27.8% | 1316.2 | 2636 | 142.4 | 2.58 |
| `qwen3.5:4b` | nepali | 0.9336 | 0.8943 | 100.0% | 15.6% | 4.4% | 5.6% | 1704.1 | 3648 | 201.1 | 3.71 |
| `qwen3.5:9b` | english | 0.9068 | 0.8402 | 83.3% | 23.3% | 6.7% | 16.7% | 1316.2 | 2636 | 135.3 | 22.66 |
| `qwen3.5:9b` | nepali | 0.9358 | 0.8946 | 100.0% | 22.2% | 2.2% | 6.7% | 1704.1 | 3648 | 194.8 | 33.14 |

### 4.2 By Query Style (90 Standard / 90 Plain-Language)

| Model | Style | Gold Sim | Post-Sim | Lang Match | Inline Sec Leak | Ungrounded # | Abstain | Median (s) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen2.5:3b` | standard | 0.8823 | 0.8750 | 73.3% | 20.0% | 1.1% | 13.3% | 3.51 |
| `qwen2.5:3b` | plain_language | 0.8628 | 0.8660 | 65.6% | 23.3% | 1.1% | 7.8% | 3.78 |
| `gemma4:e4b-it-qat` | standard | 0.9286 | 0.8486 | 95.6% | 1.1% | 0.0% | 14.4% | 1.39 |
| `gemma4:e4b-it-qat` | plain_language | 0.9167 | 0.8476 | 97.8% | 2.2% | 0.0% | 13.3% | 1.55 |
| `qwen3.5:4b` | standard | 0.9150 | 0.8742 | 78.9% | 13.3% | 7.8% | 16.7% | 2.90 |
| `qwen3.5:4b` | plain_language | 0.9051 | 0.8715 | 76.7% | 15.6% | 4.4% | 16.7% | 2.91 |
| `qwen3.5:9b` | standard | 0.9304 | 0.8677 | 94.4% | 20.0% | 2.2% | 11.1% | 24.35 |
| `qwen3.5:9b` | plain_language | 0.9123 | 0.8671 | 88.9% | 25.6% | 6.7% | 12.2% | 28.48 |

### 4.3 By Domain (60 Criminal / 60 Family / 60 Land)

| Model | Domain | Gold Sim | Post-Sim | Lang Match | Inline Sec Leak | Ungrounded # | Abstain | Median (s) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen2.5:3b` | criminal | 0.8722 | 0.8855 | 61.7% | 30.0% | 1.7% | 5.0% | 5.76 |
| `qwen2.5:3b` | family | 0.8672 | 0.8688 | 68.3% | 16.7% | 0.0% | 11.7% | 3.85 |
| `qwen2.5:3b` | land | 0.8782 | 0.8572 | 78.3% | 18.3% | 1.7% | 15.0% | 3.20 |
| `gemma4:e4b-it-qat` | criminal | 0.9297 | 0.8587 | 96.7% | 0.0% | 0.0% | 13.3% | 1.69 |
| `gemma4:e4b-it-qat` | family | 0.9122 | 0.8378 | 95.0% | 0.0% | 0.0% | 16.7% | 1.37 |
| `gemma4:e4b-it-qat` | land | 0.9260 | 0.8478 | 98.3% | 5.0% | 0.0% | 11.7% | 1.43 |
| `qwen3.5:4b` | criminal | 0.9206 | 0.8730 | 85.0% | 11.7% | 5.0% | 10.0% | 2.90 |
| `qwen3.5:4b` | family | 0.9076 | 0.8707 | 75.0% | 10.0% | 8.3% | 18.3% | 2.76 |
| `qwen3.5:4b` | land | 0.9020 | 0.8748 | 73.3% | 21.7% | 5.0% | 21.7% | 2.98 |
| `qwen3.5:9b` | criminal | 0.9278 | 0.8682 | 98.3% | 18.3% | 6.7% | 11.7% | 25.00 |
| `qwen3.5:9b` | family | 0.9162 | 0.8635 | 85.0% | 30.0% | 1.7% | 11.7% | 27.47 |
| `qwen3.5:9b` | land | 0.9201 | 0.8704 | 91.7% | 20.0% | 5.0% | 11.7% | 31.00 |

### 4.4 Domain × Language Heatmap

![Domain x Language Semantic Similarity Heatmap](charts/05_domain_language_heatmap.svg)

---

## 5. Retrieval-Hit vs. Retrieval-Miss Behavior (Abstention Calibration)

When the gold section is **retrieved** vs. **missed**, a grounded model should answer on hits and abstain more often on misses.

| Model | Gold Hit (N) | Hit Gold Sim | Hit Abstain % | Gold Miss (N) | Miss Abstain % | Guard① Passed (N) | Guard① Gold Sim |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`qwen2.5:3b`** | 123 | 0.8901 | 8.1% | 57 | 15.8% | 164 | 0.8762 |
| **`gemma4:e4b-it-qat`** | 123 | 0.9554 | 0.8% | 57 | 42.1% | 164 | 0.9293 |
| **`qwen3.5:4b`** | 123 | 0.9242 | 3.2% | 57 | 45.6% | 164 | 0.9130 |
| **`qwen3.5:9b`** | 123 | 0.9384 | 0.8% | 57 | 35.1% | 164 | 0.9244 |

---

## 6. Reproducibility & Artifacts

- **Benchmark SHA-256:** `e199f9ffe0d15e2a60032a56afd0208f47b9f1b6f4bc701364434764f82c61f0`
- **Frozen inputs SHA-256:** `7f9bcc9b398e0efd54fe3ff38b241c332e2cba5e34b038e5b6ae563b9ab4ce55`
- **Production prompt SHA-256:** `adb12ca77e2d7cbd196831fa807d5c2398b1a17814d18c88aaec7e1500a8db7f`
- **Raw data & scripts (`experiments/eval_180_comparison/`):**
  - `freeze_retrieval_180.py` / `frozen_retrieval_180.jsonl` / `retrieval_summary_180.json`
  - `run_eval_180.py` / `results_180.jsonl` / `load_times_180.jsonl`
  - `score_eval_180.py` / `scored_results_180.jsonl` / `metrics_summary_180.json`
  - `blind_audit_30_from_180.csv` & `blind_audit_key_30_from_180.json` (ready for human faithfulness scoring)
  - `generate_report_180.py` / `charts/*.svg` / `REPORT_180.md`

### Exact Commands
```powershell
.\.venv\Scripts\python.exe experiments\eval_180_comparison\freeze_retrieval_180.py
.\.venv\Scripts\python.exe experiments\eval_180_comparison\run_eval_180.py --num-ctx 6144
.\.venv\Scripts\python.exe experiments\eval_180_comparison\score_eval_180.py
.\.venv\Scripts\python.exe experiments\eval_180_comparison\generate_report_180.py
```

