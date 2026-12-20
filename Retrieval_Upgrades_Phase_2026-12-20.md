# NyayaSathi — Retrieval & Generation Upgrades Log (2026-12-20)

**Date:** `2026-12-20` (NPT / UTC+5:45)  
**Git Branch:** `exp/retrieval-upgrades` (branched from `exp/model-comparison` commit `4e6893e`)  
**Commit Hash:** `56e4409` (`21` files, `5,400` insertions, `0` secrets)  
**Safety Status:** `main`, annotated tag `v1-baseline`, existing `data/eval_set_*.json`, `nyayasathi.db`, and production `chroma_db_data/` were **not modified**.  
**Hardware:** `NVIDIA GeForce RTX 4050 Laptop GPU` (`6,141 MiB` total / `5,921 MiB` free idle), `15.31 GiB` RAM, `88.25 GB` free disk on `C:`  
**Training / Epochs:** **`0` epochs** (pure RAG — all embedding, reranker, and LLM weights are pretrained and frozen)

---

## 1. Executive Summary

Starting from yesterday's 180-query benchmark (`REPORT_180.md`), retrieval — not the LLM — was the main bottleneck (**`68.3%`** Recall@5 overall, **`48.3%`** on Family, **`55.6%`** on English). Today we ran a controlled, reproducible ablation across **EN → NE query translation**, **dual-query RRF fusion**, **multilingual cross-encoder reranking**, **OCR/chunk diagnostics**, **a `2×2` prompt × retrieval test**, and a **live co-resident GPU VRAM check**.

### Headline Results (`data/eval_set_180.json` + `data/hard_negatives_24.json`)

| Metric | Baseline (`REPORT_180` / `qwen2.5:3b`) | Previous Best (`gemma4` V1 + Orig Ctx) | Today's Winner (`F_dual_rerank` + `gemma4` V1) | Delta vs. Baseline |
| :--- | ---: | ---: | ---: | ---: |
| **Routing Accuracy** | `95.6%` (`172/180`) | `95.6%` | **`97.2%`** (`175/180`) | **`+1.6 pts`** |
| **Recall@1** | `47.2%` | `47.2%` | **`76.1%`** | **`+28.9 pts`** |
| **Recall@3** | `59.4%` | `59.4%` | **`84.4%`** | **`+25.0 pts`** |
| **Recall@5** | `68.3%` (`123/180`) | `68.3%` | **`85.0%`** (`153/180`) | **`+16.7 pts`** |
| **MRR** | `0.5453` | `0.5453` | **`0.8014`** | **`+0.2561`** |
| **English `R@5`** | `55.6%` | `55.6%` | **`78.9%`** | **`+23.3 pts`** |
| **Nepali `R@5`** | `81.1%` | `81.1%` | **`91.1%`** | **`+10.0 pts`** |
| **Family `R@5`** | `48.3%` | `48.3%` | **`76.7%`** | **`+28.3 pts`** |
| **Criminal `R@5`** | `80.0%` | `80.0%` | **`88.3%`** | **`+8.3 pts`** |
| **Land `R@5`** | `76.7%` | `76.7%` | **`90.0%`** | **`+13.3 pts`** |
| **Hard-Neg ROC-AUC** | `0.7435` (E5) | `0.7435` (E5) | **`0.9443`** (Reranker) | **`+0.2008`** |
| **Hard-Neg Specificity** | `25.0%` (E5 @ `0.60`) | `25.0%` (E5 @ `0.60`) | **`91.7%`** (`22/24` @ `0.50`) | **`+66.7 pts`** |
| **End-to-End Gold Sim** | `0.8725` (`qwen2.5:3b`) | `0.9226` | **`0.9356`** (`0.9493` on hits) | **`+0.0631`** |
| **Language Match** | `69.4%` (`qwen2.5:3b`) | `96.7%` | **`96.7%`** (`174/180`) | **`+27.3 pts`** |
| **Inline Section Leak ↓** | `21.7%` (`39/180`) | `1.7%` (`3/180`) | **`1.1%`** (`2/180`) | **`-20.6 pts`** |
| **Ungrounded # Flag ↓** | `1.1%` (`2/180`) | `0.0%` (`0/180`) | **`0.0%`** (`0/180`) | **`-1.1 pts`** |
| **Truncated / Rep. Loops** | `55` / `24` (`qwen2.5:3b`) | `1` / `0` | **`0` / `0`** | **Eliminated** |
| **Hit / Miss Abstention** | `8.1%` / `15.8%` | `0.8%` / `42.1%` | **`0.7%` (`1/153`) / `33.3%` (`9/27`)** | Calibrated |
| **Median Gen Latency** | `3.71 s` (`qwen2.5:3b`) | `1.50 s` | **`1.57 s`** (`691 ms` retr+rerank) | **`2.4×` faster** |

> **Important Note:** Automated similarity scores, language checks, section-leak checks, and numeric flags are **proxy/review metrics**, not human legal faithfulness verdicts. Scoring `experiments/eval_180_comparison/blind_audit_30_from_180.csv` remains pending before switching production defaults.

---

## 2. Pipeline Architecture Tested Today

```mermaid
flowchart LR
    Q["User Query (EN or NE)"] --> T{"Is English?"}
    T -- Yes --> TR["gemma4:e4b-it-qat EN→NE Translation (~0.75s median)"]
    T -- No --> H1["Hybrid Search (E5 Dense + BM25 + RRF, top_k=20)"]
    TR --> H2["Dual Hybrid Search (EN top-20 + NE top-20)"]
    H1 --> R["BAAI/bge-reranker-v2-m3 (FP16 CUDA, top-20 → top-5)"]
    H2 --> F["Dual RRF Fusion (k=60, top-20)"]
    F --> R
    R --> G{"Guard ①: Reranker Score ≥ 0.50?"}
    G -- No --> AB["Abstain (Out-of-Domain / Unsupported)"]
    G -- Yes --> L["gemma4:e4b-it-qat + V1 Prompt (num_ctx=6144, temp=0.1)"]
    L --> OUT["Grounded Answer + Auto Citations"]
```

---

## 3. Environment & Setup Verified

- **New Branch:** `exp/retrieval-upgrades` created from `exp/model-comparison` (`4e6893e`).
- **Pre-installed packages verified (zero installs required):** `transformers`, `sentence_transformers`, `torch`, `sklearn`.
- **Models already on Ollama:** `qwen2.5:3b` (`1.9 GB`), `qwen3.5:4b` (`3.3 GB`), `gemma4:e4b-it-qat` (`6.1 GB`), `qwen3.5:9b` (`6.6 GB`).
- **New HuggingFace model downloaded today:** `BAAI/bge-reranker-v2-m3` (`2m24s` download, cached at `C:\Users\amitk\.cache\huggingface\hub\models--BAAI--bge-reranker-v2-m3\snapshots\953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e`).
- **Evaluation datasets:**
  - `data/eval_set_180.json`: `180` in-domain queries (`60` criminal, `60` family, `60` land; `90` EN, `90` NE; `90` standard, `90` plain-language).
  - `data/hard_negatives_24.json`: `24` hard out-of-domain legal negatives (`12` EN, `12` NE — e.g., tax, labour, company, immigration, criminal procedure).

---

## 4. Step-by-Step Work Performed

### Step 1 — English → Nepali Query Translation (`translate_queries.py`)
- Translated all **`102` English queries** (`90` from `eval_set_180.json` + `12` from `hard_negatives_24.json`) into Nepali Devanagari legal search queries using **`gemma4:e4b-it-qat`** (`think=False`, `temperature=0.0`, `seed=42`, `num_ctx=2048`, `num_predict=180`).
- **Total time:** `90.7 s` (`missing_devanagari = []`, **`102/102`** valid Devanagari).
- **Per-query translation latency:** median **`749.5 ms`**, mean **`888.3 ms`**, max **`13,252.6 ms`** (first cold query).
- **Cache saved to:** `experiments/retrieval_upgrades/translations_en_to_ne.json`.
- Model unloaded (`keep_alive=0`) immediately afterward to free VRAM for E5.

### Step 2 — 7-Config Retrieval & Reranker Ablation (`run_retrieval_ablation.py`)
- Stage 1 loaded `intfloat/multilingual-e5-large` (CUDA), fetched `top_k=20` hybrid federated candidates for all `204` original queries + `102` translated English queries in **`103.3 s`**, cached them, and unloaded E5 completely.
- Stage 2 loaded `BAAI/bge-reranker-v2-m3` (FP16 CUDA) and reranked `top-20 → top-5` across all configs in **`~3.5 min`** total (`~0.3 s` per query).
- Total script runtime: **`5m33s`**, exit code `0`.

#### Complete Ablation Results

| Config | Routing | R@1 | R@3 | R@5 | MRR | EN R@5 | NE R@5 | Crim R@5 | Fam R@5 | Land R@5 | Std R@5 | Plain R@5 | Misses (`R@5`) | Guard① Pass (E5) | HN Spec @0.60 (E5) | HN Spec @0.50 (RR) | AUC (E5) | AUC (RR) | Med (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Prod `top_k=5` ref** (`REPORT_180`) | 95.6% | 47.2% | 59.4% | 68.3% | 0.5453 | 55.6% | 81.1% | 80.0% | 48.3% | 76.7% | 71.1% | 65.6% | 57 | 91.1% | — | — | — | — | 133 |
| **A: Baseline** (`A_baseline`) | 95.6% | 48.3% | 57.8% | 62.8% | 0.5319 | 52.2% | 73.3% | 80.0% | 36.7% | 71.7% | 63.3% | 62.2% | 67 | 91.1% | 25.0% | — | 0.7435 | — | 248 |
| **B: EN→NE** (`B_trans_only`) | 96.1% | 45.6% | 58.3% | 62.8% | 0.5218 | 52.2% | 73.3% | 85.0% | 38.3% | 65.0% | 65.6% | 60.0% | 67 | 99.4% | 4.2% | — | 0.7542 | — | 308 |
| **C: Dual RRF** (`C_dual_rrf`) | 97.2% | 31.7% | 51.7% | 66.1% | 0.4300 | 58.9% | 73.3% | 85.0% | 40.0% | 73.3% | 67.8% | 64.4% | 61 | 99.4% | 4.2% | — | 0.7711 | — | 413 |
| **D: +Rerank** (`D_base_rerank`) | 95.6% | 69.4% | 76.7% | 77.2% | 0.7292 | 63.3% | 91.1% | 86.7% | 63.3% | 81.7% | 78.9% | 75.6% | 41 | 91.1% | 25.0% | 91.7% | 0.7435 | 0.9045 | 568 |
| **E: EN→NE+RR** (`E_trans_rerank`) | 96.1% | 75.6% | 82.2% | 83.3% | 0.7905 | 75.6% | 91.1% | 86.7% | 76.7% | 86.7% | 83.3% | 83.3% | 30 | 99.4% | 4.2% | 91.7% | 0.7542 | 0.9409 | 625 |
| **F: Dual+RR ★** (`F_dual_rerank`) | **97.2%** | **76.1%** | **84.4%** | **85.0%** | **0.8014** | **78.9%** | **91.1%** | **88.3%** | **76.7%** | **90.0%** | **86.7%** | **83.3%** | **27** | **99.4%** | 4.2% | **91.7%** | 0.7711 | **0.9443** | 691 |
| **G: Best-Clean** (`G_best_no_mojibake`) | **97.2%** | **76.1%** | **84.4%** | **85.0%** | **0.8014** | **78.9%** | **91.1%** | **88.3%** | **76.7%** | **90.0%** | **86.7%** | **83.3%** | **27** | **99.4%** | 4.2% | **91.7%** | 0.7711 | **0.9443** | 691 |

#### Important Methodological Notes
1. **Why `A_baseline` (`62.8%`) differed from `REPORT_180` (`68.3%`):** In `backend/rag_service.py:302`, federated queries append all `per_domain_k` results from domain 1 before domain 2. Slicing `[:5]` from a `top_k=20` fetch kept only domain 1 on multi-domain queries. Even compared against the **true `top_k=5` production baseline (`68.3%` R@5, `47.2%` R@1, `0.5453` MRR)**, `F_dual_rerank` delivers **`+16.7 pts` R@5**, **`+28.9 pts` R@1**, and **`+0.2561` MRR**.
2. **Why `B_trans_only` alone lowered E5 Guard ① specificity (`25.0% → 4.2%`):** Translating hard-negative English queries into Nepali raised E5 cosine similarity across the board (including for out-of-domain Nepali legal terms: mean HN relevance `0.6247 → 0.6511`). Pairing with **`BAAI/bge-reranker-v2-m3`** completely solved this: **`ROC-AUC` jumped from `0.7435` → `0.9443`**, rejecting **`22/24` (`91.7%`)** hard negatives at sigmoid threshold `0.50` (with `75.6%` in-domain pass at `0.50`).

---

### Step 3 — Read-Only OCR & Chunk Quality Audit (`ocr_audit.py`)

Inspected all `2,282` indexed chunks across all 3 domain files in `output/*_chunks.json`:

| Domain | Act | Chunks | Mean Dev. Ratio | Mojibake | Truncated Tail | Short Stubs (`<100` chars) | Missing Chapter | Preamble as Section |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `criminal` | प्रमाण ऐन, २०३१ | 161 | 1.000 | 0 | 4 | 27 | 6 | 0 |
| `criminal` | मुलुकी अपराध संहिता ऐन, २०७४ | 341 | 1.000 | 0 | 0 | 10 | 10 | 0 |
| `family` | घरेलु हिंसा (कसूर र सजाय) ऐन, २०६६ | 78 | 1.000 | 0 | 0 | 15 | **78** | 0 |
| `family` | बालबालिका सम्बन्धी ऐन, २०७५ | 411 | 1.000 | 0 | 0 | **116** (`28.2%`) | 1 | 0 |
| `family` | मुलुकी देवानी संहिता ऐन, २०७४ | 755 | 1.000 | 0 | 0 | 11 | 4 | 1 |
| `land` | भूमिसम्बन्धी ऐन, २०२१ | 282 | 1.000 | 0 | 9 | 35 | 8 | 0 |
| `land` | जग्गा प्राप्ति ऐन, २०३४ | 90 | **0.817** | **33** | 0 | 7 | **90** | 0 |
| `land` | मालपोत ऐन, २०३४ | 119 | 1.000 | 0 | 0 | 11 | 7 | 0 |
| `land` | मुलुकी देवानी संहिता ऐन, २०७४ | 45 | 1.000 | 0 | 0 | 0 | 0 | 0 |

**Key Forensic Findings:**
- **`data/land/land acqusition acr 034_cleaned.txt` (`90` chunks):** Actually **English text accidentally scrambled through a Preeti → Unicode converter** (e.g., `"Land Acquisition Act, 2034"` became `"ीबलम ब्अत्रगष्कष्तष्यल ब्अत, द्दण्घद्ध"`, `"September 7, 1977"` became `"क्भउतझदभच ठ, ज्ञढठठ"`). Excluding those 90 chunks (`G_best_no_mojibake`) produced identical scores to `F_dual_rerank` on `eval_set_180` because `eval_set_180` didn't target that corrupted Act — replacing it with a clean Unicode PDF is needed to restore searchability.
- **`बालबालिका सम्बन्धी ऐन, २०७५`:** **`116 / 411` (`28.2%`)** chunks are short `<100`-char stubs, diluting Family Law retrieval.
- **`घरेलु हिंसा (कसूर र सजाय) ऐन, २०६६`:** **`78 / 78`** chunks are missing chapter metadata.

---

### Step 4 — `gemma4:e4b-it-qat` `2×2` Prompt × Retrieval Ablation (`run_gemma4_polished_and_vram.py` + `run_gemma4_v1_winning.py`)

We tested **two prompts** (`V1` production English-only prompt vs. `V2` prompt adding a Nepali Devanagari abstention example in Rule #5 + asking not to omit provisos/details) across **two retrieval sets** (`Orig Ctx` from `REPORT_180` vs. winning `F_dual_rerank` `Win Ctx`), with identical decoding (`think=False`, `temperature=0.1`, `seed=42`, `num_ctx=6144`, `num_predict=512`):

| Variant | Gold Sim | Post-Sim | Lang Match | Lang Mismatch # | Inline Sec Leak | Ungrounded # | Hit Abstain % | Miss Abstain % | Trunc | Rep. Loops | Mean Out Tok | Median (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **V1 Prompt + Orig Ctx** (`REPORT_180`) | 0.9226 | 0.8481 | 96.7% | 6 | 1.7% | 0.0% | 0.8% | 42.1% | 0.6% | 0 | 82.2 | 1.50 |
| **V2 Prompt + Orig Ctx** *(regressed)* | 0.8871 | 0.8684 | 58.3% | 75 | 9.4% | 0.0% | 0.8% | 42.1% | — | — | 97.6 | 1.78 |
| **V2 Prompt + Win Ctx** *(regressed)* | 0.8949 | 0.8809 | 54.4% | 82 | 7.8% | 0.0% | 0.7% | 37.0% | — | — | 106.4 | 2.00 |
| **V1 Prompt + Win Ctx ★** *(WINNER)* | **0.9356** | **0.8513** | **96.7%** | **6** | **1.1%** | **0.0%** | **0.7%** | **33.3%** | **0.0%** | **0** | 84.0 | 1.57 |

**Why V2 Regressed (Critical Lesson!):**
- Placing a **Nepali Devanagari sentence** inside Rule #5 of the English prompt (`"प्रदान गरिएको कानुनी पाठमा उत्तर फेला परेन।"`) caused `gemma4:e4b-it-qat` to copy raw Nepali statute text on **`72/90` (Orig Ctx)** and **`81/90` (Win Ctx)** English queries — crashing language match from **`96.7% → 54.4%`** and increasing section leaks (`1.7% → 7.8%`).
- **Recommendation:** Keep the original English-only **`V1` prompt** and translate abstention strings in Python on the backend if a Nepali UI abstention message is desired.

#### Best End-to-End Breakdown (`V1 Prompt + F_dual_rerank`)

| Slice | N | Gold Sim | Post-Sim | Lang Match | Inline Sec Leak | Ungrounded # | Abstain | Mean Out Tok | Median (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Overall** | 180 | **0.9356** | 0.8513 | **96.7%** | **1.1%** (`2`) | **0.0%** (`0`) | 5.6% (`10`) | 84.0 | 1.57 |
| **English** | 90 | 0.9186 | 0.8179 | 95.6% | **0.0%** | **0.0%** | 8.9% | 70.6 | 1.40 |
| **Nepali** | 90 | **0.9526** | 0.8848 | 97.8% | 2.2% | **0.0%** | 2.2% | 97.4 | 1.87 |
| **Criminal** | 60 | 0.9367 | 0.8595 | 96.7% | **0.0%** | **0.0%** | 5.0% | — | 1.85 |
| **Family** | 60 | 0.9316 | 0.8517 | 95.0% | 1.7% | **0.0%** | 6.7% | — | 1.48 |
| **Land** | 60 | **0.9386** | 0.8427 | 98.3% | 1.7% | **0.0%** | 5.0% | — | 1.52 |
| **Retrieval Hits (`R@5`)** | **153** | **0.9493** | 0.8593 | 96.7% | 1.3% (`2`) | **0.0%** | **0.7%** (`1`) | 90.3 | 1.76 |
| **Retrieval Misses** | 27 | 0.8579 | 0.8061 | 96.3% | 0.0% | **0.0%** | **33.3%** (`9`) | 48.6 | 0.95 |

*(Also verified: `truncation_rate = 0.0%`, `rep_loop_count = 0`, `empty_count = 0`, `error_count = 0`, `p95_wall_s = 4.6 s`.)*

---

### Step 5 — Live Co-Resident GPU VRAM Test (`E5` + `gemma4:e4b-it-qat`)

- **Idle GPU:** `0 / 6,141 MiB` used (`5,921 MiB` free).
- **After `intfloat/multilingual-e5-large` loaded on CUDA:** `2,271 / 6,141 MiB` used (`3,651 MiB` free).

| `num_ctx` | Co-Resident OK | Wall (ms) | Ollama Size (GiB) | Ollama VRAM % | Ollama CPU (GiB) | Total GPU Used / Total | Free VRAM |
| ---: | :--- | ---: | ---: | ---: | ---: | :--- | ---: |
| `4096` | **YES** | `11,037.5` | `2.92` | **`100.0%`** | `0.0` | `5,848 / 6,141 MiB` | `74 MiB` |
| `6144` | **YES** | `10,282.3` | `2.92` | **`100.0%`** | `0.0` | `5,862 / 6,141 MiB` | `60 MiB` |

**Deployment Note:** `E5 + gemma4` both fit `100%` on the RTX 4050 simultaneously, **but headroom is tight (`60–74 MiB` free)**. Running `BAAI/bge-reranker-v2-m3` *simultaneously* on CUDA would exceed `6 GB` VRAM — run the reranker on CPU or swap GPU residency cleanly when deploying on 6 GB hardware.

---

### Step 6 — Charts, Report & Git Commit

- Generated **5 crisp vector SVG charts** in `experiments/retrieval_upgrades/charts/`:
  1. `01_ablation_recall_mrr.svg` — `R@1 / R@3 / R@5 / MRR` progression across all 7 configs
  2. `02_english_vs_nepali_gap.svg` — English vs. Nepali `R@5` gap closure
  3. `03_domain_breakdown.svg` — Criminal / Family / Land `R@5` progression
  4. `04_guard_and_hard_negatives.svg` — Guard ① pass rate, hard-negative specificity, and ROC-AUC
  5. `05_gemma4_prompt_polish.svg` — `gemma4` `2×2` prompt × retrieval ablation
- Generated full technical report: `experiments/retrieval_upgrades/ABLATION_REPORT.md`
- Secret scan: **`0` hits**
- Committed locally on branch **`exp/retrieval-upgrades`** as **`56e4409`** (`21` files, `5,400` insertions; excluded regenerable `9.5 MB` `candidates_cache.json` and `__pycache__/`).

---

## 5. Exact Files Created Today (`experiments/retrieval_upgrades/`)

| File | Purpose |
| :--- | :--- |
| `translate_queries.py` | Translates 102 EN queries to Nepali via `gemma4:e4b-it-qat` |
| `translations_en_to_ne.json` | Cached 102 EN → NE translations with latencies |
| `run_retrieval_ablation.py` | 7-config retrieval + `BAAI/bge-reranker-v2-m3` + hard-negative ROC-AUC benchmark |
| `ablation_summary.json` | Complete quantitative output of all 7 retrieval configs |
| `winning_frozen_180.jsonl` | Frozen top-5 contexts & V1 prompts from winning `F_dual_rerank` |
| `ocr_audit.py` / `ocr_audit.json` | Read-only OCR/chunk diagnostics across all 8 Acts |
| `run_gemma4_polished_and_vram.py` | `gemma4` V2 prompt runs + live co-resident VRAM test |
| `run_gemma4_v1_winning.py` | `gemma4` V1 prompt on winning `F_dual_rerank` contexts |
| `gemma4_v2_on_orig_ctx.jsonl` | Raw 180 outputs (V2 prompt + orig ctx) |
| `gemma4_v2_on_winning_ctx.jsonl` | Raw 180 outputs (V2 prompt + winning ctx) |
| `gemma4_v1_on_winning_ctx.jsonl` | Raw 180 outputs (V1 prompt + winning ctx ★) |
| `gemma4_v2_summary.json` | Complete `2×2` scored comparison summary |
| `coresident_vram_test.json` | Live `nvidia-smi` + `ollama ps` VRAM logs |
| `generate_ablation_report.py` | Pure-Python SVG chart + markdown report generator |
| `ABLATION_REPORT.md` | Concise ablation report |
| `charts/01..05_*.svg` | 5 report-ready vector SVG charts |

---

## 6. Commands to Reproduce

```powershell
.\.venv\Scripts\python.exe experiments\retrieval_upgrades\translate_queries.py
.\.venv\Scripts\python.exe experiments\retrieval_upgrades\run_retrieval_ablation.py
.\.venv\Scripts\python.exe experiments\retrieval_upgrades\ocr_audit.py
.\.venv\Scripts\python.exe experiments\retrieval_upgrades\run_gemma4_polished_and_vram.py
.\.venv\Scripts\python.exe experiments\retrieval_upgrades\run_gemma4_v1_winning.py
.\.venv\Scripts\python.exe experiments\retrieval_upgrades\generate_ablation_report.py
```

---

## 7. Remaining Optional Next Steps

1. **Push to GitHub:** `exp/retrieval-upgrades` (`56e4409`) is committed locally only (not yet pushed; `origin/main` and `v1-baseline` tag are also still local).
2. **Human faithfulness audit:** Score `experiments/eval_180_comparison/blind_audit_30_from_180.csv` before promoting any model to production default.
3. **Production integration:** Wire `gemma4:e4b-it-qat` + `V1` prompt + EN→NE translation + `BAAI/bge-reranker-v2-m3` (`top-20 → 5`, Guard ① `0.50`) into `backend/rag_service.py` (fixing the federated `per_domain_k` slicing at line 302 and post-processing Nepali abstentions in Python).
4. **Corpus cleanup:** Replace Preeti-scrambled `जग्गा प्राप्ति ऐन, २०३४` with clean official Unicode text, merge/fix the `116` `<100`-char stubs in `बालबालिका सम्बन्धी ऐन, २०७५`, and restore chapter metadata in `घरेलु हिंसा ऐन, २०६६`, then re-index.
