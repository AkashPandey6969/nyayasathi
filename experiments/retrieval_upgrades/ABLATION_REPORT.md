# NyayaSathi — Retrieval & Generation Upgrades Ablation Report

**Generated (UTC):** `2026-12-20T12:55:13.940442+00:00`  
**Branch:** `exp/retrieval-upgrades` (branched from `exp/model-comparison`; `v1-baseline`, `main`, and production `chroma_db_data/` untouched)  
**Evaluation Sets:** `data/eval_set_180.json` (`180` in-domain queries) + `data/hard_negatives_24.json` (`24` hard out-of-domain legal negatives)  
**Reranker:** `BAAI/bge-reranker-v2-m3` (`top-20 → top-5`, FP16 CUDA)  
**Winning Retrieval Config:** **`F_dual_rerank`**  

> **Headline Gain vs. True Production `top_k=5` Baseline:** Recall@5 **`68.3% → 85.0%`** (**`+16.7 pts`**), Recall@1 **`47.2% → 76.1%`** (**`+28.9 pts`**), MRR **`0.5453 → 0.8014`** (**`+0.2561`**), English R@5 **`+23.3 pts`**, Family R@5 **`+28.3 pts`**, Hard-Negative ROC-AUC **`0.7435 (E5) → 0.9443 (Reranker)`** (**`91.7%`** specificity @ `0.50` vs. E5's **`25.0%`** @ `0.60`!).

---

## 1. Full Retrieval Ablation Table (`eval_set_180.json` + `hard_negatives_24.json`)

> **Methodological Note on `A_baseline` vs. `REPORT_180.md`:** In `backend/rag_service.py` line 302, federated queries append all `per_domain_k` results from domain 1 before domain 2. Slicing `[:5]` from a `top_k=20` fetch therefore yielded `62.8%` R@5 (`A_baseline`) vs. the true production `top_k=5` run in `REPORT_180.md` (`68.3%` R@5, `47.2%` R@1, `0.5453` MRR). Both are shown below for complete transparency.

| Config | R@1 | R@3 | R@5 | MRR | EN R@5 | NE R@5 | Crim R@5 | Fam R@5 | Land R@5 | Guard① Pass | HN Spec @0.60 (E5) | HN Spec @0.50 (RR) | AUC (E5) | AUC (RR) | Med (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Prod `top_k=5` ref** (`REPORT_180`) | 47.2% | 59.4% | 68.3% | 0.5453 | 55.6% | 81.1% | 80.0% | 48.3% | 76.7% | 91.1% | — | — | — | — | 133 |
| **A: Baseline** (`A_baseline`) | 48.3% | 57.8% | **62.8%** | **0.5319** | 52.2% | 73.3% | 80.0% | 36.7% | 71.7% | 91.1% | 25.0% | — | 0.7435 | — | 248 |
| **B: EN→NE** (`B_trans_only`) | 45.6% | 58.3% | **62.8%** | **0.5218** | 52.2% | 73.3% | 85.0% | 38.3% | 65.0% | 99.4% | 4.2% | — | 0.7542 | — | 308 |
| **C: Dual RRF** (`C_dual_rrf`) | 31.7% | 51.7% | **66.1%** | **0.4300** | 58.9% | 73.3% | 85.0% | 40.0% | 73.3% | 99.4% | 4.2% | — | 0.7711 | — | 413 |
| **D: +Rerank** (`D_base_rerank`) | 69.4% | 76.7% | **77.2%** | **0.7292** | 63.3% | 91.1% | 86.7% | 63.3% | 81.7% | 91.1% | 25.0% | 91.7% | 0.7435 | 0.9045 | 568 |
| **E: EN→NE+RR** (`E_trans_rerank`) | 75.6% | 82.2% | **83.3%** | **0.7905** | 75.6% | 91.1% | 86.7% | 76.7% | 86.7% | 99.4% | 4.2% | 91.7% | 0.7542 | 0.9409 | 625 |
| **F: Dual+RR** (`F_dual_rerank`) | 76.1% | 84.4% | **85.0%** | **0.8014** | 78.9% | 91.1% | 88.3% | 76.7% | 90.0% | 99.4% | 4.2% | 91.7% | 0.7711 | 0.9443 | 691 |
| **G: Best-Clean** (`G_best_no_mojibake`) | 76.1% | 84.4% | **85.0%** | **0.8014** | 78.9% | 91.1% | 88.3% | 76.7% | 90.0% | 99.4% | 4.2% | 91.7% | 0.7711 | 0.9443 | 691 |

![Retrieval Ablation Recall and MRR](charts/01_ablation_recall_mrr.svg)

![English vs Nepali Recall@5 Gap](charts/02_english_vs_nepali_gap.svg)

![Domain Recall@5 Breakdown](charts/03_domain_breakdown.svg)

![Guard1 and Hard-Negative Separation](charts/04_guard_and_hard_negatives.svg)

---

## 2. Corpus OCR & Chunk Quality Audit (Read-Only Diagnostic)

Key forensic discovery: **`data/land/land acqusition acr 034_cleaned.txt`** (`90` chunks in `output/land_chunks.json`) is **English text accidentally passed through a Preeti→Unicode converter** (e.g., `"Land Acquisition Act, 2034"` became `"ीबलम ब्अत्रगष्कष्तष्यल ब्अत, द्दण्घद्ध"`). Config `G_best_no_mojibake` isolates the effect of excluding those 90 unreadable chunks without modifying production `chroma_db_data/`.

| Domain | Act | Chunks | Mean Dev. Ratio | Mojibake | Truncated Tail | Short Stubs (<100) | Missing Chapter | Preamble as Section |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| criminal | प्रमाण ऐन, २०३१ | 161 | 1.000 | 0 | 4 | 27 | 6 | 0 |
| criminal | मुलुकी अपराध संहिता ऐन, २०७४ | 341 | 1.000 | 0 | 0 | 10 | 10 | 0 |
| family | घरेलु हिंसा (कसूर र सजाय) ऐन, २०६६ | 78 | 1.000 | 0 | 0 | 15 | 78 | 0 |
| family | बालबालिका सम्बन्धी ऐन, २०७५ | 411 | 1.000 | 0 | 0 | 116 | 1 | 0 |
| family | मुलुकी देवानी संहिता ऐन, २०७४ | 755 | 1.000 | 0 | 0 | 11 | 4 | 1 |
| land | भूमिसम्बन्धी ऐन, २०२१ | 282 | 1.000 | 0 | 9 | 35 | 8 | 0 |
| land | जग्गा प्राप्ति ऐन, २०३४ | 90 | 0.817 | 33 | 0 | 7 | 90 | 0 |
| land | मालपोत ऐन, २०३४ | 119 | 1.000 | 0 | 0 | 11 | 7 | 0 |
| land | मुलुकी देवानी संहिता ऐन, २०७४ | 45 | 1.000 | 0 | 0 | 0 | 0 | 0 |

---

## 3. `gemma4:e4b-it-qat` Prompt Polish & Winning Retrieval End-to-End

| Variant | Gold Sim | Post-Sim | Lang Match | Lang Mismatch # | Inline Sec Leak | Ungrounded # | Hit Abstain % | Miss Abstain % | Mean Out Tok | Median (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **V1 Prompt + Orig Ctx** *(REPORT_180 baseline)* | 0.9226 | 0.8481 | 96.7% | 6 | 1.7% | 0.0% | 0.8% | 42.1% | 82.2 | 1.50 |
| **V2 Prompt + Orig Ctx** *(regressed — keep V1!)* | 0.8871 | 0.8684 | 58.3% | 75 | 9.4% | 0.0% | 0.8% | 42.1% | 97.6 | 1.78 |
| **V2 Prompt + Win Ctx** *(regressed — keep V1!)* | 0.8949 | 0.8809 | 54.4% | 82 | 7.8% | 0.0% | 0.7% | 37.0% | 106.4 | 2.00 |
| **V1 Prompt + Win Ctx ★** *(BEST END-TO-END)* | **0.9356** | **0.8513** | **96.7%** | **6** | **1.1%** | **0.0%** | **0.7%** | **33.3%** | 84.0 | 1.57 |

> **Critical Ablation Finding — Why V2 Regressed (Keep V1 Prompt!):** Adding a Nepali Devanagari abstention example inside Rule #5 of the English system prompt (plus asking for all provisos/details) caused `gemma4:e4b-it-qat` to copy raw Nepali statute text on **`72/90` (Orig Ctx)** and **`81/90` (Win Ctx)** English queries, crashing language match from **`96.7% → 54.4%`** and raising inline section leaks (`1.7% → 7.8%`). **Always keep the English-only `V1` production prompt** (and post-process abstention strings in Python if you want a Nepali UI message!).

![Gemma 4 2x2 Prompt x Retrieval Ablation](charts/05_gemma4_prompt_polish.svg)

### Best End-to-End Breakdown by Language (`V1 Prompt + F_dual_rerank`)

| Language | N | Gold Sim | Post-Sim | Lang Match | Inline Sec Leak | Ungrounded # | Abstain | Mean Out Tok | Median (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| english | 90 | 0.9186 | 0.8179 | 95.6% | 0.0% | 0.0% | 8.9% | 70.6 | 1.40 |
| nepali | 90 | 0.9526 | 0.8848 | 97.8% | 2.2% | 0.0% | 2.2% | 97.4 | 1.87 |

---

## 4. Live Co-Resident GPU VRAM Test (`E5` + `gemma4:e4b-it-qat` on RTX 4050 6 GB)

- **Idle before test:** `{'total_mib': 6141, 'used_mib': 0, 'free_mib': 5921}`
- **After `intfloat/multilingual-e5-large` loaded on CUDA:** `{'total_mib': 6141, 'used_mib': 2271, 'free_mib': 3651}`

| `num_ctx` | OK | Wall (ms) | Ollama Size (GiB) | Ollama VRAM % | Ollama CPU (GiB) | Total GPU Used / Total (MiB) |
| ---: | :--- | ---: | ---: | ---: | ---: | :--- |
| `4096` | YES | 11037.5 | 2.92 | **100.0%** | 0.0 | `5848 / 6141 MiB` (`74` free) |
| `6144` | YES | 10282.3 | 2.92 | **100.0%** | 0.0 | `5862 / 6141 MiB` (`60` free) |

---

## 5. Honest Limitations & Next Human Step

- **Human faithfulness audit pending:** Automated similarity and flag checks are **proxy metrics**, not legal correctness verdicts. Score `experiments/eval_180_comparison/blind_audit_30_from_180.csv` before promoting any model to production default.
- **Clean `जग्गा प्राप्ति ऐन, २०३४` source needed:** No online scraping was attempted to replace the Preeti-scrambled English file; obtaining an official clean Unicode PDF from Nepal Law Commission and re-indexing will restore those 90 chunks properly.
- **Production files untouched:** All scripts, caches, charts, and reports live exclusively inside `experiments/retrieval_upgrades/` on branch `exp/retrieval-upgrades`.

