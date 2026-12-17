# LLM Phase Report — Local Ollama GPU Deployment, Benchmarking & Retrieval Tuning

### NyayaSathi: Domain-Based Legal Assistant in Context of Nepal
**Date:** December 17, 2026  
**Target Hardware:** NVIDIA GeForce RTX 4050 Laptop GPU (`6141 MiB` VRAM, Driver `581.57`, CUDA `13.0`) · `15.31 GB` Usable RAM · `22.6 GB` Free Disk (`C:`)  
**Software Stack:** Python `3.11.9` (`.venv`), `torch-2.14.1+cu130`, Ollama `0.40.22` (`qwen2.5:3b`), `intfloat/multilingual-e5-large` (CUDA), FastAPI + React/Vite (`8.3.4`)  
**Data & Visual Artifacts:**
- Baseline Snapshots: [`output/eval_summary_gemini.json`](output/eval_summary_gemini.json), [`output/eval_results_gemini.csv`](output/eval_results_gemini.csv)
- Tuned Evaluation Outputs: [`output/eval_summary.json`](output/eval_summary.json), [`output/eval_results.csv`](output/eval_results.csv)
- Generated Charts: [`output/llm_phase_overall_comparison.svg`](output/llm_phase_overall_comparison.svg), [`output/llm_phase_domain_language.svg`](output/llm_phase_domain_language.svg), [`output/llm_phase_latency_vram.svg`](output/llm_phase_latency_vram.svg), [`output/llm_phase_retrieval_tuning.svg`](output/llm_phase_retrieval_tuning.svg)

---

## 1. Phase Workflow & Chronological Milestone Summary

```mermaid
flowchart LR
    S1["1. Hardware & VRAM Audit (3.82 GB free)"] --> S2["2. Install Ollama 0.40.22 & Pull qwen2.5:3b"]
    S2 --> S3["3. Verify 100% GPU Load & Backend Wiring"]
    S3 --> S4["4. Unit Tests (19/20) & Vite Build"]
    S4 --> S5["5. Baseline 90-Query Eval (qwen2.5:3b k=2)"]
    S5 --> S6["6. Diagnose Timeouts, Routing & OCR Misses"]
    S6 --> S7["7. Tune top_k=5, Router & num_predict=512"]
    S7 --> S8["8. Final 90-Query Eval (63.89% Cit, 100% Route)"]
```

| Step | Milestone | Key Command / File Modified | Outcome / Key Finding |
|---:|---|---|---|
| **1** | **GPU & Resource Audit** | `nvidia-smi`, `DriveInfo('C')`, `Win32_ComputerSystem` | `6141 MiB` VRAM (`2229 MiB` used by E5, `3912 MiB` free), `15.31 GB` RAM, `22.6 GB` free disk |
| **2** | **Ollama Installation** | `winget install --id Ollama.Ollama --exact` | Installed `Ollama 0.40.22` (`4m10s`); service active on `127.0.0.1:11434` |
| **3** | **Local Model Pull** | `ollama pull qwen2.5:3b` | Downloaded `1.9 GB` (`2m53s`); fits `100% GPU` (`2.2 GB` VRAM, `4096` ctx) |
| **4** | **Backend Wiring & Smoke Test** | [`backend/rag_service.py`](backend/rag_service.py), [`.env.example`](.env.example) | Defaulted `OLLAMA_MODEL=qwen2.5:3b`; live Nepali `/api/chat` returned `200 OK` in `4206 ms` |
| **5** | **Full `pytest` Suite** | `.\.venv\Scripts\python.exe -m pytest -v` | **19/20 passed**; isolated pre-existing mock bug in `test_pre_llm_guard_rejection_logic` |
| **6** | **React Frontend Build** | `npm --prefix frontend install` & `npm --prefix frontend run build` | Built `frontend/dist/` in `857ms`; Chrome DevTools UI check blocked (`DevToolsActivePort` `ENOENT`) |
| **7** | **Baseline Benchmark (`k=2`)** | `Copy-Item` backups + `python run_evaluation.py` (`12m28s`) | Median dropped to `4859.1 ms`, but 5 `60s` timeouts pushed mean to `11069.9 ms` |
| **8** | **Bottleneck Diagnosis & Sweep** | Scratch diagnostics (`diag_retrieval.py`, `test_candidates.py`) | Found 8 routing errors, federated `per_domain_k` truncation, 7 OCR-corrupted chunks |
| **9** | **Retrieval & Timeout Tuning** | [`backend/domain_router.py`](backend/domain_router.py), [`backend/rag_service.py`](backend/rag_service.py), [`run_evaluation.py`](run_evaluation.py) | `top_k=5`, ceiling `per_domain_k`, expanded `DOMAIN_KEYWORDS`, `num_predict=512` |
| **10** | **Final Tuned Benchmark (`k=5`)** | `python run_evaluation.py` (`7m24s`) + `uvicorn` restart | **`100%` routing, `63.89%` citation acc, `6166.0 ms` mean, `0` timeouts, `0` Guard ② drifts** |

---

## 2. Executive KPI Visual Overview

![End-to-End KPI Progression Across LLM and Retrieval Stages](output/llm_phase_overall_comparison.svg)

| Key Performance Indicator (KPI) | Gemini Baseline (`k=2`) | `qwen2.5:3b` (`k=2`) | **`qwen2.5:3b` (`k=5` + Tuning)** | Delta vs. Gemini |
|---|---:|---:|---:|---:|
| **Domain Routing Accuracy** | `88.89%` (`64/72`) | `88.89%` (`64/72`) | **`100.00%` (`72/72`)** | **`+11.11 pp`** |
| **Citation Strict Accuracy** | `48.61%` (`35/72`) | `50.00%` (`36/72`) | **`63.89%` (`46/72`)** | **`+15.28 pp`** |
| **Section Hit Rate** | `48.61%` (`35/72`) | `50.00%` (`36/72`) | **`63.89%` (`46/72`)** | **`+15.28 pp`** |
| **Pre-Guard ① Legal Sensitivity** | `87.50%` (`63/72`) | `88.89%` (`64/72`) | **`90.28%` (`65/72`)** | **`+2.78 pp`** |
| **Pre-Guard ① Control Specificity** | `88.89%` (`16/18`) | `88.89%` (`16/18`) | **`88.89%` (`16/18`)** | `0.00 pp` |
| **Mean Semantic Similarity (E5)** | `0.8827` | `0.8603` | **`0.8732`** | `-0.0095` |
| **Mean Pipeline Latency (In-Scope)** | `8042.3 ms` | `11069.9 ms` | **`6166.0 ms`** | **`-23.3%` (`-1876.3 ms`)** |
| **Median Pipeline Latency (In-Scope)** | `7520.6 ms` | `4859.1 ms` | **`5443.0 ms`** | **`-27.6%` (`-2077.6 ms`)** |
| **60s Ollama Timeouts** | `0` | `5` | **`0`** | **Eliminated** |
| **Post-Guard ② Drift Warnings** | `0 / 63` | `0 / 64` | **`0 / 65`** | **Zero drift** |

---

## 3. Hardware Transition, VRAM Co-Residency & Model Sizing

Earlier evaluations in [reportrelated.md](reportrelated.md) ran on a CPU-only laptop (`AMD Ryzen 5 5500U`, `8.0 GB` RAM, `torch.cuda.is_available() == False`). Migrating to the RTX 4050 workstation required fitting **both** the embedding model and the local LLM inside `6141 MiB` total VRAM simultaneously.

```mermaid
flowchart TD
    GPU["NVIDIA GeForce RTX 4050 - 6141 MiB Total VRAM"] --> E5["FastAPI Python Process: multilingual-e5-large (2229 MiB / 36.3%)"]
    GPU --> QWEN["Ollama llama-server.exe: qwen2.5:3b Q4_K_M (2215 MiB / 36.1%)"]
    GPU --> FREE["Remaining WDDM Headroom (1697 MiB / 27.6%)"]
```

### 3.1 Host Environment & GPU Memory Budget

| Component / Resource | Previous Baseline ([reportrelated.md](reportrelated.md)) | Current Workstation | Notes |
|---|---|---|---|
| **Processor / GPU** | Ryzen 5 5500U (CPU-only) | **RTX 4050 Laptop GPU (`6141 MiB`)** | Driver `581.57`, CUDA `13.0` |
| **PyTorch Execution** | CPU (`torch.cuda.is_available() == False`) | **`torch-2.14.1+cu130` (`CUDA == True`)** | Python `3.11.9` in `.venv` |
| **System RAM / Disk Free** | `7.35 GB` usable RAM | **`15.31 GB` usable RAM / `22.6 GB` free (`C:`)** | Ample RAM; tight disk margin |
| **E5 Embedding Footprint** | System RAM | **`2229 MiB` VRAM (`36.3%`)** | FP32 CUDA in `embedding.py` |
| **Ollama LLM Footprint** | Gemini Cloud / `llama3.1` CPU | **`2215 MiB` VRAM (`36.1%`, `100% GPU`)** | `2109 MiB` idle, `2215 MiB` w/ KV cache |
| **Combined Active VRAM** | N/A | **`4394–4444 MiB / 6141 MiB`** | **`1697 MiB` (`27.6%`) headroom** |

### 3.2 Ollama Model Selection Matrix (`3912 MiB` Free VRAM Constraint)

| Candidate Model | Download Size | Est. Runtime Footprint | Fits in `3912 MiB` Free VRAM? | Selection Outcome |
|---|---:|---:|:---:|---|
| **`qwen2.5:3b`** | **`1.9 GB`** | **`2.2 GB` (`4096` ctx)** | **Yes (`100% GPU`)** | **Selected** — zero CPU offload, strong multilingual |
| `qwen3:4b` | `~2.5–3.0 GB` | `~3.0–3.4 GB` | Yes (tighter margin) | Kept as future upgrade candidate |
| `gemma3:4b` | `3.4 GB` | `~3.8 GB` | Borderline with KV cache | Not selected |
| `llama3.1` (`8B`) | `4.9 GB` | `> 5.0 GB` | **No** (spills to system RAM) | Deferred unless E5 moves to FP16/CPU |

---

## 4. Ollama Deployment, Backend Wiring & Live Smoke Tests

### 4.1 Installation & Configuration Details

| Artifact / Step | Implementation Detail | Verified Output |
|---|---|---|
| **Ollama Install** | `winget install --id Ollama.Ollama --exact` | `Ollama 0.40.22` at `%LOCALAPPDATA%\Programs\Ollama\ollama.exe` |
| **Model Pull** | `ollama pull qwen2.5:3b` | Manifest `161ddde4c9cd`, blob `5ee4f07cdb9b` (`1.9 GB`), `success` |
| **GPU Offload Check** | `ollama ps` + `nvidia-smi` | `qwen2.5:3b` (`357c53fb659c`), `100% GPU`, `llamacpp`, `4096` ctx |
| **[`backend/rag_service.py`](backend/rag_service.py)** | Env-configurable `OLLAMA_URL` & `OLLAMA_MODEL` (`qwen2.5:3b`) | Added HTTP status error logging in `call_ollama` |
| **[`.env.example`](.env.example)** | Added `OLLAMA_MODEL=qwen2.5:3b` & `OLLAMA_URL` | Keeps configuration portable across machines |

### 4.2 Live `/api/chat` Smoke Verification

| Query | Language | Domain | Relevance Score | Post Sim | Warning | Latency | Observed Behavior |
|---|---|---|---:|---:|:---:|---:|---|
| `"चोरी कसूरमा के सजाय हुन्छ?"` | Nepali | `criminal` | `0.7242` | `0.8643` | `False` | `4206 ms` | Passed both guards; returned concise Nepali penalty (`2` citations) |
| `"What is the punishment for theft in Nepal?"` | English | `criminal` | `0.5687` | `N/A` | `True` | `1032 ms` | Intentionally halted at Pre-LLM Guard ① (`< 0.60`) |

---

## 5. Automated Testing, Frontend Build & Browser Verification Status

### 5.1 Unit & API Integration Tests (`pytest -v`)

| Test Suite File | Passed | Failed | Runtime Notes |
|---|---:|---:|---|
| [`tests/test_backend_api.py`](tests/test_backend_api.py) | `5` | `0` | Verified `/api/status`, `/api/health`, `/api/domains`, empty input rejection, `/api/chat` logging |
| [`tests/test_domain_router.py`](tests/test_domain_router.py) | `7` | `0` | Re-verified (`0.20s`) after expanding `DOMAIN_KEYWORDS` |
| [`tests/test_text_processing.py`](tests/test_text_processing.py) | `5` | `0` | Unicode NFC & regex section/chapter/part splitters |
| [`tests/test_guards.py`](tests/test_guards.py) | `2` | `1` | `test_pre_llm_guard_rejection_logic` fails with pre-existing `MagicMock` `_collection.query` mismatch |
| **Total (`pytest -v` post-tuning)** | **`19`** | **`1`** | Completed in `50.88s` (`2` FastAPI `@app.on_event` deprecation warnings) |

> **Root Cause of `test_pre_llm_guard_rejection_logic` Failure:** [`tests/test_guards.py`](tests/test_guards.py) mocks `get_chroma_collection` with a plain `MagicMock()` and only populates `similarity_search_with_score`. In [`backend/rag_service.py`](backend/rag_service.py), `vectorstore._collection.query(...)` executes first inside a `try` block, returning a `MagicMock` for `d_distances` (`truthy` on `if d_distances:`) and raising `ValueError: min() arg is an empty sequence` rather than hitting the `similarity_search_with_score` fallback.

### 5.2 Frontend Production Build & Browser Check Status

| Stage | Command / Target | Status | Details |
|---|---|---|---|
| **NPM Install** | `npm --prefix frontend install` | **Done** | Added `25` packages (`8s`) |
| **Vite Build** | `npm --prefix frontend run build` | **Done** | Built `frontend/dist/` (`index.html` `0.82 kB`, CSS `15.58 kB`, JS `252.66 kB`) in `857ms` |
| **Unified Server** | `uvicorn backend.app:app --host 0.0.0.0 --port 8000` | **Running** | Mounts `/assets`, serves `frontend/dist/index.html`, CUDA E5 warmed up |
| **Chrome DevTools E2E** | `http://localhost:8000` via `chrome_devtools` MCP | **Blocked** | `DevToolsActivePort` not found (`ENOENT`); enable `chrome://inspect/#remote-debugging` to run |

---

## 6. Latency Distribution & Timeout Elimination Analysis

![RTX 4050 Latency Distribution and 6 GB VRAM Co-Residency Budget](output/llm_phase_latency_vram.svg)

At `top_k=2`, `qwen2.5:3b` achieved a **35.4% median speedup** (`4859.1 ms` vs. `7520.6 ms` Gemini), **but** 5 runaway generations hit the `timeout=60` second limit in `call_ollama` (`62,145–62,215 ms`), dragging the mean up to `11069.9 ms`. Adding `"num_predict": 512` completely eliminated timeouts—even with `2.5×` larger `top_k=5` retrieval context—cutting **mean latency to `6166.0 ms`** and **P90 latency from `20.4s` to `9.6s`**.

| Latency & Safety Metric (In-Scope Passed Queries) | Gemini (`k=2`, `N=63`) | `qwen2.5:3b` (`k=2`, `N=64`) | **`qwen2.5:3b` (`k=5` + Tuning, `N=65`)** |
|---|---:|---:|---:|
| **Minimum Latency** | `6556.0 ms` | **`2618.5 ms`** | `2770.4 ms` |
| **Median Latency (P50)** | `7520.6 ms` | **`4859.1 ms`** | `5443.0 ms` (`-27.6%` vs Gemini) |
| **Mean Latency** | `8042.3 ms` | `11069.9 ms` (`6737.6 ms` excl. timeouts) | **`6166.0 ms`** (`-23.3%` vs Gemini) |
| **P90 Latency** | `9786.9 ms` | `20414.1 ms` | **`9580.2 ms`** (`-53.1%` vs `k=2`) |
| **P95 Latency** | `10751.6 ms` | `62145.3 ms` | **`9755.2 ms`** (`-84.3%` vs `k=2`) |
| **Maximum Latency** | `11714.6 ms` | `62215.4 ms` | **`10153.2 ms`** |
| **Nepali Median / Mean** | `7781.7` / `8162.9 ms` | `5228.7` / `8301.4 ms` | **`6537.1` / `7020.1 ms`** |
| **English Median / Mean** | `7387.9` / `7891.5 ms` | `3782.8` / `14411.1 ms` | **`3846.3` / `5105.7 ms`** |
| **60s Timeouts (`>= 60000 ms`)** | `0` | `5` (`CRIM_ENG_01`, `FAM_NEP_PL_03`, `FAM_ENG_04`, `LAND_ENG_01`, `LAND_ENG_PL_06`) | **`0`** |
| **Guard ② Drift (`post_sim < 0.50`)** | `0` (min `0.7568`, mean `0.8809`) | `0` (min `0.7591`, mean `0.8615`) | **`0`** (min `0.7612`, mean `0.8535`) |

---

## 7. Retrieval Tuning, Domain Routing & Root-Cause Diagnostics

### 7.1 Tuned Hybrid Retrieval Pipeline Architecture

```mermaid
flowchart TD
    Q["User Query (Nepali or English)"] --> R["Enhanced Domain Router (backend/domain_router.py)"]
    R -->|Single Domain| D1["Target Chroma + BM25 Index"]
    R -->|Cross-Domain Federation| D2["Federated Domains: per_k = ceil(top_k / num_domains)"]
    D1 --> F["RRF Fusion (k=60, top_k=5)"]
    D2 --> F
    F --> G1{"Pre-LLM Guard >= 0.60?"}
    G1 -->|No| REJ["Reject Early (0 LLM Compute)"]
    G1 -->|Yes| LLM["Ollama qwen2.5:3b (100% GPU, temp=0.1, num_predict=512)"]
    LLM --> G2{"Post-LLM Guard >= 0.50?"}
    G2 -->|Pass| OUT["Answer + Verified Citations + Procedural Guide"]
```

### 7.2 Retrieval Sweep Matrix & 72-Query Outcome Shift

![Retrieval Tuning Sweep and 72-Query Citation Outcome Breakdown](output/llm_phase_retrieval_tuning.svg)

| Experiment Configuration | Routing Acc | Pre-Guard Sensitivity | Control Specificity | Strict Citation Acc | Nepali / English Acc | Land Acc |
|---|---:|---:|---:|---:|---:|---:|
| Baseline (`k=2`, orig router, `cm=2`, floor `per_k`) | `88.9%` | `88.9%` | `88.9%` | `50.00%` (`36/72`) | `58.3%` / `41.7%` | `37.5%` |
| `k=4` only (orig router) | `88.9%` | `88.9%` | `88.9%` | `58.33%` (`42/72`) | `72.2%` / `44.4%` | `50.0%` |
| `k=5` only (orig router) | `88.9%` | `88.9%` | `88.9%` | `59.72%` (`43/72`) | `72.2%` / `47.2%` | `54.2%` |
| `k=6` only (orig router) | `88.9%` | `88.9%` | `88.9%` | `65.28%` (`47/72`) | — | — |
| `k=4` + Enhanced Router + `cm=2` + Ceil `per_k` | `100.0%` | `90.3%` | `88.9%` | `59.72%` (`43/72`) | `72.2%` / `47.2%` | `50.0%` |
| `k=4` + Enhanced Router + `cm=3` + Ceil `per_k` + EN→NE BM25 | `100.0%` | `90.3%` | `88.9%` | `52.78%` (`38/72`) | `66.7%` / `38.9%` | `45.8%` |
| **`k=5` + Enhanced Router + `cm=2` + Ceil `per_k` (Adopted)** | **`100.0%`** | **`90.3%`** | **`88.9%`** | **`63.89%` (`46/72`)** | **`77.8%` / `50.0%`** | **`58.3%`** |
| `k=5` + Enhanced Router + `cm=3` + Ceil `per_k` | `100.0%` | `90.3%` | `88.9%` | `63.89%` (`46/72`) | `77.8%` / `50.0%` | `54.2%` |

#### 72 In-Domain Query Outcome Breakdown (Computed from CSV Logs)

| Outcome Category | Gemini (`k=2`) | `qwen2.5:3b` (`k=2`) | **`qwen2.5:3b` (`k=5` + Tuned)** |
|---|---:|---:|---:|
| **Strict Citation Hit (`Act + Section` Match)** | `35` (`48.6%`) | `36` (`50.0%`) | **`46` (`63.9%`)** |
| **Act Hit Only (Right Act, Section outside `top_k`)** | `17` (`23.6%`) | `17` (`23.6%`) | **`14` (`19.4%`)** |
| **Pre-Guard ① Rejected (`relevance < 0.60`)** | `9` (`12.5%`) | `8` (`11.1%`) | **`7` (`9.7%`, all English)** |
| **Other / Corpus OCR Miss (`act_hit == False`)** | `11` (`15.3%`) | `11` (`15.3%`) | **`5` (`6.9%`)** |
| **Total In-Domain Queries** | **`72`** | **`72`** | **`72`** |

### 7.3 All 8 Fixed Domain-Routing Gaps ([`backend/domain_router.py`](backend/domain_router.py))

| Query ID | True Domain | Old Pred (`k=2`) | Root Cause in Original `DOMAIN_KEYWORDS` | Keywords Added & New Outcome (`k=5`) |
|---|---|---|---|---|
| `CRIM_ENG_02` | `criminal` | `land` (`0.5831`) | `"property"` hit `land`; `"criminal"`, `"extortion"` missing | Added `"criminal"`, `"extortion"`, `"intimidation"` → `Criminal + Land` (`0.5981`) |
| `CRIM_ENG_PL_03` | `criminal` | `family` (`0.6618`) | `"child"` hit `family`; `"jail"`, `"hurt"` missing | Added `"jail"`, `"hurt"` → `Criminal + Family` (Strict Hit) |
| `CRIM_ENG_PL_06` | `criminal` | `family` (`0.6476`) | `"husband"`/`"wife"` hit `family`; `"judge"` missing | Added `"judge"`, `"testify"` → `Family + Criminal` |
| `FAM_NEP_PL_02` | `family` | `criminal` (`0.5856`) | `"श्रीमान्"` had halant; `"परिवार"`, `"घरभित्र"` missing | Added `"श्रीमान"`, `"परिवार"`, `"घरभित्र"` → `Family + Criminal` (`0.6223` pass!) |
| `FAM_NEP_PL_03` | `family` | `criminal` (`0.6385`) | `"कुटपिट"`/`"सजाय"` hit `criminal`; family cues missing | Added `"परिवार"`, `"घरभित्र"`, `"सताउने"` → `Family + Criminal` |
| `FAM_ENG_01` | `family` | `land` (`0.6327`) | `"property"` hit `land`; `"family"`, `"anshabanda"` missing | Added `"family"`, `"civil code"`, `"anshabanda"`, `"coparcenary"` → `Family + Land` |
| `FAM_ENG_PL_06` | `family` | `criminal` (`0.6378`) | `"police"`/`"punish"` hit `criminal`; `"boy"`, `"girl"` missing | Added `"boy"`, `"girl"`, `"minor"`, `"juvenile"` → `Criminal + Family` |
| `LAND_ENG_PL_02` | `land` | `criminal` (`0.6057`) | `"farming"`, `"crops"`, `"field"` missing in `land` | Added `"farming"`, `"crops"`, `"field"` → `land` |

### 7.4 Remaining Unresolved Bottlenecks (Cross-Lingual Pre-Guard & Preeti OCR Artifacts)

1. **7 Remaining Pre-Guard ① Rejections (`0.5790–0.5997`, 100% English):**

| Query ID | Domain | Gold Act & Section | Relevance Score | Top-100 Dense Rank | Note |
|---|---|---|---:|---:|---|
| `CRIM_ENG_03` | `criminal` | प्रमाण ऐन, २०३१ · दफा ३ | `0.5997` | `18` | `0.0003` below `0.60` |
| `LAND_ENG_02` | `land` | भूमिसम्बन्धी ऐन, २०२१ · दफा ३२ | `0.5995` | `7` | `0.0005` below `0.60` |
| `LAND_ENG_03` | `land` | भूमिसम्बन्धी ऐन, २०२१ · दफा १० | `0.5994` | `70` | `0.0006` below `0.60` |
| `CRIM_ENG_02` | `criminal` | मुलुकी अपराध संहिता ऐन, २०७४ · दफा २५३ | `0.5981` | `7` | Fixed routing (`0.5831` → `0.5981`) |
| `LAND_ENG_06` | `land` | मालपोत ऐन, २०३४ · दफा ३१ | `0.5953` | **`1`** | Exact top-1 hit rejected by `0.60` |
| `CRIM_ENG_04` | `criminal` | मुलुकी अपराध संहिता ऐन, २०७४ · दफा १७५ | `0.5891` | **`1`** | Exact top-1 hit rejected by `0.60` |
| `LAND_ENG_04` | `land` | मालपोत ऐन, २०३४ · दफा १३ | `0.5790` | **`1`** | Exact top-1 hit rejected by `0.60` |

2. **7 Corpus Chunks Unreachable in Chroma Top-100 Due to Preeti-to-Unicode OCR Corruption:**
   Verified via [`output/*_chunks.json`](output/family_chunks.json) inspection: `FAM_NEP_05` (`बालबालिका ऐन दफा ७`), `FAM_NEP_PL_03` (`घरेलु हिंसा ऐन दफा १३`), `FAM_NEP_PL_06` (`बालबालिका ऐन दफा ६६`), `FAM_ENG_03` (`बालबालिका ऐन दफा १७`), `FAM_ENG_06` (`घरेलु हिंसा ऐन दफा १४`), `FAM_ENG_PL_06` (`बालबालिका ऐन दफा ३६`), and `LAND_ENG_PL_04` (`भूमिसम्बन्धी ऐन दफा ३६`) exist in the database but contain garbled OCR text (e.g., `उम्चिक्षेत्रचाि`, `रासायमनक पदार्थ छहकनइिा`, `हवरूद्वको कसूर`, `उजुरी दर्दनु पर्नेछ`, `सिा सम्बन्धी व्वस्र्ाः`, `कूत बुझाउने सिय`).

---

## 8. Domain, Language & Query-Style Performance Breakdown

![Citation Strict Accuracy by Legal Domain, Language, and Query Style](output/llm_phase_domain_language.svg)

| Evaluation Slice | Total | Gemini (`k=2`) Cit / Sim | `qwen2.5:3b` (`k=2`) Cit / Sim | **`qwen2.5:3b` (`k=5` + Tuned) Cit / Sim** | Gain vs. Gemini |
|---|---:|---:|---:|---:|---:|
| **Criminal Law** | `24` | `66.7%` / `0.911` | `70.8%` / `0.882` | **`75.0%` / `0.892`** | **`+8.3 pp`** |
| **Family / Civil Law** | `24` | `41.7%` / `0.867` | `41.7%` / `0.849` | **`58.3%` / `0.874`** | **`+16.6 pp`** |
| **Land Law** | `24` | `37.5%` / `0.873` | `37.5%` / `0.851` | **`58.3%` / `0.853`** | **`+20.8 pp`** |
| **Nepali Queries** | `36` | `58.3%` / `0.909` | `58.3%` / `0.873` | **`77.8%` / `0.881`** | **`+19.5 pp`** |
| **English Queries** | `36` | `38.9%` / `0.849` | `41.7%` / `0.845` | **`50.0%` / `0.863`** | **`+11.1 pp`** |
| **Standard Queries** | `36` | `47.2%` / `0.877` | `47.2%` / `0.868` | **`58.3%` / `0.870`** (`80.6%` guard) | **`+11.1 pp`** |
| **Plain Language** | `36` | `50.0%` / `0.888` | `52.8%` / `0.854` | **`69.4%` / `0.876`** (`100.0%` guard) | **`+19.4 pp`** |

### Qualitative Language Observation (`qwen2.5:3b` vs. Gemini)
- While Post-LLM Guard ② drift remained **`0 / 65`** (minimum `post_similarity` = `0.7612`), spot checks on `qwen2.5:3b` responses at `k=2` showed `5` English queries (`CRIM_ENG_05`, `CRIM_ENG_PL_01`, `CRIM_ENG_PL_05`, `FAM_ENG_01`, `FAM_ENG_PL_01`) answered in Devanagari instead of English when retrieved context was Nepali, plus occasional cross-script tokens (`दिइছে`, `तक`, `छिन्नभिन्न`).

---

## 9. Stratified Dev / Test Splits & 24 Out-of-Corpus Hard Legal Negatives

To prevent threshold tuning and retrieval adjustments from being evaluated on the same data used to select them, `data/eval_set_90.json` was partitioned deterministically into stratified **`dev`** (`N=58`) and **`test`** (`N=56`) datasets, augmented with **24 out-of-corpus hard legal negatives** ([`data/hard_negatives_24.json`](data/hard_negatives_24.json)) verified against `output/*_chunks.json` across 6 legal domains absent from the corpus:

| Split / Dataset File | In-Domain | Soft Controls | Hard Legal Negatives | Total | Purpose |
|---|---:|---:|---:|---:|---|
| [`data/eval_set_dev.json`](data/eval_set_dev.json) | `36` (`12/12/12`, `18 NE / 18 EN`, `18 std / 18 plain`) | `10` (`5 NE / 5 EN`) | `12` (`6 NE / 6 EN`) | **`58`** | ROC & threshold tuning only |
| [`data/eval_set_test.json`](data/eval_set_test.json) | `36` (`12/12/12`, `18 NE / 18 EN`, `18 std / 18 plain`) | `8` (`4 NE / 4 EN`) | `12` (`6 NE / 6 EN`) | **`56`** | Held-out ablation, LLM eval, audit |
| **Hard Legal Negatives Split** | — | — | `24` (`4` each: Tax, Labour, Company, Constitutional, Immigration, Criminal Procedure) | **`24`** | Stress-tests Guard ① on realistic legal boundaries |

---

## 10. `Dev`-Only Threshold & ROC Analysis (Soft Controls vs. Hard Legal Negatives)

![Guard 1 ROC-AUC on Soft vs Hard Negatives and 30-Answer Faithfulness Audit](output/llm_phase_faithfulness_and_hardneg.svg)

Running [`run_evaluation.py`](run_evaluation.py) on [`data/eval_set_dev.json`](data/eval_set_dev.json) (`hybrid_federated`, `top_k=5`) exposes a major blind spot when Guard ① ($\tau_1$) is tested only on off-topic non-legal queries vs. out-of-corpus Nepalese law questions:

| Dev Threshold Sweep (`N=36` In-Domain vs. Negatives) | ROC-AUC | Best F1 Point ($\tau_1$, F1) | Best Youden $J$ ($\tau_1^*$, TPR, TNR, Acc) | Sensitivity `@0.60` | Specificity `@0.60` |
|---|---:|---|---|---:|---:|
| **Dev vs. Soft Controls Only (`N=10`)** | **`0.9889`** | `0.58` (`F1 = 0.973`) | **`0.60`** (`TPR=94.4%`, `TNR=90.0%`, `Acc=93.5%`) | `94.4%` (`34/36`) | **`90.0%` (`9/10`)** |
| **Dev vs. Hard Legal Negatives Only (`N=12`)** | **`0.7164`** | `0.59` (`F1 = 0.878`) | **`0.62`** (`TPR=83.3%`, `TNR=58.3%`, `Acc=77.1%`) | `94.4%` (`34/36`) | **`16.7%` (`2/12`)** |
| **Dev vs. All Negatives (`Soft + Hard`, `N=22`)** | **`0.8403`** | `0.59` (`F1 = 0.857`) | **`0.62`** (`TPR=83.3%`, `TNR=77.3%`, `Acc=81.0%`) | `94.4%` (`34/36`) | **`50.0%` (`11/22`)** |

### Held-Out `Test` Verification (`tau_1 = 0.60` vs. Dev-Tuned `tau_1^* = 0.62`)

| Operating Threshold Evaluated Once on `data/eval_set_test.json` | Pre-Guard Sensitivity | Soft Specificity (`N=8`) | Hard-Neg Specificity (`N=12`) | Combined Neg Specificity | Citation Strict Acc |
|---|---:|---:|---:|---:|---:|
| **$\tau_1 = 0.60$ (Production Baseline)** | **`86.11%` (`31/36`)** | `87.50%` (`7/8`) | `33.33%` (`4/12`) | `55.00%` (`11/20`) | **`55.56%` (`20/36`)** |
| **$\tau_1^* = 0.62$ (Dev Youden Point)** | `72.22%` (`26/36`) | **`100.00%` (`8/8`)** | **`50.00%` (`6/12`)** | **`70.00%` (`14/20`)** | `44.44%` (`16/36`) |

- **Empirical Takeaway:** Off-topic controls (recipes, sports, weather) overestimate Guard ① separation (`AUC = 0.9889` vs. `0.7164` on out-of-corpus law). Raising the global threshold to `0.62` boosts negative specificity (`55% -> 70%`) but cuts legal recall by `13.9 pp` (English citation accuracy drops `33.3% -> 16.7%`). Thus $\tau_1 = 0.60$ remains the production threshold, while rejecting out-of-corpus legal queries requires an explicit Act-scope classifier rather than cosine thresholding alone.

---

## 11. 4-Way Retrieval Ablation on Held-Out `Test` Split (`Recall@k` & `MRR`)

![4-Way Retrieval Ablation on Held-Out Test Split](output/llm_phase_ablation_mrr.svg)

All four retrieval configurations were evaluated identically on [`data/eval_set_test.json`](data/eval_set_test.json) (`top_k=5`, `Guard1=0.60`):

| Retrieval Mode | Domain Routing | `Recall@1` | `Recall@3` | `Recall@5` | `MRR` | Citation Strict Acc (Post-Guard) | Nepali / English `Recall@5` | Soft / Hard-Neg Spec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`bm25_only`** (Single-Domain) | `94.44%` | `22.22%` | `33.33%` | `33.33%` | `0.2685` | `33.33%` | `66.7%` / `0.0%` | `25.0%` / `33.3%` |
| **`dense_only`** (Single-Domain) | `94.44%` | **`52.78%`** | `58.33%` | `61.11%` | **`0.5579`** | `52.78%` | `72.2%` / `50.0%` | **`100.0%`** / **`41.7%`** |
| **`hybrid_rrf`** (Single-Domain) | `94.44%` | `47.22%` | **`61.11%`** | **`66.67%`** | `0.5449` | **`58.33%`** | **`83.3%`** / `50.0%` | **`100.0%`** / **`41.7%`** |
| **`hybrid_federated`** (Multi-Domain) | **`100.00%`** | `50.00%` | **`61.11%`** | `63.89%` | `0.5532` | `55.56%` | `77.8%` / `50.0%` | `87.5%` / `33.3%` |

- **Ablation Conclusions:**
  1. **`bm25_only` fails cross-lingually (`0.0%` English `Recall@5`)** but strongly boosts Nepali statutory matching (`66.7%`).
  2. **Adding BM25 + RRF (`hybrid_rrf`) over `dense_only`** raises overall `Recall@5` (`61.11% -> 66.67%`), strict citation accuracy (`52.78% -> 58.33%`), Nepali `Recall@5` (`72.2% -> 83.3%`), and Land `Recall@5` (`50.0% -> 66.7%`).
  3. **`hybrid_federated` achieves `100.0%` domain routing** and beats `hybrid_rrf` on `MRR` (`0.5532` vs `0.5449`), at a modest specificity trade-off (`100.0% -> 87.5%` soft, `41.7% -> 33.3%` hard-neg) from querying a secondary collection.

---

## 12. Generation Path Evaluation & 30-Answer Manual Faithfulness Audit

![Held-Out Test Generation Comparison and 30-Answer Faithfulness Audit](output/llm_phase_generation_comparison.svg)

### 12.1 Controlled Comparison: `Gemini` vs. `qwen2.5:3b` vs. `extractive_grounding` (Identical Held-Out `Test` Chunks)

All three generation paths were evaluated on the exact same held-out split ([`data/eval_set_test.json`](data/eval_set_test.json), `N=56`, `hybrid_federated`, `top_k=5`, Guard ① threshold `0.60`), yielding identical retrieval metrics (`100.0%` routing, `63.89%` `Recall@5`, `0.5532` `MRR`, `55.56%` citation strict accuracy, `31/36` in-domain queries passed Guard ①).

> **Note on Google Gemini Model Availability:** When testing [`call_gemini`](backend/rag_service.py) live with `GEMINI_API_KEY`, Google's API deprecated `gemini-2.5-flash` for new API keys (`404 NOT_FOUND`: *"models/gemini-2.5-flash is no longer available to new users. Please update your code to use models/gemini-3.5-flash-lite"*). Consequently, [`call_gemini`](backend/rag_service.py) prioritizes `gemini-3.5-flash-lite` (with `gemini-3.5-flash` / `gemini-3.8-flash` / `gemini-2.5-flash` fallback and `429` retry-next-model), and [`run_evaluation.py`](run_evaluation.py) uses `--delay 4.5` pacing to achieve **`31/31` live Gemini generations (`0` extractive fallbacks)** across all Guard ① passed test queries.

| System / Provider (`data/eval_set_test.json`, `hybrid_federated`, `top_k=5`) | Semantic Sim vs. Gold | Guard ② `post_similarity` (`Drift < 0.50`) | Output Language Match (`NE` / `EN`) | No Inline Section Leak (`Prompt Rule #3`) | Mean / Median Latency |
|---|---:|---:|---:|---:|---:|
| **`extractive_grounding`** (No LLM) | `0.8600` | `0.9203` (`0` drifts) | `58.06%` (`100%` / `0%`) | `0.00%` (`0/31`; raw chunks quote `दफा`) | `144.5` / `133.2 ms` |
| **`qwen2.5:3b`** (`ollama`, `100% GPU`) | `0.8811` | `0.8490` (`0` drifts) | **`80.65%`** (`100%` / `53.8%`) | `67.74%` (`21/31` obeyed rule) | `5585.5` / `4895.9 ms` |
| **`Gemini`** (`gemini-3.5-flash-lite` primary, API) | **`0.8833`** | `0.8693` (`0` drifts) | **`80.65%`** (`88.9%` / **`69.2%`**) | **`96.77%`** (`30/31` obeyed rule) | **`2226.5` / `2212.5 ms`** |

- **By-Language Gemini vs. Qwen Highlights (`output/llm_eval_test_gemini_summary.json`):** On Nepali in-domain queries, Gemini achieved `0.912` mean semantic similarity vs. gold (and `88.9%` language match; the only `2/18` misses were honest `"I cannot find..."` abstentions phrased in English on `CRIM_NEP_PL_04` and `FAM_NEP_PL_02`). On English queries, Gemini raised English output language compliance (`69.2%` vs. `53.8%` Qwen, `0.0%` Extractive) and attained `96.77%` prompt citation-rule compliance (only `LAND_NEP_04` leaked `दफा ३३`).

### 12.2 Manual Claim-by-Claim & Numerical Faithfulness Audit (`N = 30` Matched Test Answers)

The exact same **30** sampled Guard ①-passed test queries were audited manually claim-by-claim and number-by-number against their retrieved source chunks for both **`qwen2.5:3b`** ([`output/faithfulness_audit_30.csv`](output/faithfulness_audit_30.csv)) and **`Gemini` (`gemini-3.5-flash-lite`)** ([`output/faithfulness_audit_30_gemini.csv`](output/faithfulness_audit_30_gemini.csv)):

| Audit Category | `qwen2.5:3b` (`N=30`) | `Gemini` (`N=30`) | Guard ② Caught (`<0.50`) | Comparative Findings |
|---|---:|---:|---:|---|
| **Faithful** | `5` (`16.7%`) | **`28` (`93.3%`)** | `0` (both) | Gemini had `20` accurate statutory answers (`1` w/ inline `दफा ३३`, `3` in NE for EN queries), `1` clean synthesis, & `7` honest abstentions when gold sections were unretrieved |
| **Partially Faithful / Incomplete** | `7` (`23.3%`) | **`2` (`6.7%`)** | `0` (both) | Gemini `[13]` (`FAM_ENG_PL_06`) misread OCR `निघन्कसूर` clause; Gemini `[29]` (`LAND_NEP_06`) mixed Civil Code `पञ्जिकाधिकारी` Sec 349 High Court appeal into Land Act reply |
| **Unfaithful (Total)** | `18` (`60.0%`) | **`0` (`0.0%`)** | `0` (both) | Zero hallucinated penalties, zero section/penalty conflations (`Sec 107` vs `109`, `Sec 100` vs `174`), zero Hindi drift, zero token loops on Gemini |
| **— Direct Negation / Legal Inversions** | `5` (`16.7%`) | **`0` (`0.0%`)** | `0` (both) | Qwen inverted `CRIM_ENG_PL_04`, `FAM_ENG_PL_02`, `LAND_ENG_PL_04`, `LAND_NEP_PL_02`, `LAND_NEP_PL_06`; Gemini preserved polarity on all 5 (`0` inversions) |

<details>
<summary><strong>Gemini (`gemini-3.5-flash-lite`) Full 30-Answer Claim & Numerical Audit Table (click to expand)</strong></summary>

| # | Query ID | Lang | `post_sim` | Verdict | Numbers in Answer vs. Source | Audit Notes |
|---:|---|---|---:|---|---|---|
| 1 | `CRIM_ENG_PL_02` | `en` | `0.8755` | **Faithful (Exact)** | `1 yr, 10000 Rs` == Sec 236 | Exact offense & penalty in clean English; zero section leak |
| 2 | `CRIM_ENG_PL_04` | `en` | `0.9492` | **Faithful (Wrong Lang)** | `3m/30k, 1y/50k, +3m/+10k, 1y/10k` == Sec 125 | All 8 figures & rules exact; answered in Nepali w/ `जु of` typo |
| 3 | `CRIM_ENG_PL_06` | `en` | `0.7620` | **Faithful (Honest Abstention)** | `None` (Sec 41 absent) | Honestly abstained without importing outside knowledge |
| 4 | `CRIM_ENG_06` | `en` | `0.8387` | **Faithful (Exact)** | `None` (Sec 25 plaintiff burden) | Exact match to Sec 25 without inventing extra proof standards |
| 5 | `CRIM_NEP_PL_02` | `ne` | `0.9477` | **Faithful (Exact)** | `5 yrs, 50000 Rs` == Sec 107 | Picked food Sec 107 (`5y/50k`) cleanly over non-food Sec 109 |
| 6 | `CRIM_NEP_PL_04` | `ne` | `0.7574` | **Faithful (Honest Abstention)** | `None` (Sec 276(3) absent) | Sec 276 chunk stopped before penalty clause; abstained (EN reply) |
| 7 | `CRIM_NEP_PL_06` | `ne` | `0.9391` | **Faithful (Exact)** | `5y+50k, 3m/3k, +3m` == Sec 168 | All 5 witchcraft/Chhaupadi/official figures match Sec 168 |
| 8 | `CRIM_NEP_02` | `ne` | `0.9116` | **Faithful (Exact)** | `10 yrs, 100000 Rs` == Sec 183 | Exact attempt-to-murder rule & penalty; zero section conflation |
| 9 | `CRIM_NEP_04` | `ne` | `0.9376` | **Faithful (Exact)** | `20 yrs, 3 yrs, 30000 Rs` == Sec 173 | Exact age threshold, voidness, and penalty; clean Nepali |
| 10 | `CRIM_NEP_06` | `ne` | `0.8447` | **Faithful (Exact)** | `None` (Sec 11) | Preserved `होस छँदै` condition & omitted inline section leak |
| 11 | `FAM_ENG_PL_02` | `en` | `0.8492` | **Faithful (Exact)** | `None` (Sec 117) | Accurate father visitation, court fallback, and child-interest ban |
| 12 | `FAM_ENG_PL_04` | `en` | `0.7738` | **Faithful (Honest Abstention)** | `None` (Sec 81 absent) | Honestly abstained when surname Sec 81 was absent from top-5 |
| 13 | `FAM_ENG_PL_06` | `en` | `0.8054` | **Partial (OCR Misread / Mix)** | `<16 yrs` == Sec 9.7 (Sec 36 absent) | Abstained on 9yo gap, but misread OCR `निघन्कसूर` & mixed NE+EN |
| 14 | `FAM_ENG_02` | `en` | `0.9627` | **Faithful (Wrong Lang)** | `<5y, 5-10y, >=10y` == Sec 115 | Complete custody & remarriage rules accurate; answered in Nepali |
| 15 | `FAM_ENG_04` | `en` | `0.8657` | **Faithful (Exact)** | `20 yrs` == Sec 70 | All 4 marriage conditions + custom exception + 20y age in English |
| 16 | `FAM_ENG_06` | `en` | `0.7840` | **Faithful (Honest Abstention)** | `None` (Sec 14 `90d` absent) | Abstained cleanly without confusing `30d` mediation window |
| 17 | `FAM_NEP_PL_02` | `ne` | `0.7594` | **Faithful (Honest Abstention)** | `None` (Sec 4 absent) | Abstained cleanly when Sec 4 reporting channels weren't in top-5 |
| 18 | `FAM_NEP_PL_04` | `ne` | `0.9591` | **Faithful (Exact)** | `3m, 15d, 1m, 2 wit.` == Sec 404 | Full eviction workflow (3m -> ward 15d -> 1m -> police + 2 witnesses) |
| 19 | `FAM_NEP_PL_06` | `ne` | `0.8521` | **Faithful (Clean Synthesis)** | `None` (Sec 66 + Sec 9) | Decoded OCR child-punishment clause cleanly without Sec 212 conflation |
| 20 | `FAM_NEP_02` | `ne` | `0.9125` | **Faithful (Exact)** | `None` (Sec 100) | Accurate lump-sum/monthly alimony & remarriage cutoff |
| 21 | `LAND_ENG_PL_02` | `en` | `0.7755` | **Faithful (Honest Abstention)** | `None` (Sec 287 absent) | Abstained cleanly without misusing unregistered-land Sec 26 |
| 22 | `LAND_ENG_PL_04` | `en` | `0.7568` | **Faithful (Honest Abstention)** | `None` (Sec 36 absent) | Abstained cleanly without inverting Sec 9.6 seed-interest rule |
| 23 | `LAND_ENG_PL_06` | `en` | `0.9117` | **Faithful (Wrong Lang)** | `None` (Sec 24क confiscation) | Accurately extracted retrieved Sec 24क confiscation rule (in Nepali) |
| 24 | `LAND_NEP_PL_02` | `ne` | `0.8513` | **Faithful (Exact)** | `None` (Sec 21) | Accurate crop-disaster land tax remission without inversion |
| 25 | `LAND_NEP_PL_04` | `ne` | `0.9442` | **Faithful (Minor OCR Copy)** | `None` (Sec 15) | Accurate arrears freeze + farming right; copied 3 OCR spellings |
| 26 | `LAND_NEP_PL_06` | `ne` | `0.9308` | **Faithful (Exact)** | `None` (Sec 371 + Sec 276) | Accurately prohibited blocking public paths, water & grazing |
| 27 | `LAND_NEP_02` | `ne` | `0.8776` | **Faithful (Context-Limited)** | `None` (Sec 29(1)-(2)) | Accurate default & court eviction without inventing unretrieved causes |
| 28 | `LAND_NEP_04` | `ne` | `0.8498` | **Faithful (Inline Sec Leak)** | `50%, Sec 33` == Sec 33 half cap | Accurate `50%` cap, but leaked `दफा ३३` & `मुख्य वा वार्षिक` phrasing |
| 29 | `LAND_NEP_06` | `ne` | `0.8712` | **Partial (Cross-Act Mix)** | `35 days` (Sec 31 / Sec 349) | Mixed Civil Code Sec 349 Registrar High-Court appeal into Land Act reply |
| 30 | `FAM_NEP_04` | `ne` | `0.9252` | **Faithful (Within Context)** | `10 yrs, 45-55 yrs` == Sec 192 | Cleanly separated Sec 171 domestic rules from Sec 192 foreigner ages |

</details>

<details>
<summary><strong>Local `qwen2.5:3b` Full 30-Answer Claim & Numerical Audit Table (click to expand)</strong></summary>

| # | Query ID | Lang | `post_sim` | Verdict | Numbers in Answer vs. Source | Audit Notes |
|---:|---|---|---:|---|---|---|
| 1 | `CRIM_ENG_PL_02` | `en` | `0.8722` | **Faithful** (Sec Leak) | `1 yr, 10000 Rs, Sec 236` == Source | Exact penalty match; leaked `दफा २३६` |
| 2 | `CRIM_ENG_PL_04` | `en` | `0.7793` | **Unfaithful (Inversion)** | `None` vs `3m/30k, 1y/50k, 1y/10k` | Inverted Sec 125: claimed gambling/betting is "not illegal" |
| 3 | `CRIM_ENG_PL_06` | `en` | `0.8079` | **Partial** | `None` (Sec 41 absent) | Stated not in text, yet answered "No" from prior |
| 4 | `CRIM_ENG_06` | `en` | `0.8407` | **Partial** | `None` (Sec 25) | Added "beyond a reasonable doubt" not in chunk |
| 5 | `CRIM_NEP_PL_02` | `ne` | `0.8743` | **Unfaithful (Conflation)** | `3 yrs, 30k` vs Sec 107 `5 yrs+50k` | Used non-food Sec 109 penalty instead of food Sec 107 |
| 6 | `CRIM_NEP_PL_04` | `ne` | `0.8100` | **Unfaithful (Misattrib.)** | `Sec 268` vs Sec 276 forgery | Cited stamp-tools Sec 268 (`पर्यंत` Hindi); omitted penalty |
| 7 | `CRIM_NEP_PL_06` | `ne` | `0.8180` | **Partial** | `None` vs `5y+50k`, `3m/3k` | Garbled ending (`दो समयको`); omitted all numbers |
| 8 | `CRIM_NEP_02` | `ne` | `0.8854` | **Unfaithful (Conflation)** | `Sec 183, 250, 3` vs `10y+100k` | Conflated attempt murder with contract fraud Sec 250; omitted penalty |
| 9 | `CRIM_NEP_04` | `ne` | `0.9294` | **Faithful** (Minor Typo) | `3 yrs, 30000 Rs` == Source | Exact penalty match; `छिन्नभाग (३)` phrasing; omitted `20 yrs` |
| 10 | `CRIM_NEP_06` | `ne` | `0.8528` | **Faithful** (Sec Leak) | `Sec 11` == Source | Matches dying declaration; omitted `होस छँदै`, leaked Sec 11 |
| 11 | `FAM_ENG_PL_02` | `en` | `0.8386` | **Unfaithful (Inversion)** | `None` (Sec 117) | Inverted Sec 117: claimed father "cannot visit" |
| 12 | `FAM_ENG_PL_04` | `en` | `0.7835` | **Unfaithful (Fabricated)** | `Sec 9.7` (Sec 81 absent) | Invented meaning for Sec 9.7 (children's surname rule) |
| 13 | `FAM_ENG_PL_06` | `en` | `0.7916` | **Unfaithful (Hallucinated)** | `<10 yrs -> fine` (not in src) | Fabricated "punishment is limited to a fine" for `<10` |
| 14 | `FAM_ENG_02` | `en` | `0.8286` | **Unfaithful (Distorted)** | `None` vs `<5y, >=5y, >=10y` | Omitted all age/remarriage conditions; distorted custody rule |
| 15 | `FAM_ENG_04` | `en` | `0.8492` | **Unfaithful (Wrong Lang)** | `None` vs `>=20 yrs` | Garbled Nepali reply to English query; omitted `20 yrs` |
| 16 | `FAM_ENG_06` | `en` | `0.7994` | **Faithful (Abstention)** | `None` (Sec 14 `90d` absent) | Honestly abstained when deadline chunk was not retrieved |
| 17 | `FAM_NEP_PL_02` | `ne` | `0.8936` | **Unfaithful (Garbled)** | `Sec 9.घ` (Sec 4 absent) | Garbled output; missed police/ward/women's commission |
| 18 | `FAM_NEP_PL_04` | `ne` | `0.8702` | **Partial** | `3 mo` vs `3m, 15d, 1m, 2 wit.` | Focused on Sec 400(ग); omitted Sec 404 eviction timeline |
| 19 | `FAM_NEP_PL_06` | `ne` | `0.7953` | **Unfaithful (Conflation)** | `Sec 300` (harassment/hostage) | Conflated hostage Sec 212 & letters Sec 300; failed prohibition |
| 20 | `FAM_NEP_02` | `ne` | `0.8576` | **Unfaithful (Conflation)** | `sub-4/1/3` vs Sec 100 | Cited dowry harassment Sec 174 clauses as divorce alimony |
| 21 | `LAND_ENG_PL_02` | `en` | `0.7993` | **Unfaithful (Misattrib.)** | `Sec 26` (Sec 287 absent) | Misread unregistered-land permit Sec 26 as trespass stop right |
| 22 | `LAND_ENG_PL_04` | `en` | `0.8293` | **Unfaithful (Inversion)** | `None` (Sec 9.6 inverted) | Inverted `व्याज लिन पाउनेछैन` into "landlord can charge interest" |
| 23 | `LAND_ENG_PL_06` | `en` | `0.8472` | **Unfaithful (Loop)** | `None` | Wrong language (Nepali) + infinite `लाई असािी` token loop |
| 24 | `LAND_NEP_PL_02` | `ne` | `0.8567` | **Unfaithful (Inversion)** | `None` (Sec 21) | Inverted tax remission (`मिन्हा` -> `मिनाहुँदैन`) |
| 25 | `LAND_NEP_PL_04` | `ne` | `0.9272` | **Faithful** | `None` (Sec 15) | Preserved both tax freeze and right to continue farming |
| 26 | `LAND_NEP_PL_06` | `ne` | `0.8293` | **Unfaithful (Inversion)** | `None` (Sec 371) | Inverted public path protection (`पाउने छैन` -> `बन्द गर्न पाउँछ`) |
| 27 | `LAND_NEP_02` | `ne` | `0.8948` | **Partial** | `None` vs `30 days` | Copied removal clause omitting `30 days` & non-payment ground |
| 28 | `LAND_NEP_04` | `ne` | `0.8696` | **Unfaithful (Hindi)** | `Sec 9.2, 9.6` vs Sec 33 `50%` | Answered in Hindi; missed `आधीभन्दा बढी` (`50%`) limit |
| 29 | `LAND_NEP_06` | `ne` | `0.8854` | **Partial** | `None` vs `35 days` | Cited District Court from retrieved Sec 31; omitted deadline |
| 30 | `FAM_NEP_04` | `ne` | `0.9154` | **Partial** | `None` vs `10 yrs, 45-55 yrs` | Used foreigner adoption Sec 192; omitted `10y` & `45-55y` limits |

</details>

- **Critical Insight on Generation & Guard ②:** While `qwen2.5:3b` runs on 6 GB VRAM (`5.59s` mean), **a 3B local model is unsafe for unverified statutory prose (`60.0%` unfaithful, `5` direct inversions, `0/30` caught by Guard ② cosine similarity)** — Guard ② scored Gemini honest abstentions (`0.757–0.784`) nearly identically to Qwen direct inversions (`0.779–0.857`). Switching the LLM generator to **Gemini (`gemini-3.5-flash-lite`)** raised faithfulness from **`16.7%` -> `93.3%` (`0` unfaithful, `0` inversions)**, raised citation-rule compliance (`67.7%` -> `96.8%`), raised English answer compliance (`53.8%` -> `69.2%`), and cut mean latency by **`2.5x`** (`5.59s` -> `2.23s`).
- **Blind Human Evaluation Workbook Ready:** Exported randomized anonymized 3-way triples (`System 1 / System 2 / System 3` spanning `gemini`, `qwen2.5:3b`, and `extractive_grounding`) to [`output/human_eval_blind_30.csv`](output/human_eval_blind_30.csv) (key in [`output/human_eval_blind_30_key.json`](output/human_eval_blind_30_key.json)) with empty evaluator columns, replacing the earlier rule-synthesized scores in `scratch/evaluate_human_expert.py`.

---

## 13. Canonical Metric Definitions & Number Reconciliation

| Metric Name | Formal Mathematical Definition | Evaluation Scope |
|---|---|---|
| **Domain Routing Accuracy** | $\frac{1}{\|Q_{\text{in}}\|} \sum_{q} \mathbb{I}(\text{true\_domain}(q) \in \text{routed\_domains}(q))$ | All in-domain queries |
| **Retrieval `Recall@k`** | $\frac{1}{\|Q_{\text{in}}\|} \sum_{q} \mathbb{I}(\text{rank}_q \le k)$ over unfiltered `raw_citations` (`k \in \{1, 3, 5\}`) | All in-domain queries (pre-Guard) |
| **Mean Reciprocal Rank (`MRR`)** | $\frac{1}{\|Q_{\text{in}}\|} \sum_{q} \frac{\mathbb{I}(\text{rank}_q \neq \text{None})}{\text{rank}_q}$ over `raw_citations` | All in-domain queries (pre-Guard) |
| **Citation Strict Accuracy** | $\frac{1}{\|Q_{\text{in}}\|} \sum_{q} \mathbb{I}(\text{pre\_guard\_passed}(q) \land \exists c \in \text{citations}(q): \text{ActMatch} \land \text{SecMatch})$ | End-to-end (post-Guard ①) |
| **Section Hit Rate** | $\frac{1}{\|Q_{\text{in}}\|} \sum_{q} \mathbb{I}(\text{pre\_guard\_passed}(q) \land \exists c \in \text{citations}(q): \text{SecMatch})$ | End-to-end (post-Guard ①) |
| **Pre-Guard Sensitivity (TPR)** | $\frac{\text{TP}}{\text{TP}+\text{FN}} = \frac{1}{\|Q_{\text{in}}\|} \sum_{q} \mathbb{I}(S_{\text{pre}}(q) \ge \tau_1)$ | All in-domain queries |
| **Soft Control Specificity** | $\frac{1}{\|Q_{\text{ctrl}}\|} \sum_{q} \mathbb{I}(S_{\text{pre}}(q) < \tau_1)$ on non-legal controls (`CTRL_*`) | Soft controls only |
| **Hard-Negative Specificity** | $\frac{1}{\|Q_{\text{hn}}\|} \sum_{q} \mathbb{I}(S_{\text{pre}}(q) < \tau_1)$ on uncovered Nepalese law (`HN_*`) | Hard legal negatives only |
| **Semantic Fidelity vs. Gold** | Mean $\cos(E(\text{gold\_answer}), E(\text{answer}))$ using `multilingual-e5-large` | Guard-passed in-domain queries |
| **Post-Guard ② Similarity** | $\cos(E(\text{best\_context}), E(\text{answer}))$; drift warning if $< 0.50$ | Guard-passed queries |
| **Output Language Match %** | Nepali query contains `[\u0900-\u097F]`; English query contains `[a-zA-Z]` and no Devanagari | Guard-passed in-domain queries |
| **Citation Integrity (No Leak)** | Answer matches zero inline `(?:दफा\|section\|sec\.)\s*[0-9०-९]+` strings (Prompt Rule #3) | Guard-passed in-domain queries |

### Historical Reconciliation
- **`18` vs. `22` vs. `90` vs. `58/56`:** Phase 7 used `18` in-domain + `4` soft controls (`22` total); Phase 8/LLM expanded to `90` (`72` in-domain + `18` soft controls), then split into `dev` (`58` = `36 + 10 + 12`) and `test` (`56` = `36 + 8 + 12`).
- **`0.899` vs. `0.860` vs. `0.891` / `0.594`:** In [Phase7_Evaluation_Report.md](Phase7_Evaluation_Report.md), `0.899` is the Criminal domain mean similarity and `0.860` is the overall mean similarity; `0.891` and `0.594` do not exist in any generated artifact in this repository.
- **`"Bilingual Correctness (94.1%)"`:** Undefined in code; retired in favor of language-stratified `Recall@5`, `MRR`, `Citation Strict Accuracy`, and `Output Language Match %`.

---

## 14. Updated 9-Point Review Checklist & Remaining Actions

| # | Checklist Requirement | Current Status | Notes / Remaining Dependency |
|---:|---|---|---|
| **1** | 60–100 balanced queries + plain language | **DONE** | [`data/eval_set_90.json`](data/eval_set_90.json) (`72` balanced in-domain + `18` controls) |
| **2** | Dev/test split; tune only on `dev`, report on `test` | **DONE** | [`data/eval_set_dev.json`](data/eval_set_dev.json) (`58`) & [`data/eval_set_test.json`](data/eval_set_test.json) (`56`) |
| **3** | 20+ hard negatives from uncovered Nepalese law | **DONE** | [`data/hard_negatives_24.json`](data/hard_negatives_24.json) (`24` queries across 6 uncovered Acts) |
| **4** | 4-way retrieval ablation on same `test` set | **DONE** | `bm25_only`, `dense_only`, `hybrid_rrf`, `hybrid_federated` on `eval_set_test.json` |
| **5** | Report `Recall@k` and `MRR` alongside strict citation | **DONE** | Added to [`run_evaluation.py`](run_evaluation.py) (`Recall@1/@3/@5`, `MRR`) |
| **6** | Evaluate LLM path (`Gemini` vs. `extractive`) | **DONE** | [`output/llm_eval_test_gemini_summary.json`](output/llm_eval_test_gemini_summary.json) (`31/31` live calls, `0` fallbacks via `gemini-3.5-flash-lite` as `gemini-2.5-flash` was deprecated by Google for new keys) vs. `qwen2.5:3b` vs. `extractive_grounding` on `eval_set_test.json` |
| **7** | Manual claim & number audit on 30 answers | **DONE** | Audited both `qwen2.5:3b` ([`output/faithfulness_audit_30.csv`](output/faithfulness_audit_30.csv): `5/30` faithful, `18/30` unfaithful) and `Gemini` ([`output/faithfulness_audit_30_gemini.csv`](output/faithfulness_audit_30_gemini.csv): `28/30` faithful, `2/30` partial, `0/30` unfaithful) |
| **8** | Legal evaluators re-score LLM-generated answers | **READY (Pending Humans)** | Exported 3-way blind workbook [`output/human_eval_blind_30.csv`](output/human_eval_blind_30.csv) (`gemini` / `qwen2.5:3b` / `extractive`); awaiting real evaluator scores |
| **9** | Define metrics in one place & reconcile numbers | **DONE** | Reconciled in Section 13 above and Section 0 of [Phase7_Evaluation_Report.md](Phase7_Evaluation_Report.md) |
| **+** | Unit test suite (`pytest -v`) | **DONE (`20/20`)** | Fixed `_collection.query` fallback in [`backend/rag_service.py`](backend/rag_service.py) |

