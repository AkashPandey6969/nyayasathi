# NyayaSathi v1 Phase 10 Baseline Report (`eval_set_dev.json`)

**Freeze Date:** December 17, 2026  
**Git Commit Before Baseline Artifacts:** `c11f624` (`main`)  
**Benchmark File (`dev` only — `eval_set_test.json` untouched):** [`data/eval_set_dev.json`](../data/eval_set_dev.json) (`N = 58`: `36` in-domain [`12` Criminal, `12` Family, `12` Land; `18` Nepali, `18` English], `10` soft off-topic controls, `12` hard out-of-corpus legal negatives)  
**Retrieval Configuration (Frozen):** `--mode hybrid_federated`, `--top-k 5`, `PRE_LLM_GUARD_THRESHOLD = 0.6`, `POST_LLM_GUARD_THRESHOLD = 0.5`, `rrf_k = 60`, `BM25 (k1=1.5, b=0.75)`  
**Rule Compliance:** Strictly measurement-only. Zero fixes or modifications were applied to retrieval, prompts, thresholds, models, data, [`run_evaluation.py`](../run_evaluation.py), or `backend/*`.

---

## 1. Executive Summary & Validity Status

| Provider Requested | Validity as Single-Model Baseline | Active Calls (`45 / 58`) | Exact Model IDs Returned | Key Summary (`dev`, `N=58`) |
|---|---|---:|---|---|
| **`extractive`** | **VALID (Non-LLM Baseline)** | `45` (`34` in-domain + `11` leaked negs) | `45 × extractive_grounding` | `100%` routing, `72.22%` strict cit, `69.44%` `Recall@5`, `0.6144` `MRR`, `155.9 ms` passed mean |
| **`ollama` (`qwen2.5:3b`)** | **VALID (Local GPU LLM)** | `45` | `45 × qwen2.5:3b` (`0` fallbacks) | `86.11%` in-domain answered, `8.33%` LLM abstain, `5907.6 ms` passed mean, `67.65%` no-leak |
| **`gemini`** | **INVALID (Mixed Models)** | `45` | `42 × gemini-3.5-flash-lite`<br>`2 × gemini-3.6-flash` (`req: gemini-3.5-flash`)<br>`1 × gemini-3.8-flash` | Hit transient `503 UNAVAILABLE` on `[20]`, `[21]`, `[22]`, silently switching models and skewing mean latency (`13,353.0 ms` mean vs `2,703.9 ms` median) |

---

## 2. Environment, Frozen Parameters, Prompt & Key Checksums

Recorded verbatim in [`baseline/env_manifest.json`](env_manifest.json) and [`baseline/pip_packages.json`](pip_packages.json) (`147` installed packages):

- **OS / Python / PyTorch / GPU:** `Windows-10-10.0.26300-SP0` · Python `3.11.9` · `torch 2.14.1+cu130` (`CUDA: True`, CUDA `13.0`) · `NVIDIA GeForce RTX 4050 Laptop GPU` (`6141 MiB` VRAM, Driver `581.57`)
- **Tooling:** Ollama `0.40.22` (`qwen2.5:3b`, ID `357c53fb659c`, `1.9 GB`) · Node `v24.18.1` · npm `11.16.0`
- **Embedding Model:** `intfloat/multilingual-e5-large` (`local_files_only: True`, CUDA)
- **LLM Fallback Chain (`backend/rag_service.py`):** `OLLAMA_MODEL=qwen2.5:3b` · `GEMINI_MODELS=["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.8-flash", "gemini-2.5-flash"]`

<details>
<summary><strong>Frozen System Prompt (`PROMPT_TEMPLATE` in <code>backend/rag_service.py</code>)</strong></summary>

```text
You are an expert Nepalese legal assistant. You are given a context of extracted legal text to answer the user's question.

CRITICAL INSTRUCTIONS:
1. You MUST answer the question using ONLY the provided context.
2. DO NOT hallucinate or make up laws.
3. DO NOT mention Act names, Chapter numbers, or Section (दफा) numbers in your response. Citations will be provided automatically by our system. Just explain the legal concept and answer accurately in the user's language (Nepali if asked in Nepali, English if asked in English).
4. If the context does not contain the answer, say "I cannot find the answer in the provided legal text."

Context:
{context}

Question:
{question}

Answer:
```

</details>

| Artifact (`baseline/env_manifest.json` has all `56` hashes) | Bytes | SHA-256 |
|---|---:|---|
| [`data/eval_set_dev.json`](../data/eval_set_dev.json) | `42,954` | `ce7e7bc7b18bd7eb3abd837cc8f0d44668deec5726f14a3472cacc3d6a0fd025` |
| [`data/eval_set_test.json`](../data/eval_set_test.json) (Untouched) | `41,635` | `a68d1775a97203219576b27893fb646495f87cc85779e63185c30e9a172e6e45` |
| [`data/eval_set_90.json`](../data/eval_set_90.json) | `74,514` | `dcf8085de289a5a2b4d14c07021af1329a7081198a09ac26829d60d4fcf082ff` |
| [`data/hard_negatives_24.json`](../data/hard_negatives_24.json) | `9,859` | `10c69ab1702e9a7c96e170b2c9ddff2810114701d9c709b479fae30e7e8bec6c` |
| [`output/criminal_chunks.json`](../output/criminal_chunks.json) | `767,422` | `f7fe2cd93435606621caa17cecd916798955df0f52cc180c63bba76656747797` |
| [`output/family_chunks.json`](../output/family_chunks.json) | `1,735,480` | `4360a29829671cd920e78cb336ccfba8f806048c19767cfc277c79ddea2f0fee` |
| [`output/land_chunks.json`](../output/land_chunks.json) | `590,366` | `97c9ae3dff9326cf3d45dce4e231b02b88ff152ed3439f9c2996cd81cbbfdbb2` |
| `chroma_db_data/chroma.sqlite3` | `26,042,368` | `705304341297d5acd36af858d4f10df4496406f6b03fa824622fc93600cd74f7` |
| [`nyayasathi.db`](../nyayasathi.db) | `200,704` | `fa48bfc973ac0b302211e3a2b8e6dd8632e7e1052f278e45beb63ca464bdd08f` |

---

## 3. Safety Check & Backup Verification (Tasks 2 & 3)

### Task 2 Safety Audit
- **Secret Scan (Worktree + All `12` Git Commits via `git log -p --no-textconv --all`):** **`0` real secrets found**. One regex false positive matched variable assignment `gold_token = token_match...` at [`run_evaluation.py`](../run_evaluation.py#L74) line `74` (and commit `79d11f9d4902` line `70`, redacted: `toke****`). `.env` holds `GEMINI_API_KEY` locally and is properly excluded by `.gitignore:4`.
- **`.gitignore` Coverage vs. Tracked Large/DB/Log Files:**
  - Ignored properly: `.env`, `.venv`, `frontend/node_modules`, `__pycache__/`, `.pytest_cache/`.
  - **Tracked by legacy `.gitignore` policy / prior commits (`11` tracked files `> 1 MB`):** `chroma_db_data/chroma.sqlite3` (`24.84 MB`), `chroma_db_data/.../data_level0.bin` (`4.14 MB`), `nyayasathi.db` (`0.19 MB`), `cleaning_log.txt`, `txt_files/cleaning_log.txt`, `txt_files/extraction_log.txt`, `output/*.bak*` (`1.66 MB` on `family_chunks.json.bak`), `pdf_files/*.pdf` (`1.08–2.57 MB`), and `ms-python.vscode-python-envs-1.36.0.vsix` (`1.37 MB`, despite `*.vsix` in `.gitignore`, because it was tracked earlier).

### Task 3 External Backup
- **Destination:** `c:\Users\amitk\Downloads\nyayasathi_v1_baseline_backup` (copied via `robocopy` after stopping `uvicorn` `task-675`, excluding replaceable `.venv`, `node_modules`, `__pycache__`, `.pytest_cache`).
- **Verification:** `375 / 375` files matched (`Src count == Dst count`), **`0` SHA-256 mismatches** across all `375` files (including all `34` files in `chroma_db_data/` and `nyayasathi.db`).
- **Restore Note (for Task 10 verification):** Because `.env` (holding `GEMINI_API_KEY`), `.venv`, `frontend/node_modules`, Ollama weights (`qwen2.5:3b`), and HuggingFace cache (`intfloat/multilingual-e5-large`) are external/gitignored, restoring `v1-baseline` cleanly on a machine requires checking out tag `v1-baseline` (which includes chunks, `chroma_db_data/`, and `nyayasathi.db`) and restoring `.env` from the external backup (plus `.venv` / `npm install` / local model caches if on a fresh OS).

---

## 4. Automated Test Suite (`pytest`) Baseline (Task 5)

Executed `.\.venv\Scripts\python.exe -m pytest -v` and saved full output to [`baseline/pytest_baseline.txt`](pytest_baseline.txt):
- **Result:** **`20 passed, 2 warnings in 45.09s`** (`exit code 0`; `test_backend_api.py` `5/5`, `test_domain_router.py` `7/7`, `test_guards.py` `3/3`, `test_text_processing.py` `5/5`).

---

## 5. Dev Retrieval & End-to-End Baseline Metrics (Task 6 + Task 9 Read-Only Script)

Read-only metrics computed by [`baseline/compute_metrics.py`](compute_metrics.py) (saved in [`baseline/computed_baseline_metrics.json`](computed_baseline_metrics.json)) without altering `run_evaluation.py`:

### 5.1 Core Retrieval, Specificity & Generation KPIs (`eval_set_dev.json`)

| Metric | `extractive` **(VALID)** | `qwen2.5:3b` **(VALID)** | `gemini` **(INVALID: Mixed Models)** |
|---|---:|---:|---:|
| **Domain Routing Accuracy (`N=36`)** | **`100.00%`** (`36/36`) | **`100.00%`** (`36/36`) | **`100.00%`** (`36/36`) |
| **Retrieval `Recall@1` / `@3` / `@5`** | `55.56%` / `63.89%` / `69.44%` | `55.56%` / `63.89%` / `69.44%` | `55.56%` / `63.89%` / `69.44%` |
| **Retrieval `MRR`** | **`0.6144`** | **`0.6144`** | **`0.6144`** |
| **Strict Citation Accuracy (`N=36`)** | **`72.22%`** (`26/36`) | **`72.22%`** (`26/36`) | **`72.22%`** (`26/36`) |
| **Section Hit Rate (`N=36`)** | `72.22%` (`26/36`) | `72.22%` (`26/36`) | `72.22%` (`26/36`) |
| **Pre-Guard ① Legal Sensitivity (`N=36`)** | `94.44%` (`34/36`) | `94.44%` (`34/36`) | `94.44%` (`34/36`) |
| **Soft Control Specificity (`N=10`)** | **`90.00%`** (`9/10`) | **`90.00%`** (`9/10`) | **`90.00%`** (`9/10`) |
| **Hard-Negative Specificity (`N=12`)** | **`16.67%`** (`2/12`) | **`16.67%`** (`2/12`) | **`16.67%`** (`2/12`) |
| **All-Negative Specificity (`N=22`)** | `50.00%` (`11/22`) | `50.00%` (`11/22`) | `50.00%` (`11/22`) |
| **Mean Semantic Similarity vs. Gold (`N=34`)** | `0.8587` | `0.8699` | `0.9020` |
| **Mean Post-Guard ② Similarity (`Drift`)** | `0.9200` (`0`) | `0.8533` (`0`) | `0.8925` (`0`) |
| **Output Language Match (`N=34`)** | `52.94%` (`18/34`) | **`82.35%`** (`28/34`) | `79.41%` (`27/34`) |
| **No Inline Section Leak (`Prompt Rule #3`)** | `0.00%` (`0/34`) | `67.65%` (`23/34`) | **`100.00%`** (`34/34`) |

### 5.2 Answer Rate, Abstention Rate & Latency Breakdown

- **Pre-Guard ① Refusal:** `relevance_score < 0.60` (`provider == "none"`).
- **LLM Abstention:** Guard ① passed (`>= 0.60`), but output explicitly states it cannot find the answer in the provided legal text (`"I cannot find the answer in the provided legal text."`).
- **Substantive Answer Rate:** Guard ① passed and gave a substantive legal answer (not LLM-abstained).

| Slice & Metric | `extractive` **(VALID)** | `qwen2.5:3b` **(VALID)** | `gemini` **(INVALID)** |
|---|---:|---:|---:|
| **In-Domain (`N=36`) Answered / LLM Abstain / Pre-Reject** | `34 (94.44%)` / `0` / `2 (5.56%)` | `31 (86.11%)` / `3 (8.33%)` / `2 (5.56%)` | `32 (88.89%)` / `2 (5.56%)` / `2 (5.56%)` |
| **In-Domain Total Abstention (`Pre-Reject + LLM Abstain`)** | `5.56%` (`2/36`) | `13.89%` (`5/36`) | `11.11%` (`4/36`) |
| **All `58` Queries Answered / LLM Abstain / Pre-Reject** | `45 (77.59%)` / `0` / `13 (22.41%)` | `39 (67.24%)` / `6 (10.34%)` / `13 (22.41%)` | `33 (56.90%)` / `12 (20.69%)` / `13 (22.41%)` |
| **Soft Controls (`N=10`) Pre-Reject / LLM Abstain / Answered** | `9` / `0` / `1` (`90%` safe) | `9` / `0` / `1` (`90%` safe) | `9` / `1` (`CTRL_09`) / `0` (`100%` safe) |
| **Hard Negatives (`N=12`) Pre-Reject / LLM Abstain / Answered** | `2` / `0` / `10` (`16.7%` safe) | `2` / `3` / `7` (`41.7%` safe) | `2` / `9` / `1` (`91.7%` safe) |
| **Passed In-Domain Latency (`Mean / Median / P95 / Max` ms)** | `155.9 / 133.9 / 236.5 / 722.0` | `5907.6 / 4917.2 / 10216.0 / 10631.1` | `13353.0 / 2703.9 / 139613.8 / 154587.7` |
| **All `58` Queries Latency (`Mean / Median / P95` ms)** | `160.6 / 137.3 / 292.2` | `4734.7 / 4469.1 / 10275.8` | `8207.3 / 2115.1 / 78154.9` |

---

## 6. Breakdown by Domain and Language (`N=36` In-Domain)

### 6.1 Domain Breakdown (`12` Queries Each)

| Domain | Routing Acc | `Recall@1 / @3 / @5` | `MRR` | Strict Cit Acc | Answered (`ext / qwen / gem*`) | Total Abstain (`ext / qwen / gem*`) | Mean Latency (`ext / qwen / gem*` ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Criminal (`N=12`)** | `100.0%` | `75.0% / 75.0% / 75.0%` | `0.7500` | `75.0%` | `11 / 11 / 11` | `1 / 1 / 1` | `191.5 / 5784.1 / 2569.2` |
| **Family (`N=12`)** | `100.0%` | `50.0% / 58.3% / 66.7%` | `0.5625` | `66.7%` | `12 / 12 / 12` | `0 / 0 / 0` | `135.3 / 5888.5 / 33138.2`* |
| **Land (`N=12`)** | `100.0%` | `41.7% / 58.3% / 66.7%` | `0.5306` | `75.0%` | `11 / 8 / 9` | `1 / 4 / 3` | `122.0 / 5079.3 / 2160.9` |

*\*Family mean latency in `dev_gemini` (`33,138.2 ms`, median `3,089.8 ms`) was distorted by `503` retries on `[20]`–`[22]`.*

### 6.2 Language Breakdown (`18` Queries Each)

| Language | `Recall@1 / @3 / @5` | `MRR` | Strict Cit Acc | Answered (`ext / qwen / gem*`) | Lang Match (`ext / qwen / gem*`) | Mean Latency (`ext / qwen / gem*` ms) |
|---|---:|---:|---:|---:|---:|---:|
| **Nepali (`N=18`)** | `61.1% / 72.2% / 72.2%` | `0.6759` | `77.8%` | `18 / 18 / 18` | `100% / 100% / 100%` | `146.9 / 6459.8 / 22863.0`* |
| **English (`N=18`)** | `50.0% / 55.6% / 66.7%` | `0.5528` | `66.7%` | `16 / 13 / 14` | `0.0% / 62.5% / 56.3%` | `152.3 / 4708.1 / 2382.5` |

*(Note: `Lang Match` denominator in `run_evaluation.py` is `Pre-Guard`-passed queries per language: `18` NE and `16` EN.)*

---

## 7. Complete List of Failed Queries (By Query ID)

- **Domain Routing Failures (`0 / 36`):** None (`100.0%`).
- **Pre-Guard ① Rejections on In-Domain (`2 / 36`):** `CRIM_ENG_03` (`0.5997`), `LAND_ENG_03` (`0.5994`).
- **Strict Citation Failures (`10 / 36`, identical across all runs):** `CRIM_ENG_PL_03`, `CRIM_ENG_03`, `CRIM_NEP_01`, `FAM_ENG_03`, `FAM_NEP_PL_03`, `FAM_NEP_03`, `FAM_NEP_05`, `LAND_ENG_PL_01`, `LAND_ENG_01`, `LAND_ENG_03`.
- **`Recall@5` Misses (`11 / 36`, unfiltered `raw_citations`):** Same `10` IDs above **plus** `LAND_NEP_PL_03` (gold ranked at #`6` across federated 3+3 context, so `citation_strict_hit=True` even though `gold_rank > 5`).
- **Soft Control False Positives (`1 / 10` leaked Guard ① `>= 0.60`):** `CTRL_09` (`0.6165`, routed to `Criminal + Land`).
- **Hard Legal Negative False Positives (`10 / 12` leaked Guard ① `>= 0.60`):** `HN_COM_NEP_01`, `HN_CON_ENG_01`, `HN_CON_NEP_01`, `HN_CRP_NEP_01`, `HN_IMM_ENG_01`, `HN_IMM_NEP_01`, `HN_LAB_ENG_01`, `HN_LAB_NEP_01`, `HN_TAX_ENG_01`, `HN_TAX_NEP_01`. *(Only `HN_COM_ENG_01` and `HN_CRP_ENG_01` rejected cleanly.)*
- **LLM Abstentions on In-Domain Queries:**
  - `extractive`: None (`0`).
  - `qwen2.5:3b`: `LAND_ENG_PL_01`, `LAND_ENG_PL_05`, `LAND_ENG_05` (`3 / 34`).
  - `gemini` (INVALID): `LAND_ENG_PL_01`, `LAND_ENG_01` (`2 / 34`).
- **Output Language Mismatches (`N=34` passed in-domain):**
  - `extractive` (`16` — all passed English queries): `CRIM_ENG_PL_01`, `CRIM_ENG_PL_03`, `CRIM_ENG_PL_05`, `CRIM_ENG_01`, `CRIM_ENG_05`, `FAM_ENG_PL_01`, `FAM_ENG_PL_03`, `FAM_ENG_PL_05`, `FAM_ENG_01`, `FAM_ENG_03`, `FAM_ENG_05`, `LAND_ENG_PL_01`, `LAND_ENG_PL_03`, `LAND_ENG_PL_05`, `LAND_ENG_01`, `LAND_ENG_05`.
  - `qwen2.5:3b` (`6`): `CRIM_ENG_PL_01`, `CRIM_ENG_01`, `CRIM_ENG_05`, `FAM_ENG_PL_05`, `FAM_ENG_03`, `LAND_ENG_01`.
  - `gemini` (INVALID, `7`): `CRIM_ENG_PL_03`, `CRIM_ENG_05`, `FAM_ENG_PL_01`, `FAM_ENG_PL_05`, `FAM_ENG_01`, `FAM_ENG_03`, `LAND_ENG_PL_03`.
- **Inline Section Citation Leaks (`Prompt Rule #3` violations):**
  - `extractive`: All `34 / 34` passed in-domain answers (expected; raw chunks quote `दफा`).
  - `qwen2.5:3b` (`11`): `CRIM_ENG_PL_01`, `CRIM_ENG_01`, `CRIM_ENG_05`, `FAM_ENG_PL_05`, `FAM_NEP_PL_01`, `FAM_NEP_PL_03`, `FAM_NEP_PL_05`, `FAM_NEP_03`, `FAM_NEP_05`, `LAND_NEP_PL_01`, `LAND_NEP_PL_03`.
  - `gemini` (INVALID): `0 / 34` (`100.0%` compliant).
- **Gemini Mixed-Model Failures (`INVALID` triggers):** `FAM_NEP_PL_03` (`gemini-3.6-flash`), `FAM_NEP_PL_05` (`gemini-3.8-flash`), `FAM_NEP_01` (`gemini-3.6-flash`).

---

## 8. Stability Check & Reproducible Non-LLM Rerun (Tasks 7 & 8)

### Task 7 Retrieval Stability (`dev_extractive` vs. `dev_extractive_run2`)
- **Identical on `57 / 58` (`98.28%`) queries:** All `36` in-domain queries and `21 / 22` negative queries matched identically on `domain_pred`, `relevance_score`, `pre_guard_passed`, `gold_rank`, `citation_strict_hit`, `citations`, `raw_citations`, `retrieved_context`, `answer`, `semantic_similarity`, and `post_similarity`.
- **`1 / 58` Mismatch Found (`HN_TAX_NEP_01`):** Top chunk order flipped between [`dev_extractive`](dev_extractive_details.json) (`मुलुकी देवानी संहिता दफा ६१७.` first, `post_similarity=0.9811`) and [`dev_extractive_run2`](dev_extractive_run2_details.json) (`मालपोत ऐन दफा ९.` first, `post_similarity=0.8013`), proving non-deterministic RRF rank/Chroma HNSW tie-breaking on tied/close negative scores (`5` mismatched fields on `HN_TAX_NEP_01`: `citations`, `raw_citations`, `retrieved_context`, `answer`, `post_similarity`).

### Task 8 Single Clean-Terminal Reproducibility Command
Run [`baseline/run_non_llm_baseline.ps1`](run_non_llm_baseline.ps1) from any clean PowerShell terminal inside the repository root; it creates a new timestamped folder under `baseline/reruns/<yyyyMMdd_HHmmss>/` and never overwrites `baseline/dev_*`:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File baseline/run_non_llm_baseline.ps1
```

- **Verified Test Run:** Executed cleanly (`exit code 0`, `40s`), writing artifacts to `baseline/reruns/20261217_115148/dev_extractive_{results.csv,summary.json,details.json}` with identical summary metrics (`100.0%` routing, `55.6% / 63.9% / 69.4%` Recall, `0.6144` MRR, `72.2%` strict citation).

---

## 9. Exact Commands Executed in Phase 10

```powershell
# Task 2 — Secret & gitignore checks
.\.venv\Scripts\python.exe ...\scratch\scan_secrets.py
git check-ignore --no-index -v .env .venv frontend/node_modules ms-python.vscode-python-envs-1.36.0.vsix cleaning_log.txt nyayasathi.db chroma_db_data/chroma.sqlite3 output/eval_results.csv data/eval_set_dev.json

# Task 3 — Quiesce FastAPI daemon & verify external backup outside repo
robocopy "c:\Users\amitk\Downloads\New folder\nyayasathi" "c:\Users\amitk\Downloads\nyayasathi_v1_baseline_backup" /E /XD .venv node_modules __pycache__ .pytest_cache /R:2 /W:1 /NFL /NDL

# Task 4 — Environment & checksum manifest
.\.venv\Scripts\python.exe ...\scratch\record_env_manifest.py

# Task 5 — Unit test baseline
.\.venv\Scripts\python.exe -m pytest -v 2>&1 | Tee-Object -FilePath baseline\pytest_baseline.txt

# Task 6 — Dev baselines with exact per-query model logging (run_provider_logged.py)
.\.venv\Scripts\python.exe baseline/run_provider_logged.py --benchmark data/eval_set_dev.json --mode hybrid_federated --provider extractive --top-k 5 --out-prefix baseline/dev_extractive --save-details
.\.venv\Scripts\python.exe -u baseline/run_provider_logged.py --benchmark data/eval_set_dev.json --mode hybrid_federated --provider ollama --top-k 5 --out-prefix baseline/dev_qwen --save-details
.\.venv\Scripts\python.exe -u baseline/run_provider_logged.py --benchmark data/eval_set_dev.json --mode hybrid_federated --provider gemini --top-k 5 --delay 4.5 --out-prefix baseline/dev_gemini --save-details

# Task 7 — Retrieval stability second pass & read-only analysis
.\.venv\Scripts\python.exe baseline/run_provider_logged.py --benchmark data/eval_set_dev.json --mode hybrid_federated --provider extractive --top-k 5 --out-prefix baseline/dev_extractive_run2 --save-details
.\.venv\Scripts\python.exe baseline/compute_metrics.py

# Task 8 — Verified clean-terminal non-LLM rerun
powershell -NoProfile -ExecutionPolicy Bypass -File baseline/run_non_llm_baseline.ps1
```

---

## 10. Problems Noticed (Logged for Later Phases — Not Fixed Here)

1. **Silent Mixed-Model Switching in `call_gemini` (`backend/rag_service.py`):** When `gemini-3.5-flash-lite` returned `503 UNAVAILABLE`, `call_gemini` silently switched to `gemini-3.5-flash` (which served `gemini-3.6-flash`) and `gemini-3.8-flash` while reporting `provider = "gemini"`, invalidating the baseline.
2. **Silent Fallback to `extractive_grounding` Without Error:** If `preferred_provider` is `"ollama"` or `"gemini"` and the backend is unreachable (such as inside sandboxed execution or API failure), `generate_llm_response` silently returns `"extractive_grounding"` instead of failing loudly.
3. **Non-Deterministic Retrieval Tie-Breaking (`HN_TAX_NEP_01`):** Across identical runs, `HN_TAX_NEP_01` flipped top chunk (`दफा ६१७.` vs. `मालपोत दफा ९.`), shifting `post_similarity` between `0.9811` and `0.8013`.
4. **Hard Negative Leakage (`83.33%` leaked at Guard ① `0.60`):** `10 / 12` out-of-corpus Nepalese law queries pass `0.60` cosine similarity (`0.602–0.672`), confirming cosine thresholding alone cannot separate uncovered Nepalese Acts from the 8 corpus Acts.
5. **Family Dense vs. BM25 Chunk Mismatch & `ingest_db.py` Comment:** Chroma `nyayasathi_family` holds `1,289` vectors while `output/family_chunks.json` (used by BM25) holds `1,244` chunks; `ingest_db.py` also comments out `"criminal"`.
6. **Federated `top_k` Overflow & Guard ①/② Scope (`backend/rag_service.py`):** `per_domain_k = ceil(top_k / 2)` retrieves `6` total chunks when `top_k=5` (`LAND_NEP_PL_03` hit at rank `6`), Guard ① checks `min(all_distances)` across domains (allowing weak companion-domain chunks), and Guard ② checks only `doc_texts[0]` from `active_domains[0]`.
7. **Borderline Cross-Lingual Misses & OCR Corrupt Chunks:** `CRIM_ENG_03` (`0.5997`) and `LAND_ENG_03` (`0.5994`) missed Guard ① by `< 0.0006`; `7+` family/land corpus sections still hold Preeti-OCR artifacts (`निघन्कसूर`, broken section headers like `दफा ९.`).
8. **Hardcoded English Abstention & Code/Doc/Dep Drift:** `PROMPT_TEMPLATE` forces `"I cannot find the answer in the provided legal text."` in English even for Nepali queries; `requirements.txt` lists `google-generativeai` instead of `google-genai` (missing `fitz`, `npttf2utf`, `numpy`, `tqdm`, `transformers`, `matplotlib`); `App.jsx` expects `procedural_guide` on `/api/history/{id}` where backend does not store/return it, hides Guard ① badge when `citations=[]`, and hardcodes `provider='auto'`; `segment_legal_text.py` & `chunk_legal_corpus.py` hardcode an old author path `c:\Users\sande\OneDrive\Desktop\dataset`; `.gitignore` leaves `chroma_db_data/`, `nyayasathi.db`, logs, `.bak*`, and `*.vsix` tracked.
