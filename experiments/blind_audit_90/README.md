# NyayaSathi — 90-Answer Blind Human Faithfulness Audit

Two independent law graduates score **30 questions × 3 local models (`90` answers)** copied byte-for-byte from `experiments/eval_180_comparison/results_180.jsonl` (using `frozen_retrieval_180.jsonl` contexts). No existing files were modified and **no LLM scored or filled any verdicts**.

## Files
- `reviewer_A.xlsx` & `reviewer_B.xlsx` — identical `Item ID`s (`Q01-A`..`Q30-C`) and randomized `A/B/C` labels per question, with **different question orderings**. Each has 3 sheets: `Audit` (90 rows, dropdowns + clickable `Context link`), `Contexts` (30 rows, exact chunks in order with act/section + `Context contains the answer` dropdown), and `Instructions`.
- `audit_key.json` — separate unblinding key (`Item ID → model_tag, source_query_id, answer_sha256, seed`). **Keep hidden from reviewers until both return completed sheets.**
- `build_audit_90.py` — reproducible builder (`seed = 20261222`).
- `score_audit.py` — unblinds completed sheets and computes per-model metrics (95% Wilson CIs), inversions (union + per reviewer), wrong numbers, abstention appropriateness, language correctness, mean clarity, Cohen's kappa, and disagreement adjudication list.

## Stratified Selection Counts (`seed = 20261222`)
- **Total:** `30` questions (`90` model answers)
- **By domain:** `{'criminal': 10, 'family': 10, 'land': 10}`
- **By language:** `{'nepali': 15, 'english': 15}`
- **By query style:** `{'standard': 15, 'plain_language': 15}`
- **By retrieval hit/miss (`citation_strict_hit_raw`):** `{'hit': 20, 'miss': 10}`
- **Gold answers containing number or negation/prohibition:** `28 / 30` (requirement: `≥ 12`)

### Selected Query IDs (`Q01`–`Q30`)
- `Q01`: `CRIM_180_03` (criminal, nepali, standard, hit=True, num/neg=True)
- `Q02`: `CRIM_180_04` (criminal, nepali, plain_language, hit=True, num/neg=True)
- `Q03`: `CRIM_180_05` (criminal, english, standard, hit=True, num/neg=True)
- `Q04`: `CRIM_180_06` (criminal, english, plain_language, hit=True, num/neg=True)
- `Q05`: `CRIM_180_40` (criminal, nepali, plain_language, hit=True, num/neg=True)
- `Q06`: `CRIM_180_49` (criminal, english, standard, hit=False, num/neg=True)
- `Q07`: `CRIM_180_51` (criminal, nepali, standard, hit=False, num/neg=True)
- `Q08`: `CRIM_180_53` (criminal, english, standard, hit=True, num/neg=True)
- `Q09`: `CRIM_180_54` (criminal, english, plain_language, hit=False, num/neg=True)
- `Q10`: `CRIM_180_59` (criminal, nepali, standard, hit=True, num/neg=True)
- `Q11`: `FAM_180_02` (family, english, plain_language, hit=True, num/neg=True)
- `Q12`: `FAM_180_05` (family, english, standard, hit=False, num/neg=False)
- `Q13`: `FAM_180_10` (family, english, plain_language, hit=False, num/neg=False)
- `Q14`: `FAM_180_47` (family, nepali, standard, hit=True, num/neg=True)
- `Q15`: `FAM_180_48` (family, nepali, plain_language, hit=False, num/neg=True)
- `Q16`: `FAM_180_50` (family, english, plain_language, hit=True, num/neg=True)
- `Q17`: `FAM_180_53` (family, english, standard, hit=False, num/neg=True)
- `Q18`: `FAM_180_55` (family, nepali, standard, hit=True, num/neg=True)
- `Q19`: `FAM_180_56` (family, nepali, plain_language, hit=True, num/neg=True)
- `Q20`: `FAM_180_59` (family, nepali, standard, hit=True, num/neg=True)
- `Q21`: `LAND_180_04` (land, nepali, plain_language, hit=True, num/neg=True)
- `Q22`: `LAND_180_05` (land, english, standard, hit=True, num/neg=True)
- `Q23`: `LAND_180_07` (land, nepali, standard, hit=True, num/neg=True)
- `Q24`: `LAND_180_08` (land, nepali, plain_language, hit=True, num/neg=True)
- `Q25`: `LAND_180_12` (land, nepali, plain_language, hit=False, num/neg=True)
- `Q26`: `LAND_180_14` (land, english, plain_language, hit=False, num/neg=True)
- `Q27`: `LAND_180_16` (land, nepali, plain_language, hit=True, num/neg=True)
- `Q28`: `LAND_180_25` (land, english, standard, hit=True, num/neg=True)
- `Q29`: `LAND_180_49` (land, english, standard, hit=False, num/neg=True)
- `Q30`: `LAND_180_50` (land, english, plain_language, hit=True, num/neg=True)

## Blinding & Integrity Verification
- **Blinding grep across every cell of all sheets (`reviewer_A.xlsx`, `reviewer_B.xlsx`):** **`0` leaks** (no model names, digests, latencies, token counts, similarity scores, hit/miss flags, gold answers, gold sections, or automatic flags).
- **Answer SHA-256 byte-exact check:** **`90/90`** match in `reviewer_A.xlsx` and **`90/90`** match in `reviewer_B.xlsx`.
- **Chunk metadata mapping:** **`145/154`** (`94.2%`) raw context blocks matched directly to `output/*_chunks.json`.
- **Stylistic hint caveat:** Even with labels randomized, models differ in writing style (e.g., bullet formatting, conciseness, frequency of inline section numbers). Reviewers should **not** attempt to guess which model produced an answer and should judge every answer strictly against the retrieved context.

## Running `score_audit.py`
Once both reviewers return their completed sheets:
```powershell
.\.venv\Scripts\python.exe experiments\blind_audit_90\score_audit.py --rev-a path\to\reviewer_A_done.xlsx --rev-b path\to\reviewer_B_done.xlsx --key experiments\blind_audit_90\audit_key.json --out-md experiments\blind_audit_90\AUDIT_RESULTS.md
```
