"""Comprehensive retrieval & reranker ablation on eval_set_180.json + hard_negatives_24.json.

Stage 1 (E5 CUDA, then freed):
  Retrieves top_k=20 hybrid_federated candidates for:
    - original query (all 204 queries)
    - Nepali translation (102 English queries)
  Computes A_baseline, B_trans_only, C_dual_rrf + optional clean-land variant (drops 90
  unreadable Preeti-scrambled Land Acquisition Act chunks strictly in memory — never
  modifies production chroma_db_data/).

Stage 2 (BAAI/bge-reranker-v2-m3 FP16 CUDA, after E5 freed):
  Reranks top-20 candidates -> top-5 for:
    - D_base_rerank
    - E_trans_rerank
    - F_dual_rerank
    - G_best_clean_land (best reranked pipeline with scrambled Land Acquisition chunks excluded)

Outputs:
  - experiments/retrieval_upgrades/candidates_cache.json
  - experiments/retrieval_upgrades/ablation_summary.json
  - experiments/retrieval_upgrades/winning_frozen_180.jsonl
"""

from __future__ import annotations

import ast
import gc
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.rag_service import (
    PRE_LLM_GUARD_THRESHOLD,
    clear_chroma_cache,
    query_rag_pipeline,
)
import backend.rag_service as rag_mod
from run_evaluation import find_first_gold_rank, is_citation_match

DIR = Path(__file__).resolve().parent
EVAL_PATH = ROOT / "data" / "eval_set_180.json"
HN_PATH = ROOT / "data" / "hard_negatives_24.json"
TRANS_PATH = DIR / "translations_en_to_ne.json"
RAG_SERVICE_PY = ROOT / "backend" / "rag_service.py"

CAND_CACHE = DIR / "candidates_cache.json"
SUMMARY_OUT = DIR / "ablation_summary.json"
WINNING_FROZEN = DIR / "winning_frozen_180.jsonl"

MOJIBAKE_ACT = "जग्गा प्राप्ति ऐन, २०३४"
RERANKER_NAME = "BAAI/bge-reranker-v2-m3"
CAND_K = 20
FINAL_K = 5
RRF_K = 60


def extract_prompt_template() -> str:
    tree = ast.parse(RAG_SERVICE_PY.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "PROMPT_TEMPLATE":
                    return ast.literal_eval(node.value)
    raise RuntimeError("PROMPT_TEMPLATE not found")


def cite_key(c: dict) -> str:
    return f"{(c.get('act_name') or '').strip()}||{(c.get('section_number') or '').strip()}||{(c.get('content') or c.get('snippet') or '')[:80]}"


def split_context_blocks(raw_context: str) -> list[str]:
    """query_rag_pipeline concatenates docs; store exact full doc text per citation via helper."""
    if not raw_context:
        return []
    return [b.strip() for b in raw_context.split("\n\n---\n\n") if b.strip()]


def retrieve_top_k_with_texts(query: str, top_k: int = CAND_K) -> dict[str, Any]:
    """Calls production hybrid_federated retrieval (Guard1=0.0 to inspect all candidates)."""
    t0 = time.perf_counter()
    res = query_rag_pipeline(
        query=query,
        requested_domain="auto",
        provider="extractive",
        top_k=top_k,
        retrieval_mode="hybrid_federated",
        pre_guard_threshold=0.0,
    )
    ms = round((time.perf_counter() - t0) * 1000, 1)
    # Match exact doc text for reranking from backend/output chunks or retrieved_context split
    raw_cits = res.get("raw_citations", res.get("citations", []))
    ctx = res.get("retrieved_context", "") or ""
    blocks = split_context_blocks(ctx)
    # If block count doesn't match raw_cits, fall back to building text from snippet/header
    cands = []
    for idx, cit in enumerate(raw_cits):
        txt = blocks[idx] if idx < len(blocks) else (cit.get("content") or cit.get("text") or cit.get("snippet") or "")
        # Strip leading "[Act | Section]\n" prefix if present for clean reranking text? Keep for act context!
        cands.append({
            "rank": idx + 1,
            "act_name": cit.get("act_name", ""),
            "chapter": cit.get("chapter", ""),
            "section_number": cit.get("section_number", ""),
            "text": txt,
        })
    return {
        "domain_pred": res.get("domain"),
        "relevance_score": float(res.get("relevance_score", 0.0)),
        "ms": ms,
        "candidates": cands,
    }


def load_full_doc_lookup() -> dict[tuple[str, str], list[str]]:
    """Load exact chunk texts from output/*_chunks.json so reranker always sees full clean text."""
    lookup: dict[tuple[str, str], list[str]] = {}
    for dom in ["criminal", "family", "land"]:
        chunks = json.loads((ROOT / "output" / f"{dom}_chunks.json").read_text(encoding="utf-8"))
        for ch in chunks:
            m = ch.get("metadata", {})
            key = (m.get("act_name", ""), m.get("section_number", ""))
            txt = (ch.get("content") or ch.get("text") or ch.get("page_content") or "").strip()
            lookup.setdefault(key, []).append(txt)
    return lookup


def fill_candidate_texts(cands: list[dict], lookup: dict[tuple[str, str], list[str]]) -> list[dict]:
    out = []
    for c in cands:
        txt = c.get("text") or ""
        if len(txt) < 120:
            matches = lookup.get((c.get("act_name", ""), c.get("section_number", "")), [])
            if matches:
                txt = max(matches, key=len)
        out.append({**c, "text": txt[:2000]})
    return out


def rrf_fuse(list_a: list[dict], list_b: list[dict], k: int = RRF_K, limit: int = CAND_K) -> list[dict]:
    scores: dict[tuple[str, str], float] = {}
    best_item: dict[tuple[str, str], dict] = {}
    for lst in (list_a, list_b):
        for rank, item in enumerate(lst, 1):
            key = (item.get("act_name", ""), item.get("section_number", ""))
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
            if key not in best_item or len(item.get("text", "")) > len(best_item[key].get("text", "")):
                best_item[key] = item
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])[:limit]
    return [{**best_item[key], "rank": i + 1, "rrf_score": round(sc, 6)} for i, (key, sc) in enumerate(ranked)]


def filter_mojibake(cands: list[dict]) -> list[dict]:
    kept = [c for c in cands if c.get("act_name") != MOJIBAKE_ACT]
    return [{**c, "rank": i + 1} for i, c in enumerate(kept)]


def free_e5_gpu() -> None:
    rag_mod._EMBEDDING_MODEL = None
    clear_chroma_cache()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def eval_config(
    name: str,
    eval_cases: list[dict],
    hn_cases: list[dict],
    per_query_eval: dict[str, dict],
    per_query_hn: dict[str, dict],
    guard_threshold: float = PRE_LLM_GUARD_THRESHOLD,
    score_field: str = "relevance_score",
) -> dict[str, Any]:
    rows = []
    for case in eval_cases:
        qid = case["query_id"]
        pq = per_query_eval[qid]
        cands = pq["candidates"][:FINAL_K]
        rel = pq["relevance_score"]
        passed = rel >= guard_threshold
        dom_ok = bool(pq["domain_pred"]) and (case["domain"].lower() in str(pq["domain_pred"]).lower())
        raw_strict, raw_sec, raw_act = is_citation_match(cands, case["gold_act"], case["gold_section"])
        gold_rank = find_first_gold_rank(cands, case["gold_act"], case["gold_section"])
        rr = (1.0 / gold_rank) if gold_rank is not None else 0.0
        rows.append({
            "query_id": qid,
            "domain": case["domain"],
            "language": case["language"],
            "query_style": case["query_style"],
            "domain_correct": dom_ok,
            "pre_guard_passed": passed,
            "relevance_score": rel,
            "rerank_top1": pq.get("rerank_top1"),
            "gold_rank": gold_rank,
            "r1": gold_rank == 1,
            "r3": gold_rank is not None and gold_rank <= 3,
            "r5": gold_rank is not None and gold_rank <= 5,
            "rr": rr,
            "strict_prod": bool(passed and raw_strict),
            "strict_raw": bool(raw_strict),
            "ms": pq["ms"],
        })

    def summ(sub: list[dict]) -> dict:
        n = len(sub)
        if not n:
            return {"n": 0}
        return {
            "n": n,
            "routing_accuracy": round(sum(r["domain_correct"] for r in sub) / n, 4),
            "pre_guard_pass_rate": round(sum(r["pre_guard_passed"] for r in sub) / n, 4),
            "recall_at_1": round(sum(r["r1"] for r in sub) / n, 4),
            "recall_at_3": round(sum(r["r3"] for r in sub) / n, 4),
            "recall_at_5": round(sum(r["r5"] for r in sub) / n, 4),
            "mrr": round(sum(r["rr"] for r in sub) / n, 4),
            "strict_hit_prod": round(sum(r["strict_prod"] for r in sub) / n, 4),
            "strict_hit_raw": round(sum(r["strict_raw"] for r in sub) / n, 4),
            "mean_relevance": round(sum(r["relevance_score"] for r in sub) / n, 4),
            "median_ms": round(float(np.median([r["ms"] for r in sub])), 1),
        }

    # Hard negatives & ROC-AUC
    hn_rels = [per_query_hn[c["query_id"]]["relevance_score"] for c in hn_cases]
    hn_spec_060 = sum(1 for v in hn_rels if v < guard_threshold) / len(hn_rels)
    y_true = [1] * len(eval_cases) + [0] * len(hn_cases)
    y_e5 = [per_query_eval[c["query_id"]]["relevance_score"] for c in eval_cases] + hn_rels
    auc_e5 = round(float(roc_auc_score(y_true, y_e5)), 4)

    auc_rerank = None
    hn_rr_spec_050 = None
    id_rr_pass_050 = None
    if score_field == "rerank_top1":
        id_rr = [per_query_eval[c["query_id"]].get("rerank_top1", 0.0) for c in eval_cases]
        hn_rr = [per_query_hn[c["query_id"]].get("rerank_top1", 0.0) for c in hn_cases]
        auc_rerank = round(float(roc_auc_score(y_true, id_rr + hn_rr)), 4)
        # Compute best balanced threshold check at 0.50 (sigmoid logit) & specificity at >=90% recall
        id_rr_pass_050 = round(sum(1 for v in id_rr if v >= 0.50) / len(id_rr), 4)
        hn_rr_spec_050 = round(sum(1 for v in hn_rr if v < 0.50) / len(hn_rr), 4)

    return {
        "name": name,
        "overall": summ(rows),
        "by_domain": {d: summ([r for r in rows if r["domain"] == d]) for d in ["criminal", "family", "land"]},
        "by_language": {l: summ([r for r in rows if r["language"] == l]) for l in ["english", "nepali"]},
        "by_query_style": {s: summ([r for r in rows if r["query_style"] == s]) for s in ["standard", "plain_language"]},
        "hard_negatives": {
            "n": len(hn_cases),
            "specificity_at_060_e5": round(hn_spec_060, 4),
            "mean_hn_relevance_e5": round(float(np.mean(hn_rels)), 4),
            "roc_auc_e5": auc_e5,
            "roc_auc_reranker": auc_rerank,
            "id_pass_at_050_reranker": id_rr_pass_050,
            "hn_spec_at_050_reranker": hn_rr_spec_050,
        },
        "missed_r5_ids": [r["query_id"] for r in rows if not r["r5"]],
    }


def main() -> None:
    eval_cases = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    hn_cases = json.loads(HN_PATH.read_text(encoding="utf-8"))
    trans = json.loads(TRANS_PATH.read_text(encoding="utf-8"))
    lookup = load_full_doc_lookup()
    all_cases = eval_cases + hn_cases

    # === STAGE 1: RETRIEVE TOP-20 WITH E5 (ONCE, CACHED) ===
    if CAND_CACHE.exists():
        print(f"Loading cached top-{CAND_K} candidates from {CAND_CACHE}...", flush=True)
        cache = json.loads(CAND_CACHE.read_text(encoding="utf-8"))
    else:
        print(f"Stage 1: Retrieving top-{CAND_K} hybrid candidates for {len(all_cases)} queries (+ {len(trans)} translations)...", flush=True)
        cache = {"orig": {}, "trans": {}}
        t0 = time.perf_counter()
        for i, c in enumerate(all_cases, 1):
            qid = c["query_id"]
            r_orig = retrieve_top_k_with_texts(c["query"], top_k=CAND_K)
            r_orig["candidates"] = fill_candidate_texts(r_orig["candidates"], lookup)
            cache["orig"][qid] = r_orig
            if c["language"] == "english" and qid in trans:
                ne_q = trans[qid]["nepali_translation"]
                r_tr = retrieve_top_k_with_texts(ne_q, top_k=CAND_K)
                r_tr["candidates"] = fill_candidate_texts(r_tr["candidates"], lookup)
                cache["trans"][qid] = r_tr
            if i == 1 or i % 25 == 0 or i == len(all_cases):
                print(f"  [{i:3d}/{len(all_cases)}] {qid} orig_ms={r_orig['ms']:.0f} orig_rel={r_orig['relevance_score']:.3f}", flush=True)
        CAND_CACHE.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        print(f"Stage 1 complete in {time.perf_counter() - t0:.1f}s. Freeing E5 GPU memory...", flush=True)

    free_e5_gpu()

    # Build non-reranked views
    orig_eval = {c["query_id"]: cache["orig"][c["query_id"]] for c in eval_cases}
    orig_hn = {c["query_id"]: cache["orig"][c["query_id"]] for c in hn_cases}

    def make_trans_only(cases: list[dict]) -> dict[str, dict]:
        out = {}
        for c in cases:
            qid = c["query_id"]
            out[qid] = cache["trans"][qid] if qid in cache["trans"] else cache["orig"][qid]
        return out

    def make_dual_rrf(cases: list[dict]) -> dict[str, dict]:
        out = {}
        for c in cases:
            qid = c["query_id"]
            ro = cache["orig"][qid]
            if qid in cache["trans"]:
                rt = cache["trans"][qid]
                fused = rrf_fuse(ro["candidates"], rt["candidates"], k=RRF_K, limit=CAND_K)
                out[qid] = {
                    "domain_pred": rt["domain_pred"] if rt["relevance_score"] >= ro["relevance_score"] else ro["domain_pred"],
                    "relevance_score": max(ro["relevance_score"], rt["relevance_score"]),
                    "ms": round(ro["ms"] + rt["ms"], 1),
                    "candidates": fused,
                }
            else:
                out[qid] = ro
        return out

    trans_eval, trans_hn = make_trans_only(eval_cases), make_trans_only(hn_cases)
    dual_eval, dual_hn = make_dual_rrf(eval_cases), make_dual_rrf(hn_cases)

    # Evaluate A, B, C
    results = {}
    results["A_baseline"] = eval_config("A_baseline", eval_cases, hn_cases, orig_eval, orig_hn)
    results["B_trans_only"] = eval_config("B_trans_only", eval_cases, hn_cases, trans_eval, trans_hn)
    results["C_dual_rrf"] = eval_config("C_dual_rrf", eval_cases, hn_cases, dual_eval, dual_hn)

    # === STAGE 2: MULTILINGUAL CROSS-ENCODER RERANKER ===
    print(f"\nStage 2: Loading {RERANKER_NAME} on CUDA (FP16)...", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(RERANKER_NAME, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        RERANKER_NAME,
        local_files_only=True,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    ).to(device)
    model.eval()
    print(f"Reranker loaded on {device}.", flush=True)

    @torch.inference_mode()
    def rerank_pool(cases: list[dict], pool_map: dict[str, dict], use_translated_query: bool) -> dict[str, dict]:
        out = {}
        t_start = time.perf_counter()
        for idx, c in enumerate(cases, 1):
            qid = c["query_id"]
            pq = pool_map[qid]
            q_text = trans[qid]["nepali_translation"] if (use_translated_query and qid in trans) else c["query"]
            cands = pq["candidates"]
            if not cands:
                out[qid] = {**pq, "rerank_top1": 0.0}
                continue
            pairs = [[q_text, f"{x.get('act_name', '')} {x.get('section_number', '')}\n{x.get('text', '')}"] for x in cands]
            t0 = time.perf_counter()
            scores = []
            for start in range(0, len(pairs), 16):
                batch = pairs[start : start + 16]
                enc = tok(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                ).to(device)
                logits = model(**enc).logits.squeeze(-1).float().cpu().tolist()
                if isinstance(logits, float):
                    logits = [logits]
                scores.extend(logits)
            rr_ms = (time.perf_counter() - t0) * 1000
            ranked = sorted(zip(cands, scores), key=lambda kv: -kv[1])
            new_cands = [
                {**item, "rank": i + 1, "rerank_logit": round(sc, 4), "rerank_prob": round(sigmoid(sc), 4)}
                for i, (item, sc) in enumerate(ranked)
            ]
            out[qid] = {
                **pq,
                "ms": round(pq["ms"] + rr_ms, 1),
                "rerank_top1": new_cands[0]["rerank_prob"],
                "candidates": new_cands,
            }
            if idx == 1 or idx % 40 == 0 or idx == len(cases):
                print(f"  reranked {idx}/{len(cases)} ({time.perf_counter()-t_start:.1f}s)", flush=True)
        return out

    print("  -> D_base_rerank (original query, top-20 -> 5)", flush=True)
    d_eval = rerank_pool(eval_cases, orig_eval, use_translated_query=False)
    d_hn = rerank_pool(hn_cases, orig_hn, use_translated_query=False)
    results["D_base_rerank"] = eval_config("D_base_rerank", eval_cases, hn_cases, d_eval, d_hn, score_field="rerank_top1")

    print("  -> E_trans_rerank (translated query, top-20 -> 5)", flush=True)
    e_eval = rerank_pool(eval_cases, trans_eval, use_translated_query=True)
    e_hn = rerank_pool(hn_cases, trans_hn, use_translated_query=True)
    results["E_trans_rerank"] = eval_config("E_trans_rerank", eval_cases, hn_cases, e_eval, e_hn, score_field="rerank_top1")

    print("  -> F_dual_rerank (dual RRF pool + translated query rerank, top-20 -> 5)", flush=True)
    f_eval = rerank_pool(eval_cases, dual_eval, use_translated_query=True)
    f_hn = rerank_pool(hn_cases, dual_hn, use_translated_query=True)
    results["F_dual_rerank"] = eval_config("F_dual_rerank", eval_cases, hn_cases, f_eval, f_hn, score_field="rerank_top1")

    # G: Clean Land (drop 90 unreadable Preeti-scrambled Land Acquisition chunks from pool!)
    def strip_mojibake_map(pmap: dict[str, dict]) -> dict[str, dict]:
        out = {}
        for qid, pq in pmap.items():
            kept = filter_mojibake(pq["candidates"])
            out[qid] = {**pq, "candidates": kept, "rerank_top1": kept[0].get("rerank_prob", 0.0) if kept else 0.0}
        return out

    # Pick winner between E and F by Recall@5 then MRR
    best_key = max(["D_base_rerank", "E_trans_rerank", "F_dual_rerank"], key=lambda k: (results[k]["overall"]["recall_at_5"], results[k]["overall"]["mrr"]))
    best_eval_map = {"D_base_rerank": d_eval, "E_trans_rerank": e_eval, "F_dual_rerank": f_eval}[best_key]
    best_hn_map = {"D_base_rerank": d_hn, "E_trans_rerank": e_hn, "F_dual_rerank": f_hn}[best_key]
    g_eval = strip_mojibake_map(best_eval_map)
    g_hn = strip_mojibake_map(best_hn_map)
    results["G_best_no_mojibake"] = eval_config("G_best_no_mojibake", eval_cases, hn_cases, g_eval, g_hn, score_field="rerank_top1")

    # Clean up reranker GPU memory
    del model, tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Select overall winning retrieval map for Step 5 LLM test
    final_winner = max(results.keys(), key=lambda k: (results[k]["overall"]["recall_at_5"], results[k]["overall"]["mrr"]))
    win_map = {
        "A_baseline": orig_eval,
        "B_trans_only": trans_eval,
        "C_dual_rrf": dual_eval,
        "D_base_rerank": d_eval,
        "E_trans_rerank": e_eval,
        "F_dual_rerank": f_eval,
        "G_best_no_mojibake": g_eval,
    }[final_winner]

    # Build frozen_180 JSONL with winning top-5 contexts & production PROMPT_TEMPLATE
    prompt_tpl = extract_prompt_template()
    with WINNING_FROZEN.open("w", encoding="utf-8", newline="\n") as wf:
        for idx, c in enumerate(eval_cases, 1):
            qid = c["query_id"]
            pq = win_map[qid]
            top5 = pq["candidates"][:FINAL_K]
            ctx = "\n\n---\n\n".join(x.get("text", "") for x in top5 if x.get("text"))
            prompt = prompt_tpl.format(context=ctx, question=c["query"])
            raw_strict, _, _ = is_citation_match(top5, c["gold_act"], c["gold_section"])
            gold_rank = find_first_gold_rank(top5, c["gold_act"], c["gold_section"])
            wf.write(
                json.dumps(
                    {
                        "idx": idx,
                        "query_id": qid,
                        "domain_true": c["domain"],
                        "domain_pred": pq["domain_pred"],
                        "language": c["language"],
                        "query_style": c["query_style"],
                        "query": c["query"],
                        "translated_query": trans[qid]["nepali_translation"] if qid in trans else None,
                        "gold_act": c["gold_act"],
                        "gold_section": c["gold_section"],
                        "gold_answer": c["gold_answer"],
                        "relevance_score": pq["relevance_score"],
                        "rerank_top1": pq.get("rerank_top1"),
                        "pre_guard_passed": pq["relevance_score"] >= PRE_LLM_GUARD_THRESHOLD,
                        "gold_rank": gold_rank,
                        "citation_strict_hit_raw": bool(raw_strict),
                        "citations": [{k: x.get(k) for k in ("act_name", "chapter", "section_number", "rerank_prob")} for x in top5],
                        "retrieved_context": ctx,
                        "context_chars": len(ctx),
                        "prompt": prompt,
                        "prompt_chars": len(prompt),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "reranker_model": RERANKER_NAME,
        "cand_k": CAND_K,
        "final_k": FINAL_K,
        "rrf_k": RRF_K,
        "pre_guard_threshold": PRE_LLM_GUARD_THRESHOLD,
        "best_rerank_before_mojibake_fix": best_key,
        "winning_config": final_winner,
        "configs": results,
    }
    SUMMARY_OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("\n=== ABLATION SUMMARY (eval_set_180 + hard_negatives_24) ===")
    for k, v in results.items():
        ov = v["overall"]
        en = v["by_language"]["english"]
        ne = v["by_language"]["nepali"]
        fa = v["by_domain"]["family"]
        hn = v["hard_negatives"]
        print(
            f"  {k:20s} | R@1={ov['recall_at_1']*100:5.1f}% R@5={ov['recall_at_5']*100:5.1f}% MRR={ov['mrr']:.4f} "
            f"| EN={en['recall_at_5']*100:5.1f}% NE={ne['recall_at_5']*100:5.1f}% Fam={fa['recall_at_5']*100:5.1f}% "
            f"| HN_Spec={hn['specificity_at_060_e5']*100:5.1f}% AUC_E5={hn['roc_auc_e5']:.3f} AUC_RR={hn['roc_auc_reranker']}"
        )
    print(f"\nWINNING CONFIG: {final_winner} -> saved to {WINNING_FROZEN}")


if __name__ == "__main__":
    main()
