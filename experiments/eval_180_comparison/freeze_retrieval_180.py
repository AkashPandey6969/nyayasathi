"""Run production hybrid_federated retrieval (top_k=5) ONCE on data/eval_set_180.json.

Saves:
  - experiments/eval_180_comparison/frozen_retrieval_180.jsonl
  - experiments/eval_180_comparison/retrieval_summary_180.json

Exits completely afterward so PyTorch / E5 GPU VRAM is 100% freed before Ollama runs.
Does NOT modify any existing data, code, database, or baseline files.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.rag_service import PRE_LLM_GUARD_THRESHOLD, query_rag_pipeline
from run_evaluation import find_first_gold_rank, is_citation_match

EVAL_PATH = ROOT / "data" / "eval_set_180.json"
RAG_SERVICE_PY = ROOT / "backend" / "rag_service.py"
OUT_DIR = Path(__file__).resolve().parent
OUT_JSONL = OUT_DIR / "frozen_retrieval_180.jsonl"
OUT_SUMMARY = OUT_DIR / "retrieval_summary_180.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_prompt_template(rag_service_path: Path) -> str:
    tree = ast.parse(rag_service_path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "PROMPT_TEMPLATE":
                    val = ast.literal_eval(node.value)
                    if isinstance(val, str):
                        return val
    raise RuntimeError("PROMPT_TEMPLATE not found")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    eval_cases = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    prompt_template = extract_prompt_template(RAG_SERVICE_PY)
    top_k = 5
    retrieval_mode = "hybrid_federated"

    print(
        f"Running {retrieval_mode} retrieval (top_k={top_k}, Guard1={PRE_LLM_GUARD_THRESHOLD}) "
        f"on {len(eval_cases)} queries...",
        flush=True,
    )

    records = []
    t_start = time.perf_counter()

    with OUT_JSONL.open("w", encoding="utf-8", newline="\n") as out_f:
        for idx, case in enumerate(eval_cases, 1):
            qid = case["query_id"]
            query = case["query"]
            lang = case["language"]
            domain = case["domain"]
            query_style = case["query_style"]
            gold_act = case["gold_act"]
            gold_sec = case["gold_section"]
            gold_ans = case["gold_answer"]

            t0 = time.perf_counter()
            # Use pre_guard_threshold=0.0 ONLY to always retrieve raw_citations & context,
            # while computing production pre_guard_passed explicitly against PRE_LLM_GUARD_THRESHOLD.
            rag_res = query_rag_pipeline(
                query=query,
                requested_domain="auto",
                provider="extractive",
                top_k=top_k,
                retrieval_mode=retrieval_mode,
                pre_guard_threshold=0.0,
            )
            retrieval_ms = round((time.perf_counter() - t0) * 1000, 1)

            routed_domain = rag_res.get("domain")
            relevance_score = float(rag_res.get("relevance_score", 0.0))
            pre_guard_passed = relevance_score >= PRE_LLM_GUARD_THRESHOLD
            citations = rag_res.get("citations", [])
            raw_citations = rag_res.get("raw_citations", citations)
            retrieved_context = rag_res.get("retrieved_context", "") or ""
            extractive_answer = rag_res.get("answer", "") or ""

            domain_correct = bool(routed_domain) and (domain.lower() in str(routed_domain).lower())
            # Production strict hit only counts if Guard 1 passed (otherwise system abstains)
            raw_strict_hit, raw_sec_hit, raw_act_hit = is_citation_match(citations, gold_act, gold_sec)
            strict_hit = bool(pre_guard_passed and raw_strict_hit)
            sec_hit = bool(pre_guard_passed and raw_sec_hit)
            act_hit = bool(pre_guard_passed and raw_act_hit)
            gold_rank = find_first_gold_rank(raw_citations, gold_act, gold_sec)
            r1 = gold_rank is not None and gold_rank <= 1
            r3 = gold_rank is not None and gold_rank <= 3
            r5 = gold_rank is not None and gold_rank <= 5
            rr = (1.0 / gold_rank) if (gold_rank is not None and gold_rank <= max(top_k, len(raw_citations))) else 0.0

            rendered_prompt = prompt_template.format(context=retrieved_context, question=query)
            rec = {
                "idx": idx,
                "query_id": qid,
                "domain_true": domain,
                "domain_pred": routed_domain,
                "domain_correct": domain_correct,
                "language": lang,
                "query_style": query_style,
                "query": query,
                "gold_act": gold_act,
                "gold_section": gold_sec,
                "gold_answer": gold_ans,
                "relevance_score": round(relevance_score, 4),
                "pre_guard_threshold": PRE_LLM_GUARD_THRESHOLD,
                "pre_guard_passed": pre_guard_passed,
                "gold_rank": gold_rank,
                "recall_at_1": r1,
                "recall_at_3": r3,
                "recall_at_5": r5,
                "reciprocal_rank": round(rr, 4),
                "citation_strict_hit_prod": strict_hit,
                "citation_strict_hit_raw": bool(raw_strict_hit),
                "section_hit_raw": bool(raw_sec_hit),
                "act_hit_raw": bool(raw_act_hit),
                "num_citations": len(citations),
                "citations": citations,
                "retrieved_context": retrieved_context,
                "context_chars": len(retrieved_context),
                "extractive_answer": extractive_answer,
                "prompt": rendered_prompt,
                "prompt_chars": len(rendered_prompt),
                "prompt_sha256": hashlib.sha256(rendered_prompt.encode("utf-8")).hexdigest(),
                "retrieval_ms": retrieval_ms,
            }
            records.append(rec)
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out_f.flush()

            if idx % 15 == 0 or idx == 1 or idx == len(eval_cases):
                print(
                    f"  [{idx:3d}/{len(eval_cases)}] {qid} rel={relevance_score:.3f} "
                    f"pass={pre_guard_passed} dom_ok={domain_correct} rank={gold_rank} "
                    f"ms={retrieval_ms:.0f}",
                    flush=True,
                )

    total_s = round(time.perf_counter() - t_start, 1)

    def summarize(sub: list[dict]) -> dict:
        n = len(sub)
        if n == 0:
            return {"n": 0}
        lats = sorted(r["retrieval_ms"] for r in sub)
        return {
            "n": n,
            "routing_accuracy": round(sum(r["domain_correct"] for r in sub) / n, 4),
            "pre_guard_pass_rate": round(sum(r["pre_guard_passed"] for r in sub) / n, 4),
            "recall_at_1": round(sum(r["recall_at_1"] for r in sub) / n, 4),
            "recall_at_3": round(sum(r["recall_at_3"] for r in sub) / n, 4),
            "recall_at_5": round(sum(r["recall_at_5"] for r in sub) / n, 4),
            "mrr": round(sum(r["reciprocal_rank"] for r in sub) / n, 4),
            "citation_strict_hit_prod": round(sum(r["citation_strict_hit_prod"] for r in sub) / n, 4),
            "citation_strict_hit_raw": round(sum(r["citation_strict_hit_raw"] for r in sub) / n, 4),
            "act_hit_raw": round(sum(r["act_hit_raw"] for r in sub) / n, 4),
            "section_hit_raw": round(sum(r["section_hit_raw"] for r in sub) / n, 4),
            "mean_relevance_score": round(sum(r["relevance_score"] for r in sub) / n, 4),
            "mean_retrieval_ms": round(sum(lats) / n, 1),
            "median_retrieval_ms": round(lats[n // 2], 1),
        }

    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "eval_path": str(EVAL_PATH.relative_to(ROOT)).replace("\\", "/"),
        "eval_sha256": sha256_file(EVAL_PATH),
        "rag_service_sha256": sha256_file(RAG_SERVICE_PY),
        "prompt_template_sha256": hashlib.sha256(prompt_template.encode("utf-8")).hexdigest(),
        "frozen_jsonl_sha256": sha256_file(OUT_JSONL),
        "retrieval_mode": retrieval_mode,
        "top_k": top_k,
        "pre_guard_threshold": PRE_LLM_GUARD_THRESHOLD,
        "total_wall_s": total_s,
        "overall": summarize(records),
        "by_domain": {
            d: summarize([r for r in records if r["domain_true"] == d])
            for d in ["criminal", "family", "land"]
        },
        "by_language": {
            l: summarize([r for r in records if r["language"] == l])
            for l in ["english", "nepali"]
        },
        "by_query_style": {
            s: summarize([r for r in records if r["query_style"] == s])
            for s in ["standard", "plain_language"]
        },
        "by_domain_language": {
            f"{d}_{l}": summarize([r for r in records if r["domain_true"] == d and r["language"] == l])
            for d in ["criminal", "family", "land"]
            for l in ["english", "nepali"]
        },
        "context_chars_min": min(r["context_chars"] for r in records),
        "context_chars_max": max(r["context_chars"] for r in records),
        "prompt_chars_min": min(r["prompt_chars"] for r in records),
        "prompt_chars_max": max(r["prompt_chars"] for r in records),
        "failed_pre_guard_ids": [r["query_id"] for r in records if not r["pre_guard_passed"]],
        "failed_routing_ids": [r["query_id"] for r in records if not r["domain_correct"]],
        "missed_recall5_ids": [r["query_id"] for r in records if not r["recall_at_5"]],
    }
    OUT_SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    ov = summary["overall"]
    print(f"\nDONE in {total_s}s! Overall:")
    print(
        f"  Routing={ov['routing_accuracy']*100:.2f}% | Guard1Pass={ov['pre_guard_pass_rate']*100:.2f}% | "
        f"R@1={ov['recall_at_1']*100:.2f}% R@3={ov['recall_at_3']*100:.2f}% R@5={ov['recall_at_5']*100:.2f}% | "
        f"MRR={ov['mrr']:.4f} | StrictProd={ov['citation_strict_hit_prod']*100:.2f}% | "
        f"StrictRaw={ov['citation_strict_hit_raw']*100:.2f}%"
    )
    print(f"  Prompt chars: min={summary['prompt_chars_min']}, max={summary['prompt_chars_max']}")


if __name__ == "__main__":
    main()
