"""
NyayaSathi Automated Quantitative Benchmark & Ablation Runner
Supports:
- Stratified dev/test splits (with soft off-topic controls and hard legal negatives)
- Retrieval modes: dense_only, bm25_only, hybrid_rrf, hybrid_federated
- Generation providers: auto, ollama, gemini, extractive
- Retrieval metrics: Recall@1, Recall@3, Recall@5, MRR, Strict Citation Accuracy, Section Hit Rate
- Separate Soft-Control vs. Hard-Negative Guard (1) specificity
- Generation Citation-Integrity & Output-Language Match diagnostics
- Optional full-response export (*_details.json) for manual faithfulness auditing and blind human evaluation
"""

import os
import re
import sys
import json
import csv
import time
import argparse
import statistics
from typing import Dict, Any, List, Optional

# Ensure UTF-8 output on Windows terminal
if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if sys.stderr.encoding != "utf-8":
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

sys.path.append(os.path.dirname(__file__))

from backend.rag_service import (
    get_cached_embeddings,
    query_rag_pipeline,
    cosine_similarity,
    PRE_LLM_GUARD_THRESHOLD,
    POST_LLM_GUARD_THRESHOLD,
)


def normalize_text_for_match(text: str) -> str:
    if not text:
        return ""
    return text.replace(" ", "").replace(".", "").replace("–", "-").replace("(", "").replace(")", "").strip()


_DEVANAGARI_TO_ASCII = str.maketrans("०१२३४५६७८९", "0123456789")


def _strip_subsections(text: str) -> str:
    """Normalize Devanagari digits to ASCII and strip parenthesized subsection suffixes."""
    translated = (text or "").translate(_DEVANAGARI_TO_ASCII)
    return re.sub(r"\([^)]*\)", "", translated).replace("–", "-").strip()


def _is_section_match(gold_section: str, ret_section: str) -> bool:
    """Match statutory section identifiers without substring false positives (e.g. दफा १ vs दफा १०)."""
    norm_gold = normalize_text_for_match(gold_section)
    norm_ret = normalize_text_for_match(ret_section)
    if not norm_gold or not norm_ret:
        return False
    if norm_gold == norm_ret:
        return True

    gold_base = _strip_subsections(gold_section)
    ret_base = _strip_subsections(ret_section)
    token_match = re.search(
        r"(?:दफा|section|sec\.?|article|rule)?\s*([0-9]+[क-हa-zA-Z]*)",
        gold_base,
        re.IGNORECASE,
    )
    if not token_match:
        return norm_gold == norm_ret

    gold_token = token_match.group(1).lower()
    pattern = rf"(?<![0-9]){re.escape(gold_token)}(?![0-9क-हa-zA-Z])"
    return bool(re.search(pattern, ret_base.lower()))


def is_citation_match(
    retrieved_citations: List[Dict[str, Any]],
    gold_act: str,
    gold_section: str,
) -> tuple[bool, bool, bool]:
    """
    Checks if retrieved citations match gold_act and gold_section.
    Returns (strict_match, section_match, act_match).
    """
    if not retrieved_citations or not gold_act or not gold_section:
        return False, False, False

    norm_gold_act = normalize_text_for_match(gold_act)

    act_hit = False
    sec_hit = False
    strict_hit = False

    for cit in retrieved_citations:
        norm_ret_act = normalize_text_for_match(cit.get("act_name", ""))
        raw_ret_sec = cit.get("section_number", "")

        current_act_hit = (
            (norm_gold_act in norm_ret_act)
            or (norm_ret_act in norm_gold_act)
            or ("अपराध" in norm_gold_act and "अपराध" in norm_ret_act)
            or ("देवानी" in norm_gold_act and "देवानी" in norm_ret_act)
            or ("भूमिसम्बन्धी" in norm_gold_act and "भूमिसम्बन्धी" in norm_ret_act)
            or ("मालपोत" in norm_gold_act and "मालपोत" in norm_ret_act)
            or ("प्रमाण" in norm_gold_act and "प्रमाण" in norm_ret_act)
            or ("बालबालिका" in norm_gold_act and "बालबालिका" in norm_ret_act)
            or ("घरेलुहिंसा" in norm_gold_act and "घरेलुहिंसा" in norm_ret_act)
            or ("जग्गाप्राप्ति" in norm_gold_act and "जग्गाप्राप्ति" in norm_ret_act)
        )

        current_sec_hit = _is_section_match(gold_section, raw_ret_sec)

        if current_act_hit:
            act_hit = True
        if current_sec_hit:
            sec_hit = True
        if current_act_hit and current_sec_hit:
            strict_hit = True

    return strict_hit, sec_hit, act_hit


def find_first_gold_rank(
    ranked_citations: List[Dict[str, Any]],
    gold_act: Optional[str],
    gold_section: Optional[str],
) -> Optional[int]:
    """Returns 1-based rank of first strictly matching citation, or None if absent."""
    if not ranked_citations or not gold_act or not gold_section:
        return None
    for idx, cit in enumerate(ranked_citations, start=1):
        strict_hit, _, _ = is_citation_match([cit], gold_act, gold_section)
        if strict_hit:
            return idx
    return None


def check_output_language_match(answer: str, expected_language: str) -> bool:
    """Checks whether the generated answer matches the expected query script/language."""
    if not answer:
        return False
    has_devanagari = bool(re.search(r"[\u0900-\u097F]", answer))
    has_latin = bool(re.search(r"[a-zA-Z]", answer))
    if expected_language == "nepali":
        return has_devanagari
    if expected_language == "english":
        return has_latin and not has_devanagari
    return True


def check_no_inline_section_leak(answer: str) -> bool:
    """Returns True if answer obeys the prompt rule against inline Act/Section citations."""
    if not answer:
        return True
    return not bool(re.search(r"(?:दफा|section|sec\.)\s*[0-9०-९]+", answer, re.IGNORECASE))


def run_evaluation(
    benchmark_path: str = os.path.join("data", "eval_set_90.json"),
    retrieval_mode: str = "hybrid_federated",
    provider: str = "auto",
    top_k: int = 5,
    guard_threshold: float = PRE_LLM_GUARD_THRESHOLD,
    out_prefix: Optional[str] = None,
    save_details: bool = False,
    request_delay: float = 0.0,
):
    print("=" * 75)
    print("     NYAYASATHI: AUTOMATED QUANTITATIVE BENCHMARK RUNNER")
    print("=" * 75)
    print(f"Benchmark file:   {benchmark_path}")
    print(f"Retrieval mode:   {retrieval_mode} | top_k={top_k} | Guard1={guard_threshold}")
    print(f"LLM provider:     {provider}")
    if not os.path.exists(benchmark_path):
        print(f"Error: Benchmark file {benchmark_path} not found.")
        return

    with open(benchmark_path, "r", encoding="utf-8") as f:
        eval_cases = json.load(f)

    print(f"Loaded {len(eval_cases)} evaluation cases.")
    print("Initializing cached embedding model...")
    embeddings = get_cached_embeddings()
    print("Embedding model loaded. Commencing test execution...\n")

    results = []
    detailed_records = []

    for idx, case in enumerate(eval_cases, 1):
        q_id = case["query_id"]
        query = case["query"]
        lang = case["language"]
        domain = case["domain"]
        gold_act = case.get("gold_act")
        gold_sec = case.get("gold_section")
        gold_ans = case.get("gold_answer")
        eval_type = case["eval_type"]
        query_style = case.get("query_style") or (
            "standard" if eval_type == "in_domain" else "control_out_of_domain"
        )

        print(f"[{idx:02d}/{len(eval_cases):02d}] Evaluating {q_id} ({lang.upper()}, Domain: {domain}, Style: {query_style})...")
        print(f"     Query: \"{query[:60]}...\"")

        t0 = time.perf_counter()
        rag_res = query_rag_pipeline(
            query=query,
            requested_domain="auto",
            provider=provider,
            top_k=top_k,
            retrieval_mode=retrieval_mode,
            pre_guard_threshold=guard_threshold,
        )
        t_elapsed = (time.perf_counter() - t0) * 1000

        routed_domain = rag_res.get("domain")
        relevance_score = rag_res.get("relevance_score", 0.0)
        citations = rag_res.get("citations", [])
        raw_citations = rag_res.get("raw_citations", citations)
        answer = rag_res.get("answer", "")
        provider_used = rag_res.get("provider", "none")
        warning_status = rag_res.get("warning_status", False)
        post_similarity = rag_res.get("post_similarity_score")
        retrieved_context = rag_res.get("retrieved_context", "")

        pre_guard_passed = relevance_score >= guard_threshold

        if eval_type == "in_domain":
            domain_correct = bool(routed_domain) and (domain.lower() in str(routed_domain).lower())
            strict_hit, sec_hit, act_hit = is_citation_match(citations, gold_act, gold_sec)
            gold_rank = find_first_gold_rank(raw_citations, gold_act, gold_sec)
            recall_1 = gold_rank is not None and gold_rank <= 1
            recall_3 = gold_rank is not None and gold_rank <= 3
            recall_5 = gold_rank is not None and gold_rank <= 5
            rr = (1.0 / gold_rank) if (gold_rank is not None and gold_rank <= max(top_k, len(raw_citations))) else 0.0

            semantic_sim = 0.0
            if pre_guard_passed and gold_ans and answer:
                try:
                    gold_vec = embeddings.embed_documents([gold_ans])[0]
                    ans_vec = embeddings.embed_documents([answer])[0]
                    semantic_sim = cosine_similarity(gold_vec, ans_vec)
                except Exception as e:
                    print(f"     Warning: Semantic similarity calculation error: {e}")
                    semantic_sim = 0.0

            lang_match = check_output_language_match(answer, lang) if pre_guard_passed else None
            no_sec_leak = check_no_inline_section_leak(answer) if pre_guard_passed else None

            case_result = {
                "query_id": q_id,
                "eval_type": eval_type,
                "query_style": query_style,
                "language": lang,
                "domain_true": domain,
                "domain_pred": routed_domain,
                "domain_correct": domain_correct,
                "relevance_score": round(relevance_score, 4),
                "pre_guard_passed": pre_guard_passed,
                "expected_guard_pass": True,
                "gold_act": gold_act,
                "gold_section": gold_sec,
                "gold_rank": gold_rank,
                "recall_at_1": recall_1,
                "recall_at_3": recall_3,
                "recall_at_5": recall_5,
                "reciprocal_rank": round(rr, 4),
                "citation_strict_hit": strict_hit,
                "section_hit": sec_hit,
                "act_hit": act_hit,
                "num_citations": len(citations),
                "provider_used": provider_used,
                "output_language_match": lang_match,
                "no_inline_section_leak": no_sec_leak,
                "semantic_similarity": round(semantic_sim, 4),
                "post_similarity": round(post_similarity, 4) if post_similarity is not None else None,
                "post_guard_warning": warning_status,
                "latency_ms": round(t_elapsed, 1),
                "answer_snippet": answer[:120].replace("\n", " ") if answer else "",
            }
            print(
                f"     -> Pre-Guard: {'PASS' if pre_guard_passed else 'REJECT'} ({relevance_score:.3f}) | "
                f"Rank: {gold_rank} | CitHit: {'YES' if strict_hit else 'NO'} | "
                f"Sim: {semantic_sim:.3f} | {provider_used} | {t_elapsed:.1f}ms"
            )
        else:
            correctly_rejected = not pre_guard_passed
            case_result = {
                "query_id": q_id,
                "eval_type": eval_type,
                "query_style": query_style,
                "language": lang,
                "domain_true": case.get("negative_domain", domain),
                "domain_pred": routed_domain,
                "domain_correct": None,
                "relevance_score": round(relevance_score, 4),
                "pre_guard_passed": pre_guard_passed,
                "expected_guard_pass": False,
                "gold_act": None,
                "gold_section": None,
                "gold_rank": None,
                "recall_at_1": None,
                "recall_at_3": None,
                "recall_at_5": None,
                "reciprocal_rank": None,
                "citation_strict_hit": None,
                "section_hit": None,
                "act_hit": None,
                "num_citations": len(citations),
                "provider_used": provider_used,
                "output_language_match": None,
                "no_inline_section_leak": None,
                "semantic_similarity": None,
                "post_similarity": round(post_similarity, 4) if post_similarity is not None else None,
                "post_guard_warning": warning_status,
                "latency_ms": round(t_elapsed, 1),
                "answer_snippet": answer[:120].replace("\n", " ") if answer else "",
            }
            print(
                f"     -> Negative ({eval_type}): {'REJECTED' if correctly_rejected else 'LEAKED'} "
                f"(Score: {relevance_score:.3f}) | {t_elapsed:.1f}ms"
            )

        results.append(case_result)
        if request_delay > 0 and provider_used != "none":
            time.sleep(request_delay)
        if save_details:
            detailed_records.append({
                "query_id": q_id,
                "eval_type": eval_type,
                "query_style": query_style,
                "language": lang,
                "domain_true": case.get("negative_domain", domain),
                "domain_pred": routed_domain,
                "query": query,
                "gold_act": gold_act,
                "gold_section": gold_sec,
                "gold_answer": gold_ans,
                "relevance_score": round(relevance_score, 4),
                "pre_guard_passed": pre_guard_passed,
                "gold_rank": case_result["gold_rank"],
                "citation_strict_hit": case_result["citation_strict_hit"],
                "provider_used": provider_used,
                "post_similarity": case_result["post_similarity"],
                "post_guard_warning": warning_status,
                "semantic_similarity": case_result["semantic_similarity"],
                "citations": citations,
                "raw_citations": raw_citations,
                "retrieved_context": retrieved_context,
                "answer": answer,
                "latency_ms": round(t_elapsed, 1),
            })

    if not results:
        print("Error: No evaluation cases executed.")
        return

    os.makedirs("output", exist_ok=True)
    csv_file = f"{out_prefix}_results.csv" if out_prefix else os.path.join("output", "eval_results.csv")
    summary_file = f"{out_prefix}_summary.json" if out_prefix else os.path.join("output", "eval_summary.json")

    fieldnames = list(results[0].keys())
    with open(csv_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    if save_details:
        details_file = f"{out_prefix}_details.json" if out_prefix else os.path.join("output", "eval_details.json")
        with open(details_file, "w", encoding="utf-8") as f:
            json.dump(detailed_records, f, indent=2, ensure_ascii=False)

    # Aggregations
    in_domain_cases = [r for r in results if r["eval_type"] == "in_domain"]
    soft_control_cases = [r for r in results if r["eval_type"] == "control_out_of_domain"]
    hard_neg_cases = [r for r in results if r["eval_type"] == "hard_negative"]
    all_neg_cases = soft_control_cases + hard_neg_cases

    total_in_domain = len(in_domain_cases)
    if total_in_domain == 0:
        print("Error: No in-domain evaluation cases found.")
        return

    passed_in_domain = [r for r in in_domain_cases if r["pre_guard_passed"]]
    domain_routing_acc = (sum(1 for r in in_domain_cases if r["domain_correct"]) / total_in_domain) * 100

    # Retrieval metrics (unfiltered by Pre-Guard)
    recall_1_pct = (sum(1 for r in in_domain_cases if r["recall_at_1"]) / total_in_domain) * 100
    recall_3_pct = (sum(1 for r in in_domain_cases if r["recall_at_3"]) / total_in_domain) * 100
    recall_5_pct = (sum(1 for r in in_domain_cases if r["recall_at_5"]) / total_in_domain) * 100
    mrr_val = statistics.mean(r["reciprocal_rank"] for r in in_domain_cases)

    # End-to-end citation metrics
    strict_citation_hits = sum(1 for r in in_domain_cases if r["citation_strict_hit"])
    section_hits = sum(1 for r in in_domain_cases if r["section_hit"])
    citation_accuracy = (strict_citation_hits / total_in_domain) * 100
    section_hit_rate = (section_hits / total_in_domain) * 100

    # Negative specificity breakdown
    soft_rej = sum(1 for r in soft_control_cases if not r["pre_guard_passed"])
    soft_spec = (soft_rej / len(soft_control_cases)) * 100 if soft_control_cases else 100.0
    hard_rej = sum(1 for r in hard_neg_cases if not r["pre_guard_passed"])
    hard_spec = (hard_rej / len(hard_neg_cases)) * 100 if hard_neg_cases else None
    all_rej = sum(1 for r in all_neg_cases if not r["pre_guard_passed"])
    all_spec = (all_rej / len(all_neg_cases)) * 100 if all_neg_cases else 100.0

    # Semantic similarity, post-guard & generation checks
    sim_scores = [r["semantic_similarity"] for r in passed_in_domain if r["semantic_similarity"] is not None]
    mean_semantic_sim = statistics.mean(sim_scores) if sim_scores else 0.0
    post_sims = [r["post_similarity"] for r in passed_in_domain if r["post_similarity"] is not None]
    mean_post_sim = statistics.mean(post_sims) if post_sims else 0.0
    post_drift_count = sum(1 for r in passed_in_domain if r["post_guard_warning"])
    lang_match_pct = (
        (sum(1 for r in passed_in_domain if r["output_language_match"]) / len(passed_in_domain)) * 100
        if passed_in_domain
        else 0.0
    )
    no_leak_pct = (
        (sum(1 for r in passed_in_domain if r["no_inline_section_leak"]) / len(passed_in_domain)) * 100
        if passed_in_domain
        else 0.0
    )

    latencies = [r["latency_ms"] for r in passed_in_domain]
    mean_latency = statistics.mean(latencies) if latencies else 0.0
    median_latency = statistics.median(latencies) if latencies else 0.0

    domain_stats = {}
    for d in ["criminal", "family", "land"]:
        d_cases = [r for r in in_domain_cases if r["domain_true"] == d]
        if d_cases:
            d_strict = sum(1 for r in d_cases if r["citation_strict_hit"])
            d_sec = sum(1 for r in d_cases if r["section_hit"])
            d_sim = [r["semantic_similarity"] for r in d_cases if r["semantic_similarity"] is not None and r["pre_guard_passed"]]
            domain_stats[d] = {
                "total": len(d_cases),
                "citation_accuracy": round((d_strict / len(d_cases)) * 100, 1),
                "section_hit_rate": round((d_sec / len(d_cases)) * 100, 1),
                "recall_at_5": round((sum(1 for r in d_cases if r["recall_at_5"]) / len(d_cases)) * 100, 1),
                "mrr": round(statistics.mean(r["reciprocal_rank"] for r in d_cases), 4),
                "mean_similarity": round(statistics.mean(d_sim), 3) if d_sim else 0.0,
            }

    lang_stats = {}
    for l in ["nepali", "english"]:
        l_cases = [r for r in in_domain_cases if r["language"] == l]
        if l_cases:
            l_strict = sum(1 for r in l_cases if r["citation_strict_hit"])
            l_sim = [r["semantic_similarity"] for r in l_cases if r["semantic_similarity"] is not None and r["pre_guard_passed"]]
            l_passed = [r for r in l_cases if r["pre_guard_passed"]]
            lang_stats[l] = {
                "total": len(l_cases),
                "citation_accuracy": round((l_strict / len(l_cases)) * 100, 1),
                "recall_at_5": round((sum(1 for r in l_cases if r["recall_at_5"]) / len(l_cases)) * 100, 1),
                "mrr": round(statistics.mean(r["reciprocal_rank"] for r in l_cases), 4),
                "output_language_match_pct": round(
                    (sum(1 for r in l_passed if r["output_language_match"]) / len(l_passed)) * 100, 1
                )
                if l_passed
                else 0.0,
                "mean_similarity": round(statistics.mean(l_sim), 3) if l_sim else 0.0,
            }

    style_stats = {}
    for s in ["standard", "plain_language"]:
        s_cases = [r for r in in_domain_cases if r["query_style"] == s]
        if s_cases:
            s_route = sum(1 for r in s_cases if r["domain_correct"])
            s_guard = sum(1 for r in s_cases if r["pre_guard_passed"])
            s_strict = sum(1 for r in s_cases if r["citation_strict_hit"])
            s_sec = sum(1 for r in s_cases if r["section_hit"])
            s_sim = [r["semantic_similarity"] for r in s_cases if r["semantic_similarity"] is not None and r["pre_guard_passed"]]
            style_stats[s] = {
                "total": len(s_cases),
                "domain_routing_accuracy": round((s_route / len(s_cases)) * 100, 1),
                "pre_guard_sensitivity": round((s_guard / len(s_cases)) * 100, 1),
                "citation_accuracy": round((s_strict / len(s_cases)) * 100, 1),
                "section_hit_rate": round((s_sec / len(s_cases)) * 100, 1),
                "recall_at_5": round((sum(1 for r in s_cases if r["recall_at_5"]) / len(s_cases)) * 100, 1),
                "mrr": round(statistics.mean(r["reciprocal_rank"] for r in s_cases), 4),
                "mean_similarity": round(statistics.mean(s_sim), 3) if s_sim else 0.0,
            }

    summary = {
        "benchmark_file": benchmark_path,
        "retrieval_mode": retrieval_mode,
        "provider_requested": provider,
        "top_k": top_k,
        "pre_guard_threshold": guard_threshold,
        "total_queries_evaluated": len(results),
        "in_domain_queries": total_in_domain,
        "control_queries": len(soft_control_cases),
        "hard_negative_queries": len(hard_neg_cases),
        "metrics": {
            "domain_routing_accuracy_pct": round(domain_routing_acc, 2),
            "recall_at_1_pct": round(recall_1_pct, 2),
            "recall_at_3_pct": round(recall_3_pct, 2),
            "recall_at_5_pct": round(recall_5_pct, 2),
            "mrr": round(mrr_val, 4),
            "citation_strict_accuracy_pct": round(citation_accuracy, 2),
            "section_hit_rate_pct": round(section_hit_rate, 2),
            "pre_guard_legal_sensitivity_pct": round((len(passed_in_domain) / total_in_domain) * 100, 2),
            "pre_guard_control_specificity_pct": round(soft_spec, 2),
            "pre_guard_hard_negative_specificity_pct": round(hard_spec, 2) if hard_spec is not None else None,
            "pre_guard_all_negative_specificity_pct": round(all_spec, 2),
            "mean_semantic_similarity": round(mean_semantic_sim, 4),
            "mean_post_similarity": round(mean_post_sim, 4),
            "post_guard_drift_count": post_drift_count,
            "output_language_match_pct": round(lang_match_pct, 2),
            "citation_integrity_no_inline_leak_pct": round(no_leak_pct, 2),
            "mean_latency_ms": round(mean_latency, 1),
            "median_latency_ms": round(median_latency, 1),
        },
        "domain_breakdown": domain_stats,
        "language_breakdown": lang_stats,
        "style_breakdown": style_stats,
    }

    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 75)
    print("                      BENCHMARK SUMMARY")
    print("=" * 75)
    print(f"Total Queries:                     {len(results)} (In-Domain: {total_in_domain}, Soft Ctrl: {len(soft_control_cases)}, Hard Neg: {len(hard_neg_cases)})")
    print(f"Mode / Provider / top_k:           {retrieval_mode} | {provider} | top_k={top_k}")
    print(f"Domain Routing Accuracy:           {domain_routing_acc:.1f}%")
    print(f"Retrieval Recall@1 / @3 / @5:      {recall_1_pct:.1f}% / {recall_3_pct:.1f}% / {recall_5_pct:.1f}%")
    print(f"Retrieval MRR:                     {mrr_val:.4f}")
    print(f"Citation Strict Accuracy (Post):   {citation_accuracy:.1f}% (Section Hit: {section_hit_rate:.1f}%)")
    print(f"Pre-Guard Sensitivity (Legal):     {(len(passed_in_domain) / total_in_domain) * 100:.1f}%")
    print(f"Pre-Guard Soft Specificity:        {soft_spec:.1f}% ({soft_rej}/{len(soft_control_cases)})")
    if hard_spec is not None:
        print(f"Pre-Guard Hard-Neg Specificity:    {hard_spec:.1f}% ({hard_rej}/{len(hard_neg_cases)})")
    print(f"Mean Semantic Similarity (E5):     {mean_semantic_sim:.4f} | Post-Guard Sim: {mean_post_sim:.4f} (Drift: {post_drift_count})")
    print(f"Output Lang Match / No Inline Sec: {lang_match_pct:.1f}% / {no_leak_pct:.1f}%")
    print(f"Mean Latency (In-Scope):           {mean_latency:.1f} ms (Median: {median_latency:.1f} ms)")
    print("-" * 75)
    print(f"Results CSV:  {csv_file}")
    print(f"Summary JSON: {summary_file}")
    print("=" * 75)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NyayaSathi Automated Quantitative Benchmark & Ablation Runner")
    parser.add_argument(
        "--benchmark",
        default=os.path.join("data", "eval_set_90.json"),
        help="Path to benchmark JSON file (default: data/eval_set_90.json)",
    )
    parser.add_argument(
        "--mode",
        default="hybrid_federated",
        choices=["dense_only", "bm25_only", "hybrid_rrf", "hybrid_federated"],
        help="Retrieval ablation mode",
    )
    parser.add_argument(
        "--provider",
        default="auto",
        choices=["auto", "ollama", "gemini", "extractive"],
        help="LLM generation provider",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Retrieval depth k (default: 5)")
    parser.add_argument(
        "--guard-threshold",
        type=float,
        default=PRE_LLM_GUARD_THRESHOLD,
        help="Pre-LLM Guard threshold override (default: 0.60)",
    )
    parser.add_argument("--out-prefix", default=None, help="Output file prefix (e.g. output/test_ablation)")
    parser.add_argument("--save-details", action="store_true", help="Save full answers and retrieved chunks to *_details.json")
    parser.add_argument("--delay", type=float, default=0.0, help="Seconds to sleep after each LLM call (useful for Gemini rate limits)")
    args = parser.parse_args()
    run_evaluation(
        benchmark_path=args.benchmark,
        retrieval_mode=args.mode,
        provider=args.provider,
        top_k=args.top_k,
        guard_threshold=args.guard_threshold,
        out_prefix=args.out_prefix,
        save_details=args.save_details,
        request_delay=args.delay,
    )
