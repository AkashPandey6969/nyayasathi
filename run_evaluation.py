"""
NyayaSathi Automated Quantitative Benchmark Runner
Runs the balanced benchmark suite (default: 90 queries = 72 in-domain + 18 controls;
also supports legacy benchmarks via --benchmark data/eval_set_18.json).
Measures:
1. Domain Routing Accuracy (single and federated domains)
2. Pre-LLM Guard ① Sensitivity & Specificity
3. Citation Accuracy (Act and boundary-aware Section hit rate)
4. Post-LLM Guard ② Behavior
5. Semantic Similarity (via multilingual-e5-large embeddings vs Gold Answer)
6. Latency, Domain, Language, and Query-Style Breakdown (Standard vs Plain Language)
"""

import os
import re
import sys
import json
import csv
import time
import argparse
import statistics
from typing import Dict, Any, List

# Ensure UTF-8 output on Windows terminal
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if sys.stderr.encoding != 'utf-8':
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

sys.path.append(os.path.dirname(__file__))

from backend.rag_service import (
    get_cached_embeddings,
    query_rag_pipeline,
    cosine_similarity,
    PRE_LLM_GUARD_THRESHOLD,
    POST_LLM_GUARD_THRESHOLD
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


def is_citation_match(retrieved_citations: List[Dict[str, Any]], gold_act: str, gold_section: str) -> tuple[bool, bool, bool]:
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

        # Check Act match (allow substring matches due to (संहिता) or ऐन variations)
        current_act_hit = (norm_gold_act in norm_ret_act) or (norm_ret_act in norm_gold_act) or (
            "अपराध" in norm_gold_act and "अपराध" in norm_ret_act
        ) or (
            "देवानी" in norm_gold_act and "देवानी" in norm_ret_act
        ) or (
            "भूमिसम्बन्धी" in norm_gold_act and "भूमिसम्बन्धी" in norm_ret_act
        ) or (
            "मालपोत" in norm_gold_act and "मालपोत" in norm_ret_act
        ) or (
            "प्रमाण" in norm_gold_act and "प्रमाण" in norm_ret_act
        ) or (
            "बालबालिका" in norm_gold_act and "बालबालिका" in norm_ret_act
        ) or (
            "घरेलुहिंसा" in norm_gold_act and "घरेलुहिंसा" in norm_ret_act
        ) or (
            "जग्गाप्राप्ति" in norm_gold_act and "जग्गाप्राप्ति" in norm_ret_act
        )

        current_sec_hit = _is_section_match(gold_section, raw_ret_sec)

        if current_act_hit:
            act_hit = True
        if current_sec_hit:
            sec_hit = True
        if current_act_hit and current_sec_hit:
            strict_hit = True

    return strict_hit, sec_hit, act_hit


def run_evaluation(benchmark_path: str = os.path.join("data", "eval_set_90.json")):
    print("=" * 75)
    print("     NYAYASATHI: AUTOMATED QUANTITATIVE BENCHMARK RUNNER")
    print("=" * 75)
    print(f"Benchmark file: {benchmark_path}")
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
            provider="auto",
            top_k=2
        )
        t_elapsed = (time.perf_counter() - t0) * 1000

        routed_domain = rag_res.get("domain")
        relevance_score = rag_res.get("relevance_score", 0.0)
        citations = rag_res.get("citations", [])
        answer = rag_res.get("answer", "")
        warning_status = rag_res.get("warning_status", False)
        warning_msg = rag_res.get("warning_message", "")
        post_similarity = rag_res.get("post_similarity_score")
        reported_latency = rag_res.get("latency_ms", t_elapsed)

        pre_guard_passed = (relevance_score >= PRE_LLM_GUARD_THRESHOLD)

        # Classification Analysis
        if eval_type == "in_domain":
            domain_correct = bool(routed_domain) and (domain.lower() in str(routed_domain).lower())
            strict_hit, sec_hit, act_hit = is_citation_match(citations, gold_act, gold_sec)
            
            # Semantic Similarity between Gold Answer and Generated Answer
            semantic_sim = 0.0
            if pre_guard_passed and gold_ans and answer:
                try:
                    gold_vec = embeddings.embed_documents([gold_ans])[0]
                    ans_vec = embeddings.embed_documents([answer])[0]
                    semantic_sim = cosine_similarity(gold_vec, ans_vec)
                except Exception as e:
                    print(f"     Warning: Semantic similarity calculation error: {e}")
                    semantic_sim = 0.0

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
                "citation_strict_hit": strict_hit,
                "section_hit": sec_hit,
                "act_hit": act_hit,
                "num_citations": len(citations),
                "semantic_similarity": round(semantic_sim, 4),
                "post_similarity": round(post_similarity, 4) if post_similarity is not None else None,
                "post_guard_warning": warning_status,
                "latency_ms": round(t_elapsed, 1),
                "answer_snippet": answer[:120].replace("\n", " ") if answer else ""
            }
            print(f"     -> Pre-Guard: {'PASS' if pre_guard_passed else 'REJECT'} (Score: {relevance_score:.3f}) | "
                  f"Citation Hit: {'YES' if strict_hit else 'NO'} | "
                  f"Semantic Sim: {semantic_sim:.3f} | Latency: {t_elapsed:.1f}ms")
        else:
            # Control query
            correctly_rejected = (not pre_guard_passed)
            case_result = {
                "query_id": q_id,
                "eval_type": eval_type,
                "query_style": query_style,
                "language": lang,
                "domain_true": domain,
                "domain_pred": routed_domain,
                "domain_correct": None,
                "relevance_score": round(relevance_score, 4),
                "pre_guard_passed": pre_guard_passed,
                "expected_guard_pass": False,
                "gold_act": None,
                "gold_section": None,
                "citation_strict_hit": None,
                "section_hit": None,
                "act_hit": None,
                "num_citations": len(citations),
                "semantic_similarity": None,
                "post_similarity": None,
                "post_guard_warning": warning_status,
                "latency_ms": round(t_elapsed, 1),
                "answer_snippet": answer[:120].replace("\n", " ") if answer else ""
            }
            print(f"     -> Control Query: {'CORRECTLY REJECTED' if correctly_rejected else 'LEAKED'} "
                  f"(Score: {relevance_score:.3f}) | Latency: {t_elapsed:.1f}ms")

        results.append(case_result)

    if not results:
        print("Error: No evaluation cases executed.")
        return

    # Save to CSV
    os.makedirs("output", exist_ok=True)
    csv_file = os.path.join("output", "eval_results.csv")
    fieldnames = list(results[0].keys())
    with open(csv_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    # Aggregations & Metrics Calculation
    in_domain_cases = [r for r in results if r["eval_type"] == "in_domain"]
    control_cases = [r for r in results if r["eval_type"] != "in_domain"]

    total_in_domain = len(in_domain_cases)
    if total_in_domain == 0:
        print("Error: No in-domain evaluation cases found.")
        return
    passed_in_domain = sum(1 for r in in_domain_cases if r["pre_guard_passed"])
    domain_routing_acc = (sum(1 for r in in_domain_cases if r["domain_correct"]) / total_in_domain) * 100

    strict_citation_hits = sum(1 for r in in_domain_cases if r["citation_strict_hit"])
    section_hits = sum(1 for r in in_domain_cases if r["section_hit"])
    act_hits = sum(1 for r in in_domain_cases if r["act_hit"])
    citation_accuracy = (strict_citation_hits / total_in_domain) * 100
    section_hit_rate = (section_hits / total_in_domain) * 100

    # Controls Rejection (Specificity)
    correctly_rejected_controls = sum(1 for r in control_cases if not r["pre_guard_passed"])
    control_rejection_rate = (correctly_rejected_controls / len(control_cases)) * 100 if control_cases else 100.0

    # Semantic Similarity
    sim_scores = [r["semantic_similarity"] for r in in_domain_cases if r["semantic_similarity"] is not None and r["pre_guard_passed"]]
    mean_semantic_sim = statistics.mean(sim_scores) if sim_scores else 0.0

    # Latencies
    latencies = [r["latency_ms"] for r in in_domain_cases if r["pre_guard_passed"]]
    mean_latency = statistics.mean(latencies) if latencies else 0.0
    median_latency = statistics.median(latencies) if latencies else 0.0

    # Domain-wise Breakdown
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
                "mean_similarity": round(statistics.mean(d_sim), 3) if d_sim else 0.0
            }

    # Language-wise Breakdown
    lang_stats = {}
    for l in ["nepali", "english"]:
        l_cases = [r for r in in_domain_cases if r["language"] == l]
        if l_cases:
            l_strict = sum(1 for r in l_cases if r["citation_strict_hit"])
            l_sim = [r["semantic_similarity"] for r in l_cases if r["semantic_similarity"] is not None and r["pre_guard_passed"]]
            lang_stats[l] = {
                "total": len(l_cases),
                "citation_accuracy": round((l_strict / len(l_cases)) * 100, 1),
                "mean_similarity": round(statistics.mean(l_sim), 3) if l_sim else 0.0
            }

    # Query-Style Breakdown (Standard vs Plain Language)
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
                "mean_similarity": round(statistics.mean(s_sim), 3) if s_sim else 0.0
            }

    summary = {
        "benchmark_file": benchmark_path,
        "total_queries_evaluated": len(results),
        "in_domain_queries": total_in_domain,
        "control_queries": len(control_cases),
        "metrics": {
            "domain_routing_accuracy_pct": round(domain_routing_acc, 2),
            "citation_strict_accuracy_pct": round(citation_accuracy, 2),
            "section_hit_rate_pct": round(section_hit_rate, 2),
            "pre_guard_legal_sensitivity_pct": round((passed_in_domain / total_in_domain) * 100, 2),
            "pre_guard_control_specificity_pct": round(control_rejection_rate, 2),
            "mean_semantic_similarity": round(mean_semantic_sim, 4),
            "mean_latency_ms": round(mean_latency, 1),
            "median_latency_ms": round(median_latency, 1)
        },
        "domain_breakdown": domain_stats,
        "language_breakdown": lang_stats,
        "style_breakdown": style_stats
    }

    summary_file = os.path.join("output", "eval_summary.json")
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 75)
    print("                      BENCHMARK SUMMARY")
    print("=" * 75)
    print(f"Total Benchmark Queries:           {len(results)}")
    print(f"Domain Routing Accuracy:           {domain_routing_acc:.1f}%")
    print(f"Citation Strict Accuracy:          {citation_accuracy:.1f}% (Target: >=80.0%)")
    print(f"Section Hit Rate:                  {section_hit_rate:.1f}%")
    print(f"Pre-LLM Guard (1) Sensitivity:     {(passed_in_domain / total_in_domain) * 100:.1f}% (Legal In-Scope Pass)")
    print(f"Pre-LLM Guard (1) Specificity:     {control_rejection_rate:.1f}% (Control Query Rejection)")
    print(f"Mean Semantic Similarity (E5):     {mean_semantic_sim:.3f} (Target: >=0.75)")
    print(f"Mean Pipeline Latency (In-Scope):  {mean_latency:.1f} ms (Median: {median_latency:.1f} ms)")
    print("-" * 75)
    print("Domain Breakdown (Citation Accuracy | Mean Semantic Sim):")
    for d, st in domain_stats.items():
        print(f"  - {d.capitalize():<10}: {st['citation_accuracy']}% Citation Acc | Sim: {st['mean_similarity']}")
    print("Language Breakdown (Citation Accuracy | Mean Semantic Sim):")
    for l, st in lang_stats.items():
        print(f"  - {l.capitalize():<10}: {st['citation_accuracy']}% Citation Acc | Sim: {st['mean_similarity']}")
    if style_stats:
        print("Query Style Breakdown (Citation Accuracy | Guard Sensitivity | Sim):")
        for s, st in style_stats.items():
            print(f"  - {s:<15}: {st['citation_accuracy']}% Citation Acc | Guard: {st['pre_guard_sensitivity']}% | Sim: {st['mean_similarity']}")
    print("-" * 75)
    print(f"Granular evaluation dataset saved to: {csv_file}")
    print(f"Summary metrics saved to:              {summary_file}")
    print("=" * 75)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NyayaSathi Automated Quantitative Benchmark Runner")
    parser.add_argument(
        "--benchmark",
        default=os.path.join("data", "eval_set_90.json"),
        help="Path to benchmark JSON file (default: data/eval_set_90.json)",
    )
    args = parser.parse_args()
    run_evaluation(benchmark_path=args.benchmark)
