"""
Read-only Phase 10 metrics analyzer & stability checker.
Does NOT modify run_evaluation.py or any retrieval/LLM artifact.
Reads baseline/*_summary.json, *_details.json, and *_model_trace.json.
"""

import json
import math
import pathlib
import re
import statistics

BASE = pathlib.Path(__file__).resolve().parent


def is_abstention(row: dict) -> str:
    """
    Distinguishes Pre-Guard (1) refusal, LLM honest abstention, and substantive answer.
    Returns one of: 'pre_guard_reject', 'llm_abstain', 'answered'.
    """
    if not row.get("pre_guard_passed", False):
        return "pre_guard_reject"
    ans = (row.get("answer") or "").strip()
    if re.search(r"i cannot find the answer in the provided legal text", ans, re.IGNORECASE):
        return "llm_abstain"
    if re.search(r"(?:उपलब्ध|दिएको)\s*कानुनी\s*पाठ.*(?:फेला\s*परेन|भेटिएन|पाइँदैन)", ans):
        return "llm_abstain"
    return "answered"


def p95(vals: list[float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, math.ceil(0.95 * len(s)) - 1)
    return float(s[idx])


def check_stability(run1_path: pathlib.Path, run2_path: pathlib.Path) -> dict:
    r1 = json.loads(run1_path.read_text(encoding="utf-8"))
    r2 = json.loads(run2_path.read_text(encoding="utf-8"))
    assert len(r1) == len(r2), f"Length mismatch: {len(r1)} vs {len(r2)}"

    diffs = []
    lat1 = []
    lat2 = []
    for a, b in zip(r1, r2):
        assert a["query_id"] == b["query_id"]
        lat1.append(a["latency_ms"])
        lat2.append(b["latency_ms"])
        for field in [
            "domain_pred",
            "relevance_score",
            "pre_guard_passed",
            "gold_rank",
            "citation_strict_hit",
            "citations",
            "raw_citations",
            "retrieved_context",
            "answer",
            "semantic_similarity",
            "post_similarity",
            "post_guard_warning",
        ]:
            if a.get(field) != b.get(field):
                diffs.append((a["query_id"], field, a.get(field), b.get(field)))

    return {
        "total_compared": len(r1),
        "exact_match_fields": len(diffs) == 0,
        "mismatch_count": len(diffs),
        "mismatches": diffs[:10],
        "run1_mean_latency_all_ms": round(statistics.mean(lat1), 1),
        "run2_mean_latency_all_ms": round(statistics.mean(lat2), 1),
    }


def analyze_run(prefix: str) -> dict:
    summary = json.loads((BASE / f"{prefix}_summary.json").read_text(encoding="utf-8"))
    details = json.loads((BASE / f"{prefix}_details.json").read_text(encoding="utf-8"))
    trace_path = BASE / f"{prefix}_model_trace.json"
    traces = json.loads(trace_path.read_text(encoding="utf-8")) if trace_path.exists() else []
    trace_by_qid = {t.get("query_id"): t for t in traces if t.get("query_id")}

    in_domain = [d for d in details if d["eval_type"] == "in_domain"]
    soft_ctrl = [d for d in details if d["eval_type"] == "control_out_of_domain"]
    hard_neg = [d for d in details if d["eval_type"] == "hard_negative"]

    # Classify answer / abstention across slices
    def slice_rates(rows: list[dict]) -> dict:
        n = len(rows)
        cats = [is_abstention(r) for r in rows]
        pre_rej = cats.count("pre_guard_reject")
        llm_abs = cats.count("llm_abstain")
        ans = cats.count("answered")
        lats = [r["latency_ms"] for r in rows]
        return {
            "total": n,
            "answered_count": ans,
            "answered_pct": round(ans / n * 100, 2) if n else 0.0,
            "pre_guard_reject_count": pre_rej,
            "pre_guard_reject_pct": round(pre_rej / n * 100, 2) if n else 0.0,
            "llm_abstain_count": llm_abs,
            "llm_abstain_pct": round(llm_abs / n * 100, 2) if n else 0.0,
            "total_abstention_count": pre_rej + llm_abs,
            "total_abstention_pct": round((pre_rej + llm_abs) / n * 100, 2) if n else 0.0,
            "latency_mean_ms": round(statistics.mean(lats), 1) if lats else 0.0,
            "latency_median_ms": round(statistics.median(lats), 1) if lats else 0.0,
            "latency_p95_ms": round(p95(lats), 1) if lats else 0.0,
            "latency_min_ms": round(min(lats), 1) if lats else 0.0,
            "latency_max_ms": round(max(lats), 1) if lats else 0.0,
        }

    # Passed in-domain latency
    passed_in = [d for d in in_domain if d["pre_guard_passed"]]
    passed_lats = [d["latency_ms"] for d in passed_in]

    # Failed query IDs across dimensions
    pre_guard_misses = [d["query_id"] for d in in_domain if not d["pre_guard_passed"]]
    citation_misses = [d["query_id"] for d in in_domain if not d["citation_strict_hit"]]
    recall5_misses = [d["query_id"] for d in in_domain if d["gold_rank"] is None or d["gold_rank"] > 5]
    soft_leaks = [d["query_id"] for d in soft_ctrl if d["pre_guard_passed"]]
    hard_leaks = [d["query_id"] for d in hard_neg if d["pre_guard_passed"]]
    lang_mismatches = []
    inline_leaks = []
    llm_abstentions_in = []
    for d in passed_in:
        ans = d.get("answer", "")
        has_dev = bool(re.search(r"[\u0900-\u097F]", ans))
        has_lat = bool(re.search(r"[a-zA-Z]", ans))
        ok_lang = has_dev if d["language"] == "nepali" else (has_lat and not has_dev)
        if not ok_lang:
            lang_mismatches.append(d["query_id"])
        if re.search(r"(?:दफा|section|sec\.)\s*[0-9०-९]+", ans, re.IGNORECASE):
            inline_leaks.append(d["query_id"])
        if is_abstention(d) == "llm_abstain":
            llm_abstentions_in.append(d["query_id"])

    # Domain & Language breakdown including Recall@1/3/5 + Strict Cit + MRR + Abstention
    domain_bd = {}
    for dom in ["criminal", "family", "land"]:
        rows = [d for d in in_domain if d["domain_true"] == dom]
        domain_bd[dom] = {
            "total": len(rows),
            "routing_acc_pct": round(sum(1 for r in rows if dom in str(r["domain_pred"]).lower()) / len(rows) * 100, 1),
            "recall_at_1_pct": round(sum(1 for r in rows if r["gold_rank"] is not None and r["gold_rank"] <= 1) / len(rows) * 100, 1),
            "recall_at_3_pct": round(sum(1 for r in rows if r["gold_rank"] is not None and r["gold_rank"] <= 3) / len(rows) * 100, 1),
            "recall_at_5_pct": round(sum(1 for r in rows if r["gold_rank"] is not None and r["gold_rank"] <= 5) / len(rows) * 100, 1),
            "mrr": round(statistics.mean((1.0 / r["gold_rank"]) if r["gold_rank"] else 0.0 for r in rows), 4),
            "strict_cit_pct": round(sum(1 for r in rows if r["citation_strict_hit"]) / len(rows) * 100, 1),
            "rates": slice_rates(rows),
        }

    lang_bd = {}
    for lng in ["nepali", "english"]:
        rows = [d for d in in_domain if d["language"] == lng]
        lang_bd[lng] = {
            "total": len(rows),
            "recall_at_1_pct": round(sum(1 for r in rows if r["gold_rank"] is not None and r["gold_rank"] <= 1) / len(rows) * 100, 1),
            "recall_at_3_pct": round(sum(1 for r in rows if r["gold_rank"] is not None and r["gold_rank"] <= 3) / len(rows) * 100, 1),
            "recall_at_5_pct": round(sum(1 for r in rows if r["gold_rank"] is not None and r["gold_rank"] <= 5) / len(rows) * 100, 1),
            "mrr": round(statistics.mean((1.0 / r["gold_rank"]) if r["gold_rank"] else 0.0 for r in rows), 4),
            "strict_cit_pct": round(sum(1 for r in rows if r["citation_strict_hit"]) / len(rows) * 100, 1),
            "rates": slice_rates(rows),
        }

    # Exact model breakdown
    model_counts = {}
    mixed_or_fallback = []
    for t in traces:
        if t.get("provider_used") == "none":
            continue
        key = f"{t.get('provider_used')}:{t.get('exact_model_id')}"
        model_counts[key] = model_counts.get(key, 0) + 1
        if len(t.get("attempts", [])) > 1 or (
            summary["provider_requested"] == "gemini" and t.get("exact_model_id") != "gemini-3.5-flash-lite"
        ) or (
            summary["provider_requested"] == "ollama" and t.get("provider_used") != "ollama"
        ):
            mixed_or_fallback.append({
                "query_id": t.get("query_id"),
                "requested": t.get("requested_model_id"),
                "returned": t.get("exact_model_id"),
                "provider_used": t.get("provider_used"),
            })

    return {
        "prefix": prefix,
        "summary_metrics": summary["metrics"],
        "all_58_rates": slice_rates(details),
        "in_domain_36_rates": slice_rates(in_domain),
        "soft_ctrl_10_rates": slice_rates(soft_ctrl),
        "hard_neg_12_rates": slice_rates(hard_neg),
        "passed_in_domain_latency": {
            "mean_ms": round(statistics.mean(passed_lats), 1),
            "median_ms": round(statistics.median(passed_lats), 1),
            "p95_ms": round(p95(passed_lats), 1),
            "min_ms": round(min(passed_lats), 1),
            "max_ms": round(max(passed_lats), 1),
        },
        "domain_breakdown": domain_bd,
        "language_breakdown": lang_bd,
        "failed_ids": {
            "pre_guard_misses_in_domain": pre_guard_misses,
            "citation_strict_misses_in_domain": citation_misses,
            "recall_at_5_misses_in_domain": recall5_misses,
            "soft_control_leaks": soft_leaks,
            "hard_negative_leaks": hard_leaks,
            "output_language_mismatches": lang_mismatches,
            "inline_section_leaks": inline_leaks,
            "llm_abstentions_in_domain": llm_abstentions_in,
            "post_guard_warnings": [d["query_id"] for d in passed_in if d["post_guard_warning"]],
        },
        "model_counts": model_counts,
        "mixed_or_fallback_events": mixed_or_fallback,
    }


def main():
    stability = check_stability(BASE / "dev_extractive_details.json", BASE / "dev_extractive_run2_details.json")
    report = {
        "stability": stability,
        "runs": {
            "extractive": analyze_run("dev_extractive"),
            "qwen": analyze_run("dev_qwen"),
            "gemini": analyze_run("dev_gemini"),
        },
    }
    out_path = BASE / "computed_baseline_metrics.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Stability exact match:", stability["exact_match_fields"], "| mismatches:", stability["mismatch_count"])
    for k, v in report["runs"].items():
        print(
            k,
            "| models:", v["model_counts"],
            "| in_domain answered:", v["in_domain_36_rates"]["answered_count"],
            "| llm_abstain:", v["in_domain_36_rates"]["llm_abstain_count"],
            "| pre_reject:", v["in_domain_36_rates"]["pre_guard_reject_count"],
            "| p95_ms(in):", v["passed_in_domain_latency"]["p95_ms"],
        )


if __name__ == "__main__":
    main()
