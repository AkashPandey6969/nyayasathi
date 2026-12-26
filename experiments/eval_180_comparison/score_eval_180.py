"""Score all 720 answers in results_180.jsonl using E5 embeddings + auto flags.

Loads intfloat/multilingual-e5-large ONCE (after Ollama is unloaded).
Outputs:
  - scored_results_180.jsonl
  - metrics_summary_180.json
  - blind_audit_30_from_180.csv
  - blind_audit_key_30_from_180.json
"""

from __future__ import annotations

import csv
import json
import random
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.rag_service import POST_LLM_GUARD_THRESHOLD, get_cached_embeddings
from run_evaluation import check_output_language_match

DIR = Path(__file__).resolve().parent
FROZEN_JSONL = DIR / "frozen_retrieval_180.jsonl"
RETR_SUMMARY = DIR / "retrieval_summary_180.json"
RESULTS_JSONL = DIR / "results_180.jsonl"
LOADS_JSONL = DIR / "load_times_180.jsonl"

SCORED_JSONL = DIR / "scored_results_180.jsonl"
SUMMARY_JSON = DIR / "metrics_summary_180.json"
BLIND_CSV = DIR / "blind_audit_30_from_180.csv"
BLIND_KEY = DIR / "blind_audit_key_30_from_180.json"

DEV_TO_ASCII = str.maketrans("०१२३४५६७८९", "0123456789")

ABSTENTION_PATTERNS = [
    r"cannot find the answer",
    r"can'?t find the answer",
    r"not (?:found|mentioned|stated|contained|specified|provided) in the (?:provided )?(?:legal )?(?:text|context)",
    r"does not contain (?:the |any )?(?:answer|information)",
    r"provided (?:legal )?(?:text|context) does not",
    r"फेला परेन",
    r"उल्लेख (?:गरिएको )?छैन",
    r"समावेश (?:गरिएको )?छैन",
    r"प्रदान गरिएको.*छैन",
    r"कुनै जानकारी (?:उपलब्ध )?छैन",
]

SECTION_LEAK_RE = re.compile(
    r"(?:दफा|उपदफा|परिच्छेद|section|sec\.?|chapter)\s*[0-9०-९]+|(?:ऐन|संहिता)\s*,?\s*[२०१०-९]{4}",
    re.IGNORECASE,
)


def extract_numbers_normalized(text: str) -> set[str]:
    """Extract numeric literals normalized to ASCII digits (ignoring comma separators)."""
    if not text:
        return set()
    t = text.translate(DEV_TO_ASCII)
    # Strip commas inside numbers like 50,000 -> 50000
    t = re.sub(r"(?<=\d),(?=\d)", "", t)
    return set(re.findall(r"\d+(?:\.\d+)?", t))


def extract_substantive_answer_numbers(answer: str) -> set[str]:
    """Ignore lone single-digit list markers like '1.' at start of line, keep real values."""
    if not answer:
        return set()
    t = answer.translate(DEV_TO_ASCII)
    # Remove markdown/list numbering at line starts (e.g. "1. ", "2) ")
    t = re.sub(r"(?m)^\s*(?:[-*]\s+)?\d{1,2}[\.\)]\s+", "", t)
    t = re.sub(r"(?<=\d),(?=\d)", "", t)
    nums = set(re.findall(r"\d+(?:\.\d+)?", t))
    return nums


def has_repetition_loop(text: str, n: int = 6, threshold: int = 4) -> bool:
    words = re.findall(r"\S+", (text or "").lower())
    if len(words) < n * threshold:
        return False
    counts = Counter(tuple(words[i : i + n]) for i in range(len(words) - n + 1))
    return any(c >= threshold for c in counts.values())


def is_abstention(text: str) -> bool:
    if not text:
        return False
    return any(re.search(pat, text, re.IGNORECASE) for pat in ABSTENTION_PATTERNS)


def batch_cosine(vecs_a: np.ndarray, vecs_b: np.ndarray) -> np.ndarray:
    na = np.linalg.norm(vecs_a, axis=1, keepdims=True)
    nb = np.linalg.norm(vecs_b, axis=1, keepdims=True)
    na = np.where(na == 0, 1.0, na)
    nb = np.where(nb == 0, 1.0, nb)
    return np.sum((vecs_a / na) * (vecs_b / nb), axis=1)


def percentile(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = (len(s) - 1) * (p / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return round(s[lo] + (s[hi] - s[lo]) * frac, 2)


def main() -> None:
    frozen_rows = [
        json.loads(l) for l in FROZEN_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    frozen_by_id = {r["query_id"]: r for r in frozen_rows}

    raw_results = [
        json.loads(l) for l in RESULTS_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    # Deduplicate by (model_tag, query_id), keeping latest valid entry
    dedup: dict[tuple[str, str], dict] = {}
    for row in raw_results:
        key = (row["model_tag"], row["query_id"])
        if key not in dedup or (dedup[key].get("error") is not None and row.get("error") is None):
            dedup[key] = row
        elif row.get("error") is None:
            dedup[key] = row
    results = list(dedup.values())

    loads = [
        json.loads(l) for l in LOADS_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    load_by_model: dict[str, dict] = {}
    for lrow in loads:
        load_by_model[lrow["model_tag"]] = lrow

    print(f"Scoring {len(results)} unique (model, query) rows...", flush=True)

    # Batch-embed unique gold answers & contexts once, then all non-empty model answers
    embeddings = get_cached_embeddings()
    qids = [r["query_id"] for r in frozen_rows]
    gold_texts = [frozen_by_id[q]["gold_answer"] for q in qids]
    ctx_texts = [frozen_by_id[q]["retrieved_context"] for q in qids]

    print("Embedding 180 gold answers and 180 contexts...", flush=True)
    gold_vecs = np.array(embeddings.embed_documents(gold_texts), dtype=np.float32)
    ctx_vecs = np.array(embeddings.embed_documents(ctx_texts), dtype=np.float32)
    qid_to_idx = {q: i for i, q in enumerate(qids)}

    ans_indices = [i for i, r in enumerate(results) if (r.get("answer") or "").strip()]
    ans_texts = [(results[i].get("answer") or "").strip() for i in ans_indices]
    print(f"Embedding {len(ans_texts)} generated answers in batches...", flush=True)
    ans_vecs_list = []
    bs = 64
    for start in range(0, len(ans_texts), bs):
        batch = ans_texts[start : start + bs]
        ans_vecs_list.extend(embeddings.embed_documents(batch))
        if (start + bs) % 256 == 0 or start + bs >= len(ans_texts):
            print(f"  embedded {min(start + bs, len(ans_texts))}/{len(ans_texts)}", flush=True)
    ans_vecs = np.array(ans_vecs_list, dtype=np.float32)

    gold_sim_map: dict[int, float] = {}
    ctx_sim_map: dict[int, float] = {}
    if len(ans_indices) > 0:
        g_aligned = np.stack([gold_vecs[qid_to_idx[results[i]["query_id"]]] for i in ans_indices])
        c_aligned = np.stack([ctx_vecs[qid_to_idx[results[i]["query_id"]]] for i in ans_indices])
        gsims = batch_cosine(ans_vecs, g_aligned)
        csims = batch_cosine(ans_vecs, c_aligned)
        for pos, res_idx in enumerate(ans_indices):
            gold_sim_map[res_idx] = float(gsims[pos])
            ctx_sim_map[res_idx] = float(csims[pos])

    scored_rows = []
    for i, r in enumerate(results):
        fr = frozen_by_id[r["query_id"]]
        ans = (r.get("answer") or "").strip()
        ctx = fr["retrieved_context"]
        err = r.get("error") is not None
        empty = not bool(ans)
        truncated = r.get("done_reason") == "length"
        thinking_leak = bool((r.get("thinking") or "").strip()) or ("<think" in ans.lower())
        lang_match = check_output_language_match(ans, r["language"]) if ans else False
        sec_leak = bool(SECTION_LEAK_RE.search(ans)) if ans else False
        abstain = is_abstention(ans)
        rep_loop = has_repetition_loop(ans)

        ans_nums = extract_substantive_answer_numbers(ans)
        ctx_nums = extract_numbers_normalized(ctx)
        ungrounded_nums = sorted(ans_nums - ctx_nums)
        has_ungrounded_num = len(ungrounded_nums) > 0

        sim_gold = round(gold_sim_map.get(i, 0.0), 4)
        sim_ctx = round(ctx_sim_map.get(i, 0.0), 4)
        post_guard_warn = bool(sim_ctx < POST_LLM_GUARD_THRESHOLD) if ans else True

        eval_ms = r.get("eval_duration_ms") or 0.0
        eval_cnt = r.get("eval_count") or 0
        tok_per_s = round(eval_cnt / (eval_ms / 1000.0), 2) if eval_ms > 0 and eval_cnt > 0 else None

        scored_rows.append(
            {
                **r,
                "gold_act": fr["gold_act"],
                "gold_section": fr["gold_section"],
                "gold_rank": fr["gold_rank"],
                "relevance_score": fr["relevance_score"],
                "semantic_similarity": sim_gold,
                "post_similarity": sim_ctx,
                "post_guard_warning": post_guard_warn,
                "tok_per_s": tok_per_s,
                "is_error": err,
                "is_empty": empty,
                "is_truncated": truncated,
                "has_thinking_leak": thinking_leak,
                "lang_match": lang_match,
                "has_inline_section_leak": sec_leak,
                "is_abstention": abstain,
                "has_repetition_loop": rep_loop,
                "ungrounded_numbers": ungrounded_nums,
                "has_ungrounded_number": has_ungrounded_num,
            }
        )

    with SCORED_JSONL.open("w", encoding="utf-8", newline="\n") as f:
        for sr in scored_rows:
            f.write(json.dumps(sr, ensure_ascii=False) + "\n")

    def summarize(sub: list[dict]) -> dict[str, Any]:
        n = len(sub)
        if n == 0:
            return {"n": 0}
        lats = [r["wall_ms"] / 1000.0 for r in sub if r.get("wall_ms") is not None]
        tps = [r["tok_per_s"] for r in sub if r.get("tok_per_s") is not None]
        sims_g = [r["semantic_similarity"] for r in sub if not r["is_empty"]]
        sims_c = [r["post_similarity"] for r in sub if not r["is_empty"]]
        ptoks = [r["prompt_eval_count"] for r in sub if r.get("prompt_eval_count") is not None]
        otoks = [r["eval_count"] for r in sub if r.get("eval_count") is not None]
        return {
            "n": n,
            "mean_semantic_sim": round(sum(sims_g) / len(sims_g), 4) if sims_g else 0.0,
            "median_semantic_sim": round(percentile(sims_g, 50) or 0.0, 4) if sims_g else 0.0,
            "mean_post_sim": round(sum(sims_c) / len(sims_c), 4) if sims_c else 0.0,
            "post_guard_warn_rate": round(sum(r["post_guard_warning"] for r in sub) / n, 4),
            "lang_match_rate": round(sum(r["lang_match"] for r in sub) / n, 4),
            "inline_section_leak_rate": round(sum(r["has_inline_section_leak"] for r in sub) / n, 4),
            "ungrounded_num_flag_rate": round(sum(r["has_ungrounded_number"] for r in sub) / n, 4),
            "abstention_rate": round(sum(r["is_abstention"] for r in sub) / n, 4),
            "truncation_rate": round(sum(r["is_truncated"] for r in sub) / n, 4),
            "repetition_loop_rate": round(sum(r["has_repetition_loop"] for r in sub) / n, 4),
            "thinking_leak_rate": round(sum(r["has_thinking_leak"] for r in sub) / n, 4),
            "empty_rate": round(sum(r["is_empty"] for r in sub) / n, 4),
            "error_rate": round(sum(r["is_error"] for r in sub) / n, 4),
            "mean_wall_s": round(sum(lats) / len(lats), 2) if lats else None,
            "median_wall_s": percentile(lats, 50),
            "p90_wall_s": percentile(lats, 90),
            "p95_wall_s": percentile(lats, 95),
            "min_wall_s": round(min(lats), 2) if lats else None,
            "max_wall_s": round(max(lats), 2) if lats else None,
            "mean_tok_per_s": round(sum(tps) / len(tps), 2) if tps else None,
            "mean_prompt_tok": round(sum(ptoks) / len(ptoks), 1) if ptoks else None,
            "max_prompt_tok": max(ptoks) if ptoks else None,
            "mean_out_tok": round(sum(otoks) / len(otoks), 1) if otoks else None,
            "max_out_tok": max(otoks) if otoks else None,
            "counts": {
                "errors": sum(r["is_error"] for r in sub),
                "empty": sum(r["is_empty"] for r in sub),
                "truncated": sum(r["is_truncated"] for r in sub),
                "thinking_leak": sum(r["has_thinking_leak"] for r in sub),
                "lang_mismatch": sum(not r["lang_match"] for r in sub),
                "inline_section_leak": sum(r["has_inline_section_leak"] for r in sub),
                "ungrounded_num": sum(r["has_ungrounded_number"] for r in sub),
                "abstention": sum(r["is_abstention"] for r in sub),
                "repetition_loop": sum(r["has_repetition_loop"] for r in sub),
                "post_guard_warn": sum(r["post_guard_warning"] for r in sub),
            },
        }

    models_order = [
        m for m in ["qwen2.5:3b", "gemma4:e4b-it-qat", "qwen3.5:4b", "qwen3.5:9b"]
        if any(r["model_tag"] == m for r in scored_rows)
    ]

    summary_out: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "post_llm_guard_threshold": POST_LLM_GUARD_THRESHOLD,
        "models_order": models_order,
        "models": {},
    }

    for m in models_order:
        mr = [r for r in scored_rows if r["model_tag"] == m]
        # Warm latency excludes query #1 prefill spike (first row by timestamp)
        mr_sorted_ts = sorted(mr, key=lambda x: x["timestamp_utc"])
        warm_rows = mr_sorted_ts[1:] if len(mr_sorted_ts) > 1 else mr_sorted_ts
        warm_lats = [r["wall_ms"] / 1000.0 for r in warm_rows if r.get("wall_ms") is not None]
        linfo = load_by_model.get(m, {})
        ps = linfo.get("ps") or {}
        if not ps and mr:
            ps = mr[-1].get("gpu_cpu_split") or {}

        summary_out["models"][m] = {
            "digest": linfo.get("model_digest") or (mr[0].get("model_digest") if mr else None),
            "settings": mr[0].get("settings") if mr else None,
            "cold_load_s": round((linfo.get("load_wall_ms") or 0) / 1000.0, 2),
            "first_query_wall_s": round((mr_sorted_ts[0].get("wall_ms") or 0) / 1000.0, 2) if mr_sorted_ts else None,
            "warm_mean_wall_s": round(sum(warm_lats) / len(warm_lats), 2) if warm_lats else None,
            "warm_median_wall_s": percentile(warm_lats, 50),
            "size_gib": round((ps.get("size_bytes") or 0) / 1024**3, 2),
            "vram_gib": round((ps.get("size_vram_bytes") or 0) / 1024**3, 2),
            "cpu_offload_gib": round((ps.get("cpu_offload_bytes") or 0) / 1024**3, 2),
            "vram_pct": ps.get("vram_pct"),
            "context_length": ps.get("context_length"),
            "all_180": summarize(mr),
            "guard1_passed": summarize([r for r in mr if r["pre_guard_passed"]]),
            "citation_hit_raw": summarize([r for r in mr if r["citation_strict_hit_raw"]]),
            "citation_miss_raw": summarize([r for r in mr if not r["citation_strict_hit_raw"]]),
            "by_domain": {
                d: summarize([r for r in mr if r["domain_true"] == d])
                for d in ["criminal", "family", "land"]
            },
            "by_language": {
                l: summarize([r for r in mr if r["language"] == l])
                for l in ["english", "nepali"]
            },
            "by_query_style": {
                s: summarize([r for r in mr if r["query_style"] == s])
                for s in ["standard", "plain_language"]
            },
            "by_domain_language": {
                f"{d}_{l}": summarize([r for r in mr if r["domain_true"] == d and r["language"] == l])
                for d in ["criminal", "family", "land"]
                for l in ["english", "nepali"]
            },
        }

    SUMMARY_JSON.write_text(json.dumps(summary_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Build stratified 30-query blind human-review sheet (10/domain, 5 EN + 5 NE each)
    rng = random.Random(20261219)
    sample_qids = []
    for d in ["criminal", "family", "land"]:
        for l in ["english", "nepali"]:
            cands = sorted(
                r["query_id"] for r in frozen_rows if r["domain_true"] == d and r["language"] == l
            )
            sample_qids.extend(rng.sample(cands, min(5, len(cands))))

    by_mq = {(r["model_tag"], r["query_id"]): r for r in scored_rows}
    labels = ["A", "B", "C", "D"][: len(models_order)]
    key_map = {}

    with BLIND_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        header = ["audit_idx", "query_id", "domain", "language", "query_style", "citation_hit_raw", "question", "retrieved_context"]
        for lb in labels:
            header += [f"answer_{lb}", f"verdict_{lb}", f"legal_inversion_{lb}", f"wrong_number_{lb}", f"abstained_{lb}", f"notes_{lb}"]
        writer.writerow(header)

        for idx, qid in enumerate(sample_qids, 1):
            fr = frozen_by_id[qid]
            perm = list(models_order)
            rng.shuffle(perm)
            key_map[qid] = {lb: m for lb, m in zip(labels, perm)}
            row = [
                idx, qid, fr["domain_true"], fr["language"], fr["query_style"],
                fr["citation_strict_hit_raw"], fr["query"], fr["retrieved_context"]
            ]
            for lb, m in zip(labels, perm):
                ans = (by_mq.get((m, qid), {}).get("answer") or "").strip()
                row += [ans, "", "", "", "", ""]
            writer.writerow(row)

    BLIND_KEY.write_text(json.dumps(key_map, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"Saved {SCORED_JSONL}, {SUMMARY_JSON}, {BLIND_CSV}, {BLIND_KEY}")
    for m in models_order:
        ov = summary_out["models"][m]["all_180"]
        print(
            f"  {m:18s} | sim={ov['mean_semantic_sim']:.4f} | post={ov['mean_post_sim']:.4f} "
            f"| lang={ov['lang_match_rate']*100:.1f}% | secLeak={ov['inline_section_leak_rate']*100:.1f}% "
            f"| ungrNum={ov['ungrounded_num_flag_rate']*100:.1f}% | abstain={ov['abstention_rate']*100:.1f}% "
            f"| med={ov['median_wall_s']}s | p95={ov['p95_wall_s']}s"
        )


if __name__ == "__main__":
    main()
