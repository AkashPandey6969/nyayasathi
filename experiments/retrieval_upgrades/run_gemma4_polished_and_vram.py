"""Run gemma4:e4b-it-qat with polished bilingual prompt (V2) on:
  1. orig_ctx_180 (same contexts as REPORT_180.md -> isolates pure prompt effect)
  2. winning_ctx_180 (upgraded retrieval contexts -> measures full pipeline gain)

Also scores all outputs with E5 embeddings + auto flags, AND runs a real
co-resident VRAM test loading BOTH intfloat/multilingual-e5-large (CUDA) AND
gemma4:e4b-it-qat simultaneously in Ollama!
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import requests
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.rag_service import POST_LLM_GUARD_THRESHOLD, get_cached_embeddings
from run_evaluation import check_output_language_match

DIR = Path(__file__).resolve().parent
ORIG_FROZEN = ROOT / "experiments" / "eval_180_comparison" / "frozen_retrieval_180.jsonl"
WIN_FROZEN = DIR / "winning_frozen_180.jsonl"
OLD_GEMMA_SCORED = ROOT / "experiments" / "eval_180_comparison" / "scored_results_180.jsonl"

OUT_ORIG_RESULTS = DIR / "gemma4_v2_on_orig_ctx.jsonl"
OUT_WIN_RESULTS = DIR / "gemma4_v2_on_winning_ctx.jsonl"
OUT_SUMMARY = DIR / "gemma4_v2_summary.json"
OUT_VRAM = DIR / "coresident_vram_test.json"

OLLAMA_BASE = "http://127.0.0.1:11434"
MODEL = "gemma4:e4b-it-qat"

PROMPT_TEMPLATE_V2 = """You are an expert Nepalese legal assistant. Answer the user's question using ONLY the provided extracted legal text.

CRITICAL INSTRUCTIONS:
1. Use ONLY the provided context. Do NOT invent, assume, or add outside laws.
2. Include key conditions, exceptions, provisos, punishments, fines, fees, and timeframes that are explicitly stated in the context—do not over-summarize or omit important legal details.
3. DO NOT mention Act names, Chapter numbers, or Section (दफा) numbers in your response. Citations are displayed separately by our system.
4. Answer strictly in the user's language: English if the question is in English, Nepali (Devanagari) if the question is in Nepali.
5. If the provided context does not contain the answer, respond with ONLY:
   - English question: "I cannot find the answer in the provided legal text."
   - Nepali question: "प्रदान गरिएको कानुनी पाठमा उत्तर फेला परेन।"

Context:
{context}

Question:
{question}

Answer:"""

DEV_TO_ASCII = str.maketrans("०१२३४५६७८९", "0123456789")
ABSTENTION_PATTERNS = [
    r"cannot find the answer",
    r"not (?:found|mentioned|stated|contained|specified|provided) in the (?:provided )?(?:legal )?(?:text|context)",
    r"does not contain (?:the |any )?(?:answer|information)",
    r"फेला परेन",
    r"उल्लेख (?:गरिएको )?छैन",
    r"समावेश (?:गरिएको )?छैन",
    r"जानकारी (?:उपलब्ध )?छैन",
]
SECTION_LEAK_RE = re.compile(
    r"(?:दफा|उपदफा|परिच्छेद|section|sec\.?|chapter)\s*[0-9०-९]+|(?:ऐन|संहिता)\s*,?\s*[२०१०-९]{4}",
    re.IGNORECASE,
)


def extract_nums(text: str, strip_list: bool = False) -> set[str]:
    t = (text or "").translate(DEV_TO_ASCII)
    if strip_list:
        t = re.sub(r"(?m)^\s*(?:[-*]\s+)?\d{1,2}[\.\)]\s+", "", t)
    t = re.sub(r"(?<=\d),(?=\d)", "", t)
    return set(re.findall(r"\d+(?:\.\d+)?", t))


def is_abstain(ans: str) -> bool:
    return any(re.search(p, ans or "", re.I) for p in ABSTENTION_PATTERNS)


def has_rep(text: str, n: int = 6, thresh: int = 4) -> bool:
    w = re.findall(r"\S+", (text or "").lower())
    if len(w) < n * thresh:
        return False
    c = Counter(tuple(w[i : i + n]) for i in range(len(w) - n + 1))
    return any(v >= thresh for v in c.values())


def unload_all() -> None:
    try:
        r = requests.get(f"{OLLAMA_BASE}/api/ps", timeout=15)
        for m in r.json().get("models", []):
            requests.post(
                f"{OLLAMA_BASE}/api/generate",
                json={"model": m.get("name") or m.get("model"), "keep_alive": 0, "stream": False},
                timeout=30,
            )
    except Exception:
        pass
    time.sleep(2)


def nvidia_smi_mem() -> dict:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total,memory.used,memory.free", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        tot, used, free = [int(x.strip()) for x in out.split(",")]
        return {"total_mib": tot, "used_mib": used, "free_mib": free}
    except Exception as e:
        return {"error": str(e)}


def ollama_ps() -> list[dict]:
    try:
        return requests.get(f"{OLLAMA_BASE}/api/ps", timeout=15).json().get("models", [])
    except Exception:
        return []


def run_batch(label: str, frozen_path: Path, out_path: Path, num_ctx: int = 6144) -> list[dict]:
    items = [json.loads(l) for l in frozen_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    done: set[str] = set()
    rows: list[dict] = []
    if out_path.exists():
        for l in out_path.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            if r.get("error") is None:
                done.add(r["query_id"])
                rows.append(r)

    pending = [it for it in items if it["query_id"] not in done]
    print(f"\n=== [{label}] pending={len(pending)}/{len(items)} (num_ctx={num_ctx}) ===", flush=True)
    if pending:
        with out_path.open("a", encoding="utf-8", newline="\n") as f:
            t_start = time.perf_counter()
            for idx, it in enumerate(pending, 1):
                prompt = PROMPT_TEMPLATE_V2.format(context=it["retrieved_context"], question=it["query"])
                t0 = time.perf_counter()
                try:
                    res = requests.post(
                        f"{OLLAMA_BASE}/api/generate",
                        json={
                            "model": MODEL,
                            "prompt": prompt,
                            "think": False,
                            "stream": False,
                            "keep_alive": "15m",
                            "options": {"temperature": 0.1, "seed": 42, "num_ctx": num_ctx, "num_predict": 512},
                        },
                        timeout=180,
                    )
                    res.raise_for_status()
                    d = res.json()
                    row = {
                        "query_id": it["query_id"],
                        "domain_true": it["domain_true"],
                        "language": it["language"],
                        "query_style": it["query_style"],
                        "pre_guard_passed": it["pre_guard_passed"],
                        "citation_strict_hit_raw": it["citation_strict_hit_raw"],
                        "gold_answer": it["gold_answer"],
                        "retrieved_context": it["retrieved_context"],
                        "answer": (d.get("response") or "").strip(),
                        "thinking": d.get("thinking") or "",
                        "done_reason": d.get("done_reason"),
                        "prompt_eval_count": d.get("prompt_eval_count"),
                        "eval_count": d.get("eval_count"),
                        "wall_ms": round((time.perf_counter() - t0) * 1000, 1),
                        "error": None,
                    }
                except Exception as exc:
                    row = {
                        "query_id": it["query_id"],
                        "domain_true": it["domain_true"],
                        "language": it["language"],
                        "query_style": it["query_style"],
                        "pre_guard_passed": it["pre_guard_passed"],
                        "citation_strict_hit_raw": it["citation_strict_hit_raw"],
                        "gold_answer": it["gold_answer"],
                        "retrieved_context": it["retrieved_context"],
                        "answer": "",
                        "thinking": "",
                        "done_reason": None,
                        "prompt_eval_count": None,
                        "eval_count": None,
                        "wall_ms": round((time.perf_counter() - t0) * 1000, 1),
                        "error": str(exc),
                    }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                rows.append(row)
                if idx == 1 or idx % 30 == 0 or idx == len(pending):
                    em = (time.perf_counter() - t_start) / 60
                    print(f"  [{label}] {idx:3d}/{len(pending)} wall={row['wall_ms']:.0f}ms elapsed={em:.1f}m err={row['error']}", flush=True)
    return rows


def batch_cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    na = np.where(np.linalg.norm(a, axis=1, keepdims=True) == 0, 1.0, np.linalg.norm(a, axis=1, keepdims=True))
    nb = np.where(np.linalg.norm(b, axis=1, keepdims=True) == 0, 1.0, np.linalg.norm(b, axis=1, keepdims=True))
    return np.sum((a / na) * (b / nb), axis=1)


def score_rows(rows: list[dict], embeddings) -> dict:
    # Embed in batches
    ans_texts = [r["answer"] for r in rows]
    gold_texts = [r["gold_answer"] for r in rows]
    ctx_texts = [r["retrieved_context"] for r in rows]
    def emb(texts):
        out = []
        for s in range(0, len(texts), 64):
            out.extend(embeddings.embed_documents(texts[s : s + 64]))
        return np.array(out, dtype=np.float32)

    av, gv, cv = emb(ans_texts), emb(gold_texts), emb(ctx_texts)
    gs = batch_cos(av, gv)
    cs = batch_cos(av, cv)

    enriched = []
    for i, r in enumerate(rows):
        ans = r["answer"]
        ctx = r["retrieved_context"]
        ungr = sorted(extract_nums(ans, strip_list=True) - extract_nums(ctx, strip_list=False))
        enriched.append({
            **r,
            "semantic_similarity": float(gs[i]) if ans else 0.0,
            "post_similarity": float(cs[i]) if ans else 0.0,
            "post_guard_warning": (float(cs[i]) < POST_LLM_GUARD_THRESHOLD) if ans else True,
            "lang_match": check_output_language_match(ans, r["language"]) if ans else False,
            "inline_sec_leak": bool(SECTION_LEAK_RE.search(ans)) if ans else False,
            "ungrounded_num": bool(ungr),
            "abstention": is_abstain(ans),
            "truncated": r.get("done_reason") == "length",
            "rep_loop": has_rep(ans),
            "empty": not bool(ans),
            "is_err": r.get("error") is not None,
        })

    def summ(sub: list[dict]) -> dict:
        n = len(sub)
        if not n:
            return {"n": 0}
        lats = sorted(x["wall_ms"] / 1000.0 for x in sub)
        otoks = [x["eval_count"] for x in sub if x.get("eval_count") is not None]
        return {
            "n": n,
            "mean_semantic_sim": round(float(np.mean([x["semantic_similarity"] for x in sub])), 4),
            "mean_post_sim": round(float(np.mean([x["post_similarity"] for x in sub])), 4),
            "lang_match_rate": round(sum(x["lang_match"] for x in sub) / n, 4),
            "inline_sec_leak_rate": round(sum(x["inline_sec_leak"] for x in sub) / n, 4),
            "ungrounded_num_rate": round(sum(x["ungrounded_num"] for x in sub) / n, 4),
            "abstention_rate": round(sum(x["abstention"] for x in sub) / n, 4),
            "truncation_rate": round(sum(x["truncated"] for x in sub) / n, 4),
            "rep_loop_count": sum(x["rep_loop"] for x in sub),
            "empty_count": sum(x["empty"] for x in sub),
            "error_count": sum(x["is_err"] for x in sub),
            "lang_mismatch_count": sum(not x["lang_match"] for x in sub),
            "sec_leak_count": sum(x["inline_sec_leak"] for x in sub),
            "ungr_num_count": sum(x["ungrounded_num"] for x in sub),
            "abstain_count": sum(x["abstention"] for x in sub),
            "mean_out_tok": round(float(np.mean(otoks)), 1) if otoks else None,
            "median_wall_s": round(lats[n // 2], 2),
            "p95_wall_s": round(lats[min(int(0.95 * n), n - 1)], 2),
        }

    return {
        "overall": summ(enriched),
        "english": summ([x for x in enriched if x["language"] == "english"]),
        "nepali": summ([x for x in enriched if x["language"] == "nepali"]),
        "hits": summ([x for x in enriched if x["citation_strict_hit_raw"]]),
        "misses": summ([x for x in enriched if not x["citation_strict_hit_raw"]]),
        "by_domain": {d: summ([x for x in enriched if x["domain_true"] == d]) for d in ["criminal", "family", "land"]},
    }


def main() -> None:
    unload_all()
    rows_orig = run_batch("gemma4_v2_on_orig_ctx", ORIG_FROZEN, OUT_ORIG_RESULTS)
    rows_win = run_batch("gemma4_v2_on_winning_ctx", WIN_FROZEN, OUT_WIN_RESULTS)
    unload_all()

    # Real co-resident VRAM test: load E5 on CUDA + gemma4 simultaneously!
    print("\n=== CO-RESIDENT VRAM TEST (E5 + gemma4:e4b-it-qat) ===", flush=True)
    vram_log = {"idle_before": nvidia_smi_mem(), "tests": []}
    embeddings = get_cached_embeddings()
    # Warm E5 once
    _ = embeddings.embed_query("test nepali legal retrieval")
    vram_log["after_e5_loaded"] = nvidia_smi_mem()
    print("  After E5 loaded:", vram_log["after_e5_loaded"], flush=True)

    for ctx_sz in [4096, 6144]:
        unload_all()
        time.sleep(1)
        t0 = time.perf_counter()
        try:
            r = requests.post(
                f"{OLLAMA_BASE}/api/generate",
                json={
                    "model": MODEL,
                    "prompt": "नेपालको कानुन अनुसार चोरीको सजाय के हो?",
                    "think": False,
                    "stream": False,
                    "keep_alive": "5m",
                    "options": {"num_ctx": ctx_sz, "num_predict": 64, "temperature": 0.1},
                },
                timeout=120,
            )
            r.raise_for_status()
            ms = round((time.perf_counter() - t0) * 1000, 1)
            ps = ollama_ps()
            ps0 = ps[0] if ps else {}
            size_b = ps0.get("size") or 0
            vram_b = ps0.get("size_vram") or 0
            mem = nvidia_smi_mem()
            entry = {
                "num_ctx": ctx_sz,
                "ok": True,
                "wall_ms": ms,
                "ollama_size_gib": round(size_b / 1024**3, 2),
                "ollama_vram_gib": round(vram_b / 1024**3, 2),
                "ollama_cpu_gib": round(max(0, size_b - vram_b) / 1024**3, 2),
                "ollama_vram_pct": round(100 * vram_b / size_b, 1) if size_b else None,
                "nvidia_smi": mem,
                "answer_preview": (r.json().get("response") or "")[:120],
            }
        except Exception as exc:
            entry = {"num_ctx": ctx_sz, "ok": False, "error": str(exc), "nvidia_smi": nvidia_smi_mem()}
        vram_log["tests"].append(entry)
        print("  Co-resident:", entry, flush=True)

    unload_all()
    OUT_VRAM.write_text(json.dumps(vram_log, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Score both new runs using already-loaded E5
    print("\nScoring gemma4 V2 runs with E5...", flush=True)
    s_orig = score_rows(rows_orig, embeddings)
    s_win = score_rows(rows_win, embeddings)

    # Pull old gemma4 baseline summary from scored_results_180.jsonl for exact apples-to-apples
    old_gemma_rows = [
        json.loads(l)
        for l in OLD_GEMMA_SCORED.read_text(encoding="utf-8").splitlines()
        if l.strip() and json.loads(l)["model_tag"] == MODEL
    ]
    old_summary = {
        "n": len(old_gemma_rows),
        "mean_semantic_sim": round(float(np.mean([x["semantic_similarity"] for x in old_gemma_rows])), 4),
        "mean_post_sim": round(float(np.mean([x["post_similarity"] for x in old_gemma_rows])), 4),
        "lang_match_rate": round(sum(x["lang_match"] for x in old_gemma_rows) / len(old_gemma_rows), 4),
        "inline_sec_leak_rate": round(sum(x["has_inline_section_leak"] for x in old_gemma_rows) / len(old_gemma_rows), 4),
        "ungrounded_num_rate": round(sum(x["has_ungrounded_number"] for x in old_gemma_rows) / len(old_gemma_rows), 4),
        "abstention_rate": round(sum(x["is_abstention"] for x in old_gemma_rows) / len(old_gemma_rows), 4),
        "hit_abstain_rate": round(
            sum(x["is_abstention"] for x in old_gemma_rows if x["citation_strict_hit_raw"])
            / max(1, sum(1 for x in old_gemma_rows if x["citation_strict_hit_raw"])),
            4,
        ),
        "miss_abstain_rate": round(
            sum(x["is_abstention"] for x in old_gemma_rows if not x["citation_strict_hit_raw"])
            / max(1, sum(1 for x in old_gemma_rows if not x["citation_strict_hit_raw"])),
            4,
        ),
        "mean_out_tok": round(float(np.mean([x["eval_count"] for x in old_gemma_rows if x.get("eval_count") is not None])), 1),
        "median_wall_s": round(sorted(x["wall_ms"] / 1000.0 for x in old_gemma_rows)[len(old_gemma_rows) // 2], 2),
    }

    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": MODEL,
        "gemma4_v1_baseline_orig_ctx": old_summary,
        "gemma4_v2_prompt_orig_ctx": s_orig,
        "gemma4_v2_prompt_winning_ctx": s_win,
        "coresident_vram": vram_log,
    }
    OUT_SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {OUT_SUMMARY} and {OUT_VRAM}")
    print("  V1 (orig ctx):", old_summary["mean_semantic_sim"], "lang=", old_summary["lang_match_rate"], "secLeak=", old_summary["inline_sec_leak_rate"], "out_tok=", old_summary["mean_out_tok"])
    print("  V2 (orig ctx):", s_orig["overall"]["mean_semantic_sim"], "lang=", s_orig["overall"]["lang_match_rate"], "secLeak=", s_orig["overall"]["inline_sec_leak_rate"], "out_tok=", s_orig["overall"]["mean_out_tok"])
    print("  V2 (win  ctx):", s_win["overall"]["mean_semantic_sim"], "lang=", s_win["overall"]["lang_match_rate"], "secLeak=", s_win["overall"]["inline_sec_leak_rate"], "out_tok=", s_win["overall"]["mean_out_tok"])


if __name__ == "__main__":
    main()
