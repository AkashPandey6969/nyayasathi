"""Run gemma4:e4b-it-qat with the WINNING V1 production prompt on F_dual_rerank contexts.

Completes the 2x2 ablation matrix:
  - V1 Prompt + Orig Ctx   (from REPORT_180.md)
  - V2 Prompt + Orig Ctx   (tested: failed — Nepali text in prompt caused EN->NE copying!)
  - V2 Prompt + Win Ctx    (tested: failed — same regression)
  - V1 Prompt + Win Ctx    (this script: TRUE best pipeline!)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.rag_service import get_cached_embeddings
import experiments.retrieval_upgrades.run_gemma4_polished_and_vram as mod

DIR = Path(__file__).resolve().parent
WIN_FROZEN = DIR / "winning_frozen_180.jsonl"
OUT_V1_WIN = DIR / "gemma4_v1_on_winning_ctx.jsonl"
SUMMARY_PATH = DIR / "gemma4_v2_summary.json"


def main() -> None:
    import requests

    mod.unload_all()
    items = [json.loads(l) for l in WIN_FROZEN.read_text(encoding="utf-8").splitlines() if l.strip()]
    done: set[str] = set()
    rows: list[dict] = []
    if OUT_V1_WIN.exists():
        for l in OUT_V1_WIN.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            if r.get("error") is None:
                done.add(r["query_id"])
                rows.append(r)

    pending = [it for it in items if it["query_id"] not in done]
    print(f"=== [gemma4_v1_on_winning_ctx] pending={len(pending)}/{len(items)} ===", flush=True)
    if pending:
        with OUT_V1_WIN.open("a", encoding="utf-8", newline="\n") as f:
            t_start = time.perf_counter()
            for idx, it in enumerate(pending, 1):
                # WINNING_FROZEN already stores exact production PROMPT_TEMPLATE rendered as 'prompt'
                prompt = it["prompt"]
                t0 = time.perf_counter()
                try:
                    res = requests.post(
                        f"{mod.OLLAMA_BASE}/api/generate",
                        json={
                            "model": mod.MODEL,
                            "prompt": prompt,
                            "think": False,
                            "stream": False,
                            "keep_alive": "15m",
                            "options": {"temperature": 0.1, "seed": 42, "num_ctx": 6144, "num_predict": 512},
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
                    print(f"  [gemma4_v1_on_winning_ctx] {idx:3d}/{len(pending)} wall={row['wall_ms']:.0f}ms elapsed={em:.1f}m err={row['error']}", flush=True)

    mod.unload_all()
    embeddings = get_cached_embeddings()
    scored = mod.score_rows(rows, embeddings)

    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    summary["gemma4_v1_prompt_winning_ctx"] = scored
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    ov = scored["overall"]
    print(
        f"\nV1 (win ctx): sim={ov['mean_semantic_sim']:.4f} post={ov['mean_post_sim']:.4f} "
        f"lang={ov['lang_match_rate']*100:.1f}% secLeak={ov['inline_sec_leak_rate']*100:.1f}% "
        f"ungrNum={ov['ungrounded_num_rate']*100:.1f}% out_tok={ov['mean_out_tok']} med={ov['median_wall_s']}s"
    )
    print(
        f"  Hit abstain={scored['hits']['abstention_rate']*100:.1f}% (n={scored['hits']['n']}, sim={scored['hits']['mean_semantic_sim']:.4f}) | "
        f"Miss abstain={scored['misses']['abstention_rate']*100:.1f}% (n={scored['misses']['n']})"
    )


if __name__ == "__main__":
    main()
