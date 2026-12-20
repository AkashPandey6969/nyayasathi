"""Translate English queries from eval_set_180.json (90) and hard_negatives_24.json (12)
into concise, accurate Nepali legal search queries using local Ollama gemma4:e4b-it-qat.

Caches results to experiments/retrieval_upgrades/translations_en_to_ne.json.
Unloads model cleanly afterward so GPU VRAM is 100% freed for E5 / reranker.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
DIR = Path(__file__).resolve().parent
CACHE_PATH = DIR / "translations_en_to_ne.json"

OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
MODEL = "gemma4:e4b-it-qat"

SYSTEM_PROMPT = """Translate the following English legal question into a natural, accurate Nepali (Devanagari) legal question suitable for searching Nepalese statutes (Muluki Criminal Code, Muluki Civil Code, Evidence Act, Lands Act, Land Revenue Act, Children's Act, Domestic Violence Act, etc.).

Rules:
- Output ONLY the Nepali Devanagari question. No explanation, no quotes, no transliteration, no markdown.
- Preserve exact legal concepts, numbers, ages, timeframes, and everyday meaning.
- Do NOT invent Act names or section numbers that are not in the English question.

English question:
{query}

Nepali question:"""


def translate_one(query: str) -> tuple[str, float]:
    t0 = time.perf_counter()
    res = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL,
            "prompt": SYSTEM_PROMPT.format(query=query),
            "think": False,
            "stream": False,
            "keep_alive": "10m",
            "options": {"temperature": 0.0, "seed": 42, "num_ctx": 2048, "num_predict": 180},
        },
        timeout=120,
    )
    res.raise_for_status()
    text = (res.json().get("response") or "").strip().strip('"').strip("'")
    # Take first non-empty line if extra lines appear
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    clean = lines[0] if lines else text
    return clean, round((time.perf_counter() - t0) * 1000, 1)


def unload() -> None:
    try:
        requests.post(OLLAMA_URL, json={"model": MODEL, "keep_alive": 0, "stream": False}, timeout=30)
    except Exception:
        pass


def main() -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    cache: dict[str, dict] = {}
    if CACHE_PATH.exists():
        cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))

    eval180 = json.loads((ROOT / "data" / "eval_set_180.json").read_text(encoding="utf-8"))
    hn24 = json.loads((ROOT / "data" / "hard_negatives_24.json").read_text(encoding="utf-8"))

    en_items = [r for r in eval180 if r["language"] == "english"] + [
        r for r in hn24 if r["language"] == "english"
    ]
    print(f"Total English queries to translate: {len(en_items)} (cached: {sum(1 for r in en_items if r['query_id'] in cache)})", flush=True)

    t_all = time.perf_counter()
    for i, item in enumerate(en_items, 1):
        qid = item["query_id"]
        if qid in cache and cache[qid].get("nepali_translation"):
            continue
        ne, ms = translate_one(item["query"])
        has_dev = any("\u0900" <= ch <= "\u097f" for ch in ne)
        cache[qid] = {
            "query_id": qid,
            "english_query": item["query"],
            "nepali_translation": ne,
            "has_devanagari": has_dev,
            "latency_ms": ms,
        }
        CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if i == 1 or i % 15 == 0 or i == len(en_items):
            print(f"  [{i:3d}/{len(en_items)}] {qid} ({ms:.0f}ms) -> {ne[:70]}", flush=True)

    unload()
    bad = [k for k, v in cache.items() if not v.get("has_devanagari")]
    print(f"Done in {time.perf_counter() - t_all:.1f}s! Cached={len(cache)} | missing_devanagari={bad}", flush=True)


if __name__ == "__main__":
    main()
