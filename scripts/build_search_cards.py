"""One-time offline builder for Plain-English Search Cards over all clean Nepali statute chunks.

Outputs (additive — NEVER modifies chroma_db_data/ or output/*_chunks.json):
  - output/search_cards_en.jsonl   (resumable append-only checkpoint, 1 JSON line per chunk)
  - output/search_cards_en.json    (consolidated list built at end or via --consolidate)

Usage:
  .\.venv\Scripts\python.exe scripts\build_search_cards.py --limit 5     # smoke test
  .\.venv\Scripts\python.exe scripts\build_search_cards.py               # full resumable run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
MODEL_NAME = os.getenv("OLLAMA_MODEL", "gemma4:e4b-it-qat")
NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "4096"))
MOJIBAKE_ACT_SUBSTR = "जग्गा प्राप्ति ऐन"
DOMAINS = ["criminal", "family", "land"]

JSONL_PATH = ROOT / "output" / "search_cards_en.jsonl"
JSON_PATH = ROOT / "output" / "search_cards_en.json"

CARD_PROMPT = """Read this Nepalese legal statute section written in Nepali and create a plain-English search card so ordinary people (even with casual or broken English) can find it.

Rules:
- Output ONLY valid JSON with keys: "title", "summary", "keywords"
- "title": Short 4-10 word plain-English heading of what this section is about.
- "summary": 1 concise plain-English sentence describing the rule, right, offence, or penalty. Include exact numbers/years/fines ONLY if explicitly present in the Nepali text.
- "keywords": List of 8-12 everyday English words/phrases an ordinary person might type (e.g., "built house on my land", "stole jewellery", "brother property share", "demolish", "3 months", "fine"). Do NOT invent laws not in the text.

Act: {act_name}
Section: {section_number}
Nepali text:
{text}

JSON:"""


def clean_act_name(act: str) -> str:
    act = re.sub(r"^\d+\.", "", act or "Unknown Act").strip()
    act = re.sub(r"\_[a-zA-Z0-9]+$", "", act).strip()
    act = act.replace("_", " ").replace("(", "").replace(")", "")
    return re.sub(r"\s+", " ", act).strip()


def make_chunk_id(domain: str, act_name: str, section: str, text: str) -> str:
    h = hashlib.sha1(f"{domain}|{act_name}|{section}|{text[:500]}".encode("utf-8")).hexdigest()[:16]
    return f"{domain}_{h}"


def load_clean_chunks() -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for d in DOMAINS:
        path = ROOT / "output" / f"{d}_chunks.json"
        raw = json.loads(path.read_text(encoding="utf-8"))
        for idx, ch in enumerate(raw):
            meta = ch.get("metadata", {})
            raw_act = meta.get("act_name") or ""
            if MOJIBAKE_ACT_SUBSTR in raw_act:
                continue
            text = (ch.get("text") or "").strip()
            if not text:
                continue
            act_clean = clean_act_name(raw_act)
            sec = (meta.get("section_number") or "").strip()
            cid = make_chunk_id(d, act_clean, sec, text)
            items.append({
                "chunk_id": cid,
                "domain": d,
                "chunk_index": idx,
                "act_name": act_clean,
                "raw_act_name": raw_act,
                "chapter": meta.get("chapter"),
                "section_number": sec,
                "text": text,
            })
    return items


def load_done_ids(jsonl_path: Path) -> Dict[str, Dict[str, Any]]:
    done: Dict[str, Dict[str, Any]] = {}
    if not jsonl_path.exists():
        return done
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                cid = obj.get("chunk_id")
                if cid and obj.get("title"):
                    done[cid] = obj
            except Exception:
                continue
    return done


def generate_card(item: Dict[str, Any], model_name: str) -> Dict[str, Any]:
    prompt = CARD_PROMPT.format(
        act_name=item["act_name"],
        section_number=item["section_number"] or "N/A",
        text=item["text"][:2200],
    )
    payload = {
        "model": model_name,
        "prompt": prompt,
        "stream": False,
        "keep_alive": "30m",
        "format": "json",
        "options": {"temperature": 0.0, "num_ctx": NUM_CTX, "num_predict": 220},
    }
    if model_name.lower().startswith(("gemma4", "qwen3.5")):
        payload["think"] = False

    last_err = None
    for attempt in range(2):
        try:
            r = requests.post(OLLAMA_URL, json=payload, timeout=90)
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:160]}")
            raw = (r.json().get("response") or "").strip()
            data = json.loads(raw)
            title = str(data.get("title") or "").strip()
            summary = str(data.get("summary") or "").strip()
            kws = data.get("keywords") or []
            if isinstance(kws, str):
                kws = [k.strip() for k in kws.split(",") if k.strip()]
            keywords = [str(k).strip() for k in kws if str(k).strip()][:14]
            if not title:
                raise ValueError(f"Empty title in JSON: {raw[:140]}")
            return {
                "chunk_id": item["chunk_id"],
                "domain": item["domain"],
                "chunk_index": item["chunk_index"],
                "act_name": item["act_name"],
                "chapter": item["chapter"],
                "section_number": item["section_number"],
                "title": title,
                "summary": summary,
                "keywords": keywords,
                "model": model_name,
            }
        except Exception as exc:
            last_err = exc
            time.sleep(1.0)
    raise RuntimeError(f"Card failed for {item['chunk_id']} ({item['act_name']} {item['section_number']}): {last_err}")


def consolidate(jsonl_path: Path, json_path: Path) -> int:
    done = load_done_ids(jsonl_path)
    cards = list(done.values())
    json_path.write_text(json.dumps(cards, ensure_ascii=False, indent=2), encoding="utf-8")
    return len(cards)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="Process at most N new chunks (0 = all)")
    ap.add_argument("--model", type=str, default=MODEL_NAME)
    ap.add_argument("--consolidate", action="store_true", help="Only rebuild JSON from JSONL")
    ap.add_argument("--pick-sections", type=str, default="", help="Comma-separated section substrings for smoke test")
    args = ap.parse_args()

    if args.consolidate:
        n = consolidate(JSONL_PATH, JSON_PATH)
        print(f"Consolidated {n} cards -> {JSON_PATH}")
        return

    chunks = load_clean_chunks()
    done = load_done_ids(JSONL_PATH)
    print(f"Total clean chunks: {len(chunks)} | Already completed: {len(done)} | Remaining: {len(chunks) - len(done)}", flush=True)

    todo = [c for c in chunks if c["chunk_id"] not in done]
    if args.pick_sections:
        wanted = [w.strip() for w in args.pick_sections.split(",") if w.strip()]
        todo = [c for c in todo if any(w in (c["section_number"] or "") for w in wanted)]
    if args.limit > 0:
        todo = todo[: args.limit]

    if not todo:
        n = consolidate(JSONL_PATH, JSON_PATH)
        print(f"Nothing left to do! Consolidated {n} cards -> {JSON_PATH}", flush=True)
        return

    t0 = time.time()
    ok = 0
    errors = 0
    JSONL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with JSONL_PATH.open("a", encoding="utf-8") as fout:
        for i, item in enumerate(todo, 1):
            t_item = time.time()
            try:
                card = generate_card(item, args.model)
                fout.write(json.dumps(card, ensure_ascii=False) + "\n")
                fout.flush()
                ok += 1
                dt = time.time() - t_item
                if args.limit and args.limit <= 10:
                    print(f"[{i}/{len(todo)}] ({dt:.2f}s) {card['domain']} | {card['act_name']} | {card['section_number']}", flush=True)
                    print(f"  title:    {card['title']}", flush=True)
                    print(f"  summary:  {card['summary']}", flush=True)
                    print(f"  keywords: {card['keywords']}", flush=True)
                elif i == 1 or i % 25 == 0 or i == len(todo):
                    elapsed = time.time() - t0
                    rate = elapsed / i
                    eta_min = (len(todo) - i) * rate / 60.0
                    print(
                        f"[{i}/{len(todo)}] ok={ok} err={errors} | {rate:.2f}s/chunk | elapsed={elapsed/60:.1f}m | ETA={eta_min:.1f}m | last={card['domain']}:{card['section_number']}",
                        flush=True,
                    )
            except Exception as exc:
                errors += 1
                print(f"[ERR {i}/{len(todo)}] {exc}", flush=True)

    total_time = time.time() - t0
    print(f"Batch complete: ok={ok}, errors={errors}, elapsed={total_time:.1f}s ({total_time/max(ok,1):.2f}s/card)", flush=True)
    if args.limit == 0:
        n = consolidate(JSONL_PATH, JSON_PATH)
        print(f"Consolidated {n} total cards -> {JSON_PATH}", flush=True)


if __name__ == "__main__":
    main()
