"""Sequential, resume-safe Ollama evaluator for the 3-model NyayaSathi comparison.

Reads identical frozen prompts from frozen_inputs_30.jsonl.
Unloads each model before loading the next. Times model loading separately.
Disables thinking mode via {"think": false} on /api/generate.

Usage:
  python run_eval.py --mode smoke
  python run_eval.py --mode full
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

OLLAMA_BASE = "http://127.0.0.1:11434"
DEFAULT_MODELS = [
    "qwen3.5:4b",
    "gemma4:e4b-it-qat",
    "qwen3.5:9b",
]
SMOKE_QUERY_IDS = [
    "CRIM_ENG_PL_06",  # median English plain-language (2,858 chars)
    "LAND_NEP_06",     # median Nepali standard (3,784 chars)
    "FAM_NEP_02",      # longest prompt overall, Nepali (5,997 chars)
]

DIR = Path(__file__).resolve().parent
FROZEN_JSONL = DIR / "frozen_inputs_30.jsonl"


def load_frozen_inputs(query_ids: list[str] | None = None) -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in FROZEN_JSONL.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if query_ids is not None:
        by_id = {r["query_id"]: r for r in rows}
        return [by_id[qid] for qid in query_ids]
    return rows


def get_model_digest(model_tag: str) -> str | None:
    try:
        res = requests.get(f"{OLLAMA_BASE}/api/tags", timeout=15)
        res.raise_for_status()
        for m in res.json().get("models", []):
            if m.get("name") == model_tag:
                return m.get("digest")
    except Exception:
        return None
    return None


def get_ps_entry(model_tag: str) -> dict[str, Any] | None:
    try:
        res = requests.get(f"{OLLAMA_BASE}/api/ps", timeout=15)
        res.raise_for_status()
        for m in res.json().get("models", []):
            if m.get("name") == model_tag or m.get("model") == model_tag:
                size = m.get("size") or 0
                size_vram = m.get("size_vram") or 0
                vram_pct = round(100.0 * size_vram / size, 1) if size else None
                return {
                    "size_bytes": size,
                    "size_vram_bytes": size_vram,
                    "cpu_offload_bytes": max(0, size - size_vram),
                    "vram_pct": vram_pct,
                    "context_length": m.get("context_length"),
                    "expires_at": m.get("expires_at"),
                }
    except Exception:
        return None
    return None


def unload_model(model_tag: str, timeout: int = 60) -> None:
    try:
        requests.post(
            f"{OLLAMA_BASE}/api/generate",
            json={"model": model_tag, "keep_alive": 0, "stream": False},
            timeout=timeout,
        )
    except Exception:
        pass
    # Wait briefly until Ollama releases it from /api/ps
    deadline = time.time() + 15
    while time.time() < deadline:
        if get_ps_entry(model_tag) is None:
            return
        time.sleep(0.5)


def unload_all_models() -> None:
    try:
        res = requests.get(f"{OLLAMA_BASE}/api/ps", timeout=15)
        res.raise_for_status()
        for m in res.json().get("models", []):
            name = m.get("name") or m.get("model")
            if name:
                unload_model(name)
    except Exception:
        pass


def warmup_load_model(
    model_tag: str, num_ctx: int, timeout: int
) -> dict[str, Any]:
    """Load model into memory with an empty prompt to measure load time separately."""
    t0 = time.perf_counter()
    try:
        res = requests.post(
            f"{OLLAMA_BASE}/api/generate",
            json={
                "model": model_tag,
                "prompt": "",
                "stream": False,
                "keep_alive": "15m",
                "options": {"num_ctx": num_ctx},
            },
            timeout=timeout,
        )
        res.raise_for_status()
        data = res.json()
        wall_ms = round((time.perf_counter() - t0) * 1000, 1)
        load_ms = round((data.get("load_duration") or 0) / 1e6, 1)
        ps = get_ps_entry(model_tag)
        return {
            "ok": True,
            "load_wall_ms": wall_ms,
            "load_duration_ms": load_ms,
            "ps": ps,
            "error": None,
        }
    except Exception as exc:
        return {
            "ok": False,
            "load_wall_ms": round((time.perf_counter() - t0) * 1000, 1),
            "load_duration_ms": None,
            "ps": None,
            "error": str(exc),
        }


def generate_one(
    model_tag: str,
    prompt: str,
    *,
    temperature: float,
    seed: int,
    num_ctx: int,
    num_predict: int,
    timeout: int,
) -> dict[str, Any]:
    payload = {
        "model": model_tag,
        "prompt": prompt,
        "think": False,
        "stream": False,
        "keep_alive": "15m",
        "options": {
            "temperature": temperature,
            "seed": seed,
            "num_ctx": num_ctx,
            "num_predict": num_predict,
        },
    }
    t0 = time.perf_counter()
    try:
        res = requests.post(
            f"{OLLAMA_BASE}/api/generate",
            json=payload,
            timeout=timeout,
        )
        wall_ms = round((time.perf_counter() - t0) * 1000, 1)
        if res.status_code != 200:
            return {
                "answer": "",
                "thinking": "",
                "done": False,
                "done_reason": None,
                "prompt_eval_count": None,
                "eval_count": None,
                "total_duration_ms": None,
                "load_duration_ms": None,
                "prompt_eval_duration_ms": None,
                "eval_duration_ms": None,
                "wall_ms": wall_ms,
                "error": f"HTTP {res.status_code}: {res.text[:500]}",
            }
        data = res.json()
        return {
            "answer": data.get("response", ""),
            "thinking": data.get("thinking", ""),
            "done": data.get("done"),
            "done_reason": data.get("done_reason"),
            "prompt_eval_count": data.get("prompt_eval_count"),
            "eval_count": data.get("eval_count"),
            "total_duration_ms": round((data.get("total_duration") or 0) / 1e6, 1),
            "load_duration_ms": round((data.get("load_duration") or 0) / 1e6, 1),
            "prompt_eval_duration_ms": round(
                (data.get("prompt_eval_duration") or 0) / 1e6, 1
            ),
            "eval_duration_ms": round((data.get("eval_duration") or 0) / 1e6, 1),
            "wall_ms": wall_ms,
            "error": None,
        }
    except Exception as exc:
        return {
            "answer": "",
            "thinking": "",
            "done": False,
            "done_reason": None,
            "prompt_eval_count": None,
            "eval_count": None,
            "total_duration_ms": None,
            "load_duration_ms": None,
            "prompt_eval_duration_ms": None,
            "eval_duration_ms": None,
            "wall_ms": round((time.perf_counter() - t0) * 1000, 1),
            "error": str(exc),
        }


def load_existing_keys(path: Path) -> set[tuple[str, str]]:
    done: set[tuple[str, str]] = set()
    if not path.exists():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            done.add((row["model_tag"], row["query_id"]))
        except Exception:
            continue
    return done


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "full"], required=True)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-ctx", type=int, default=4096)
    parser.add_argument("--num-predict", type=int, default=512)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.mode == "smoke":
        out_path = DIR / "results_smoke.jsonl"
        load_log_path = DIR / "load_times_smoke.jsonl"
        items = load_frozen_inputs(SMOKE_QUERY_IDS)
    else:
        out_path = DIR / "results_full.jsonl"
        load_log_path = DIR / "load_times_full.jsonl"
        items = load_frozen_inputs(None)

    if args.force and out_path.exists():
        out_path.unlink()

    completed = load_existing_keys(out_path)
    settings = {
        "think": False,
        "temperature": args.temperature,
        "seed": args.seed,
        "num_ctx": args.num_ctx,
        "num_predict": args.num_predict,
        "timeout_s": args.timeout,
    }

    print(
        f"Mode={args.mode} | Items={len(items)} | Models={args.models} | Settings={settings}",
        flush=True,
    )

    unload_all_models()

    with out_path.open("a", encoding="utf-8", newline="\n") as out_f, load_log_path.open(
        "a", encoding="utf-8", newline="\n"
    ) as load_f:
        for model_tag in args.models:
            pending = [
                it for it in items if (model_tag, it["query_id"]) not in completed
            ]
            if not pending:
                print(f"[{model_tag}] All {len(items)} already done, skipping.", flush=True)
                continue

            digest = get_model_digest(model_tag)
            print(f"\n=== [{model_tag}] digest={digest} | unloading prev & warming up ===", flush=True)
            unload_all_models()

            load_info = warmup_load_model(model_tag, args.num_ctx, args.timeout)
            load_record = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "model_tag": model_tag,
                "model_digest": digest,
                "settings": settings,
                **load_info,
            }
            load_f.write(json.dumps(load_record, ensure_ascii=False) + "\n")
            load_f.flush()

            ps = load_info.get("ps")
            print(
                f"[{model_tag}] load ok={load_info['ok']} wall_ms={load_info['load_wall_ms']} "
                f"load_duration_ms={load_info['load_duration_ms']} ps={ps} err={load_info['error']}",
                flush=True,
            )

            if not load_info["ok"]:
                print(f"[{model_tag}] Warmup failed; recording error and continuing.", flush=True)
                continue

            for idx, item in enumerate(pending, start=1):
                qid = item["query_id"]
                gen = generate_one(
                    model_tag,
                    item["prompt"],
                    temperature=args.temperature,
                    seed=args.seed,
                    num_ctx=args.num_ctx,
                    num_predict=args.num_predict,
                    timeout=args.timeout,
                )
                ps_after = get_ps_entry(model_tag)
                record = {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "model_tag": model_tag,
                    "model_digest": digest,
                    "query_id": qid,
                    "audit_idx": item["audit_idx"],
                    "language": item["language"],
                    "domain_true": item["domain_true"],
                    "prompt_chars": item["prompt_chars"],
                    "prompt_sha256": item["prompt_sha256"],
                    "settings": settings,
                    "gpu_cpu_split": ps_after or ps,
                    **gen,
                }
                out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                out_f.flush()
                completed.add((model_tag, qid))

                has_think_tag = "<think" in (gen["answer"] or "").lower()
                print(
                    f"  [{model_tag}] {idx}/{len(pending)} {qid} ({item['language']}) "
                    f"wall={gen['wall_ms']}ms prompt_tok={gen['prompt_eval_count']} "
                    f"out_tok={gen['eval_count']} reason={gen['done_reason']} "
                    f"empty={not bool((gen['answer'] or '').strip())} "
                    f"think_field={bool(gen['thinking'])} think_tag={has_think_tag} "
                    f"err={gen['error']}",
                    flush=True,
                )

            print(f"[{model_tag}] Unloading model...", flush=True)
            unload_model(model_tag)

    print(f"\nDone! Results saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
