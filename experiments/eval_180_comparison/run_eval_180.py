"""Run all 4 local Ollama models sequentially on the 180 frozen prompts.

Uses identical retrieved contexts and production PROMPT_TEMPLATE from
experiments/eval_180_comparison/frozen_retrieval_180.jsonl.

Order (fastest -> slowest so early checkpoints finish quickly):
  1. qwen2.5:3b          (no 'think' flag)
  2. gemma4:e4b-it-qat   (think: false)
  3. qwen3.5:4b          (think: false)
  4. qwen3.5:9b          (think: false)

Resume-safe: flushes one JSONL row per query to results_180.jsonl.
Unloads each model cleanly before loading the next.
Records cold load time separately in load_times_180.jsonl.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

OLLAMA_BASE = "http://127.0.0.1:11434"
DEFAULT_MODELS = [
    "qwen2.5:3b",
    "gemma4:e4b-it-qat",
    "qwen3.5:4b",
    "qwen3.5:9b",
]
THINK_DISABLE_PREFIXES = ("qwen3.5", "gemma4")

DIR = Path(__file__).resolve().parent
FROZEN_JSONL = DIR / "frozen_retrieval_180.jsonl"
RESULTS_JSONL = DIR / "results_180.jsonl"
LOADS_JSONL = DIR / "load_times_180.jsonl"


def supports_think_flag(model_tag: str) -> bool:
    return model_tag.lower().startswith(THINK_DISABLE_PREFIXES)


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
                return {
                    "size_bytes": size,
                    "size_vram_bytes": size_vram,
                    "cpu_offload_bytes": max(0, size - size_vram),
                    "vram_pct": round(100.0 * size_vram / size, 1) if size else None,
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


def warmup_load_model(model_tag: str, num_ctx: int, timeout: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        res = requests.post(
            f"{OLLAMA_BASE}/api/generate",
            json={
                "model": model_tag,
                "prompt": "",
                "stream": False,
                "keep_alive": "20m",
                "options": {"num_ctx": num_ctx},
            },
            timeout=timeout,
        )
        res.raise_for_status()
        data = res.json()
        return {
            "ok": True,
            "load_wall_ms": round((time.perf_counter() - t0) * 1000, 1),
            "load_duration_ms": round((data.get("load_duration") or 0) / 1e6, 1),
            "ps": get_ps_entry(model_tag),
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
    payload: dict[str, Any] = {
        "model": model_tag,
        "prompt": prompt,
        "stream": False,
        "keep_alive": "20m",
        "options": {
            "temperature": temperature,
            "seed": seed,
            "num_ctx": num_ctx,
            "num_predict": num_predict,
        },
    }
    if supports_think_flag(model_tag):
        payload["think"] = False

    t0 = time.perf_counter()
    try:
        res = requests.post(f"{OLLAMA_BASE}/api/generate", json=payload, timeout=timeout)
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
            "prompt_eval_duration_ms": round((data.get("prompt_eval_duration") or 0) / 1e6, 1),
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
            if row.get("error") is None:
                done.add((row["model_tag"], row["query_id"]))
        except Exception:
            continue
    return done


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-ctx", type=int, default=4096)
    parser.add_argument("--num-predict", type=int, default=512)
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args()

    items = [
        json.loads(line)
        for line in FROZEN_JSONL.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    completed = load_existing_keys(RESULTS_JSONL)

    print(
        f"Loaded {len(items)} frozen queries | Models={args.models} | "
        f"Already completed={len(completed)}",
        flush=True,
    )

    unload_all_models()

    with RESULTS_JSONL.open("a", encoding="utf-8", newline="\n") as out_f, LOADS_JSONL.open(
        "a", encoding="utf-8", newline="\n"
    ) as load_f:
        for model_tag in args.models:
            pending = [it for it in items if (model_tag, it["query_id"]) not in completed]
            if not pending:
                print(f"[{model_tag}] All {len(items)} queries already completed, skipping.", flush=True)
                continue

            digest = get_model_digest(model_tag)
            think_cfg = False if supports_think_flag(model_tag) else None
            settings = {
                "think": think_cfg,
                "temperature": args.temperature,
                "seed": args.seed,
                "num_ctx": args.num_ctx,
                "num_predict": args.num_predict,
                "timeout_s": args.timeout,
            }

            print(
                f"\n=== [{model_tag}] digest={str(digest)[:12]} | pending={len(pending)}/{len(items)} | think={think_cfg} ===",
                flush=True,
            )
            unload_all_models()

            load_info = warmup_load_model(model_tag, args.num_ctx, args.timeout)
            load_f.write(
                json.dumps(
                    {
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        "model_tag": model_tag,
                        "model_digest": digest,
                        "settings": settings,
                        **load_info,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            load_f.flush()

            ps = load_info.get("ps") or {}
            print(
                f"[{model_tag}] load ok={load_info['ok']} wall={load_info['load_wall_ms']}ms "
                f"vram={ps.get('vram_pct')}% size={round((ps.get('size_bytes') or 0)/1024**3,2)}GiB "
                f"err={load_info['error']}",
                flush=True,
            )
            if not load_info["ok"]:
                print(f"[{model_tag}] Warmup failed; skipping to next model.", flush=True)
                continue

            t_model_start = time.perf_counter()
            for idx, item in enumerate(pending, 1):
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
                ps_cur = get_ps_entry(model_tag) or ps
                row = {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "model_tag": model_tag,
                    "model_digest": digest,
                    "query_id": qid,
                    "domain_true": item["domain_true"],
                    "language": item["language"],
                    "query_style": item["query_style"],
                    "pre_guard_passed": item["pre_guard_passed"],
                    "citation_strict_hit_raw": item["citation_strict_hit_raw"],
                    "prompt_chars": item["prompt_chars"],
                    "prompt_sha256": item["prompt_sha256"],
                    "settings": settings,
                    "gpu_cpu_split": ps_cur,
                    **gen,
                }
                out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                out_f.flush()
                if gen["error"] is None:
                    completed.add((model_tag, qid))

                if idx == 1 or idx % 10 == 0 or idx == len(pending) or gen["error"]:
                    elapsed_m = (time.perf_counter() - t_model_start) / 60
                    rate = idx / max(elapsed_m, 1e-6)
                    eta_m = (len(pending) - idx) / max(rate, 1e-6)
                    print(
                        f"  [{model_tag}] {idx:3d}/{len(pending)} {qid} ({item['language'][:2]}) "
                        f"wall={gen['wall_ms']:.0f}ms p={gen['prompt_eval_count']} o={gen['eval_count']} "
                        f"r={gen['done_reason']} elapsed={elapsed_m:.1f}m eta={eta_m:.1f}m "
                        f"err={gen['error']}",
                        flush=True,
                    )

            print(f"[{model_tag}] Finished! Unloading model...", flush=True)
            unload_model(model_tag)

    print(f"\nALL MODELS FINISHED! Results saved to {RESULTS_JSONL}", flush=True)


if __name__ == "__main__":
    main()
