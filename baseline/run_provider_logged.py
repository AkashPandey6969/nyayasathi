"""
Phase 10 read-only measurement wrapper around run_evaluation.py.
Does NOT modify run_evaluation.py, backend code, prompts, thresholds, models, or data.
Wraps outgoing LLM API calls in memory to record exact per-query model IDs and fallback events.
"""

import argparse
import json
import os
import sys
import threading

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import requests
import google.genai.models as genai_models
import backend.rag_service as rag_service
import run_evaluation as eval_mod

_TLS = threading.local()
_TRACE_RECORDS = []


def _get_attempts():
    if not hasattr(_TLS, "attempts"):
        _TLS.attempts = []
    return _TLS.attempts


_ORIG_POST = requests.post
_ORIG_GEN_CONTENT = genai_models.Models.generate_content
_ORIG_QUERY_RAG = eval_mod.query_rag_pipeline


def _wrapped_post(url, *args, **kwargs):
    if url == rag_service.OLLAMA_URL or "11434/api/generate" in str(url):
        payload = kwargs.get("json") or {}
        req_model = payload.get("model")
        try:
            res = _ORIG_POST(url, *args, **kwargs)
            ret_model = None
            if res.status_code == 200:
                try:
                    ret_model = res.json().get("model")
                except Exception:
                    ret_model = None
            _get_attempts().append({
                "backend": "ollama",
                "model_requested": req_model,
                "model_returned": ret_model or req_model,
                "status_code": res.status_code,
                "ok": bool(res.status_code == 200),
            })
            return res
        except Exception as e:
            _get_attempts().append({
                "backend": "ollama",
                "model_requested": req_model,
                "model_returned": None,
                "status_code": None,
                "ok": False,
                "error": str(e)[:200],
            })
            raise
    return _ORIG_POST(url, *args, **kwargs)


def _wrapped_generate_content(self, *args, **kwargs):
    req_model = kwargs.get("model") or (args[0] if args else None)
    try:
        res = _ORIG_GEN_CONTENT(self, *args, **kwargs)
        has_text = bool(res and getattr(res, "text", None))
        model_ver = getattr(res, "model_version", None) if res else None
        _get_attempts().append({
            "backend": "gemini",
            "model_requested": req_model,
            "model_returned": model_ver or req_model,
            "ok": has_text,
        })
        return res
    except Exception as e:
        _get_attempts().append({
            "backend": "gemini",
            "model_requested": req_model,
            "model_returned": None,
            "ok": False,
            "error": str(e)[:200],
        })
        raise


def _wrapped_query_rag_pipeline(**kwargs):
    _TLS.attempts = []
    res = _ORIG_QUERY_RAG(**kwargs)
    attempts = list(_TLS.attempts)
    ok_models = [a["model_returned"] for a in attempts if a.get("ok")]
    req_models = [a["model_requested"] for a in attempts if a.get("ok")]
    provider_used = res.get("provider", "none")
    if provider_used == "none":
        exact_model = "none"
    elif provider_used == "extractive_grounding":
        exact_model = "extractive_grounding"
    elif ok_models:
        exact_model = ok_models[-1]
    else:
        exact_model = provider_used

    _TRACE_RECORDS.append({
        "query": kwargs.get("query"),
        "provider_requested": kwargs.get("provider"),
        "provider_used": provider_used,
        "pre_guard_passed": float(res.get("relevance_score", 0.0)) >= float(kwargs.get("pre_guard_threshold", 0.6)),
        "relevance_score": round(float(res.get("relevance_score", 0.0)), 4),
        "exact_model_id": exact_model,
        "requested_model_id": req_models[-1] if req_models else None,
        "attempts": attempts,
    })
    return res


def main():
    parser = argparse.ArgumentParser(description="Measurement-only baseline runner with per-query model trace")
    parser.add_argument("--benchmark", default=os.path.join("data", "eval_set_dev.json"))
    parser.add_argument("--mode", default="hybrid_federated")
    parser.add_argument("--provider", required=True, choices=["auto", "ollama", "gemini", "extractive"])
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--out-prefix", required=True)
    parser.add_argument("--save-details", action="store_true")
    parser.add_argument("--delay", type=float, default=0.0)
    args = parser.parse_args()

    out_dir = os.path.dirname(args.out_prefix)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    requests.post = _wrapped_post
    genai_models.Models.generate_content = _wrapped_generate_content
    eval_mod.query_rag_pipeline = _wrapped_query_rag_pipeline

    try:
        eval_mod.run_evaluation(
            benchmark_path=args.benchmark,
            retrieval_mode=args.mode,
            provider=args.provider,
            top_k=args.top_k,
            out_prefix=args.out_prefix,
            save_details=args.save_details,
            request_delay=args.delay,
        )
    finally:
        requests.post = _ORIG_POST
        genai_models.Models.generate_content = _ORIG_GEN_CONTENT
        eval_mod.query_rag_pipeline = _ORIG_QUERY_RAG

    # Correlate query_ids cleanly from details if present
    details_path = f"{args.out_prefix}_details.json"
    if os.path.exists(details_path):
        with open(details_path, "r", encoding="utf-8") as f:
            details = json.load(f)
        for trace, det in zip(_TRACE_RECORDS, details):
            trace["query_id"] = det.get("query_id")
            trace["eval_type"] = det.get("eval_type")

    trace_path = f"{args.out_prefix}_model_trace.json"
    with open(trace_path, "w", encoding="utf-8") as f:
        json.dump(_TRACE_RECORDS, f, indent=2, ensure_ascii=False)

    # Validation check for Task 6 Rule #3
    active_traces = [t for t in _TRACE_RECORDS if t["provider_used"] != "none"]
    providers_seen = sorted({t["provider_used"] for t in active_traces})
    models_seen = sorted({t["exact_model_id"] for t in active_traces})
    req_models_seen = sorted({str(t["requested_model_id"]) for t in active_traces})
    print("\n--- EXACT PER-QUERY MODEL TRACE SUMMARY ---")
    print(f"Active LLM/Fallback calls: {len(active_traces)} / {len(_TRACE_RECORDS)}")
    print(f"Providers used:            {providers_seen}")
    print(f"Requested models used:     {req_models_seen}")
    print(f"Server model IDs returned: {models_seen}")
    print(f"Saved model trace to:      {trace_path}")


if __name__ == "__main__":
    main()
