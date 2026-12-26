"""Freeze the exact 30 audited queries, retrieved chunks, and production prompt.

Reads:
  - output/faithfulness_audit_30.csv
  - output/llm_eval_test_qwen_details.json
  - backend/rag_service.py (AST-parses PROMPT_TEMPLATE without importing runtime deps)

Writes:
  - experiments/model_comparison/frozen_inputs_30.jsonl
  - experiments/model_comparison/frozen_manifest.json

Never re-runs retrieval or modifies any existing file.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AUDIT_CSV = ROOT / "output" / "faithfulness_audit_30.csv"
DETAILS_JSON = ROOT / "output" / "llm_eval_test_qwen_details.json"
GEMINI_DETAILS_JSON = ROOT / "output" / "llm_eval_test_gemini_details.json"
RAG_SERVICE_PY = ROOT / "backend" / "rag_service.py"

OUT_DIR = Path(__file__).resolve().parent
OUT_JSONL = OUT_DIR / "frozen_inputs_30.jsonl"
OUT_MANIFEST = OUT_DIR / "frozen_manifest.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_prompt_template(rag_service_path: Path) -> str:
    source = rag_service_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(rag_service_path))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "PROMPT_TEMPLATE":
                    value = ast.literal_eval(node.value)
                    if not isinstance(value, str):
                        raise TypeError("PROMPT_TEMPLATE is not a string literal")
                    return value
    raise RuntimeError(f"PROMPT_TEMPLATE not found in {rag_service_path}")


def main() -> None:
    prompt_template = extract_prompt_template(RAG_SERVICE_PY)

    with AUDIT_CSV.open(encoding="utf-8") as f:
        audit_rows = list(csv.DictReader(f))

    qwen_details = {
        row["query_id"]: row
        for row in json.loads(DETAILS_JSON.read_text(encoding="utf-8"))
    }
    gemini_details = {
        row["query_id"]: row
        for row in json.loads(GEMINI_DETAILS_JSON.read_text(encoding="utf-8"))
    }

    records = []
    discrepancies = []

    for audit in audit_rows:
        qid = audit["query_id"]
        if qid not in qwen_details:
            raise KeyError(f"Missing {qid} in {DETAILS_JSON}")
        src = qwen_details[qid]
        ctx = src["retrieved_context"]
        if not ctx or not ctx.strip():
            raise ValueError(f"Empty retrieved_context for {qid}")

        # Verify alignment with audit CSV
        if abs(float(audit["post_similarity"]) - float(src["post_similarity"])) >= 1e-3:
            raise ValueError(f"post_similarity mismatch for {qid}")

        # Note any chunk discrepancy vs Gemini eval run
        gem = gemini_details.get(qid)
        if gem and gem.get("retrieved_context") != ctx:
            discrepancies.append(
                {
                    "query_id": qid,
                    "qwen_ctx_chars": len(ctx),
                    "gemini_ctx_chars": len(gem.get("retrieved_context", "")),
                    "qwen_citations": [
                        f"{c.get('act_name')} | {c.get('section_number')}"
                        for c in src.get("citations", [])
                    ],
                    "gemini_citations": [
                        f"{c.get('act_name')} | {c.get('section_number')}"
                        for c in gem.get("citations", [])
                    ],
                }
            )

        rendered_prompt = prompt_template.format(context=ctx, question=src["query"])

        records.append(
            {
                "audit_idx": int(audit["audit_idx"]),
                "query_id": qid,
                "language": src["language"],
                "domain_true": src["domain_true"],
                "domain_pred": src["domain_pred"],
                "query_style": src.get("query_style"),
                "query": src["query"],
                "gold_act": src.get("gold_act"),
                "gold_section": src.get("gold_section"),
                "gold_answer": src.get("gold_answer"),
                "citation_strict_hit": src.get("citation_strict_hit"),
                "relevance_score": src.get("relevance_score"),
                "pre_guard_passed": src.get("pre_guard_passed"),
                "citations": src.get("citations", []),
                "retrieved_context": ctx,
                "prompt": rendered_prompt,
                "prompt_chars": len(rendered_prompt),
                "context_chars": len(ctx),
                "prompt_sha256": hashlib.sha256(
                    rendered_prompt.encode("utf-8")
                ).hexdigest(),
            }
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with OUT_JSONL.open("w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_audit_csv": str(AUDIT_CSV.relative_to(ROOT)).replace("\\", "/"),
        "source_audit_csv_sha256": sha256_file(AUDIT_CSV),
        "source_details_json": str(DETAILS_JSON.relative_to(ROOT)).replace("\\", "/"),
        "source_details_json_sha256": sha256_file(DETAILS_JSON),
        "source_rag_service_sha256": sha256_file(RAG_SERVICE_PY),
        "prompt_template_sha256": hashlib.sha256(
            prompt_template.encode("utf-8")
        ).hexdigest(),
        "prompt_template": prompt_template,
        "output_jsonl": str(OUT_JSONL.relative_to(ROOT)).replace("\\", "/"),
        "output_jsonl_sha256": sha256_file(OUT_JSONL),
        "record_count": len(records),
        "languages": {
            lang: sum(1 for r in records if r["language"] == lang)
            for lang in sorted({r["language"] for r in records})
        },
        "domains": {
            dom: sum(1 for r in records if r["domain_true"] == dom)
            for dom in sorted({r["domain_true"] for r in records})
        },
        "context_chars_min": min(r["context_chars"] for r in records),
        "context_chars_max": max(r["context_chars"] for r in records),
        "prompt_chars_min": min(r["prompt_chars"] for r in records),
        "prompt_chars_max": max(r["prompt_chars"] for r in records),
        "discrepancies_vs_gemini_details": discrepancies,
    }
    OUT_MANIFEST.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(f"Wrote {len(records)} records to {OUT_JSONL}")
    print(f"Manifest written to {OUT_MANIFEST}")
    print(f"Languages: {manifest['languages']}, Domains: {manifest['domains']}")
    print(
        f"Prompt chars: min={manifest['prompt_chars_min']}, max={manifest['prompt_chars_max']}"
    )
    print(f"Discrepancies vs gemini details: {len(discrepancies)}")
    for d in discrepancies:
        print("  -", d["query_id"], f"qwen={d['qwen_ctx_chars']} vs gem={d['gemini_ctx_chars']}")


if __name__ == "__main__":
    main()
