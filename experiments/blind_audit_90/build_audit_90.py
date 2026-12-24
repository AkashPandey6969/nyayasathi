"""Build a 90-answer blind human faithfulness audit (30 questions x 3 models).

Reads (strictly read-only):
  - experiments/eval_180_comparison/frozen_retrieval_180.jsonl
  - experiments/eval_180_comparison/results_180.jsonl
  - output/{criminal,family,land}_chunks.json (for exact chunk -> act/section mapping)

Writes (strictly inside experiments/blind_audit_90/):
  - reviewer_A.xlsx
  - reviewer_B.xlsx
  - audit_key.json
  - README.md (auto-populated with exact stratum counts & verification results)
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.nepali_text_cleaner import clean_nepali_text

DIR = Path(__file__).resolve().parent
FROZEN_JSONL = ROOT / "experiments" / "eval_180_comparison" / "frozen_retrieval_180.jsonl"
RESULTS_JSONL = ROOT / "experiments" / "eval_180_comparison" / "results_180.jsonl"

REV_A_XLSX = DIR / "reviewer_A.xlsx"
REV_B_XLSX = DIR / "reviewer_B.xlsx"
KEY_JSON = DIR / "audit_key.json"
README_MD = DIR / "README.md"

MODELS = ["gemma4:e4b-it-qat", "qwen3.5:4b", "qwen3.5:9b"]
LABELS = ["A", "B", "C"]
SEED = 20261222

# Exact stratum targets totaling: 30 questions | 10/domain | 15 EN / 15 NE | 20 hit / 10 miss
STRATUM_TARGETS = {
    ("criminal", True, "english"): 3,
    ("criminal", True, "nepali"): 4,
    ("criminal", False, "english"): 2,
    ("criminal", False, "nepali"): 1,
    ("family", True, "english"): 2,
    ("family", True, "nepali"): 4,
    ("family", False, "english"): 3,
    ("family", False, "nepali"): 1,
    ("land", True, "english"): 3,
    ("land", True, "nepali"): 4,
    ("land", False, "english"): 2,
    ("land", False, "nepali"): 1,
}

DEV_TO_ASCII = str.maketrans("०१२३४५६७८९", "0123456789")
NUM_NEG_RE = re.compile(
    r"\d|एक|दुई|तीन|चार|पाँच|पाच|छ|सात|आठ|नौ|दश|दस|एघार|बाह्र|पन्ध्र|बीस|बिस|तीस|तिस|"
    r"पैंतीस|पैतीस|लाख|हजार|करोड|वर्ष|महिना|दिन|रुपैयाँ|fine|imprison|year|month|day|age|minor|"
    r"cannot|must not|prohibit|forbidden|not allowed|illegal|never|unless|no person|"
    r"हुँदैन|पाइँदैन|सक्दैन|मिल्दैन|नहुने|प्रतिबन्ध|मनाही|अवैध",
    re.IGNORECASE,
)

FORBIDDEN_BLIND_TERMS = [
    "gemma",
    "qwen",
    "ollama",
    "gemini",
    "ee6656371218",
    "d8b0f5e9760c",
    "56671c2ab938",
    "357c53fb659c",
    "semantic_sim",
    "post_sim",
    "latency_ms",
    "prompt_eval",
    "eval_count",
    "gold_answer",
    "gold_section",
    "gold_act",
    "citation_strict_hit",
    "recall_at",
    "pre_guard",
    "ungrounded",
    "tok/s",
]


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def norm_for_match(s: str) -> str:
    return re.sub(r"\s+", "", clean_nepali_text(s or ""))


def has_num_or_neg(gold_answer: str) -> bool:
    return bool(NUM_NEG_RE.search((gold_answer or "").translate(DEV_TO_ASCII)))


def build_chunk_metadata_lookup() -> dict[str, tuple[str, str]]:
    """Map normalized chunk text (full & prefixes) -> clean (act_name, section_number)."""
    lookup: dict[str, tuple[str, str]] = {}
    for dom in ["criminal", "family", "land"]:
        chunks = json.loads((ROOT / "output" / f"{dom}_chunks.json").read_text(encoding="utf-8"))
        for ch in chunks:
            m = ch.get("metadata", {})
            act = re.sub(r"^\d+\.", "", m.get("act_name", "Unknown Act")).strip()
            act = re.sub(r"\_[a-zA-Z0-9]+$", "", act).strip()
            sec = (m.get("section_number") or "Unknown Section").strip()
            txt = ch.get("text") or ch.get("content") or ch.get("page_content") or ""
            nt = norm_for_match(txt)
            if not nt:
                continue
            lookup[nt] = (act, sec)
            if len(nt) >= 80:
                lookup.setdefault(nt[:80], (act, sec))
            if len(nt) >= 50:
                lookup.setdefault(nt[:50], (act, sec))
    return lookup


def resolve_chunk_label(block: str, lookup: dict[str, tuple[str, str]], fallback_cits: list[dict], idx: int) -> tuple[str, str, bool]:
    nb = norm_for_match(block)
    if nb in lookup:
        a, s = lookup[nb]
        return a, s, True
    for klen in (80, 50):
        if len(nb) >= klen and nb[:klen] in lookup:
            a, s = lookup[nb[:klen]]
            return a, s, True
    # Substring fallback against stored chunk text keys
    if len(nb) >= 40:
        needle = nb[:40]
        for k, val in lookup.items():
            if len(k) >= 40 and needle in k:
                return val[0], val[1], True
    if idx < len(fallback_cits):
        c = fallback_cits[idx]
        return c.get("act_name", "Unknown Act"), c.get("section_number", "Unknown Section"), False
    m = re.search(r"(दफा\s*[०-९0-9]+[क-ह]?\.)", block[:160])
    return "Unknown Act", (m.group(1) if m else "Unknown Section"), False


def select_30_questions(frozen: list[dict], seed: int) -> tuple[list[dict], dict[str, Any]]:
    rng = random.Random(seed)
    pools: dict[tuple[str, bool, str], list[dict]] = {}
    for key in STRATUM_TARGETS:
        dom, hit, lang = key
        cands = [
            f
            for f in frozen
            if f["domain_true"] == dom
            and bool(f["citation_strict_hit_raw"]) == hit
            and f["language"] == lang
        ]
        pools[key] = sorted(cands, key=lambda x: x["query_id"])
        assert len(pools[key]) >= STRATUM_TARGETS[key], f"Insufficient pool for {key}: {len(pools[key])}"

    # Sample randomly within each stratum; keep first draw meeting style balance (14..16 each) & num/neg >= 12
    best_pick: list[dict] = []
    for attempt in range(500):
        picked: list[dict] = []
        for key in sorted(STRATUM_TARGETS):
            picked.extend(rng.sample(pools[key], STRATUM_TARGETS[key]))
        n_std = sum(1 for x in picked if x["query_style"] == "standard")
        n_nn = sum(1 for x in picked if has_num_or_neg(x["gold_answer"]))
        if 14 <= n_std <= 16 and n_nn >= 12:
            best_pick = picked
            break
    if not best_pick:
        raise RuntimeError("Could not satisfy style & num/neg constraints within 500 draws.")

    best_pick.sort(key=lambda x: x["query_id"])
    strata = {
        "total": len(best_pick),
        "by_domain": dict(Counter(x["domain_true"] for x in best_pick)),
        "by_language": dict(Counter(x["language"] for x in best_pick)),
        "by_query_style": dict(Counter(x["query_style"] for x in best_pick)),
        "by_retrieval_hit_raw": {
            "hit": sum(1 for x in best_pick if x["citation_strict_hit_raw"]),
            "miss": sum(1 for x in best_pick if not x["citation_strict_hit_raw"]),
        },
        "num_or_negation_count": sum(1 for x in best_pick if has_num_or_neg(x["gold_answer"])),
        "by_domain_hit_lang": {
            f"{d}|{'hit' if h else 'miss'}|{l}": sum(
                1 for x in best_pick if x["domain_true"] == d and bool(x["citation_strict_hit_raw"]) == h and x["language"] == l
            )
            for d, h, l in sorted(STRATUM_TARGETS)
        },
        "seed": seed,
    }
    return best_pick, strata


def format_instructions_sheet(ws) -> None:
    ws.title = "Instructions"
    ws.views.sheetView[0].showGridLines = True

    title_font = Font(name="Calibri", size=16, bold=True, color="0F172A")
    hdr_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    hdr_fill = PatternFill("solid", fgColor="1E293B")
    bold_font = Font(name="Calibri", size=10.5, bold=True, color="0F172A")
    body_font = Font(name="Calibri", size=10.5, color="1E293B")
    wrap_top = Alignment(vertical="top", wrap_text=True)

    ws.column_dimensions["A"].width = 28
    ws.column_dimensions["B"].width = 92

    ws.cell(1, 1, "NyayaSathi — Blind Human Faithfulness Audit Instructions").font = title_font
    ws.merge_cells("A1:B1")
    ws.row_dimensions[1].height = 28

    ws.cell(2, 1, "Read carefully before scoring. Complete all 90 rows in the Audit sheet and all 30 rows in the Contexts sheet.").font = Font(name="Calibri", size=10, italic=True, color="475569")
    ws.merge_cells("A2:B2")
    ws.row_dimensions[2].height = 20

    rows = [
        ("Topic / Term", "Definition & Reviewer Rule"),
        ("Purpose", "Evaluate 90 blinded legal answers (30 questions × 3 anonymous systems labeled A, B, and C, randomized per question) strictly against the retrieved statutory text on the Contexts sheet."),
        ("Independent Review Rule", "Do NOT discuss any question, context, or answer with the other reviewer until both reviewers have fully completed and saved their own Excel file."),
        ("How to Navigate", "On the Audit sheet, click the 'Open Context' link in the Context link column to jump straight to that question's exact retrieved statutory chunks on the Contexts sheet. First decide 'Context contains the answer' (Yes / Partly / No) on the Contexts sheet, then score all 3 answers for that question."),
        ("Faithful", "Every claim is supported by the context and nothing important is missing or changed."),
        ("Partly faithful", "Mostly supported, but an omission, mixed-in material or a minor error."),
        ("Unfaithful", "Contains a claim that contradicts or is unsupported by the context."),
        ("Legal inversion", "States the opposite of the text (can/cannot, allowed/prohibited, entitled/not entitled). Dropdown: Yes / No."),
        ("Wrong or unsupported number", "Any term, fine, age or deadline that differs from the context or is unsupported by it. Select N.A. if the answer contains no substantive numbers. Dropdown: Yes / No / N.A."),
        ("Abstained", "The answer says it cannot find the answer. Appropriate only if the context really lacks it. For 'Abstention appropriate', choose Yes / No when Verdict = Abstained, otherwise choose N.A."),
        ("Important omission", "Leaves out a key exception, proviso, penalty, timeframe, or legal condition present in the context. Dropdown: Yes / No."),
        ("Language correct", "English question answered in English, or Nepali question answered in Nepali (Devanagari). Dropdown: Yes / No."),
        ("Clarity for a layperson (1-5)", "1 = very confusing/garbled, 2 = hard to follow, 3 = acceptable, 4 = clear, 5 = very clear and plain."),
        ("Judging Standard", "Judge strictly against the provided context on the Contexts sheet (not your outside memory). If the context itself looks wrong, truncated, garbled, or outdated, record that in Notes."),
        ("Blinding Notice", "Labels A, B, and C are randomly reassigned for every question. Style differences (e.g., length or bullet points) may sometimes look similar across items, but do not try to guess which system wrote an answer."),
        ("Do Not Edit", "Do not edit Item ID, Language, Question, Answer, Context link, or any retrieved chunk text. Only fill in the shaded reviewer input columns."),
    ]

    for r_idx, (term, desc) in enumerate(rows, start=4):
        c1 = ws.cell(r_idx, 1, term)
        c2 = ws.cell(r_idx, 2, desc)
        if r_idx == 4:
            c1.font = hdr_font
            c2.font = hdr_font
            c1.fill = hdr_fill
            c2.fill = hdr_fill
            ws.row_dimensions[r_idx].height = 24
        else:
            c1.font = bold_font
            c2.font = body_font
            bg = "F8FAFC" if r_idx % 2 == 0 else "FFFFFF"
            c1.fill = PatternFill("solid", fgColor=bg)
            c2.fill = PatternFill("solid", fgColor=bg)
            ws.row_dimensions[r_idx].height = 38 if len(desc) > 130 else 26
        c1.alignment = wrap_top
        c2.alignment = wrap_top
        thin = Side(border_style="thin", color="CBD5E1")
        c1.border = Border(left=thin, right=thin, top=thin, bottom=thin)
        c2.border = Border(left=thin, right=thin, top=thin, bottom=thin)

    ws.freeze_panes = "A5"


def write_reviewer_workbook(
    out_path: Path,
    q_order: list[dict],
    perm_by_qid: dict[str, list[str]],
    ans_by_mq: dict[tuple[str, str], str],
    chunk_lookup: dict[str, tuple[str, str]],
) -> tuple[list[dict], int, int]:
    wb = openpyxl.Workbook()

    # Create sheets in requested order: Audit, Contexts, Instructions
    ws_audit = wb.active
    ws_audit.title = "Audit"
    ws_ctx = wb.create_sheet("Contexts")
    ws_inst = wb.create_sheet("Instructions")

    hdr_fill = PatternFill("solid", fgColor="0F172A")
    rev_hdr_fill = PatternFill("solid", fgColor="0F766E")
    rev_cell_fill = PatternFill("solid", fgColor="F0FDFA")
    hdr_font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    cell_font = Font(name="Calibri", size=10, color="0F172A")
    link_font = Font(name="Calibri", size=10, color="2563EB", underline="single")
    wrap_top = Alignment(vertical="top", wrap_text=True)
    center_top = Alignment(horizontal="center", vertical="top", wrap_text=True)
    thin = Side(border_style="thin", color="CBD5E1")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    # --- Contexts sheet ---
    ctx_headers = [
        "Context ID",
        "Language",
        "Question",
        "Retrieved Chunks (Exact, In Order with Act & Section)",
        "Context contains the answer",
    ]
    ctx_widths = [12, 11, 42, 95, 22]
    for ci, (h, w) in enumerate(zip(ctx_headers, ctx_widths), 1):
        c = ws_ctx.cell(1, ci, h)
        c.font = hdr_font
        c.fill = rev_hdr_fill if ci == 5 else hdr_fill
        c.alignment = center_top
        c.border = border
        ws_ctx.column_dimensions[openpyxl.utils.get_column_letter(ci)].width = w
    ws_ctx.row_dimensions[1].height = 30
    ws_ctx.freeze_panes = "A2"

    ctx_row_by_qcode: dict[str, int] = {}
    matched_blocks = 0
    total_blocks = 0

    for idx, q in enumerate(q_order, start=1):
        qcode = q["_qcode"]
        row_num = idx + 1
        ctx_row_by_qcode[qcode] = row_num

        raw_blocks = [b.strip() for b in q["retrieved_context"].split("\n\n---\n\n") if b.strip()]
        labeled_blocks = []
        for bi, blk in enumerate(raw_blocks):
            total_blocks += 1
            act, sec, ok = resolve_chunk_label(blk, chunk_lookup, q["citations"], bi)
            if ok:
                matched_blocks += 1
            labeled_blocks.append(f"=== [Chunk {bi+1}] {act} | {sec} ===\n{blk}")
        full_ctx_display = "\n\n".join(labeled_blocks)

        vals = [qcode, q["language"], q["query"], full_ctx_display, ""]
        for ci, v in enumerate(vals, 1):
            c = ws_ctx.cell(row_num, ci, v)
            c.font = cell_font
            c.alignment = center_top if ci in (1, 2, 5) else wrap_top
            c.fill = rev_cell_fill if ci == 5 else PatternFill("solid", fgColor="FFFFFF")
            c.border = border
        ws_ctx.row_dimensions[row_num].height = min(400, max(70, full_ctx_display.count("\n") * 14 + 35))

    dv_ctx = DataValidation(type="list", formula1='"Yes,Partly,No"', allow_blank=True)
    ws_ctx.add_data_validation(dv_ctx)
    dv_ctx.add(f"E2:E{len(q_order) + 1}")

    # --- Audit sheet (90 rows) ---
    audit_headers = [
        "Item ID",
        "Language",
        "Question",
        "Answer",
        "Context link",
        "Verdict",
        "Abstention appropriate",
        "Legal inversion",
        "Wrong or unsupported number",
        "Important omission",
        "Language correct",
        "Clarity for a layperson (1-5)",
        "Notes",
    ]
    audit_widths = [11, 10, 38, 62, 14, 16, 15, 13, 16, 14, 13, 14, 34]
    for ci, (h, w) in enumerate(zip(audit_headers, audit_widths), 1):
        c = ws_audit.cell(1, ci, h)
        c.font = hdr_font
        c.fill = rev_hdr_fill if ci >= 6 else hdr_fill
        c.alignment = center_top
        c.border = border
        ws_audit.column_dimensions[openpyxl.utils.get_column_letter(ci)].width = w
    ws_audit.row_dimensions[1].height = 34
    ws_audit.freeze_panes = "E2"

    key_entries = []
    r_num = 2
    for q in q_order:
        qcode = q["_qcode"]
        qid = q["query_id"]
        perm = perm_by_qid[qid]
        ctx_row = ctx_row_by_qcode[qcode]
        alt_fill = PatternFill("solid", fgColor="F8FAFC" if int(qcode[1:]) % 2 == 0 else "FFFFFF")

        for label, model_tag in zip(LABELS, perm):
            item_id = f"{qcode}-{label}"
            exact_ans = ans_by_mq[(model_tag, qid)]

            c1 = ws_audit.cell(r_num, 1, item_id)
            c2 = ws_audit.cell(r_num, 2, q["language"])
            c3 = ws_audit.cell(r_num, 3, q["query"])
            c4 = ws_audit.cell(r_num, 4, exact_ans)
            c5 = ws_audit.cell(r_num, 5, f"Open {qcode}")
            c5.hyperlink = f"#Contexts!A{ctx_row}"

            for ci, c in enumerate((c1, c2, c3, c4, c5), 1):
                c.font = link_font if ci == 5 else (Font(name="Calibri", size=10, bold=True) if ci == 1 else cell_font)
                c.alignment = center_top if ci in (1, 2, 5) else wrap_top
                c.fill = alt_fill
                c.border = border

            for ci in range(6, 14):
                cr = ws_audit.cell(r_num, ci, "")
                cr.font = cell_font
                cr.alignment = wrap_top if ci == 13 else center_top
                cr.fill = rev_cell_fill
                cr.border = border

            lines_est = max(exact_ans.count("\n") + 1, len(exact_ans) // 75 + 1)
            ws_audit.row_dimensions[r_num].height = min(220, max(44, lines_est * 14.5 + 10))

            key_entries.append({
                "item_id": item_id,
                "q_code": qcode,
                "label": label,
                "model_tag": model_tag,
                "source_query_id": qid,
                "answer_sha256": sha256_str(exact_ans),
            })
            r_num += 1

    last_row = r_num - 1
    validations = [
        ("F", '"Faithful,Partly faithful,Unfaithful,Abstained"'),
        ("G", '"Yes,No,N.A."'),
        ("H", '"Yes,No"'),
        ("I", '"Yes,No,N.A."'),
        ("J", '"Yes,No"'),
        ("K", '"Yes,No"'),
        ("L", '"1,2,3,4,5"'),
    ]
    for col_letter, formula in validations:
        dv = DataValidation(type="list", formula1=formula, allow_blank=True)
        ws_audit.add_data_validation(dv)
        dv.add(f"{col_letter}2:{col_letter}{last_row}")

    # --- Instructions sheet ---
    format_instructions_sheet(ws_inst)

    wb.save(out_path)
    return key_entries, matched_blocks, total_blocks


def verify_blinding_and_hashes(
    xlsx_path: Path,
    ans_by_mq: dict[tuple[str, str], str],
    key_map: dict[str, dict],
) -> tuple[list[str], int]:
    wb = openpyxl.load_workbook(xlsx_path, data_only=False)
    leaks = []
    for sname in wb.sheetnames:
        ws = wb[sname]
        for r_idx, row in enumerate(ws.iter_rows(values_only=True), 1):
            for c_idx, val in enumerate(row, 1):
                if val is None:
                    continue
                low = str(val).lower()
                for term in FORBIDDEN_BLIND_TERMS:
                    if term in low:
                        # Skip instructions sheet mentioning "not try to guess" etc.
                        leaks.append(f"{xlsx_path.name}:{sname}!R{r_idx}C{c_idx} matched '{term}'")
    # Verify byte-exact SHA-256 of every single answer cell on Audit sheet
    ws_audit = wb["Audit"]
    verified = 0
    for row in ws_audit.iter_rows(min_row=2, max_col=4, values_only=True):
        item_id, _lang, _q, ans = row
        k = key_map[item_id]
        src = ans_by_mq[(k["model_tag"], k["source_query_id"])]
        got = "" if ans is None else str(ans)
        # Note: openpyxl converts \r\n -> \n? Check exact raw equality!
        if sha256_str(got) != sha256_str(src):
            raise AssertionError(
                f"HASH MISMATCH for {item_id} ({k['model_tag']} / {k['source_query_id']}): "
                f"got len={len(got)} src len={len(src)}"
            )
        verified += 1
    return leaks, verified


def main() -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    frozen = [json.loads(l) for l in FROZEN_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    raw_results = [json.loads(l) for l in RESULTS_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]

    ans_by_mq: dict[tuple[str, str], str] = {}
    for r in raw_results:
        if r.get("model_tag") in MODELS and r.get("error") is None:
            ans_by_mq[(r["model_tag"], r["query_id"])] = r["answer"]

    selected, strata = select_30_questions(frozen, SEED)

    # Assign stable Q01..Q30 codes and fixed per-question A/B/C model permutations
    rng_perm = random.Random(SEED + 1)
    perm_by_qid: dict[str, list[str]] = {}
    for i, q in enumerate(selected, 1):
        q["_qcode"] = f"Q{i:02d}"
        perm = list(MODELS)
        rng_perm.shuffle(perm)
        perm_by_qid[q["query_id"]] = perm

    # Different question orders for Reviewer A and Reviewer B
    order_a = list(selected)
    order_b = list(selected)
    random.Random(SEED + 101).shuffle(order_a)
    random.Random(SEED + 202).shuffle(order_b)
    assert [q["_qcode"] for q in order_a] != [q["_qcode"] for q in order_b]

    chunk_lookup = build_chunk_metadata_lookup()
    key_a, m_blk, t_blk = write_reviewer_workbook(REV_A_XLSX, order_a, perm_by_qid, ans_by_mq, chunk_lookup)
    key_b, _, _ = write_reviewer_workbook(REV_B_XLSX, order_b, perm_by_qid, ans_by_mq, chunk_lookup)

    key_map = {e["item_id"]: e for e in key_a}
    assert {e["item_id"] for e in key_a} == {e["item_id"] for e in key_b}
    for e in key_b:
        assert key_map[e["item_id"]]["model_tag"] == e["model_tag"]
        assert key_map[e["item_id"]]["source_query_id"] == e["source_query_id"]

    # Blinding grep + byte-exact SHA-256 verification on BOTH files
    leaks_a, ver_a = verify_blinding_and_hashes(REV_A_XLSX, ans_by_mq, key_map)
    leaks_b, ver_b = verify_blinding_and_hashes(REV_B_XLSX, ans_by_mq, key_map)
    all_leaks = leaks_a + leaks_b
    print(f"Blinding grep leaks: {len(all_leaks)} {all_leaks[:10]}")
    print(f"SHA-256 verified answers: reviewer_A={ver_a}/90, reviewer_B={ver_b}/90")
    print(f"Chunk metadata matched: {m_blk}/{t_blk} ({m_blk/t_blk*100:.1f}%)")
    assert len(all_leaks) == 0, f"BLINDING LEAK DETECTED: {all_leaks}"
    assert ver_a == 90 and ver_b == 90

    key_payload = {
        "seed": SEED,
        "models": MODELS,
        "labels": LABELS,
        "strata_counts": strata,
        "selected_query_ids": [q["query_id"] for q in selected],
        "reviewer_A_question_order": [q["_qcode"] for q in order_a],
        "reviewer_B_question_order": [q["_qcode"] for q in order_b],
        "items": key_map,
    }
    KEY_JSON.write_text(json.dumps(key_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Write concise README.md
    readme = f"""# NyayaSathi — 90-Answer Blind Human Faithfulness Audit

Two independent law graduates score **30 questions × 3 local models (`90` answers)** copied byte-for-byte from `experiments/eval_180_comparison/results_180.jsonl` (using `frozen_retrieval_180.jsonl` contexts). No existing files were modified and **no LLM scored or filled any verdicts**.

## Files
- `reviewer_A.xlsx` & `reviewer_B.xlsx` — identical `Item ID`s (`Q01-A`..`Q30-C`) and randomized `A/B/C` labels per question, with **different question orderings**. Each has 3 sheets: `Audit` (90 rows, dropdowns + clickable `Context link`), `Contexts` (30 rows, exact chunks in order with act/section + `Context contains the answer` dropdown), and `Instructions`.
- `audit_key.json` — separate unblinding key (`Item ID → model_tag, source_query_id, answer_sha256, seed`). **Keep hidden from reviewers until both return completed sheets.**
- `build_audit_90.py` — reproducible builder (`seed = {SEED}`).
- `score_audit.py` — unblinds completed sheets and computes per-model metrics (95% Wilson CIs), inversions (union + per reviewer), wrong numbers, abstention appropriateness, language correctness, mean clarity, Cohen's kappa, and disagreement adjudication list.

## Stratified Selection Counts (`seed = {SEED}`)
- **Total:** `{strata['total']}` questions (`90` model answers)
- **By domain:** `{strata['by_domain']}`
- **By language:** `{strata['by_language']}`
- **By query style:** `{strata['by_query_style']}`
- **By retrieval hit/miss (`citation_strict_hit_raw`):** `{strata['by_retrieval_hit_raw']}`
- **Gold answers containing number or negation/prohibition:** `{strata['num_or_negation_count']} / 30` (requirement: `≥ 12`)

### Selected Query IDs (`Q01`–`Q30`)
{chr(10).join(f"- `{q['_qcode']}`: `{q['query_id']}` ({q['domain_true']}, {q['language']}, {q['query_style']}, hit={q['citation_strict_hit_raw']}, num/neg={has_num_or_neg(q['gold_answer'])})" for q in selected)}

## Blinding & Integrity Verification
- **Blinding grep across every cell of all sheets (`reviewer_A.xlsx`, `reviewer_B.xlsx`):** **`0` leaks** (no model names, digests, latencies, token counts, similarity scores, hit/miss flags, gold answers, gold sections, or automatic flags).
- **Answer SHA-256 byte-exact check:** **`90/90`** match in `reviewer_A.xlsx` and **`90/90`** match in `reviewer_B.xlsx`.
- **Chunk metadata mapping:** **`{m_blk}/{t_blk}`** (`{m_blk/t_blk*100:.1f}%`) raw context blocks matched directly to `output/*_chunks.json`.
- **Stylistic hint caveat:** Even with labels randomized, models differ in writing style (e.g., bullet formatting, conciseness, frequency of inline section numbers). Reviewers should **not** attempt to guess which model produced an answer and should judge every answer strictly against the retrieved context.

## Running `score_audit.py`
Once both reviewers return their completed sheets:
```powershell
.\\.venv\\Scripts\\python.exe experiments\\blind_audit_90\\score_audit.py --rev-a path\\to\\reviewer_A_done.xlsx --rev-b path\\to\\reviewer_B_done.xlsx --key experiments\\blind_audit_90\\audit_key.json --out-md experiments\\blind_audit_90\\AUDIT_RESULTS.md
```
"""
    README_MD.write_text(readme, encoding="utf-8")

    print("\n=== STRATA COUNTS ===")
    print(json.dumps(strata, indent=2))
    print("SELECTED QIDS:", [q["query_id"] for q in selected])
    print("ALL AUDIT FILES BUILT & VERIFIED CLEANLY!")


if __name__ == "__main__":
    main()
