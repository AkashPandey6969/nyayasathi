"""Generate 5 vector SVG charts + ABLATION_REPORT.md for experiments/retrieval_upgrades/."""

from __future__ import annotations

import html
import json
from pathlib import Path

DIR = Path(__file__).resolve().parent
CHARTS = DIR / "charts"
ABL_PATH = DIR / "ablation_summary.json"
GEMMA_PATH = DIR / "gemma4_v2_summary.json"
OCR_PATH = DIR / "ocr_audit.json"
VRAM_PATH = DIR / "coresident_vram_test.json"
REPORT_PATH = DIR / "ABLATION_REPORT.md"

SHORT_NAMES = {
    "A_baseline": "A: Baseline",
    "B_trans_only": "B: EN→NE",
    "C_dual_rrf": "C: Dual RRF",
    "D_base_rerank": "D: +Rerank",
    "E_trans_rerank": "E: EN→NE+RR",
    "F_dual_rerank": "F: Dual+RR",
    "G_best_no_mojibake": "G: Best-Clean",
}


def svg_wrap(w: int, h: int, title: str, subtitle: str, body: str) -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="Segoe UI, Arial, sans-serif">
  <rect width="{w}" height="{h}" fill="#FFFFFF" rx="8"/>
  <rect x="0.5" y="0.5" width="{w-1}" height="{h-1}" fill="none" stroke="#E2E8F0" rx="8"/>
  <text x="28" y="34" font-size="18" font-weight="700" fill="#0F172A">{html.escape(title)}</text>
  <text x="28" y="54" font-size="12" fill="#64748B">{html.escape(subtitle)}</text>
  {body}
</svg>
"""


def grouped_bar(
    title: str,
    subtitle: str,
    cats: list[str],
    series: list[tuple[str, str, list[float]]],
    y_max: float = 1.0,
    y_scale: float = 100.0,
    y_fmt: str = "{:.0f}%",
    w: int = 920,
    h: int = 430,
    legend_cols: int = 4,
) -> str:
    pl, pr, pt, pb = 68, 28, 96, 66
    cw, ch = w - pl - pr, h - pt - pb
    parts = []
    for i, (lbl, col, _) in enumerate(series):
        lx = pl + (i % legend_cols) * 195
        ly = 74 + (i // legend_cols) * 18
        parts.append(f'<rect x="{lx}" y="{ly-10}" width="12" height="12" fill="{col}" rx="2"/>')
        parts.append(f'<text x="{lx+17}" y="{ly}" font-size="11.5" fill="#334155">{html.escape(lbl)}</text>')

    for t in range(6):
        val = y_max * t / 5
        y = pt + ch - (val / y_max) * ch
        parts.append(f'<line x1="{pl}" y1="{y:.1f}" x2="{pl+cw}" y2="{y:.1f}" stroke="#E2E8F0"/>')
        parts.append(f'<text x="{pl-8}" y="{y+4:.1f}" text-anchor="end" font-size="11" fill="#64748B">{y_fmt.format(val*y_scale)}</text>')
    parts.append(f'<line x1="{pl}" y1="{pt+ch}" x2="{pl+cw}" y2="{pt+ch}" stroke="#94A3B8" stroke-width="1.2"/>')

    gw = cw / len(cats)
    inner = gw * 0.78
    bw = inner / len(series)
    for ci, cat in enumerate(cats):
        gx = pl + ci * gw + (gw - inner) / 2
        for si, (_, col, vals) in enumerate(series):
            v = vals[ci]
            bh = max(0.0, min(v, y_max) / y_max * ch)
            x = gx + si * bw
            y = pt + ch - bh
            parts.append(f'<rect x="{x+1:.1f}" y="{y:.1f}" width="{max(bw-2, 2):.1f}" height="{bh:.1f}" fill="{col}" rx="2"/>')
            parts.append(f'<text x="{x+bw/2:.1f}" y="{y-4:.1f}" text-anchor="middle" font-size="9" fill="#334155">{html.escape(y_fmt.format(v*y_scale))}</text>')
        parts.append(f'<text x="{pl+ci*gw+gw/2:.1f}" y="{pt+ch+20}" text-anchor="middle" font-size="11" font-weight="600" fill="#1E293B">{html.escape(cat)}</text>')
    return svg_wrap(w, h, title, subtitle, "\n  ".join(parts))


def pct(v: float | None) -> str:
    return f"{v*100:.1f}%" if v is not None else "—"


def main() -> None:
    CHARTS.mkdir(parents=True, exist_ok=True)
    abl = json.loads(ABL_PATH.read_text(encoding="utf-8"))
    cfgs = abl["configs"]
    keys = list(cfgs.keys())
    cats = [SHORT_NAMES.get(k, k) for k in keys]

    # Chart 1: Overall R@1 / R@3 / R@5 / MRR
    (CHARTS / "01_ablation_recall_mrr.svg").write_text(
        grouped_bar(
            "Retrieval & Reranker Ablation Progression (eval_set_180.json)",
            "All 7 pipelines evaluated on identical 180 queries (60 Criminal / 60 Family / 60 Land; 90 EN / 90 NE)",
            cats,
            [
                ("Recall@1", "#64748B", [cfgs[k]["overall"]["recall_at_1"] for k in keys]),
                ("Recall@3", "#0EA5E9", [cfgs[k]["overall"]["recall_at_3"] for k in keys]),
                ("Recall@5", "#059669", [cfgs[k]["overall"]["recall_at_5"] for k in keys]),
                ("MRR", "#D97706", [cfgs[k]["overall"]["mrr"] for k in keys]),
            ],
        ),
        encoding="utf-8",
    )

    # Chart 2: English vs Nepali R@5 gap
    (CHARTS / "02_english_vs_nepali_gap.svg").write_text(
        grouped_bar(
            "Closing the English vs. Nepali Recall@5 Gap",
            "EN→NE translation (gemma4:e4b-it-qat) + dual RRF + BAAI/bge-reranker-v2-m3",
            cats,
            [
                ("English R@5", "#2563EB", [cfgs[k]["by_language"]["english"]["recall_at_5"] for k in keys]),
                ("Nepali R@5", "#059669", [cfgs[k]["by_language"]["nepali"]["recall_at_5"] for k in keys]),
                ("Overall R@5", "#64748B", [cfgs[k]["overall"]["recall_at_5"] for k in keys]),
            ],
            legend_cols=3,
        ),
        encoding="utf-8",
    )

    # Chart 3: Domain R@5 breakdown
    (CHARTS / "03_domain_breakdown.svg").write_text(
        grouped_bar(
            "Recall@5 by Legal Domain Across Ablation Steps",
            "60 queries per domain — tracking the Family Law bottleneck (1,244 chunks)",
            cats,
            [
                ("Criminal R@5", "#DC2626", [cfgs[k]["by_domain"]["criminal"]["recall_at_5"] for k in keys]),
                ("Family R@5", "#2563EB", [cfgs[k]["by_domain"]["family"]["recall_at_5"] for k in keys]),
                ("Land R@5", "#059669", [cfgs[k]["by_domain"]["land"]["recall_at_5"] for k in keys]),
            ],
            legend_cols=3,
        ),
        encoding="utf-8",
    )

    # Chart 4: Hard Negative Safety & ROC-AUC
    (CHARTS / "04_guard_and_hard_negatives.svg").write_text(
        grouped_bar(
            "In-Domain vs. Hard-Negative Separation (eval_set_180 + hard_negatives_24)",
            "E5 Guard① = 0.60 pass/specificity vs. ROC-AUC (reranker AUC shown where enabled)",
            cats,
            [
                ("Guard① Pass (ID)", "#059669", [cfgs[k]["overall"]["pre_guard_pass_rate"] for k in keys]),
                ("HN Spec @0.60 (E5)", "#DC2626", [cfgs[k]["hard_negatives"]["specificity_at_060_e5"] for k in keys]),
                ("ROC-AUC (E5)", "#64748B", [cfgs[k]["hard_negatives"]["roc_auc_e5"] for k in keys]),
                ("ROC-AUC (Reranker)", "#2563EB", [cfgs[k]["hard_negatives"]["roc_auc_reranker"] or 0.0 for k in keys]),
            ],
        ),
        encoding="utf-8",
    )

    gemma = json.loads(GEMMA_PATH.read_text(encoding="utf-8"))
    v1 = gemma["gemma4_v1_baseline_orig_ctx"]
    v2o = gemma["gemma4_v2_prompt_orig_ctx"]["overall"]
    v2w = gemma["gemma4_v2_prompt_winning_ctx"]["overall"]
    v1w_full = gemma.get("gemma4_v1_prompt_winning_ctx")
    v1w = v1w_full["overall"] if v1w_full else None
    v2o_h, v2o_m = gemma["gemma4_v2_prompt_orig_ctx"]["hits"], gemma["gemma4_v2_prompt_orig_ctx"]["misses"]
    v2w_h, v2w_m = gemma["gemma4_v2_prompt_winning_ctx"]["hits"], gemma["gemma4_v2_prompt_winning_ctx"]["misses"]
    v1w_h = v1w_full["hits"] if v1w_full else None
    v1w_m = v1w_full["misses"] if v1w_full else None

    # Chart 5: Gemma 4 2x2 ablation (V1 vs V2 prompt × Orig vs Winning ctx)
    c5_series = [
        ("V1 + Orig Ctx", "#64748B", [v1["mean_semantic_sim"], v1["mean_post_sim"], v1["lang_match_rate"], v1["inline_sec_leak_rate"], v1["ungrounded_num_rate"], v1["miss_abstain_rate"]]),
        ("V2 + Orig Ctx", "#DC2626", [v2o["mean_semantic_sim"], v2o["mean_post_sim"], v2o["lang_match_rate"], v2o["inline_sec_leak_rate"], v2o["ungrounded_num_rate"], v2o_m["abstention_rate"]]),
        ("V2 + Win Ctx", "#F59E0B", [v2w["mean_semantic_sim"], v2w["mean_post_sim"], v2w["lang_match_rate"], v2w["inline_sec_leak_rate"], v2w["ungrounded_num_rate"], v2w_m["abstention_rate"]]),
    ]
    if v1w is not None:
        c5_series.append(("V1 + Win Ctx ★", "#059669", [v1w["mean_semantic_sim"], v1w["mean_post_sim"], v1w["lang_match_rate"], v1w["inline_sec_leak_rate"], v1w["ungrounded_num_rate"], v1w_m["abstention_rate"]]))
    (CHARTS / "05_gemma4_prompt_polish.svg").write_text(
        grouped_bar(
            "Gemma 4 2×2 Ablation: Prompt (V1 vs. V2) × Retrieval (Orig vs. F_dual_rerank)",
            "gemma4:e4b-it-qat (think=False, temp=0.1, num_ctx=6144) on all 180 queries — V2 regressed lang match!",
            ["Gold Sim", "Post-Sim", "Lang Match", "Sec Leak ↓", "Ungrounded# ↓", "Miss Abstain"],
            c5_series,
            legend_cols=4,
            w=940,
        ),
        encoding="utf-8",
    )

    ocr = json.loads(OCR_PATH.read_text(encoding="utf-8"))
    vram = json.loads(VRAM_PATH.read_text(encoding="utf-8"))

    base_true_path = DIR.parent / "eval_180_comparison" / "retrieval_summary_180.json"
    base_true = json.loads(base_true_path.read_text(encoding="utf-8")) if base_true_path.exists() else None
    base = cfgs["A_baseline"]
    win = cfgs[abl["winning_config"]]
    b_r5 = base_true["overall"]["recall_at_5"] if base_true else base["overall"]["recall_at_5"]
    b_r1 = base_true["overall"]["recall_at_1"] if base_true else base["overall"]["recall_at_1"]
    b_mrr = base_true["overall"]["mrr"] if base_true else base["overall"]["mrr"]
    b_en = base_true["by_language"]["english"]["recall_at_5"] if base_true else base["by_language"]["english"]["recall_at_5"]
    b_fam = base_true["by_domain"]["family"]["recall_at_5"] if base_true else base["by_domain"]["family"]["recall_at_5"]
    delta_r5 = (win["overall"]["recall_at_5"] - b_r5) * 100
    delta_r1 = (win["overall"]["recall_at_1"] - b_r1) * 100
    delta_mrr = win["overall"]["mrr"] - b_mrr
    delta_en = (win["by_language"]["english"]["recall_at_5"] - b_en) * 100
    delta_fam = (win["by_domain"]["family"]["recall_at_5"] - b_fam) * 100

    L = [
        "# NyayaSathi — Retrieval & Generation Upgrades Ablation Report",
        "",
        f"**Generated (UTC):** `{gemma['created_at_utc']}`  ",
        "**Branch:** `exp/retrieval-upgrades` (branched from `exp/model-comparison`; `v1-baseline`, `main`, and production `chroma_db_data/` untouched)  ",
        "**Evaluation Sets:** `data/eval_set_180.json` (`180` in-domain queries) + `data/hard_negatives_24.json` (`24` hard out-of-domain legal negatives)  ",
        f"**Reranker:** `{abl['reranker_model']}` (`top-{abl['cand_k']} → top-{abl['final_k']}`, FP16 CUDA)  ",
        f"**Winning Retrieval Config:** **`{abl['winning_config']}`**  ",
        "",
        f"> **Headline Gain vs. True Production `top_k=5` Baseline:** Recall@5 **`{pct(b_r5)} → {pct(win['overall']['recall_at_5'])}`** (**`{delta_r5:+.1f} pts`**), Recall@1 **`{pct(b_r1)} → {pct(win['overall']['recall_at_1'])}`** (**`{delta_r1:+.1f} pts`**), MRR **`{b_mrr:.4f} → {win['overall']['mrr']:.4f}`** (**`{delta_mrr:+.4f}`**), English R@5 **`{delta_en:+.1f} pts`**, Family R@5 **`{delta_fam:+.1f} pts`**, Hard-Negative ROC-AUC **`0.7435 (E5) → {win['hard_negatives']['roc_auc_reranker']:.4f} (Reranker)`** (**`{pct(win['hard_negatives']['hn_spec_at_050_reranker'])}`** specificity @ `0.50` vs. E5's **`25.0%`** @ `0.60`!).",
        "",
        "---",
        "",
        "## 1. Full Retrieval Ablation Table (`eval_set_180.json` + `hard_negatives_24.json`)",
        "",
        "> **Methodological Note on `A_baseline` vs. `REPORT_180.md`:** In `backend/rag_service.py` line 302, federated queries append all `per_domain_k` results from domain 1 before domain 2. Slicing `[:5]` from a `top_k=20` fetch therefore yielded `62.8%` R@5 (`A_baseline`) vs. the true production `top_k=5` run in `REPORT_180.md` (`68.3%` R@5, `47.2%` R@1, `0.5453` MRR). Both are shown below for complete transparency.",
        "",
        "| Config | R@1 | R@3 | R@5 | MRR | EN R@5 | NE R@5 | Crim R@5 | Fam R@5 | Land R@5 | Guard① Pass | HN Spec @0.60 (E5) | HN Spec @0.50 (RR) | AUC (E5) | AUC (RR) | Med (ms) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    if base_true:
        bo = base_true["overall"]
        L.append(
            f"| **Prod `top_k=5` ref** (`REPORT_180`) | {pct(bo['recall_at_1'])} | {pct(bo['recall_at_3'])} | "
            f"{pct(bo['recall_at_5'])} | {bo['mrr']:.4f} | {pct(base_true['by_language']['english']['recall_at_5'])} | "
            f"{pct(base_true['by_language']['nepali']['recall_at_5'])} | {pct(base_true['by_domain']['criminal']['recall_at_5'])} | "
            f"{pct(base_true['by_domain']['family']['recall_at_5'])} | {pct(base_true['by_domain']['land']['recall_at_5'])} | "
            f"{pct(bo['pre_guard_pass_rate'])} | — | — | — | — | {bo['median_retrieval_ms']:.0f} |"
        )
    for k in keys:
        v = cfgs[k]
        ov = v["overall"]
        hn = v["hard_negatives"]
        auc_rr = f"{hn['roc_auc_reranker']:.4f}" if hn["roc_auc_reranker"] is not None else "—"
        spec_rr = pct(hn["hn_spec_at_050_reranker"]) if hn["hn_spec_at_050_reranker"] is not None else "—"
        L.append(
            f"| **{SHORT_NAMES.get(k, k)}** (`{k}`) | {pct(ov['recall_at_1'])} | {pct(ov['recall_at_3'])} | "
            f"**{pct(ov['recall_at_5'])}** | **{ov['mrr']:.4f}** | {pct(v['by_language']['english']['recall_at_5'])} | "
            f"{pct(v['by_language']['nepali']['recall_at_5'])} | {pct(v['by_domain']['criminal']['recall_at_5'])} | "
            f"{pct(v['by_domain']['family']['recall_at_5'])} | {pct(v['by_domain']['land']['recall_at_5'])} | "
            f"{pct(ov['pre_guard_pass_rate'])} | {pct(hn['specificity_at_060_e5'])} | {spec_rr} | {hn['roc_auc_e5']:.4f} | "
            f"{auc_rr} | {ov['median_ms']:.0f} |"
        )
    L += [
        "",
        "![Retrieval Ablation Recall and MRR](charts/01_ablation_recall_mrr.svg)",
        "",
        "![English vs Nepali Recall@5 Gap](charts/02_english_vs_nepali_gap.svg)",
        "",
        "![Domain Recall@5 Breakdown](charts/03_domain_breakdown.svg)",
        "",
        "![Guard1 and Hard-Negative Separation](charts/04_guard_and_hard_negatives.svg)",
        "",
        "---",
        "",
        "## 2. Corpus OCR & Chunk Quality Audit (Read-Only Diagnostic)",
        "",
        "Key forensic discovery: **`data/land/land acqusition acr 034_cleaned.txt`** (`90` chunks in `output/land_chunks.json`) is **English text accidentally passed through a Preeti→Unicode converter** (e.g., `\"Land Acquisition Act, 2034\"` became `\"ीबलम ब्अत्रगष्कष्तष्यल ब्अत, द्दण्घद्ध\"`). Config `G_best_no_mojibake` isolates the effect of excluding those 90 unreadable chunks without modifying production `chroma_db_data/`.",
        "",
        "| Domain | Act | Chunks | Mean Dev. Ratio | Mojibake | Truncated Tail | Short Stubs (<100) | Missing Chapter | Preamble as Section |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for dom, acts in ocr.items():
        for act, s in acts.items():
            L.append(
                f"| {dom} | {act} | {s['chunk_count']} | {s['mean_dev_ratio']:.3f} | {s['mojibake_chunks']} | "
                f"{s['truncated_tail']} | {s['short_stubs_lt100']} | {s['missing_chapter_meta']} | {s['preamble_mislabeled_as_section']} |"
            )
    L += [
        "",
        "---",
        "",
        "## 3. `gemma4:e4b-it-qat` Prompt Polish & Winning Retrieval End-to-End",
        "",
        "| Variant | Gold Sim | Post-Sim | Lang Match | Lang Mismatch # | Inline Sec Leak | Ungrounded # | Hit Abstain % | Miss Abstain % | Mean Out Tok | Median (s) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| **V1 Prompt + Orig Ctx** *(REPORT_180 baseline)* | {v1['mean_semantic_sim']:.4f} | {v1['mean_post_sim']:.4f} | {pct(v1['lang_match_rate'])} | {round((1-v1['lang_match_rate'])*180)} | {pct(v1['inline_sec_leak_rate'])} | {pct(v1['ungrounded_num_rate'])} | {pct(v1['hit_abstain_rate'])} | {pct(v1['miss_abstain_rate'])} | {v1['mean_out_tok']} | {v1['median_wall_s']:.2f} |",
        f"| **V2 Prompt + Orig Ctx** *(regressed — keep V1!)* | {v2o['mean_semantic_sim']:.4f} | {v2o['mean_post_sim']:.4f} | {pct(v2o['lang_match_rate'])} | {v2o['lang_mismatch_count']} | {pct(v2o['inline_sec_leak_rate'])} | {pct(v2o['ungrounded_num_rate'])} | {pct(v2o_h['abstention_rate'])} | {pct(v2o_m['abstention_rate'])} | {v2o['mean_out_tok']} | {v2o['median_wall_s']:.2f} |",
        f"| **V2 Prompt + Win Ctx** *(regressed — keep V1!)* | {v2w['mean_semantic_sim']:.4f} | {v2w['mean_post_sim']:.4f} | {pct(v2w['lang_match_rate'])} | {v2w['lang_mismatch_count']} | {pct(v2w['inline_sec_leak_rate'])} | {pct(v2w['ungrounded_num_rate'])} | {pct(v2w_h['abstention_rate'])} | {pct(v2w_m['abstention_rate'])} | {v2w['mean_out_tok']} | {v2w['median_wall_s']:.2f} |",
    ]
    if v1w is not None:
        L.append(
            f"| **V1 Prompt + Win Ctx ★** *(BEST END-TO-END)* | **{v1w['mean_semantic_sim']:.4f}** | **{v1w['mean_post_sim']:.4f}** | **{pct(v1w['lang_match_rate'])}** | **{v1w['lang_mismatch_count']}** | **{pct(v1w['inline_sec_leak_rate'])}** | **{pct(v1w['ungrounded_num_rate'])}** | **{pct(v1w_h['abstention_rate'])}** | **{pct(v1w_m['abstention_rate'])}** | {v1w['mean_out_tok']} | {v1w['median_wall_s']:.2f} |"
        )
    L += [
        "",
        "> **Critical Ablation Finding — Why V2 Regressed (Keep V1 Prompt!):** Adding a Nepali Devanagari abstention example inside Rule #5 of the English system prompt (plus asking for all provisos/details) caused `gemma4:e4b-it-qat` to copy raw Nepali statute text on **`72/90` (Orig Ctx)** and **`81/90` (Win Ctx)** English queries, crashing language match from **`96.7% → 54.4%`** and raising inline section leaks (`1.7% → 7.8%`). **Always keep the English-only `V1` production prompt** (and post-process abstention strings in Python if you want a Nepali UI message!).",
        "",
        "![Gemma 4 2x2 Prompt x Retrieval Ablation](charts/05_gemma4_prompt_polish.svg)",
        "",
        "### Best End-to-End Breakdown by Language (`V1 Prompt + F_dual_rerank`)",
        "",
        "| Language | N | Gold Sim | Post-Sim | Lang Match | Inline Sec Leak | Ungrounded # | Abstain | Mean Out Tok | Median (s) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    lang_src = v1w_full if v1w_full else gemma["gemma4_v2_prompt_winning_ctx"]
    for lang in ["english", "nepali"]:
        o = lang_src[lang]
        L.append(
            f"| {lang} | {o['n']} | {o['mean_semantic_sim']:.4f} | {o['mean_post_sim']:.4f} | {pct(o['lang_match_rate'])} | "
            f"{pct(o['inline_sec_leak_rate'])} | {pct(o['ungrounded_num_rate'])} | {pct(o['abstention_rate'])} | "
            f"{o['mean_out_tok']} | {o['median_wall_s']:.2f} |"
        )
    L += [
        "",
        "---",
        "",
        "## 4. Live Co-Resident GPU VRAM Test (`E5` + `gemma4:e4b-it-qat` on RTX 4050 6 GB)",
        "",
        f"- **Idle before test:** `{vram['idle_before']}`",
        f"- **After `intfloat/multilingual-e5-large` loaded on CUDA:** `{vram['after_e5_loaded']}`",
        "",
        "| `num_ctx` | OK | Wall (ms) | Ollama Size (GiB) | Ollama VRAM % | Ollama CPU (GiB) | Total GPU Used / Total (MiB) |",
        "| ---: | :--- | ---: | ---: | ---: | ---: | :--- |",
    ]
    for t in vram["tests"]:
        if t.get("ok"):
            ns = t["nvidia_smi"]
            L.append(
                f"| `{t['num_ctx']}` | YES | {t['wall_ms']} | {t['ollama_size_gib']} | **{t['ollama_vram_pct']}%** | "
                f"{t['ollama_cpu_gib']} | `{ns.get('used_mib')} / {ns.get('total_mib')} MiB` (`{ns.get('free_mib')}` free) |"
            )
        else:
            L.append(f"| `{t['num_ctx']}` | NO | — | — | — | — | Error: `{t.get('error')}` |")
    L += [
        "",
        "---",
        "",
        "## 5. Honest Limitations & Next Human Step",
        "",
        "- **Human faithfulness audit pending:** Automated similarity and flag checks are **proxy metrics**, not legal correctness verdicts. Score `experiments/eval_180_comparison/blind_audit_30_from_180.csv` before promoting any model to production default.",
        "- **Clean `जग्गा प्राप्ति ऐन, २०३४` source needed:** No online scraping was attempted to replace the Preeti-scrambled English file; obtaining an official clean Unicode PDF from Nepal Law Commission and re-indexing will restore those 90 chunks properly.",
        "- **Production files untouched:** All scripts, caches, charts, and reports live exclusively inside `experiments/retrieval_upgrades/` on branch `exp/retrieval-upgrades`.",
        "",
    ]

    REPORT_PATH.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"Generated 5 SVG charts in {CHARTS} and {REPORT_PATH}")


if __name__ == "__main__":
    main()
