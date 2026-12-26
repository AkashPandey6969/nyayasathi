"""Generate publication-grade SVG charts + comprehensive REPORT_180.md.

Zero external plotting dependencies (pure crisp vector SVG).
Reads:
  - retrieval_summary_180.json
  - metrics_summary_180.json
  - scored_results_180.jsonl
Outputs:
  - charts/01_retrieval_baseline_180.svg
  - charts/02_latency_comparison.svg
  - charts/03_semantic_similarity.svg
  - charts/04_quality_flags_breakdown.svg
  - charts/05_domain_language_heatmap.svg
  - charts/06_memory_vram_profile.svg
  - REPORT_180.md
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

DIR = Path(__file__).resolve().parent
CHARTS = DIR / "charts"
RETR_PATH = DIR / "retrieval_summary_180.json"
METRICS_PATH = DIR / "metrics_summary_180.json"
SCORED_PATH = DIR / "scored_results_180.jsonl"
REPORT_PATH = DIR / "REPORT_180.md"

PALETTE = {
    "qwen2.5:3b": "#64748B",        # slate
    "gemma4:e4b-it-qat": "#2563EB", # royal blue
    "qwen3.5:4b": "#059669",        # emerald
    "qwen3.5:9b": "#D97706",        # amber
}

DOMAIN_COLORS = {
    "criminal": "#DC2626",
    "family": "#2563EB",
    "land": "#059669",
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


def grouped_bar_svg(
    title: str,
    subtitle: str,
    categories: list[str],
    series: list[tuple[str, str, list[float]]],
    y_max: float,
    y_fmt: str = "{:.0f}%",
    y_scale: float = 100.0,
    y_ticks: int = 5,
    w: int = 860,
    h: int = 420,
    legend_cols: int = 4,
) -> str:
    pl, pr, pt, pb = 68, 28, 92, 66
    cw = w - pl - pr
    ch = h - pt - pb
    parts = []

    # Legend
    lx0 = pl
    for i, (label, color, _) in enumerate(series):
        col = i % legend_cols
        row = i // legend_cols
        lx = lx0 + col * 190
        ly = 74 + row * 18
        parts.append(f'<rect x="{lx}" y="{ly-10}" width="12" height="12" fill="{color}" rx="2"/>')
        parts.append(f'<text x="{lx+17}" y="{ly}" font-size="11.5" fill="#334155">{html.escape(label)}</text>')

    # Gridlines
    for t in range(y_ticks + 1):
        val = y_max * t / y_ticks
        y = pt + ch - (val / y_max) * ch
        parts.append(f'<line x1="{pl}" y1="{y:.1f}" x2="{pl+cw}" y2="{y:.1f}" stroke="#E2E8F0" stroke-width="1"/>')
        parts.append(f'<text x="{pl-8}" y="{y+4:.1f}" text-anchor="end" font-size="11" fill="#64748B">{y_fmt.format(val*y_scale)}</text>')

    parts.append(f'<line x1="{pl}" y1="{pt+ch}" x2="{pl+cw}" y2="{pt+ch}" stroke="#94A3B8" stroke-width="1.2"/>')

    # Bars
    n_cat = len(categories)
    n_ser = len(series)
    gw = cw / n_cat
    inner = gw * 0.76
    bw = inner / max(n_ser, 1)
    for ci, cat in enumerate(categories):
        gx = pl + ci * gw + (gw - inner) / 2
        for si, (label, color, vals) in enumerate(series):
            v = vals[ci]
            bh = max(0.0, min(v, y_max) / y_max * ch)
            x = gx + si * bw
            y = pt + ch - bh
            parts.append(f'<rect x="{x+1:.1f}" y="{y:.1f}" width="{max(bw-2, 2):.1f}" height="{bh:.1f}" fill="{color}" rx="2"/>')
            val_txt = y_fmt.format(v * y_scale)
            parts.append(f'<text x="{x+bw/2:.1f}" y="{y-4:.1f}" text-anchor="middle" font-size="9.5" fill="#334155">{html.escape(val_txt)}</text>')
        parts.append(f'<text x="{pl+ci*gw+gw/2:.1f}" y="{pt+ch+20}" text-anchor="middle" font-size="12" fill="#1E293B" font-weight="600">{html.escape(cat)}</text>')

    return svg_wrap(w, h, title, subtitle, "\n  ".join(parts))


def heatmap_svg(
    title: str,
    subtitle: str,
    rows: list[str],
    cols: list[str],
    values: list[list[float]],
    fmt: str = "{:.3f}",
    vmin: float = 0.0,
    vmax: float = 1.0,
    w: int = 860,
    h: int = 330,
) -> str:
    pl, pr, pt, pb = 155, 36, 94, 34
    cw = w - pl - pr
    ch = h - pt - pb
    cell_w = cw / len(cols)
    cell_h = ch / len(rows)
    parts = []

    def color_for(v: float) -> str:
        t = max(0.0, min(1.0, (v - vmin) / max(vmax - vmin, 1e-6)))
        # interpolate soft slate-red (#FEE2E2) -> warm amber (#FEF3C7) -> emerald (#059669)
        if t < 0.5:
            u = t / 0.5
            r = int(254 + (254 - 254) * u)
            g = int(226 + (243 - 226) * u)
            b = int(226 + (199 - 226) * u)
        else:
            u = (t - 0.5) / 0.5
            r = int(254 + (16 - 254) * u)
            g = int(243 + (185 - 243) * u)
            b = int(199 + (129 - 199) * u)
        return f"rgb({r},{g},{b})"

    for ci, col in enumerate(cols):
        cx = pl + ci * cell_w + cell_w / 2
        parts.append(f'<text x="{cx:.1f}" y="{pt-12}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#1E293B">{html.escape(col)}</text>')

    for ri, row in enumerate(rows):
        ry = pt + ri * cell_h
        parts.append(f'<text x="{pl-12}" y="{ry+cell_h/2+4:.1f}" text-anchor="end" font-size="12" font-weight="600" fill="#0F172A">{html.escape(row)}</text>')
        for ci, val in enumerate(values[ri]):
            rx = pl + ci * cell_w
            bg = color_for(val)
            txt_color = "#FFFFFF" if (val - vmin) / max(vmax - vmin, 1e-6) > 0.82 else "#0F172A"
            parts.append(f'<rect x="{rx+2:.1f}" y="{ry+2:.1f}" width="{cell_w-4:.1f}" height="{cell_h-4:.1f}" fill="{bg}" rx="4"/>')
            parts.append(f'<text x="{rx+cell_w/2:.1f}" y="{ry+cell_h/2+4:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="{txt_color}">{fmt.format(val)}</text>')

    return svg_wrap(w, h, title, subtitle, "\n  ".join(parts))


def memory_profile_svg(models: list[str], mdata: dict[str, Any], w: int = 860, h: int = 380) -> str:
    pl, pr, pt, pb = 155, 110, 92, 52
    cw = w - pl - pr
    ch = h - pt - pb
    max_gb = max(max(mdata[m]["size_gib"] for m in models), 6.0) * 1.15
    row_h = ch / len(models)
    parts = [
        '<rect x="155" y="64" width="12" height="12" fill="#2563EB" rx="2"/><text x="172" y="74" font-size="11.5" fill="#334155">GPU VRAM (GiB)</text>',
        '<rect x="295" y="64" width="12" height="12" fill="#F59E0B" rx="2"/><text x="312" y="74" font-size="11.5" fill="#334155">CPU RAM Offload (GiB)</text>',
        '<line x1="0" y1="0" x2="0" y2="0"/>',
    ]
    # Vertical gridlines + RTX 4050 6 GB reference line
    for g in range(int(max_gb) + 1):
        x = pl + (g / max_gb) * cw
        parts.append(f'<line x1="{x:.1f}" y1="{pt}" x2="{x:.1f}" y2="{pt+ch}" stroke="#E2E8F0"/>')
        parts.append(f'<text x="{x:.1f}" y="{pt+ch+18}" text-anchor="middle" font-size="11" fill="#64748B">{g} GiB</text>')

    vram_x = pl + (5.78 / max_gb) * cw  # 5921 MiB free VRAM
    parts.append(f'<line x1="{vram_x:.1f}" y1="{pt-6}" x2="{vram_x:.1f}" y2="{pt+ch}" stroke="#DC2626" stroke-dasharray="4,3" stroke-width="1.5"/>')
    parts.append(f'<text x="{vram_x:.1f}" y="{pt-10}" text-anchor="middle" font-size="10" fill="#DC2626" font-weight="600">5.78 GiB free VRAM</text>')

    for i, m in enumerate(models):
        d = mdata[m]
        y = pt + i * row_h + row_h * 0.24
        bh = row_h * 0.52
        vw = (d["vram_gib"] / max_gb) * cw
        cw_off = (d["cpu_offload_gib"] / max_gb) * cw
        parts.append(f'<text x="{pl-12}" y="{y+bh/2+4:.1f}" text-anchor="end" font-size="12.5" font-weight="700" fill="#0F172A">{html.escape(m)}</text>')
        parts.append(f'<rect x="{pl:.1f}" y="{y:.1f}" width="{vw:.1f}" height="{bh:.1f}" fill="#2563EB" rx="2"/>')
        if cw_off > 0.5:
            parts.append(f'<rect x="{pl+vw:.1f}" y="{y:.1f}" width="{cw_off:.1f}" height="{bh:.1f}" fill="#F59E0B" rx="2"/>')
        lbl = f'{d["size_gib"]:.2f} GiB ({d["vram_pct"]}% GPU) | load {d["cold_load_s"]:.1f}s'
        parts.append(f'<text x="{pl+vw+cw_off+8:.1f}" y="{y+bh/2+4:.1f}" font-size="11" fill="#334155">{html.escape(lbl)}</text>')

    return svg_wrap(
        w, h,
        f"GPU VRAM vs. CPU RAM Offload Profile (num_ctx = {mdata[models[0]].get('context_length') or 6144})",
        "RTX 4050 Laptop GPU (6,141 MiB total / 5,921 MiB free without E5) — measured via Ollama /api/ps",
        "\n  ".join(parts),
    )


def pct(v: float | None) -> str:
    return f"{v*100:.1f}%" if v is not None else "—"


def main() -> None:
    CHARTS.mkdir(parents=True, exist_ok=True)
    retr = json.loads(RETR_PATH.read_text(encoding="utf-8"))
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    models = metrics["models_order"]
    mdata = metrics["models"]

    # 1. Retrieval Baseline Chart
    ret_cats = ["Overall", "Criminal", "Family", "Land", "English", "Nepali", "Standard", "Plain Lang"]
    ret_objs = [
        retr["overall"],
        retr["by_domain"]["criminal"],
        retr["by_domain"]["family"],
        retr["by_domain"]["land"],
        retr["by_language"]["english"],
        retr["by_language"]["nepali"],
        retr["by_query_style"]["standard"],
        retr["by_query_style"]["plain_language"],
    ]
    svg1 = grouped_bar_svg(
        "Hybrid Federated Retrieval on New 180-Query Benchmark (top_k = 5)",
        "Production router + ChromaDB dense + BM25 + RRF; Guard 1 threshold = 0.60 (frozen once for all 4 LLMs)",
        ret_cats,
        [
            ("Routing Acc", "#64748B", [o["routing_accuracy"] for o in ret_objs]),
            ("Guard 1 Pass", "#0EA5E9", [o["pre_guard_pass_rate"] for o in ret_objs]),
            ("Recall@5", "#059669", [o["recall_at_5"] for o in ret_objs]),
            ("Strict Cit Hit (Prod)", "#2563EB", [o["citation_strict_hit_prod"] for o in ret_objs]),
        ],
        y_max=1.0,
        y_fmt="{:.0f}%",
        y_scale=100.0,
        w=920,
        h=420,
    )
    (CHARTS / "01_retrieval_baseline_180.svg").write_text(svg1, encoding="utf-8")

    # 2. Latency Comparison Chart (Median / Mean / P95 wall time in seconds)
    max_lat = max(mdata[m]["all_180"]["p95_wall_s"] or 1.0 for m in models) * 1.15
    ctx_len = mdata[models[0]].get("context_length") or (mdata[models[0]].get("settings") or {}).get("num_ctx") or 6144
    svg2 = grouped_bar_svg(
        "End-to-End Generation Latency by Model (180 Frozen Prompts)",
        f"Wall time per query in seconds (excluding cold model load); temperature=0.1, num_ctx={ctx_len}, num_predict=512",
        models,
        [
            ("Median (P50)", "#059669", [mdata[m]["all_180"]["median_wall_s"] or 0 for m in models]),
            ("Mean", "#2563EB", [mdata[m]["all_180"]["mean_wall_s"] or 0 for m in models]),
            ("P95", "#D97706", [mdata[m]["all_180"]["p95_wall_s"] or 0 for m in models]),
        ],
        y_max=max_lat,
        y_fmt="{:.1f}s",
        y_scale=1.0,
        w=860,
        h=420,
        legend_cols=3,
    )
    (CHARTS / "02_latency_comparison.svg").write_text(svg2, encoding="utf-8")

    # 3. Semantic Similarity & Context Grounding
    svg3 = grouped_bar_svg(
        "Semantic Similarity vs. Gold Answer & Context Grounding (180 Queries)",
        "Cosine similarity via intfloat/multilingual-e5-large (proxy metrics — not human faithfulness verdicts)",
        models,
        [
            ("Gold Sim (All)", "#2563EB", [mdata[m]["all_180"]["mean_semantic_sim"] for m in models]),
            ("Gold Sim (EN)", "#60A5FA", [mdata[m]["by_language"]["english"]["mean_semantic_sim"] for m in models]),
            ("Gold Sim (NE)", "#1D4ED8", [mdata[m]["by_language"]["nepali"]["mean_semantic_sim"] for m in models]),
            ("Context Post-Sim", "#059669", [mdata[m]["all_180"]["mean_post_sim"] for m in models]),
        ],
        y_max=1.0,
        y_fmt="{:.2f}",
        y_scale=1.0,
        w=860,
        h=420,
    )
    (CHARTS / "03_semantic_similarity.svg").write_text(svg3, encoding="utf-8")

    # 4. Automatic Quality & Policy Flags Breakdown
    flag_cats = ["Inline Sec Leak", "Ungrounded #", "Abstention", "Post-Guard <0.5", "Lang Mismatch", "Truncated"]
    flag_keys = [
        "inline_section_leak_rate",
        "ungrounded_num_flag_rate",
        "abstention_rate",
        "post_guard_warn_rate",
        "__lang_mismatch__",
        "truncation_rate",
    ]
    max_flag = 0.05
    series_flags = []
    for m in models:
        ov = mdata[m]["all_180"]
        vals = [
            round(1.0 - ov["lang_match_rate"], 4) if k == "__lang_mismatch__" else ov[k]
            for k in flag_keys
        ]
        max_flag = max(max_flag, max(vals))
        series_flags.append((m, PALETTE.get(m, "#64748B"), vals))
    y_top = min(1.0, max(0.2, max_flag * 1.18))
    svg4 = grouped_bar_svg(
        "Automatic Quality & Rule-Compliance Flag Rates (Lower Is Better)",
        "Deterministic automated checks across all 180 queries per model — review flags, not accuracy verdicts",
        flag_cats,
        series_flags,
        y_max=y_top,
        y_fmt="{:.0f}%",
        y_scale=100.0,
        w=940,
        h=430,
    )
    (CHARTS / "04_quality_flags_breakdown.svg").write_text(svg4, encoding="utf-8")

    # 5. Domain × Language Mean Semantic Similarity Heatmap
    hm_cols = ["Crim EN", "Crim NE", "Fam EN", "Fam NE", "Land EN", "Land NE"]
    hm_keys = ["criminal_english", "criminal_nepali", "family_english", "family_nepali", "land_english", "land_nepali"]
    hm_vals = [
        [mdata[m]["by_domain_language"][k]["mean_semantic_sim"] for k in hm_keys]
        for m in models
    ]
    all_v = [x for row in hm_vals for x in row]
    svg5 = heatmap_svg(
        "Domain × Language Mean Semantic Similarity vs. Gold Answer",
        "intfloat/multilingual-e5-large cosine similarity (30 queries per cell × 4 models = 720 answers)",
        models,
        hm_cols,
        hm_vals,
        fmt="{:.3f}",
        vmin=max(0.5, min(all_v) - 0.03),
        vmax=min(1.0, max(all_v) + 0.02),
    )
    (CHARTS / "05_domain_language_heatmap.svg").write_text(svg5, encoding="utf-8")

    # 6. Memory / VRAM Profile
    svg6 = memory_profile_svg(models, mdata)
    (CHARTS / "06_memory_vram_profile.svg").write_text(svg6, encoding="utf-8")

    # === BUILD REPORT_180.md ===
    ov_r = retr["overall"]
    lines = []
    lines.append("# NyayaSathi — 180-Query Multi-Model Benchmark Report")
    lines.append("")
    lines.append(f"**Generated (UTC):** `{metrics['created_at_utc']}`  ")
    lines.append(f"**Benchmark file:** `data/eval_set_180.json` (`180` new, non-overlapping queries: `60` criminal, `60` family, `60` land; `45` EN standard, `45` EN plain-language, `45` NE standard, `45` NE plain-language)  ")
    lines.append(f"**Retrieval setup (frozen once for all models):** `{retr['retrieval_mode']}`, `top_k={retr['top_k']}`, Guard ① threshold = `{retr['pre_guard_threshold']}`  ")
    lines.append(f"**Generation settings (identical across models):** `temperature=0.1`, `seed=42`, `num_ctx={ctx_len}`, `num_predict=512`, `timeout=300s`, `think=False` (for `qwen3.5` / `gemma4`)  ")
    lines.append(f"**Hardware:** `NVIDIA GeForce RTX 4050 Laptop GPU` (`6,141 MiB` total / `5,921 MiB` free with E5 unloaded), `15.31 GiB` system RAM  ")
    lines.append("")
    lines.append("> **Important Methodological Note:** Semantic similarity, context post-similarity, inline section checks, and ungrounded-number flags are **automated proxy/review metrics**. They **do not replace human legal faithfulness auditing** (a stratified 30-query blind sheet `blind_audit_30_from_180.csv` with separate `blind_audit_key_30_from_180.json` is ready for human verification).")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 1. Retrieval Baseline on the 180 New Queries (Frozen Inputs)")
    lines.append("")
    lines.append("Retrieval ran **once** so all 4 LLMs received **byte-identical** prompts and retrieved legal text.")
    lines.append("")
    lines.append("| Slice | N | Routing Acc | Guard ① Pass | Recall@1 | Recall@3 | Recall@5 | MRR | Strict Hit (Prod) | Strict Hit (Raw) | Mean Rel. | Median Latency |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for label, obj in [
        ("**Overall**", retr["overall"]),
        ("Criminal", retr["by_domain"]["criminal"]),
        ("Family", retr["by_domain"]["family"]),
        ("Land", retr["by_domain"]["land"]),
        ("English", retr["by_language"]["english"]),
        ("Nepali", retr["by_language"]["nepali"]),
        ("Standard", retr["by_query_style"]["standard"]),
        ("Plain Language", retr["by_query_style"]["plain_language"]),
    ]:
        lines.append(
            f"| {label} | {obj['n']} | {pct(obj['routing_accuracy'])} | {pct(obj['pre_guard_pass_rate'])} | "
            f"{pct(obj['recall_at_1'])} | {pct(obj['recall_at_3'])} | {pct(obj['recall_at_5'])} | "
            f"{obj['mrr']:.4f} | {pct(obj['citation_strict_hit_prod'])} | {pct(obj['citation_strict_hit_raw'])} | "
            f"{obj['mean_relevance_score']:.4f} | {obj['median_retrieval_ms']:.0f} ms |"
        )
    lines.append("")
    lines.append("![Retrieval Baseline on 180 Queries](charts/01_retrieval_baseline_180.svg)")
    lines.append("")
    lines.append(f"- **Failed Guard ① (`< 0.60`):** `{len(retr['failed_pre_guard_ids'])}` / `180` queries")
    lines.append(f"- **Routing misses:** `{len(retr['failed_routing_ids'])}` / `180` queries")
    lines.append(f"- **Missed Recall@5:** `{len(retr['missed_recall5_ids'])}` / `180` queries")
    lines.append(f"- **Prompt length range:** `{retr['prompt_chars_min']}` – `{retr['prompt_chars_max']}` chars (context `{retr['context_chars_min']}` – `{retr['context_chars_max']}` chars)")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 2. Overall LLM Comparison (All 180 Frozen Prompts)")
    lines.append("")
    lines.append("| Model | Digest | Size (GiB) | GPU % | Cold Load | Median (s) | Mean (s) | P95 (s) | Tok/s | Mean Gold Sim | Mean Post-Sim | Lang Match | Inline Sec Leak | Ungrounded # | Abstain | Post-Guard Warn | Trunc | Err |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for m in models:
        md = mdata[m]
        ov = md["all_180"]
        lines.append(
            f"| **`{m}`** | `{str(md['digest'])[:10]}` | {md['size_gib']:.2f} | {md['vram_pct']}% | {md['cold_load_s']:.1f}s | "
            f"{ov['median_wall_s']:.2f} | {ov['mean_wall_s']:.2f} | {ov['p95_wall_s']:.2f} | {ov['mean_tok_per_s'] or 0:.1f} | "
            f"{ov['mean_semantic_sim']:.4f} | {ov['mean_post_sim']:.4f} | {pct(ov['lang_match_rate'])} | "
            f"{pct(ov['inline_section_leak_rate'])} | {pct(ov['ungrounded_num_flag_rate'])} | {pct(ov['abstention_rate'])} | "
            f"{pct(ov['post_guard_warn_rate'])} | {pct(ov['truncation_rate'])} | {pct(ov['error_rate'])} |"
        )
    lines.append("")
    lines.append("![Latency Comparison](charts/02_latency_comparison.svg)")
    lines.append("")
    lines.append("![Semantic Similarity and Grounding](charts/03_semantic_similarity.svg)")
    lines.append("")
    lines.append("![Automatic Quality and Policy Flags](charts/04_quality_flags_breakdown.svg)")
    lines.append("")
    lines.append("![Memory and VRAM Profile](charts/06_memory_vram_profile.svg)")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 3. Exact Flag Counts (out of 180 Queries per Model)")
    lines.append("")
    lines.append("| Model | Errors | Empty | Truncated | Thinking Leak | Lang Mismatch | Inline Sec Leak | Ungrounded # | Abstention | Repetition Loop | Post-Guard <0.50 |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for m in models:
        c = mdata[m]["all_180"]["counts"]
        lines.append(
            f"| **`{m}`** | {c['errors']} | {c['empty']} | {c['truncated']} | {c['thinking_leak']} | "
            f"{c['lang_mismatch']} | {c['inline_section_leak']} | {c['ungrounded_num']} | {c['abstention']} | "
            f"{c['repetition_loop']} | {c['post_guard_warn']} |"
        )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 4. Performance Breakdown by Language, Style & Domain")
    lines.append("")
    lines.append("### 4.1 By Language (90 English / 90 Nepali)")
    lines.append("")
    lines.append("| Model | Language | Gold Sim | Post-Sim | Lang Match | Inline Sec Leak | Ungrounded # | Abstain | Mean Prompt Tok | Max Prompt Tok | Mean Out Tok | Median (s) |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for m in models:
        for l in ["english", "nepali"]:
            o = mdata[m]["by_language"][l]
            lines.append(
                f"| `{m}` | {l} | {o['mean_semantic_sim']:.4f} | {o['mean_post_sim']:.4f} | {pct(o['lang_match_rate'])} | "
                f"{pct(o['inline_section_leak_rate'])} | {pct(o['ungrounded_num_flag_rate'])} | {pct(o['abstention_rate'])} | "
                f"{o['mean_prompt_tok']} | {o['max_prompt_tok']} | {o['mean_out_tok']} | {o['median_wall_s']:.2f} |"
            )
    lines.append("")
    lines.append("### 4.2 By Query Style (90 Standard / 90 Plain-Language)")
    lines.append("")
    lines.append("| Model | Style | Gold Sim | Post-Sim | Lang Match | Inline Sec Leak | Ungrounded # | Abstain | Median (s) |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for m in models:
        for s in ["standard", "plain_language"]:
            o = mdata[m]["by_query_style"][s]
            lines.append(
                f"| `{m}` | {s} | {o['mean_semantic_sim']:.4f} | {o['mean_post_sim']:.4f} | {pct(o['lang_match_rate'])} | "
                f"{pct(o['inline_section_leak_rate'])} | {pct(o['ungrounded_num_flag_rate'])} | {pct(o['abstention_rate'])} | {o['median_wall_s']:.2f} |"
            )
    lines.append("")
    lines.append("### 4.3 By Domain (60 Criminal / 60 Family / 60 Land)")
    lines.append("")
    lines.append("| Model | Domain | Gold Sim | Post-Sim | Lang Match | Inline Sec Leak | Ungrounded # | Abstain | Median (s) |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for m in models:
        for d in ["criminal", "family", "land"]:
            o = mdata[m]["by_domain"][d]
            lines.append(
                f"| `{m}` | {d} | {o['mean_semantic_sim']:.4f} | {o['mean_post_sim']:.4f} | {pct(o['lang_match_rate'])} | "
                f"{pct(o['inline_section_leak_rate'])} | {pct(o['ungrounded_num_flag_rate'])} | {pct(o['abstention_rate'])} | {o['median_wall_s']:.2f} |"
            )
    lines.append("")
    lines.append("### 4.4 Domain × Language Heatmap")
    lines.append("")
    lines.append("![Domain x Language Semantic Similarity Heatmap](charts/05_domain_language_heatmap.svg)")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 5. Retrieval-Hit vs. Retrieval-Miss Behavior (Abstention Calibration)")
    lines.append("")
    lines.append("When the gold section is **retrieved** vs. **missed**, a grounded model should answer on hits and abstain more often on misses.")
    lines.append("")
    lines.append("| Model | Gold Hit (N) | Hit Gold Sim | Hit Abstain % | Gold Miss (N) | Miss Abstain % | Guard① Passed (N) | Guard① Gold Sim |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for m in models:
        hit = mdata[m]["citation_hit_raw"]
        miss = mdata[m]["citation_miss_raw"]
        gp = mdata[m]["guard1_passed"]
        lines.append(
            f"| **`{m}`** | {hit['n']} | {hit['mean_semantic_sim']:.4f} | {pct(hit['abstention_rate'])} | "
            f"{miss['n']} | {pct(miss['abstention_rate'])} | {gp['n']} | {gp['mean_semantic_sim']:.4f} |"
        )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 6. Reproducibility & Artifacts")
    lines.append("")
    lines.append(f"- **Benchmark SHA-256:** `{retr['eval_sha256']}`")
    lines.append(f"- **Frozen inputs SHA-256:** `{retr['frozen_jsonl_sha256']}`")
    lines.append(f"- **Production prompt SHA-256:** `{retr['prompt_template_sha256']}`")
    lines.append("- **Raw data & scripts (`experiments/eval_180_comparison/`):**")
    lines.append("  - `freeze_retrieval_180.py` / `frozen_retrieval_180.jsonl` / `retrieval_summary_180.json`")
    lines.append("  - `run_eval_180.py` / `results_180.jsonl` / `load_times_180.jsonl`")
    lines.append("  - `score_eval_180.py` / `scored_results_180.jsonl` / `metrics_summary_180.json`")
    lines.append("  - `blind_audit_30_from_180.csv` & `blind_audit_key_30_from_180.json` (ready for human faithfulness scoring)")
    lines.append("  - `generate_report_180.py` / `charts/*.svg` / `REPORT_180.md`")
    lines.append("")
    lines.append("### Exact Commands")
    lines.append("```powershell")
    lines.append(".\\.venv\\Scripts\\python.exe experiments\\eval_180_comparison\\freeze_retrieval_180.py")
    lines.append(".\\.venv\\Scripts\\python.exe experiments\\eval_180_comparison\\run_eval_180.py --num-ctx 6144")
    lines.append(".\\.venv\\Scripts\\python.exe experiments\\eval_180_comparison\\score_eval_180.py")
    lines.append(".\\.venv\\Scripts\\python.exe experiments\\eval_180_comparison\\generate_report_180.py")
    lines.append("```")
    lines.append("")

    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Generated 6 SVG charts in {CHARTS} and report at {REPORT_PATH}")


if __name__ == "__main__":
    main()
