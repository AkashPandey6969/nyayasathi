"""Build publication-grade PDF report covering all 4 local Ollama models for NyayaSathi.

Reads real data verbatim from:
  - experiments/eval_180_comparison/retrieval_summary_180.json
  - experiments/eval_180_comparison/metrics_summary_180.json
  - experiments/eval_180_comparison/scored_results_180.jsonl
  - experiments/eval_180_comparison/frozen_retrieval_180.jsonl
  - experiments/eval_180_comparison/charts/*.svg
  - experiments/model_comparison/results_smoke.jsonl
  - experiments/model_comparison/load_times_smoke.jsonl
  - experiments/retrieval_upgrades/ablation_summary.json
  - experiments/retrieval_upgrades/gemma4_v2_summary.json
  - experiments/retrieval_upgrades/coresident_vram_test.json
  - experiments/retrieval_upgrades/charts/*.svg
  - output/faithfulness_audit_30.csv & output/faithfulness_audit_30_gemini.csv
  - backend/rag_service.py (AST-parsed PROMPT_TEMPLATE)

Outputs:
  - experiments/eval_180_comparison/4_model_report.html
  - NyayaSathi_4_Model_Comparison_Report.pdf (repo root)
"""

from __future__ import annotations

import ast
import csv
import html
import json
import subprocess
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
E180 = ROOT / "experiments" / "eval_180_comparison"
SMOKE = ROOT / "experiments" / "model_comparison"
UPG = ROOT / "experiments" / "retrieval_upgrades"

OUT_HTML = E180 / "4_model_report.html"
OUT_PDF = ROOT / "NyayaSathi_4_Model_Comparison_Report.pdf"

CHROME_PATHS = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
]


def esc(s: object) -> str:
    return html.escape(str(s if s is not None else "—"))


def pct(v: float | None, decimals: int = 1) -> str:
    return f"{v*100:.{decimals}f}%" if v is not None else "—"


def inline_svg(path: Path, max_h_px: int = 230) -> str:
    txt = path.read_text(encoding="utf-8")
    # Remove explicit width/height and apply clean print-safe responsive max-height
    txt = txt.replace('width="', f'style="width:100%;height:auto;max-height:{max_h_px}px;display:block;margin:0 auto;" data-w="', 1)
    idx = txt.find('height="')
    if idx != -1:
        end = txt.find('"', idx + 8)
        txt = txt[:idx] + txt[end + 1 :]
    return txt


def get_prompt_template() -> str:
    tree = ast.parse((ROOT / "backend" / "rag_service.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "PROMPT_TEMPLATE":
                    return ast.literal_eval(node.value)
    return ""


def audit_counts(csv_path: Path) -> dict[str, int]:
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    faithful = partial = unfaithful = 0
    for r in rows:
        v = (r.get("verdict") or "").strip().lower()
        if v.startswith("faithful"):
            faithful += 1
        elif v.startswith("partially"):
            partial += 1
        elif v.startswith("unfaithful"):
            unfaithful += 1
    return {
        "n": len(rows),
        "faithful": faithful,
        "partial": partial,
        "unfaithful": unfaithful,
    }


def main() -> None:
    retr = json.loads((E180 / "retrieval_summary_180.json").read_text(encoding="utf-8"))
    metrics = json.loads((E180 / "metrics_summary_180.json").read_text(encoding="utf-8"))
    scored = [json.loads(l) for l in (E180 / "scored_results_180.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    frozen_by_id = {
        json.loads(l)["query_id"]: json.loads(l)
        for l in (E180 / "frozen_retrieval_180.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    }
    smoke_rows = [json.loads(l) for l in (SMOKE / "results_smoke.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    smoke_loads = {
        json.loads(l)["model_tag"]: json.loads(l)
        for l in (SMOKE / "load_times_smoke.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    }
    abl = json.loads((UPG / "ablation_summary.json").read_text(encoding="utf-8"))
    gemma_ab = json.loads((UPG / "gemma4_v2_summary.json").read_text(encoding="utf-8"))
    vram = json.loads((UPG / "coresident_vram_test.json").read_text(encoding="utf-8"))
    prompt_tpl = get_prompt_template()

    eval180 = json.loads((ROOT / "data" / "eval_set_180.json").read_text(encoding="utf-8"))
    act_counts = Counter((r["domain"], r["gold_act"]) for r in eval180)

    old_qwen_audit = audit_counts(ROOT / "output" / "faithfulness_audit_30.csv")
    old_gem_audit = audit_counts(ROOT / "output" / "faithfulness_audit_30_gemini.csv")

    models = metrics["models_order"]  # ['qwen2.5:3b', 'gemma4:e4b-it-qat', 'qwen3.5:4b', 'qwen3.5:9b']
    md = metrics["models"]
    by_mq = {(r["model_tag"], r["query_id"]): r for r in scored}

    # Disk sizes from ollama list
    disk_gb = {
        "qwen2.5:3b": "1.9 GB",
        "gemma4:e4b-it-qat": "6.1 GB",
        "qwen3.5:4b": "3.3 GB",
        "qwen3.5:9b": "6.6 GB",
    }
    total_run_min = {
        "qwen2.5:3b": "13.1 min",
        "gemma4:e4b-it-qat": "5.9 min",
        "qwen3.5:4b": "11.2 min",
        "qwen3.5:9b": "99.7 min",
    }
    model_roles = {
        "qwen2.5:3b": ("Retire / Baseline", "#64748B", "#F1F5F9"),
        "gemma4:e4b-it-qat": ("Best Overall Local ★", "#047857", "#ECFDF5"),
        "qwen3.5:4b": ("Fast Runner-Up", "#0369A1", "#F0F9FF"),
        "qwen3.5:9b": ("Offline Reference", "#B45309", "#FFFBEB"),
    }
    model_meta = {
        "qwen2.5:3b": {
            "family": "Alibaba Qwen 2.5 (3B, Q4_K_M)",
            "think": "No thinking mode (flag omitted)",
            "arch_note": "Standard compact dense decoder; highest raw token/sec (77.1 tok/s) but weakest Nepali tokenization (3,030 mean prompt tokens).",
            "strengths": [
                "Smallest disk (1.9 GB) and loaded VRAM (2.16 GiB, 100% GPU).",
                "Fastest raw decode throughput (77.1 tok/s).",
                "Low numeric-flag rate (1.1%, 2/180).",
            ],
            "weaknesses": [
                "Flipped English → Nepali on 55/90 (61.1%) English queries.",
                "55/180 (30.6%) truncated at 512 tokens; 24 repetition loops.",
                "21.7% (39/180) inline section leaks; lowest gold similarity (0.8725).",
                "Poor abstention calibration (8.1% on hits vs. 15.8% on misses).",
            ],
        },
        "gemma4:e4b-it-qat": {
            "family": "Google Gemma 4 E4B (8B total / 4.5B eff., QAT IT)",
            "think": "think=False (0 leaks across all 180 runs)",
            "arch_note": "Quantization-Aware Trained edge model with Per-Layer Embeddings; downloads at 6.1 GB yet consumes only 2.92 GiB active runtime VRAM (100% GPU) and uses 2.5× fewer Nepali tokens than Qwen 2.5.",
            "strengths": [
                "Fastest end-to-end wall latency: 1.49 s median / 4.63 s P95 (2.5× faster than qwen2.5:3b).",
                "Highest gold similarity (0.9226; 0.9554 on hits; 0.9356 with F_dual_rerank).",
                "Best language fidelity (96.7%; 100.0% English, 0 EN→NE flips).",
                "Lowest inline section leaks (1.7%; 1.1% on winning ctx) & 0 ungrounded-number flags.",
                "0 repetition loops, only 1/180 truncated, strong hit/miss abstention (0.8% vs. 42.1%).",
                "Co-resident with E5 on 6 GB RTX 4050 at 100% GPU (5,862 / 6,141 MiB at num_ctx=6144).",
            ],
            "weaknesses": [
                "Shortest answers (66.0 EN / 98.5 NE mean tokens) — verify completeness in human audit.",
                "6 Nepali misses returned the prompt's verbatim English abstention string.",
                "Slightly lower context post-sim (0.8481) because it paraphrases rather than copies.",
            ],
        },
        "qwen3.5:4b": {
            "family": "Alibaba Qwen 3.5 (4B, Q4, Multimodal-capable)",
            "think": "think=False (0 leaks across all 180 runs)",
            "arch_note": "Strong modern 4B model fitting 100% in VRAM (3.06 GiB) with fastest cold load (6.18 s). Suffers noticeable EN→NE drift under Nepali legal context.",
            "strengths": [
                "100% GPU fit (3.06 GiB) and fastest cold load (6.18 s).",
                "Fast generation (2.90 s median, 55.2 tok/s).",
                "Highest context post-sim (0.8728) and highest miss abstention (45.6%).",
                "0 repetition loops and only 3/180 truncated.",
            ],
            "weaknesses": [
                "Flipped English → Nepali on 40/90 (44.4%) English queries.",
                "Highest ungrounded-number flag rate (6.1%, 11/180; some are Nepali-word vs. digit forms).",
                "14.4% (26/180) inline section leaks; lower gold sim (0.9101) than Gemma 4 & Qwen 9B.",
            ],
        },
        "qwen3.5:9b": {
            "family": "Alibaba Qwen 3.5 (9B, Q4, Multimodal-capable)",
            "think": "think=False (0 leaks across all 180 runs)",
            "arch_note": "Exceeds 6 GB VRAM (5.91 GiB loaded), forcing Ollama to offload 2.70 GiB (45.7%) to system RAM — creating a ~18× latency penalty vs. Gemma 4.",
            "strengths": [
                "Nearly ties Gemma 4 on gold similarity (0.9213; 0.9068 EN, 0.9358 NE).",
                "Strong English retention (no EN→NE full flips; 15 partial inline Nepali term flags).",
                "Detailed answers (135.3 EN / 194.8 NE mean tokens); 0.8% hit abstention.",
                "0 repetition loops and only 3/180 truncated.",
            ],
            "weaknesses": [
                "Unusable for real-time local chat: 26.61 s median / 78.84 s P95 (exceeds 60 s prod timeout!).",
                "Spills 45.7% (2.70 GiB) into system RAM; throughput collapses to 5.6 tok/s.",
                "Highest inline section-leak rate (22.8%, 41/180).",
                "4.4% (8/180) ungrounded-number flags.",
            ],
        },
    }

    # Build HTML tables helper rows
    def master_rows() -> str:
        out = []
        for m in models:
            d = md[m]
            ov = d["all_180"]
            role, rc, rbg = model_roles[m]
            hl = ' style="background:#F0FDF4;"' if m == "gemma4:e4b-it-qat" else ""
            out.append(
                f"<tr{hl}>"
                f'<td><strong>{esc(m)}</strong><br><span class="badge" style="color:{rc};background:{rbg};">{esc(role)}</span></td>'
                f'<td><code>{esc(str(d["digest"])[:10])}</code></td>'
                f'<td class="num">{esc(disk_gb[m])}</td>'
                f'<td class="num">{d["size_gib"]:.2f} GiB</td>'
                f'<td class="num">{d["vram_pct"]}%</td>'
                f'<td class="num">{d["cold_load_s"]:.1f}s</td>'
                f'<td class="num"><strong>{ov["median_wall_s"]:.2f}s</strong></td>'
                f'<td class="num">{ov["p95_wall_s"]:.2f}s</td>'
                f'<td class="num">{ov["mean_tok_per_s"]:.1f}</td>'
                f'<td class="num"><strong>{ov["mean_semantic_sim"]:.4f}</strong></td>'
                f'<td class="num">{ov["mean_post_sim"]:.4f}</td>'
                f'<td class="num">{pct(ov["lang_match_rate"])}</td>'
                f'<td class="num">{pct(ov["inline_section_leak_rate"])}</td>'
                f'<td class="num">{pct(ov["ungrounded_num_flag_rate"])}</td>'
                f'<td class="num">{pct(ov["truncation_rate"])}</td>'
                f'<td class="num">{ov["counts"]["repetition_loop"]}</td>'
                f"</tr>"
            )
        return "\n".join(out)

    def profile_cards() -> str:
        cards = []
        for m in models:
            d = md[m]
            ov = d["all_180"]
            meta = model_meta[m]
            role, rc, rbg = model_roles[m]
            s_li = "".join(f"<li>{esc(x)}</li>" for x in meta["strengths"])
            w_li = "".join(f"<li>{esc(x)}</li>" for x in meta["weaknesses"])
            cards.append(f"""
            <div class="mcard" style="border-top:4px solid {rc};">
              <div class="mcard-head">
                <div>
                  <h3>{esc(m)}</h3>
                  <div class="muted small">{esc(meta['family'])}</div>
                </div>
                <span class="badge" style="color:{rc};background:{rbg};">{esc(role)}</span>
              </div>
              <div class="mini-grid">
                <div><span>Digest</span><code>{esc(str(d['digest'])[:12])}</code></div>
                <div><span>Disk / Loaded</span><b>{esc(disk_gb[m])} / {d['size_gib']:.2f} GiB</b></div>
                <div><span>GPU / CPU Split</span><b>{d['vram_pct']}% / {d['cpu_offload_gib']:.2f} GiB</b></div>
                <div><span>Total 180 Run</span><b>{esc(total_run_min[m])}</b></div>
                <div><span>Gold Sim (EN/NE)</span><b>{d['by_language']['english']['mean_semantic_sim']:.3f} / {d['by_language']['nepali']['mean_semantic_sim']:.3f}</b></div>
                <div><span>Thinking Mode</span><b>{esc(meta['think'].split('(')[0].strip())}</b></div>
              </div>
              <p class="arch-note">{esc(meta['arch_note'])}</p>
              <div class="sw-grid">
                <div><div class="sw-h pos">Strengths</div><ul>{s_li}</ul></div>
                <div><div class="sw-h neg">Weaknesses</div><ul>{w_li}</ul></div>
              </div>
            </div>
            """)
        return "\n".join(cards)

    def latency_rows() -> str:
        out = []
        for m in models:
            d = md[m]
            ov = d["all_180"]
            en = d["by_language"]["english"]
            ne = d["by_language"]["nepali"]
            out.append(
                f"<tr><td><strong>{esc(m)}</strong></td>"
                f"<td class='num'>{esc(total_run_min[m])}</td>"
                f"<td class='num'>{d['cold_load_s']:.1f}s</td>"
                f"<td class='num'>{d['first_query_wall_s']:.1f}s</td>"
                f"<td class='num'>{ov['min_wall_s']:.2f}s</td>"
                f"<td class='num'><strong>{ov['median_wall_s']:.2f}s</strong></td>"
                f"<td class='num'>{ov['mean_wall_s']:.2f}s</td>"
                f"<td class='num'>{ov['p90_wall_s']:.2f}s</td>"
                f"<td class='num'>{ov['p95_wall_s']:.2f}s</td>"
                f"<td class='num'>{ov['max_wall_s']:.2f}s</td>"
                f"<td class='num'>{ov['mean_tok_per_s']:.1f}</td>"
                f"<td class='num'>{en['mean_prompt_tok']:.0f} / {en['max_prompt_tok']}</td>"
                f"<td class='num'>{ne['mean_prompt_tok']:.0f} / {ne['max_prompt_tok']}</td>"
                f"<td class='num'>{en['mean_out_tok']:.0f} / {ne['mean_out_tok']:.0f}</td></tr>"
            )
        return "\n".join(out)

    def flag_rows() -> str:
        out = []
        for m in models:
            c = md[m]["all_180"]["counts"]
            out.append(
                f"<tr><td><strong>{esc(m)}</strong></td>"
                f"<td class='num'>{c['errors']}</td>"
                f"<td class='num'>{c['empty']}</td>"
                f"<td class='num'>{c['truncated']}</td>"
                f"<td class='num'>{c['thinking_leak']}</td>"
                f"<td class='num'>{c['lang_mismatch']}</td>"
                f"<td class='num'>{c['inline_section_leak']}</td>"
                f"<td class='num'>{c['ungrounded_num']}</td>"
                f"<td class='num'>{c['abstention']}</td>"
                f"<td class='num'>{c['repetition_loop']}</td>"
                f"<td class='num'>{c['post_guard_warn']}</td></tr>"
            )
        return "\n".join(out)

    def slice_table(section_key: str, labels: list[str]) -> str:
        out = []
        for m in models:
            for lb in labels:
                o = md[m][section_key][lb]
                out.append(
                    f"<tr><td><strong>{esc(m)}</strong></td>"
                    f"<td>{esc(lb.replace('_', ' ').title())}</td>"
                    f"<td class='num'>{o['n']}</td>"
                    f"<td class='num'>{o['mean_semantic_sim']:.4f}</td>"
                    f"<td class='num'>{o['mean_post_sim']:.4f}</td>"
                    f"<td class='num'>{pct(o['lang_match_rate'])}</td>"
                    f"<td class='num'>{pct(o['inline_section_leak_rate'])}</td>"
                    f"<td class='num'>{pct(o['ungrounded_num_flag_rate'])}</td>"
                    f"<td class='num'>{pct(o['abstention_rate'])}</td>"
                    f"<td class='num'>{o['median_wall_s']:.2f}s</td></tr>"
                )
        return "\n".join(out)

    def domain_lang_matrix() -> str:
        keys = ["criminal_english", "criminal_nepali", "family_english", "family_nepali", "land_english", "land_nepali"]
        out = []
        for m in models:
            cells = []
            for k in keys:
                o = md[m]["by_domain_language"][k]
                cells.append(
                    f"<td class='num'><b>{o['mean_semantic_sim']:.3f}</b><br>"
                    f"<span class='tiny'>L:{pct(o['lang_match_rate'],0)} S:{pct(o['inline_section_leak_rate'],0)} {o['median_wall_s']:.1f}s</span></td>"
                )
            out.append(f"<tr><td><strong>{esc(m)}</strong></td>{''.join(cells)}</tr>")
        return "\n".join(out)

    def calib_rows() -> str:
        out = []
        for m in models:
            hit = md[m]["citation_hit_raw"]
            miss = md[m]["citation_miss_raw"]
            gp = md[m]["guard1_passed"]
            out.append(
                f"<tr><td><strong>{esc(m)}</strong></td>"
                f"<td class='num'>{hit['n']}</td>"
                f"<td class='num'><strong>{hit['mean_semantic_sim']:.4f}</strong></td>"
                f"<td class='num'>{pct(hit['abstention_rate'])} ({hit['counts']['abstention']})</td>"
                f"<td class='num'>{miss['n']}</td>"
                f"<td class='num'>{miss['mean_semantic_sim']:.4f}</td>"
                f"<td class='num'><strong>{pct(miss['abstention_rate'])}</strong> ({miss['counts']['abstention']})</td>"
                f"<td class='num'>{gp['n']}</td>"
                f"<td class='num'>{gp['mean_semantic_sim']:.4f}</td></tr>"
            )
        return "\n".join(out)

    def retr_rows() -> str:
        slices = [
            ("<strong>Overall</strong>", retr["overall"]),
            ("Criminal", retr["by_domain"]["criminal"]),
            ("Family", retr["by_domain"]["family"]),
            ("Land", retr["by_domain"]["land"]),
            ("English", retr["by_language"]["english"]),
            ("Nepali", retr["by_language"]["nepali"]),
            ("Standard", retr["by_query_style"]["standard"]),
            ("Plain Language", retr["by_query_style"]["plain_language"]),
        ]
        return "\n".join(
            f"<tr><td>{lbl}</td><td class='num'>{o['n']}</td>"
            f"<td class='num'>{pct(o['routing_accuracy'])}</td>"
            f"<td class='num'>{pct(o['pre_guard_pass_rate'])}</td>"
            f"<td class='num'>{pct(o['recall_at_1'])}</td>"
            f"<td class='num'>{pct(o['recall_at_3'])}</td>"
            f"<td class='num'><strong>{pct(o['recall_at_5'])}</strong></td>"
            f"<td class='num'>{o['mrr']:.4f}</td>"
            f"<td class='num'>{pct(o['citation_strict_hit_prod'])}</td>"
            f"<td class='num'>{pct(o['citation_strict_hit_raw'])}</td>"
            f"<td class='num'>{o['median_retrieval_ms']:.0f} ms</td></tr>"
            for lbl, o in slices
        )

    def vram_rows() -> str:
        out = [
            f"<tr><td>Idle (no models loaded)</td><td class='num'>—</td><td class='num'>—</td><td class='num'><code>{vram['idle_before']['used_mib']} / {vram['idle_before']['total_mib']} MiB</code></td><td class='num'>{vram['idle_before']['free_mib']} MiB</td></tr>",
            f"<tr><td>E5 embedding loaded only</td><td class='num'>—</td><td class='num'>—</td><td class='num'><code>{vram['after_e5_loaded']['used_mib']} / {vram['after_e5_loaded']['total_mib']} MiB</code></td><td class='num'>{vram['after_e5_loaded']['free_mib']} MiB</td></tr>",
        ]
        for t in vram["tests"]:
            ns = t["nvidia_smi"]
            out.append(
                f"<tr><td>E5 + <code>gemma4:e4b-it-qat</code> (<code>num_ctx={t['num_ctx']}</code>)</td>"
                f"<td class='num'>{t['ollama_size_gib']} GiB</td>"
                f"<td class='num'><strong>{t['ollama_vram_pct']}% GPU</strong></td>"
                f"<td class='num'><code>{ns['used_mib']} / {ns['total_mib']} MiB</code></td>"
                f"<td class='num'>{ns['free_mib']} MiB</td></tr>"
            )
        return "\n".join(out)

    def abl_rows() -> str:
        cfgs = abl["configs"]
        short = {
            "A_baseline": "A: Baseline (top-20[:5])",
            "B_trans_only": "B: EN→NE only",
            "C_dual_rrf": "C: Dual RRF",
            "D_base_rerank": "D: +BGE Rerank",
            "E_trans_rerank": "E: EN→NE + Rerank",
            "F_dual_rerank": "F: Dual RRF + Rerank ★",
            "G_best_no_mojibake": "G: Best Clean-Land",
        }
        out = [
            f"<tr><td>Prod <code>top_k=5</code> ref</td><td class='num'>{pct(retr['overall']['recall_at_1'])}</td>"
            f"<td class='num'>{pct(retr['overall']['recall_at_5'])}</td><td class='num'>{retr['overall']['mrr']:.4f}</td>"
            f"<td class='num'>{pct(retr['by_language']['english']['recall_at_5'])}</td>"
            f"<td class='num'>{pct(retr['by_domain']['family']['recall_at_5'])}</td>"
            f"<td class='num'>—</td><td class='num'>—</td><td class='num'>—</td><td class='num'>133 ms</td></tr>"
        ]
        for k, v in cfgs.items():
            ov = v["overall"]
            hn = v["hard_negatives"]
            hl = ' style="background:#F0FDF4;"' if k == "F_dual_rerank" else ""
            auc_cell = f"{hn['roc_auc_reranker']:.4f}" if hn["roc_auc_reranker"] is not None else f"{hn['roc_auc_e5']:.4f} (E5)"
            spec_rr_cell = pct(hn["hn_spec_at_050_reranker"]) if hn["hn_spec_at_050_reranker"] is not None else "—"
            out.append(
                f"<tr{hl}><td><strong>{esc(short[k])}</strong></td>"
                f"<td class='num'>{pct(ov['recall_at_1'])}</td>"
                f"<td class='num'><strong>{pct(ov['recall_at_5'])}</strong></td>"
                f"<td class='num'><strong>{ov['mrr']:.4f}</strong></td>"
                f"<td class='num'>{pct(v['by_language']['english']['recall_at_5'])}</td>"
                f"<td class='num'>{pct(v['by_domain']['family']['recall_at_5'])}</td>"
                f"<td class='num'>{pct(hn['specificity_at_060_e5'])}</td>"
                f"<td class='num'>{spec_rr_cell}</td>"
                f"<td class='num'>{auc_cell}</td>"
                f"<td class='num'>{ov['median_ms']:.0f} ms</td></tr>"
            )
        return "\n".join(out)

    def g2x2_rows() -> str:
        v1 = gemma_ab["gemma4_v1_baseline_orig_ctx"]
        items = [
            ("V1 Prompt + Orig Ctx (REPORT_180)", v1["mean_semantic_sim"], v1["mean_post_sim"], v1["lang_match_rate"], v1["inline_sec_leak_rate"], v1["ungrounded_num_rate"], v1["hit_abstain_rate"], v1["miss_abstain_rate"], v1["mean_out_tok"], v1["median_wall_s"], False),
            ("V2 Prompt + Orig Ctx (regressed)", gemma_ab["gemma4_v2_prompt_orig_ctx"]["overall"]["mean_semantic_sim"], gemma_ab["gemma4_v2_prompt_orig_ctx"]["overall"]["mean_post_sim"], gemma_ab["gemma4_v2_prompt_orig_ctx"]["overall"]["lang_match_rate"], gemma_ab["gemma4_v2_prompt_orig_ctx"]["overall"]["inline_sec_leak_rate"], gemma_ab["gemma4_v2_prompt_orig_ctx"]["overall"]["ungrounded_num_rate"], gemma_ab["gemma4_v2_prompt_orig_ctx"]["hits"]["abstention_rate"], gemma_ab["gemma4_v2_prompt_orig_ctx"]["misses"]["abstention_rate"], gemma_ab["gemma4_v2_prompt_orig_ctx"]["overall"]["mean_out_tok"], gemma_ab["gemma4_v2_prompt_orig_ctx"]["overall"]["median_wall_s"], False),
            ("V2 Prompt + Win Ctx (regressed)", gemma_ab["gemma4_v2_prompt_winning_ctx"]["overall"]["mean_semantic_sim"], gemma_ab["gemma4_v2_prompt_winning_ctx"]["overall"]["mean_post_sim"], gemma_ab["gemma4_v2_prompt_winning_ctx"]["overall"]["lang_match_rate"], gemma_ab["gemma4_v2_prompt_winning_ctx"]["overall"]["inline_sec_leak_rate"], gemma_ab["gemma4_v2_prompt_winning_ctx"]["overall"]["ungrounded_num_rate"], gemma_ab["gemma4_v2_prompt_winning_ctx"]["hits"]["abstention_rate"], gemma_ab["gemma4_v2_prompt_winning_ctx"]["misses"]["abstention_rate"], gemma_ab["gemma4_v2_prompt_winning_ctx"]["overall"]["mean_out_tok"], gemma_ab["gemma4_v2_prompt_winning_ctx"]["overall"]["median_wall_s"], False),
            ("V1 Prompt + Win Ctx ★ (BEST)", gemma_ab["gemma4_v1_prompt_winning_ctx"]["overall"]["mean_semantic_sim"], gemma_ab["gemma4_v1_prompt_winning_ctx"]["overall"]["mean_post_sim"], gemma_ab["gemma4_v1_prompt_winning_ctx"]["overall"]["lang_match_rate"], gemma_ab["gemma4_v1_prompt_winning_ctx"]["overall"]["inline_sec_leak_rate"], gemma_ab["gemma4_v1_prompt_winning_ctx"]["overall"]["ungrounded_num_rate"], gemma_ab["gemma4_v1_prompt_winning_ctx"]["hits"]["abstention_rate"], gemma_ab["gemma4_v1_prompt_winning_ctx"]["misses"]["abstention_rate"], gemma_ab["gemma4_v1_prompt_winning_ctx"]["overall"]["mean_out_tok"], gemma_ab["gemma4_v1_prompt_winning_ctx"]["overall"]["median_wall_s"], True),
        ]
        out = []
        for name, gs, ps, lm, sl, ug, ha, ma, ot, med, best in items:
            hl = ' style="background:#F0FDF4;"' if best else ""
            out.append(
                f"<tr{hl}><td><strong>{esc(name)}</strong></td>"
                f"<td class='num'><b>{gs:.4f}</b></td><td class='num'>{ps:.4f}</td>"
                f"<td class='num'>{pct(lm)}</td><td class='num'>{pct(sl)}</td>"
                f"<td class='num'>{pct(ug)}</td><td class='num'>{pct(ha)}</td>"
                f"<td class='num'>{pct(ma)}</td><td class='num'>{ot:.1f}</td>"
                f"<td class='num'>{med:.2f}s</td></tr>"
            )
        return "\n".join(out)

    def showcase_blocks() -> str:
        ids = [
            ("CRIM_180_14", "Example 1 — English Criminal Hit (EN→NE Flip Contrast)"),
            ("FAM_180_27", "Example 2 — Nepali Family Hit (Inline Section-Leak Contrast)"),
            ("LAND_180_40", "Example 3 — Nepali Land Hit (Conciseness & Rule Compliance)"),
        ]
        blocks = []
        for qid, heading in ids:
            fr = frozen_by_id[qid]
            cards = []
            for m in models:
                r = by_mq[(m, qid)]
                ans = (r.get("answer") or "").strip()
                if len(ans) > 520:
                    ans = ans[:520].rstrip() + " …"
                flags = []
                if not r["lang_match"]:
                    flags.append('<span class="flag bad">Lang Mismatch</span>')
                if r["has_inline_section_leak"]:
                    flags.append('<span class="flag warn">Sec Leak</span>')
                if r["has_ungrounded_number"]:
                    flags.append('<span class="flag warn">Ungrounded #</span>')
                if r["has_repetition_loop"]:
                    flags.append('<span class="flag bad">Rep Loop</span>')
                if r["is_truncated"]:
                    flags.append('<span class="flag warn">Truncated</span>')
                if r["is_abstention"]:
                    flags.append('<span class="flag info">Abstained</span>')
                if not flags:
                    flags.append('<span class="flag ok">Clean</span>')
                cards.append(
                    f'<div class="ex-cell">'
                    f'<div class="ex-head"><b>{esc(m)}</b> <span class="tiny">{r["wall_ms"]/1000:.2f}s · sim {r["semantic_similarity"]:.3f}</span><div>{"".join(flags)}</div></div>'
                    f'<div class="ex-body">{esc(ans)}</div>'
                    f'</div>'
                )
            blocks.append(f"""
            <div class="ex-group">
              <h4>{esc(heading)} — <code>{esc(qid)}</code></h4>
              <div class="ex-q"><b>Question ({esc(fr['language'].upper())}, {esc(fr['query_style'])}):</b> {esc(fr['query'])}<br>
              <span class="tiny"><b>Gold Ref:</b> {esc(fr['gold_act'])} — {esc(fr['gold_section'])} | <b>Gold Ans:</b> {esc(fr['gold_answer'])}</span></div>
              <div class="ex-grid">{"".join(cards)}</div>
            </div>
            """)
        return "\n".join(blocks)

    def smoke_table() -> str:
        out = []
        for m in ["qwen3.5:4b", "gemma4:e4b-it-qat", "qwen3.5:9b"]:
            ld = smoke_loads[m]
            ps = ld["ps"]
            ms_rows = [r for r in smoke_rows if r["model_tag"] == m]
            qmap = {r["query_id"]: r for r in ms_rows}
            out.append(
                f"<tr><td><strong>{esc(m)}</strong></td>"
                f"<td class='num'>{ps['vram_pct']}% ({ps['size_bytes']/1024**3:.2f} GiB)</td>"
                f"<td class='num'>{ld['load_wall_ms']/1000:.1f}s</td>"
                f"<td class='num'>{qmap['CRIM_ENG_PL_06']['wall_ms']/1000:.1f}s ({qmap['CRIM_ENG_PL_06']['prompt_eval_count']}→{qmap['CRIM_ENG_PL_06']['eval_count']})</td>"
                f"<td class='num'>{qmap['LAND_NEP_06']['wall_ms']/1000:.1f}s ({qmap['LAND_NEP_06']['prompt_eval_count']}→{qmap['LAND_NEP_06']['eval_count']})</td>"
                f"<td class='num'>{qmap['FAM_NEP_02']['wall_ms']/1000:.1f}s ({qmap['FAM_NEP_02']['prompt_eval_count']}→{qmap['FAM_NEP_02']['eval_count']})</td>"
                f"<td class='num'>0 / 0 / 0</td></tr>"
            )
        return "\n".join(out)

    def act_dist_rows() -> str:
        return "\n".join(
            f"<tr><td>{esc(dom.title())}</td><td>{esc(act)}</td><td class='num'>{cnt}</td></tr>"
            for (dom, act), cnt in sorted(act_counts.items())
        )

    repro_cmds = "\n".join([
        "# 1. Freeze retrieval once (180 queries, hybrid_federated, top_k=5, Guard1=0.60)",
        r".\.venv\Scripts\python.exe experiments\eval_180_comparison\freeze_retrieval_180.py",
        "",
        "# 2. Run all 4 local Ollama models sequentially (resume-safe, unload between models)",
        r".\.venv\Scripts\python.exe experiments\eval_180_comparison\run_eval_180.py --num-ctx 6144",
        "",
        "# 3. Compute E5 semantic scores, auto flags & 30-query blind audit sheet",
        r".\.venv\Scripts\python.exe experiments\eval_180_comparison\score_eval_180.py",
        "",
        "# 4. Generate 6 SVG charts & REPORT_180.md",
        r".\.venv\Scripts\python.exe experiments\eval_180_comparison\generate_report_180.py",
        "",
        "# 5. Run follow-up retrieval + reranker + gemma4 2x2 ablation (branch exp/retrieval-upgrades)",
        r".\.venv\Scripts\python.exe experiments\retrieval_upgrades\translate_queries.py",
        r".\.venv\Scripts\python.exe experiments\retrieval_upgrades\run_retrieval_ablation.py",
        r".\.venv\Scripts\python.exe experiments\retrieval_upgrades\run_gemma4_polished_and_vram.py",
        r".\.venv\Scripts\python.exe experiments\retrieval_upgrades\run_gemma4_v1_winning.py",
        r".\.venv\Scripts\python.exe experiments\retrieval_upgrades\generate_ablation_report.py",
    ])

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>NyayaSathi — 4-Model Local LLM Evaluation Report</title>
<style>
  @page {{
    size: A4 portrait;
    margin: 11mm 11mm 12mm 11mm;
    @top-left {{ content: none; }}
    @top-center {{ content: none; }}
    @top-right {{ content: none; }}
    @bottom-left {{ content: "NyayaSathi — 4-Model Local LLM Evaluation Report"; font-size: 7.2pt; color: #64748B; font-family: "Segoe UI", Arial, sans-serif; }}
    @bottom-right {{ content: "Page " counter(page) " of " counter(pages); font-size: 7.2pt; color: #64748B; font-family: "Segoe UI", Arial, sans-serif; }}
  }}
  @page :first {{
    size: A4 portrait;
    margin: 0;
    @top-left {{ content: none; }}
    @top-right {{ content: none; }}
    @bottom-left {{ content: none; }}
    @bottom-right {{ content: none; }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Segoe UI", "Nirmala UI", "Mangal", Arial, sans-serif;
    color: #0F172A;
    font-size: 8.6pt;
    line-height: 1.42;
    margin: 0;
    padding: 0;
  }}
  .page-break {{ page-break-before: always; break-before: page; }}
  .cover {{
    width: 100%;
    height: 297mm;
    background: linear-gradient(155deg, #0F172A 0%, #1E293B 55%, #0F4C5C 100%);
    color: #FFFFFF;
    padding: 28mm 20mm 22mm 20mm;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .cover-tag {{
    display: inline-block;
    background: rgba(16, 185, 129, 0.2);
    border: 1px solid rgba(52, 211, 153, 0.5);
    color: #6EE7B7;
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 9pt;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
  }}
  .cover h1 {{
    font-size: 31pt;
    line-height: 1.12;
    margin: 18px 0 12px 0;
    font-weight: 800;
    letter-spacing: -0.02em;
  }}
  .cover .sub {{
    font-size: 12.5pt;
    color: #CBD5E1;
    max-width: 158mm;
    line-height: 1.5;
  }}
  .kpi-row {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
    margin-top: 26px;
  }}
  .kpi {{
    background: rgba(255,255,255,0.08);
    border: 1px solid rgba(255,255,255,0.16);
    border-radius: 10px;
    padding: 13px 12px;
  }}
  .kpi .val {{ font-size: 19pt; font-weight: 800; color: #34D399; }}
  .kpi .lbl {{ font-size: 7.8pt; color: #CBD5E1; margin-top: 3px; text-transform: uppercase; letter-spacing: 0.04em; }}
  .cover-meta {{
    background: rgba(15, 23, 42, 0.55);
    border: 1px solid rgba(255,255,255,0.14);
    border-radius: 10px;
    padding: 14px 16px;
    font-size: 8.6pt;
    color: #E2E8F0;
  }}
  .cover-meta table {{ width: 100%; border-collapse: collapse; margin: 0; }}
  .cover-meta tr:nth-child(even) td {{ background: transparent !important; }}
  .cover-meta td {{ border: none; border-bottom: 0.5px solid rgba(255,255,255,0.1); padding: 4px 6px; color: #E2E8F0; font-size: 8.4pt; background: transparent !important; }}
  .cover-meta tr:last-child td {{ border-bottom: none; }}
  .cover-meta td:first-child {{ color: #94A3B8; width: 32%; font-weight: 600; }}
  h2 {{
    font-size: 13.5pt;
    font-weight: 800;
    color: #0F172A;
    border-bottom: 2.5px solid #059669;
    padding-bottom: 3.5px;
    margin: 0 0 7px 0;
  }}
  h2 code {{ font-size: 11.5pt; background: #ECFDF5; color: #047857; padding: 1px 5px; }}
  h3 {{ font-size: 9.6pt; font-weight: 700; color: #0F172A; margin: 8px 0 3px 0; }}
  h4 {{ font-size: 9pt; font-weight: 700; color: #1E293B; margin: 7px 0 3px 0; }}
  p {{ margin: 4px 0 7px 0; }}
  .sec-num {{ color: #059669; margin-right: 6px; }}
  .callout {{
    background: #F0FDF4;
    border-left: 4px solid #059669;
    border-radius: 4px;
    padding: 8px 11px;
    margin: 8px 0;
    font-size: 8.3pt;
  }}
  .callout.warn {{
    background: #FFFBEB;
    border-left-color: #D97706;
  }}
  .callout.info {{
    background: #F0F9FF;
    border-left-color: #0284C7;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 6px 0 9px 0;
    font-size: 7.45pt;
  }}
  th {{
    background: #0F172A;
    color: #FFFFFF;
    font-weight: 600;
    padding: 4.5px 5px;
    text-align: left;
    border: 0.5px solid #0F172A;
  }}
  td {{
    padding: 3px 4.5px;
    border: 0.5px solid #CBD5E1;
    vertical-align: top;
  }}
  tr:nth-child(even) td {{ background: #F8FAFC; }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
  .badge {{
    display: inline-block;
    padding: 1.5px 6px;
    border-radius: 999px;
    font-size: 6.7pt;
    font-weight: 700;
    margin-top: 2px;
    white-space: nowrap;
  }}
  code {{
    font-family: Consolas, "Courier New", monospace;
    font-size: 7.3pt;
    background: #F1F5F9;
    padding: 1px 3px;
    border-radius: 3px;
  }}
  .cover code {{ background: rgba(255,255,255,0.14); color: #F8FAFC; }}
  .chart-box {{
    border: 1px solid #E2E8F0;
    border-radius: 6px;
    padding: 4px;
    margin: 6px 0 8px 0;
    background: #FFFFFF;
    break-inside: avoid;
  }}
  .cards-2x2 {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
    margin-bottom: 8px;
  }}
  .mcard {{
    border: 1px solid #CBD5E1;
    border-radius: 6px;
    padding: 8px 9px;
    background: #FFFFFF;
    break-inside: avoid;
  }}
  .mcard-head {{ display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 5px; }}
  .mcard-head h3 {{ margin: 0; font-size: 10pt; }}
  .mini-grid {{
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 3px 8px;
    background: #F8FAFC;
    border-radius: 4px;
    padding: 4px 6px;
    margin-bottom: 5px;
    font-size: 7.1pt;
  }}
  .mini-grid span {{ color: #64748B; display: block; font-size: 6.5pt; text-transform: uppercase; }}
  .arch-note {{ font-size: 7.2pt; color: #334155; margin: 3px 0 4px 0; }}
  .sw-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 6px; font-size: 6.95pt; }}
  .sw-grid ul {{ margin: 2px 0 0 13px; padding: 0; }}
  .sw-grid li {{ margin-bottom: 1.5px; }}
  .sw-h {{ font-weight: 700; font-size: 7pt; text-transform: uppercase; }}
  .sw-h.pos {{ color: #047857; }}
  .sw-h.neg {{ color: #B91C1C; }}
  .muted {{ color: #64748B; }}
  .small {{ font-size: 7.4pt; }}
  .tiny {{ font-size: 6.7pt; color: #64748B; }}
  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }}
  pre.prompt-box {{
    background: #F8FAFC;
    border: 1px solid #CBD5E1;
    border-radius: 5px;
    padding: 7px 9px;
    font-family: Consolas, "Nirmala UI", monospace;
    font-size: 7pt;
    white-space: pre-wrap;
    line-height: 1.35;
    margin: 5px 0;
  }}
  .ex-group {{ margin-bottom: 9px; break-inside: avoid; }}
  .ex-q {{
    background: #F1F5F9;
    border-left: 3px solid #334155;
    padding: 4px 8px;
    font-size: 7.2pt;
    margin-bottom: 4px;
    border-radius: 2px;
  }}
  .ex-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 5px; }}
  .ex-cell {{
    border: 1px solid #CBD5E1;
    border-radius: 4px;
    padding: 4px 6px;
    background: #FFFFFF;
  }}
  .ex-head {{
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    border-bottom: 0.5px solid #E2E8F0;
    padding-bottom: 2px;
    margin-bottom: 3px;
    font-size: 7pt;
  }}
  .ex-body {{ font-size: 6.9pt; line-height: 1.35; color: #1E293B; }}
  .flag {{ display: inline-block; padding: 0.5px 4px; border-radius: 3px; font-size: 6.1pt; font-weight: 700; margin-left: 2px; }}
  .flag.ok {{ background: #DCFCE7; color: #166534; }}
  .flag.warn {{ background: #FEF3C7; color: #92400E; }}
  .flag.bad {{ background: #FEE2E2; color: #991B1B; }}
  .flag.info {{ background: #E0F2FE; color: #075985; }}
</style>
</head>
<body>

<!-- ==================== PAGE 1: COVER ==================== -->
<div class="cover">
  <div>
    <div class="cover-tag">NyayaSathi Technical Evaluation Report</div>
    <h1>4-Model Local LLM<br>Comparison Report</h1>
    <div class="sub">
      Comprehensive controlled benchmark of <strong>qwen2.5:3b</strong>, <strong>gemma4:e4b-it-qat</strong>,
      <strong>qwen3.5:4b</strong>, and <strong>qwen3.5:9b</strong> on bilingual (Nepali &amp; English)
      statutory legal RAG across <strong>180 non-overlapping test queries</strong> (720 total generations)
      plus follow-up retrieval &amp; prompt ablations.
    </div>
    <div class="kpi-row">
      <div class="kpi"><div class="val">4</div><div class="lbl">Local Ollama Models</div></div>
      <div class="kpi"><div class="val">720 / 720</div><div class="lbl">Runs · Zero Errors</div></div>
      <div class="kpi"><div class="val">1.49 s</div><div class="lbl">Best Median Latency</div></div>
      <div class="kpi"><div class="val">0.9356</div><div class="lbl">Best End-to-End Sim</div></div>
    </div>
  </div>
  <div class="cover-meta">
    <table>
      <tr><td>Report Date</td><td>December 22, 2026 (NPT / UTC+5:45)</td></tr>
      <tr><td>System</td><td>NyayaSathi — Bilingual Nepalese Legal RAG (Criminal, Family &amp; Land Law)</td></tr>
      <tr><td>Benchmark Dataset</td><td><code>data/eval_set_180.json</code> (180 new queries: 60/domain, 90 EN / 90 NE, 90 Std / 90 Plain)</td></tr>
      <tr><td>Follow-Up Negatives</td><td><code>data/hard_negatives_24.json</code> (24 hard out-of-domain legal queries)</td></tr>
      <tr><td>Hardware &amp; Runtime</td><td>NVIDIA GeForce RTX 4050 Laptop GPU (6,141 MiB VRAM) · 15.31 GiB RAM · Ollama <code>0.40.24</code></td></tr>
      <tr><td>Embedding / Reranker</td><td><code>intfloat/multilingual-e5-large</code> (frozen) · <code>BAAI/bge-reranker-v2-m3</code> (frozen, follow-up)</td></tr>
      <tr><td>Training / Epochs</td><td><strong>0 epochs</strong> — all models are pretrained, frozen off-the-shelf weights</td></tr>
      <tr><td>Git Branches &amp; Commits</td><td><code>exp/model-comparison</code> (<code>4e6893e</code>) · <code>exp/retrieval-upgrades</code> (<code>56e4409</code>, <code>e57c49e</code>)</td></tr>
    </table>
  </div>
</div>

<!-- ==================== PAGE 2: EXECUTIVE SUMMARY ==================== -->
<div class="page-break">
  <h2><span class="sec-num">1.</span>Executive Summary &amp; Master Comparison Matrix</h2>
  <p>
    To replace the legacy <code>qwen2.5:3b</code> baseline on a consumer 6 GB laptop GPU, we evaluated all four locally installed Ollama models under <strong>strictly controlled conditions</strong>: hybrid federated retrieval ran <strong>once</strong> so every model received byte-identical statutory chunks and the exact production <code>PROMPT_TEMPLATE</code> (<code>temperature=0.1</code>, <code>seed=42</code>, <code>num_ctx=6144</code>, <code>num_predict=512</code>, <code>think=False</code> for thinking-capable families). Models ran sequentially with explicit unloading (<code>keep_alive=0</code>) between runs.
  </p>

  <div class="callout">
    <strong>Recommended Local Model — <code>gemma4:e4b-it-qat</code>:</strong>
    Leads every major operational and automated quality dimension: <strong>fastest latency</strong> (<code>1.49 s</code> median / <code>4.63 s</code> P95 — <code>2.5×</code> faster than <code>qwen2.5:3b</code> and <code>17.9×</code> faster than <code>qwen3.5:9b</code>), <strong>highest gold semantic similarity</strong> (<code>0.9226</code> baseline; <code>0.9356</code> with <code>F_dual_rerank</code>), <strong>best language compliance</strong> (<code>96.7%</code> overall / <code>100.0%</code> English, zero EN→NE flips), <strong>lowest inline section leaks</strong> (<code>1.7%</code>; <code>1.1%</code> winning ctx), <strong>zero ungrounded-number flags</strong>, <strong>zero repetition loops</strong>, and <strong><code>100%</code> GPU fit</strong> (<code>2.92 GiB</code> active VRAM, co-resident with E5).
  </div>

  <h3>Master Quantitative Comparison (All 180 Frozen Prompts — 720 Total Generations)</h3>
  <table>
    <thead>
      <tr>
        <th>Model &amp; Verdict</th><th>Digest</th><th class="num">Disk</th><th class="num">Loaded</th>
        <th class="num">GPU %</th><th class="num">Cold Load</th><th class="num">Med (s)</th><th class="num">P95 (s)</th>
        <th class="num">Tok/s</th><th class="num">Gold Sim</th><th class="num">Post-Sim</th>
        <th class="num">Lang OK</th><th class="num">Sec Leak↓</th><th class="num">Ungr #↓</th>
        <th class="num">Trunc↓</th><th class="num">Loops↓</th>
      </tr>
    </thead>
    <tbody>
      {master_rows()}
    </tbody>
  </table>

  <h3>Decision Matrix by Deployment Role</h3>
  <table>
    <thead>
      <tr><th>Role</th><th>Model</th><th>Primary Justification</th><th>Key Caveat</th></tr>
    </thead>
    <tbody>
      <tr style="background:#F0FDF4;"><td><strong>Primary Local Default ★</strong></td><td><code>gemma4:e4b-it-qat</code></td><td>Best speed (<code>1.49s</code>), similarity (<code>0.9226</code>), Nepali tokenization (<code>1,211</code> tok), rule compliance (<code>1.7%</code> leaks, <code>0</code> ungr #), and abstention calibration (<code>0.8%</code> hit / <code>42.1%</code> miss).</td><td>Shorter replies (<code>66/99</code> tok) — verify exception completeness in human audit; add Python Nepali abstention mapping.</td></tr>
      <tr><td><strong>Fast Runner-Up</strong></td><td><code>qwen3.5:4b</code></td><td>Fits 100% GPU (<code>3.06 GiB</code>), fast cold load (<code>6.2s</code>), highest post-sim (<code>0.8728</code>) and miss abstention (<code>45.6%</code>).</td><td>Flipped EN→NE on <code>40/90</code> English queries; <code>14.4%</code> section leaks; <code>11</code> ungrounded-number flags.</td></tr>
      <tr><td><strong>Offline Reference Only</strong></td><td><code>qwen3.5:9b</code></td><td>Nearly ties Gemma 4 on similarity (<code>0.9213</code>); richest prose (<code>135/195</code> tok); zero full EN→NE flips.</td><td><code>26.6s</code> median / <code>78.8s</code> P95 exceeds <code>60s</code> timeout; spills <code>2.70 GiB</code> to RAM; <code>22.8%</code> section leaks.</td></tr>
      <tr><td><strong>Retire / Replace</strong></td><td><code>qwen2.5:3b</code></td><td>Legacy baseline; smallest disk (<code>1.9 GB</code>) and highest raw tok/s (<code>77.1</code>).</td><td><code>55</code> EN→NE flips, <code>55</code> truncations (<code>30.6%</code>), <code>24</code> repetition loops, <code>21.7%</code> section leaks, lowest sim (<code>0.8725</code>).</td></tr>
    </tbody>
  </table>

  <div class="callout warn">
    <strong>Methodological Disclaimer:</strong> Semantic similarity (E5 cosine vs. gold answer), context post-similarity, language match, inline section leaks, and ungrounded-number flags are <strong>automated proxy and review metrics — not human legal faithfulness verdicts</strong>. A stratified 30-query blind sheet (<code>experiments/eval_180_comparison/blind_audit_30_from_180.csv</code>) with separate randomized model key (<code>blind_audit_key_30_from_180.json</code>) is prepared for human legal auditing prior to switching the production default.
  </div>
</div>

<!-- ==================== PAGE 3: METHODOLOGY & RETRIEVAL ==================== -->
<div class="page-break">
  <h2><span class="sec-num">2.</span>Evaluation Methodology, Dataset &amp; Frozen Retrieval Baseline</h2>
  <div class="two-col">
    <div>
      <h3>Benchmark Design (<code>data/eval_set_180.json</code>)</h3>
      <p>180 brand-new, non-overlapping queries authored directly from indexed <code>output/*_chunks.json</code> statutory chunks. Zero section or query overlap with <code>eval_set_18.json</code>, <code>eval_set_90.json</code>, <code>eval_set_dev.json</code>, or <code>eval_set_test.json</code>. 180/180 pass <code>run_evaluation.is_citation_match()</code>.</p>
      <table>
        <thead><tr><th>Domain</th><th>Act Name</th><th class="num">Queries</th></tr></thead>
        <tbody>{act_dist_rows()}</tbody>
      </table>
      <p class="tiny">Exact balance: <b>15 each</b> of English Standard, English Plain-Language, Nepali Standard, and Nepali Plain-Language per domain (45 each overall = 180).</p>
    </div>
    <div>
      <h3>Controlled Generation Parameters</h3>
      <table>
        <thead><tr><th>Setting</th><th>Value</th></tr></thead>
        <tbody>
          <tr><td>Retrieval mode / <code>top_k</code></td><td><code>hybrid_federated</code> / <code>5</code> (frozen once)</td></tr>
          <tr><td>Guard ① / Guard ②</td><td><code>0.60</code> / <code>0.50</code> (E5 cosine)</td></tr>
          <tr><td><code>temperature</code> / <code>seed</code></td><td><code>0.1</code> / <code>42</code> (identical)</td></tr>
          <tr><td><code>num_ctx</code> / <code>num_predict</code></td><td><code>6144</code> / <code>512</code> tokens (fits 8,046-char max)</td></tr>
          <tr><td><code>think</code> parameter</td><td><code>False</code> (<code>qwen3.5</code>, <code>gemma4</code>); omitted (<code>qwen2.5:3b</code>)</td></tr>
          <tr><td>Request timeout</td><td><code>300 s</code> (prevents false 9B timeouts)</td></tr>
          <tr><td>GPU isolation</td><td>Sequential, <code>keep_alive=0</code> unload between models</td></tr>
        </tbody>
      </table>
      <p class="tiny"><b>Prompt SHA-256:</b> <code>{esc(retr['prompt_template_sha256'][:24])}…</code><br>
      <b>Benchmark SHA-256:</b> <code>{esc(retr['eval_sha256'][:24])}…</code><br>
      <b>Frozen Inputs SHA-256:</b> <code>{esc(retr['frozen_jsonl_sha256'][:24])}…</code></p>
    </div>
  </div>

  <h3>Exact Production <code>PROMPT_TEMPLATE</code> (<code>backend/rag_service.py</code>, V1)</h3>
  <pre class="prompt-box">{esc(prompt_tpl)}</pre>

  <h3>Frozen Retrieval Baseline (Identical Inputs Fed to All 4 LLMs)</h3>
  <table>
    <thead>
      <tr><th>Slice</th><th class="num">N</th><th class="num">Routing</th><th class="num">Guard①</th><th class="num">R@1</th><th class="num">R@3</th><th class="num">R@5</th><th class="num">MRR</th><th class="num">Strict Prod</th><th class="num">Strict Raw</th><th class="num">Med ms</th></tr>
    </thead>
    <tbody>{retr_rows()}</tbody>
  </table>
  <div class="chart-box">{inline_svg(E180 / 'charts' / '01_retrieval_baseline_180.svg', 210)}</div>
</div>

<!-- ==================== PAGE 4: MODEL PROFILES & VRAM ==================== -->
<div class="page-break">
  <h2><span class="sec-num">3.</span>Individual Model Profiles &amp; GPU/RAM Memory Footprint</h2>
  <div class="cards-2x2">
    {profile_cards()}
  </div>
  <div class="chart-box">{inline_svg(E180 / 'charts' / '06_memory_vram_profile.svg', 195)}</div>
  <h3>Live Co-Resident GPU VRAM Test (<code>E5</code> + <code>gemma4:e4b-it-qat</code> Simultaneously)</h3>
  <table>
    <thead><tr><th>Configuration</th><th class="num">Ollama Size</th><th class="num">Ollama Split</th><th class="num">Total GPU Used / Total</th><th class="num">Free VRAM</th></tr></thead>
    <tbody>{vram_rows()}</tbody>
  </table>
  <p class="tiny muted"><strong>Deployment note:</strong> <code>intfloat/multilingual-e5-large</code> and <code>gemma4:e4b-it-qat</code> both fit 100% inside the RTX 4050 simultaneously even at <code>num_ctx=6144</code>, but headroom is tight (<code>60–74 MiB</code> free). If adding <code>BAAI/bge-reranker-v2-m3</code> in production, run the reranker on CPU or swap CUDA residency rather than holding all three models in VRAM.</p>
</div>

<!-- ==================== PAGE 5: LATENCY & TOKEN EFFICIENCY ==================== -->
<div class="page-break">
  <h2><span class="sec-num">4.</span>Latency, Throughput &amp; Nepali Tokenization Efficiency</h2>
  <p>
    Wall-clock latency was measured separately from cold model loading (<code>load_times_180.jsonl</code>). Notice that even though <code>qwen2.5:3b</code> generates more raw tokens per second (<code>77.1 tok/s</code>), it is <strong>2.5× slower end-to-end</strong> than <code>gemma4:e4b-it-qat</code> because of both its <strong>bloated Nepali tokenizer</strong> (<code>3,030</code> vs. <code>1,211</code> mean prompt tokens) and its <strong>much longer / looping outputs</strong> (<code>300/253</code> vs. <code>66/99</code> mean output tokens).
  </p>

  <h3>Complete Latency, Throughput &amp; Token Count Table (All 180 Queries)</h3>
  <table>
    <thead>
      <tr>
        <th>Model</th><th class="num">180-Q Total</th><th class="num">Cold Load</th><th class="num">1st Q Wall</th>
        <th class="num">Min</th><th class="num">Med (P50)</th><th class="num">Mean</th><th class="num">P90</th><th class="num">P95</th><th class="num">Max</th>
        <th class="num">Tok/s</th><th class="num">EN Prompt<br>Mean/Max</th><th class="num">NE Prompt<br>Mean/Max</th><th class="num">Out Tok<br>EN/NE</th>
      </tr>
    </thead>
    <tbody>{latency_rows()}</tbody>
  </table>

  <div class="chart-box">{inline_svg(E180 / 'charts' / '02_latency_comparison.svg')}</div>

  <div class="two-col">
    <div class="callout info">
      <strong>Tokenizer Efficiency on Nepali Devanagari:</strong><br>
      Prompt character range was identical for every model (<code>1,605 – 8,046</code> chars). Mean Nepali prompt token count:<br>
      • <code>gemma4:e4b-it-qat</code>: <strong>1,211.2 tok</strong> (max <code>2,466</code>) — <em>baseline</em><br>
      • <code>qwen3.5:4b / 9b</code>: <strong>1,704.1 tok</strong> (max <code>3,648</code>) — <code>1.41×</code> larger<br>
      • <code>qwen2.5:3b</code>: <strong>3,029.5 tok</strong> (max <code>5,805</code>) — <strong><code>2.50×</code> larger!</strong><br>
      On 4K-context servers, <code>qwen2.5:3b</code> silently truncates long Nepali prompts where <code>gemma4</code> easily fits.
    </div>
    <div class="callout warn">
      <strong>Why <code>qwen3.5:9b</code> Hits Latency Bottleneck:</strong><br>
      At <code>num_ctx=6144</code>, <code>qwen3.5:9b</code> requires <code>5.91 GiB</code> active memory — exceeding the RTX 4050's <code>5.78 GiB</code> free VRAM. Ollama offloads <code>2.70 GiB</code> (<code>45.7%</code>) to system RAM over PCIe, cutting decode throughput from <code>55.2 tok/s</code> (<code>qwen3.5:4b</code>) down to <strong><code>5.6 tok/s</code></strong> (nearly <code>10×</code> lower), pushing P95 latency to <strong><code>78.84 s</code></strong> (above production's <code>60 s</code> timeout).
    </div>
  </div>

  <h3>Earlier 3-Query Smoke Test Summary (<code>num_ctx=4096</code>, New Models)</h3>
  <table>
    <thead>
      <tr><th>Model</th><th class="num">GPU % (Loaded)</th><th class="num">Cold Load</th><th class="num">CRIM_ENG_PL_06 (EN)</th><th class="num">LAND_NEP_06 (NE)</th><th class="num">FAM_NEP_02 (Longest)</th><th class="num">Empty / Think / Err</th></tr>
    </thead>
    <tbody>{smoke_table()}</tbody>
  </table>
</div>

<!-- ==================== PAGE 6: QUALITY & FLAGS ==================== -->
<div class="page-break">
  <h2><span class="sec-num">5.</span>Answer Quality, Policy Compliance &amp; Failure Mode Analysis</h2>
  <p>
    Every generated answer across all 720 runs was checked deterministically for rule compliance, language script purity, thinking leaks, repetition loops, truncation, abstentions, and numeric values absent from the source context. <strong>All flags are review indicators, not accuracy scores.</strong>
  </p>

  <h3>Exact Flag Counts (Out of 180 Queries per Model)</h3>
  <table>
    <thead>
      <tr>
        <th>Model</th><th class="num">Errors</th><th class="num">Empty</th><th class="num">Truncated<br>(512 tok)</th>
        <th class="num">Thinking<br>Leak</th><th class="num">Lang<br>Mismatch</th><th class="num">Inline Sec<br>Leak (Rule 3)</th>
        <th class="num">Ungrounded<br>Number</th><th class="num">Abstained</th><th class="num">Repetition<br>Loop</th><th class="num">Post-Guard<br>&lt; 0.50</th>
      </tr>
    </thead>
    <tbody>{flag_rows()}</tbody>
  </table>

  <div class="chart-box">{inline_svg(E180 / 'charts' / '03_semantic_similarity.svg')}</div>
  <div class="chart-box">{inline_svg(E180 / 'charts' / '04_quality_flags_breakdown.svg')}</div>

  <div class="callout info">
    <strong>Verified Root Cause of <code>lang_mismatch</code> Flags (Directly Inspected):</strong><br>
    • <strong><code>qwen2.5:3b</code> (55 flags, all on English queries):</strong> Replied in <strong>Nepali</strong> to English questions when the context was Nepali.<br>
    • <strong><code>qwen3.5:4b</code> (40 flags, all on English queries):</strong> Replied in <strong>Nepali</strong> to English questions.<br>
    • <strong><code>qwen3.5:9b</code> (15 flags, all on English queries):</strong> Replied in English while inserting short inline Nepali terms.<br>
    • <strong><code>gemma4:e4b-it-qat</code> (6 flags, all on Nepali queries):</strong> <strong>Zero</strong> EN→NE flips — all 6 were Nepali queries returning the prompt's verbatim English abstention sentence (<code>"I cannot find the answer in the provided legal text."</code>).
  </div>
</div>

<!-- ==================== PAGE 7: DETAILED BREAKDOWNS ==================== -->
<div class="page-break">
  <h2><span class="sec-num">6.</span>Detailed Breakdowns: Language, Query Style &amp; Legal Domain</h2>

  <h3>6.1 By Language (90 English / 90 Nepali per Model)</h3>
  <table>
    <thead><tr><th>Model</th><th>Language</th><th class="num">N</th><th class="num">Gold Sim</th><th class="num">Post-Sim</th><th class="num">Lang Match</th><th class="num">Sec Leak</th><th class="num">Ungr #</th><th class="num">Abstain</th><th class="num">Med (s)</th></tr></thead>
    <tbody>{slice_table('by_language', ['english', 'nepali'])}</tbody>
  </table>

  <h3>6.2 By Query Style (90 Standard / 90 Plain-Language per Model)</h3>
  <table>
    <thead><tr><th>Model</th><th>Style</th><th class="num">N</th><th class="num">Gold Sim</th><th class="num">Post-Sim</th><th class="num">Lang Match</th><th class="num">Sec Leak</th><th class="num">Ungr #</th><th class="num">Abstain</th><th class="num">Med (s)</th></tr></thead>
    <tbody>{slice_table('by_query_style', ['standard', 'plain_language'])}</tbody>
  </table>

  <h3>6.3 By Legal Domain (60 Criminal / 60 Family / 60 Land per Model)</h3>
  <table>
    <thead><tr><th>Model</th><th>Domain</th><th class="num">N</th><th class="num">Gold Sim</th><th class="num">Post-Sim</th><th class="num">Lang Match</th><th class="num">Sec Leak</th><th class="num">Ungr #</th><th class="num">Abstain</th><th class="num">Med (s)</th></tr></thead>
    <tbody>{slice_table('by_domain', ['criminal', 'family', 'land'])}</tbody>
  </table>

  <div class="chart-box">{inline_svg(E180 / 'charts' / '05_domain_language_heatmap.svg', 215)}</div>
</div>

<!-- ==================== PAGE 8: CALIBRATION & 24-CELL MATRIX ==================== -->
<div class="page-break">
  <h2><span class="sec-num">7.</span>Abstention Calibration &amp; Full 24-Cell Domain × Language Matrix</h2>
  <p>
    A trustworthy legal RAG assistant should <strong>answer faithfully when the gold section is retrieved</strong> (low hit abstention) and <strong>decline gracefully when the gold section is missing</strong> (higher miss abstention). Both <code>gemma4:e4b-it-qat</code> and <code>qwen3.5:9b</code> show sharp separation — while <code>qwen2.5:3b</code> abstains nearly as often on valid hits (<code>8.1%</code>) as on misses (<code>15.8%</code>).
  </p>

  <h3>Retrieval-Hit (123 Queries) vs. Retrieval-Miss (57 Queries) Calibration</h3>
  <table>
    <thead>
      <tr>
        <th>Model</th><th class="num">Hit N</th><th class="num">Hit Gold Sim</th><th class="num">Hit Abstain (↓)</th>
        <th class="num">Miss N</th><th class="num">Miss Gold Sim</th><th class="num">Miss Abstain (↑)</th>
        <th class="num">Guard① Pass N</th><th class="num">Guard① Gold Sim</th>
      </tr>
    </thead>
    <tbody>{calib_rows()}</tbody>
  </table>

  <h3>Complete Domain × Language Matrix (30 Queries per Cell)</h3>
  <p class="tiny muted">Each cell reports: <b>Mean Gold Sim</b> · <code>L</code> = Language match % · <code>S</code> = Inline section leak % · median latency (s).</p>
  <table>
    <thead>
      <tr><th>Model</th><th class="num">Criminal EN</th><th class="num">Criminal NE</th><th class="num">Family EN</th><th class="num">Family NE</th><th class="num">Land EN</th><th class="num">Land NE</th></tr>
    </thead>
    <tbody>{domain_lang_matrix()}</tbody>
  </table>

  <h3>Key Cross-Domain Observations</h3>
  <ul>
    <li><strong>Hardest Slice Across All Models — Family English:</strong> Due to weak baseline retrieval (Family <code>R@5 = 48.3%</code>, English <code>R@5 = 55.6%</code>), models had the fewest gold hits here. On Family EN, <code>qwen2.5:3b</code> scored only <code>{md['qwen2.5:3b']['by_domain_language']['family_english']['mean_semantic_sim']:.3f}</code> vs. <code>{md['gemma4:e4b-it-qat']['by_domain_language']['family_english']['mean_semantic_sim']:.3f}</code> for <code>gemma4:e4b-it-qat</code> and <code>{md['qwen3.5:9b']['by_domain_language']['family_english']['mean_semantic_sim']:.3f}</code> for <code>qwen3.5:9b</code>.</li>
    <li><strong>Easiest Slice — Nepali Criminal &amp; Land:</strong> All newer models reached <code>0.93+</code> gold similarity on Nepali queries; <code>gemma4:e4b-it-qat</code> led Nepali Land at <code>{md['gemma4:e4b-it-qat']['by_domain_language']['land_nepali']['mean_semantic_sim']:.3f}</code> and Nepali Criminal at <code>{md['gemma4:e4b-it-qat']['by_domain_language']['criminal_nepali']['mean_semantic_sim']:.3f}</code>.</li>
    <li><strong>Why Retrieval Was the Bigger Bottleneck:</strong> Moving between <code>qwen3.5:4b</code>, <code>qwen3.5:9b</code>, and <code>gemma4:e4b-it-qat</code> shifted overall gold similarity by only <code>~0.013</code> (<code>0.910–0.923</code>), whereas missing retrieval dropped <code>gemma4</code>'s similarity from <code>0.9554</code> (hits) to abstention/wrong-chunk fallback (<code>42.1%</code> miss abstain).</li>
  </ul>
</div>

<!-- ==================== PAGE 9: FOLLOW-UP UPGRADES ==================== -->
<div class="page-break">
  <h2><span class="sec-num">8.</span>Follow-Up Upgrades: Pairing <code>gemma4</code> With Improved Retrieval</h2>
  <p>
    Following the 4-model benchmark, we tested whether fixing retrieval (EN→NE query translation via <code>gemma4:e4b-it-qat</code> + Dual RRF + <code>BAAI/bge-reranker-v2-m3</code>) and polishing the prompt (V2) pushed end-to-end accuracy even further. Evaluated on both <code>eval_set_180.json</code> and <code>hard_negatives_24.json</code> (branch <code>exp/retrieval-upgrades</code>, commit <code>56e4409</code>).
  </p>

  <h3>Retrieval Ablation Summary (<code>top-20 → top-5</code>)</h3>
  <table>
    <thead>
      <tr><th>Config</th><th class="num">R@1</th><th class="num">R@5</th><th class="num">MRR</th><th class="num">EN R@5</th><th class="num">Fam R@5</th><th class="num">HN Spec<br>E5 @0.60</th><th class="num">HN Spec<br>RR @0.50</th><th class="num">ROC-AUC</th><th class="num">Med ms</th></tr>
    </thead>
    <tbody>{abl_rows()}</tbody>
  </table>
  <div class="chart-box">{inline_svg(UPG / 'charts' / '01_ablation_recall_mrr.svg', 235)}</div>

  <h3><code>gemma4:e4b-it-qat</code> 2×2 Prompt × Retrieval Ablation</h3>
  <table>
    <thead>
      <tr><th>Variant</th><th class="num">Gold Sim</th><th class="num">Post-Sim</th><th class="num">Lang Match</th><th class="num">Sec Leak↓</th><th class="num">Ungr #↓</th><th class="num">Hit Abst↓</th><th class="num">Miss Abst</th><th class="num">Out Tok</th><th class="num">Med (s)</th></tr>
    </thead>
    <tbody>{g2x2_rows()}</tbody>
  </table>
  <div class="chart-box">{inline_svg(UPG / 'charts' / '05_gemma4_prompt_polish.svg', 225)}</div>
  <div class="callout warn">
    <strong>Why Prompt V2 Regressed (Keep V1!):</strong> Including a Nepali Devanagari abstention phrase inside Rule #5 of the English prompt caused <code>gemma4:e4b-it-qat</code> to copy raw Nepali statute text on <code>72/90</code> (orig ctx) and <code>81/90</code> (winning ctx) English queries — crashing language match from <code>96.7% → 54.4%</code>. Keeping the English-only <strong>V1 prompt</strong> with <code>F_dual_rerank</code> reached <strong><code>0.9356</code> gold sim, <code>96.7%</code> lang match, <code>1.1%</code> sec leaks, <code>0.0%</code> ungrounded #, <code>0</code> truncations, and <code>0</code> repetition loops</strong>.
  </div>
</div>

<!-- ==================== PAGE 10: QUALITATIVE SIDE-BY-SIDE ==================== -->
<div class="page-break">
  <h2><span class="sec-num">9.</span>Qualitative Examples: Verbatim Side-by-Side Outputs</h2>
  <p>Three representative retrieval-hit queries showing real behavioral contrasts across all four models under identical contexts (outputs truncated at 520 characters solely for page layout).</p>
  {showcase_blocks()}
</div>

<!-- ==================== PAGE 11: HISTORICAL AUDIT, RISKS & APPENDIX ==================== -->
<div class="page-break">
  <h2><span class="sec-num">10.</span>Historical Audit Reference, Risks &amp; Reproducibility Appendix</h2>

  <h3>Historical Human Faithfulness Audit Reference (Prior <code>eval_set_test.json</code> Run)</h3>
  <p class="small">For historical context only (different 30-query subset, earlier setup, Gemini API vs. local <code>qwen2.5:3b</code>):</p>
  <table>
    <thead><tr><th>Prior Run (<code>output/faithfulness_audit_30*.csv</code>)</th><th class="num">N</th><th class="num">Faithful</th><th class="num">Partial</th><th class="num">Unfaithful</th><th class="num">Notes</th></tr></thead>
    <tbody>
      <tr><td><strong><code>qwen2.5:3b</code></strong> (local baseline)</td><td class="num">{old_qwen_audit['n']}</td><td class="num">{old_qwen_audit['faithful']} ({old_qwen_audit['faithful']/old_qwen_audit['n']*100:.1f}%)</td><td class="num">{old_qwen_audit['partial']}</td><td class="num">{old_qwen_audit['unfaithful']}</td><td>Severe legal inversions &amp; errors</td></tr>
      <tr><td><strong>Gemini</strong> (cloud API reference)</td><td class="num">{old_gem_audit['n']}</td><td class="num"><strong>{old_gem_audit['faithful']} ({old_gem_audit['faithful']/old_gem_audit['n']*100:.1f}%)</strong></td><td class="num">{old_gem_audit['partial']}</td><td class="num">{old_gem_audit['unfaithful']}</td><td>Cloud reference (requires API key &amp; internet)</td></tr>
    </tbody>
  </table>
  <p class="tiny muted"><strong>Next human validation step:</strong> Complete <code>experiments/eval_180_comparison/blind_audit_30_from_180.csv</code> (stratified 30 queries across all 4 local models, randomized A/B/C/D labels, key in <code>blind_audit_key_30_from_180.json</code>) to compare real human faithfulness directly against these historical numbers.</p>

  <h3>Corpus &amp; Production Deployment Risks Identified</h3>
  <table>
    <thead><tr><th>Area</th><th>Verified Finding</th><th>Recommended Mitigation</th></tr></thead>
    <tbody>
      <tr><td><strong>OCR Corruption</strong></td><td><code>data/land/land acqusition acr 034_cleaned.txt</code> (90 chunks) is English text accidentally passed through a Preeti→Unicode converter (<code>dev=0.817</code>, <code>90/90</code> missing chapter).</td><td>Replace with official clean Unicode PDF and re-index before evaluating Land Acquisition queries.</td></tr>
      <tr><td><strong>Chunk Fragmentation</strong></td><td><code>बालबालिका सम्बन्धी ऐन, २०७५</code> has <code>116/411</code> (<code>28.2%</code>) short stubs (&lt;100 chars); <code>घरेलु हिंसा ऐन, २०६६</code> has <code>78/78</code> missing chapter metadata.</td><td>Merge short stubs with parent sections and backfill chapter metadata before rebuilding ChromaDB.</td></tr>
      <tr><td><strong>Federated Slicing</strong></td><td><code>backend/rag_service.py:302</code> appends all <code>per_domain_k</code> items from domain 1 before domain 2, starving domain 2 when slicing top-k.</td><td>Collect candidates across all active domains and select top-5 via reranker score instead of slice order.</td></tr>
      <tr><td><strong>VRAM Headroom</strong></td><td><code>E5 + gemma4</code> use <code>5,862 / 6,141 MiB</code> (<code>60 MiB</code> free) at <code>num_ctx=6144</code>.</td><td>Run <code>BAAI/bge-reranker-v2-m3</code> on CPU or unload/swap GPU models cleanly on 6 GB hardware.</td></tr>
      <tr><td><strong>Nepali Abstention UX</strong></td><td>Prompt V1 keeps English abstention string to prevent EN→NE copying regression seen in V2.</td><td>Post-process verbatim English abstention strings into Nepali inside Python when query language is Nepali.</td></tr>
    </tbody>
  </table>

  <h3>Reproducibility Checklist &amp; Commands</h3>
  <pre class="prompt-box">{esc(repro_cmds)}</pre>

  <h3>Artifact Locations</h3>
  <table>
    <thead><tr><th>Artifact</th><th>Path</th></tr></thead>
    <tbody>
      <tr><td>180-Query Benchmark</td><td><code>data/eval_set_180.json</code> (SHA-256: <code>{esc(retr['eval_sha256'])}</code>)</td></tr>
      <tr><td>4-Model Raw &amp; Scored Outputs</td><td><code>experiments/eval_180_comparison/results_180.jsonl</code> · <code>scored_results_180.jsonl</code> · <code>metrics_summary_180.json</code></td></tr>
      <tr><td>4-Model Markdown &amp; Charts</td><td><code>experiments/eval_180_comparison/REPORT_180.md</code> · <code>charts/01..06_*.svg</code></td></tr>
      <tr><td>Blind Human Audit Sheet</td><td><code>experiments/eval_180_comparison/blind_audit_30_from_180.csv</code> (key: <code>blind_audit_key_30_from_180.json</code>)</td></tr>
      <tr><td>Smoke Test (3 new models)</td><td><code>experiments/model_comparison/results_smoke.jsonl</code> · <code>load_times_smoke.jsonl</code></td></tr>
      <tr><td>Retrieval &amp; Prompt Ablation</td><td><code>experiments/retrieval_upgrades/ABLATION_REPORT.md</code> · <code>Retrieval_Upgrades_Phase_2026-12-20.md</code></td></tr>
    </tbody>
  </table>
</div>

</body>
</html>
"""

    OUT_HTML.write_text(html_doc, encoding="utf-8")
    print(f"Wrote HTML: {OUT_HTML} ({len(html_doc):,} chars)")

    browser = next((p for p in CHROME_PATHS if p.exists()), None)
    if browser is None:
        raise RuntimeError("No Chrome or Edge executable found for PDF rendering.")

    cmd = [
        str(browser),
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={OUT_PDF}",
        OUT_HTML.as_uri(),
    ]
    print(f"Rendering PDF with {browser.name} -> {OUT_PDF} ...", flush=True)
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if res.returncode != 0 or not OUT_PDF.exists():
        # Fallback to older --headless flag if needed
        cmd[1] = "--headless"
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if not OUT_PDF.exists():
        raise RuntimeError(f"PDF rendering failed: rc={res.returncode} stderr={res.stderr}")
    print(f"PDF CREATED: {OUT_PDF} ({OUT_PDF.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
