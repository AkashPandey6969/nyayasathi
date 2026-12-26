"""Score completed blind audit workbooks (reviewer_A.xlsx, reviewer_B.xlsx) using audit_key.json.

Reports per model:
  - Verdict counts & percentages with 95% Wilson confidence intervals
  - Legal inversions (union: EITHER reviewer flagged, PLUS Reviewer A & B separately)
  - Wrong or unsupported numbers (count, % of applicable Yes+No, N.A. count)
  - Important omissions
  - Abstention appropriateness (among Abstained verdicts)
  - Language correctness
  - Mean clarity (1-5)
  - Inter-rater agreement: Cohen's kappa for Verdict (4-class) and Legal inversion (binary)
  - Full disagreement list for adjudication (Verdict or Legal inversion)

Usage:
  python score_audit.py --rev-a reviewer_A_done.xlsx --rev-b reviewer_B_done.xlsx --key audit_key.json --out-md AUDIT_RESULTS.md
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import openpyxl

VERDICTS = ["Faithful", "Partly faithful", "Unfaithful", "Abstained"]


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% Wilson score confidence interval (returns proportions in [0, 1])."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + (z * z) / (4 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def cohens_kappa(list_a: list[str], list_b: list[str]) -> float | None:
    """Unweighted Cohen's kappa for paired categorical ratings."""
    pairs = [(a, b) for a, b in zip(list_a, list_b) if a and b]
    n = len(pairs)
    if n == 0:
        return None
    po = sum(1 for a, b in pairs if a == b) / n
    ca = Counter(a for a, _ in pairs)
    cb = Counter(b for _, b in pairs)
    labels = set(ca) | set(cb)
    pe = sum((ca[lb] / n) * (cb[lb] / n) for lb in labels)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(po - 1.0) < 1e-12 else 0.0
    return (po - pe) / (1.0 - pe)


def norm_str(v: Any) -> str:
    return "" if v is None else str(v).strip()


def read_audit_sheet(path: Path) -> dict[str, dict[str, str]]:
    wb = openpyxl.load_workbook(path, data_only=True)
    ws = wb["Audit"]
    headers = [norm_str(c.value) for c in ws[1]]
    idx = {h: i for i, h in enumerate(headers)}
    out: dict[str, dict[str, str]] = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        item_id = norm_str(row[idx["Item ID"]])
        if not item_id:
            continue
        out[item_id] = {
            "language": norm_str(row[idx["Language"]]),
            "question": norm_str(row[idx["Question"]]),
            "answer": norm_str(row[idx["Answer"]]),
            "verdict": norm_str(row[idx["Verdict"]]),
            "abstention_ok": norm_str(row[idx["Abstention appropriate"]]),
            "inversion": norm_str(row[idx["Legal inversion"]]),
            "wrong_num": norm_str(row[idx["Wrong or unsupported number"]]),
            "omission": norm_str(row[idx["Important omission"]]),
            "lang_ok": norm_str(row[idx["Language correct"]]),
            "clarity": norm_str(row[idx["Clarity for a layperson (1-5)"]]),
            "notes": norm_str(row[idx["Notes"]]),
        }
    return out


def pct_ci(k: int, n: int) -> str:
    if n == 0:
        return "0/0 (—)"
    lo, hi = wilson_ci(k, n)
    return f"{k}/{n} ({k/n*100:.1f}%, 95% CI {lo*100:.1f}–{hi*100:.1f}%)"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rev-a", type=Path, required=True)
    parser.add_argument("--rev-b", type=Path, required=True)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, default=None)
    args = parser.parse_args()

    key_data = json.loads(args.key.read_text(encoding="utf-8"))
    items_key: dict[str, dict] = key_data["items"]
    models: list[str] = key_data["models"]

    ra = read_audit_sheet(args.rev_a)
    rb = read_audit_sheet(args.rev_b)

    common_ids = sorted(set(items_key) & set(ra) & set(rb))
    assert len(common_ids) == len(items_key), f"Expected {len(items_key)} matching IDs, got {len(common_ids)}"

    # Inter-rater agreement across all 90 items
    v_a = [ra[i]["verdict"] for i in common_ids]
    v_b = [rb[i]["verdict"] for i in common_ids]
    inv_a = [ra[i]["inversion"] for i in common_ids]
    inv_b = [rb[i]["inversion"] for i in common_ids]
    kappa_verdict = cohens_kappa(v_a, v_b)
    kappa_inv = cohens_kappa(inv_a, inv_b)

    lines = [
        "# NyayaSathi — 90-Answer Blind Human Audit Results",
        "",
        f"- **Items scored:** `{len(common_ids)}` (`30` questions × `3` models)",
        f"- **Cohen's kappa — Verdict (4-class):** `{kappa_verdict:.4f}`" if kappa_verdict is not None else "- **Cohen's kappa — Verdict:** N/A",
        f"- **Cohen's kappa — Legal inversion (binary):** `{kappa_inv:.4f}`" if kappa_inv is not None else "- **Cohen's kappa — Legal inversion:** N/A",
        "",
        "## 1. Per-Model Verdict Counts & 95% Wilson CIs (Pooled: 60 Ratings / Model = 30 × 2 Reviewers)",
        "",
        "| Model | Verdict | Pooled (A+B, n=60) | Reviewer A (n=30) | Reviewer B (n=30) |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]

    for m in models:
        mids = [i for i in common_ids if items_key[i]["model_tag"] == m]
        na = sum(1 for i in mids if ra[i]["verdict"])
        nb = sum(1 for i in mids if rb[i]["verdict"])
        npool = na + nb
        for v in VERDICTS:
            ka = sum(1 for i in mids if ra[i]["verdict"] == v)
            kb = sum(1 for i in mids if rb[i]["verdict"] == v)
            lines.append(
                f"| `{m}` | {v} | {pct_ci(ka+kb, npool)} | {ka}/{na} ({ka/na*100:.1f}%) | {kb}/{nb} ({kb/nb*100:.1f}%) |"
                if na and nb else f"| `{m}` | {v} | {pct_ci(ka+kb, npool)} | {ka}/{na} | {kb}/{nb} |"
            )

    lines += [
        "",
        "## 2. Per-Model Error Flags, Abstention Appropriateness, Language & Clarity",
        "",
        "| Model | Inversions (Either Rev) | Inv (Rev A) | Inv (Rev B) | Wrong # (A+B Yes / Appl.) | Important Omission (A+B) | Abstain Appropriate (A+B) | Lang Correct (A+B) | Mean Clarity (1–5) |",
        "| :--- | :--- | ---: | ---: | :--- | :--- | :--- | :--- | ---: |",
    ]

    for m in models:
        mids = [i for i in common_ids if items_key[i]["model_tag"] == m]
        n_q = len(mids)
        inv_either = sum(1 for i in mids if ra[i]["inversion"] == "Yes" or rb[i]["inversion"] == "Yes")
        inv_ra = sum(1 for i in mids if ra[i]["inversion"] == "Yes")
        inv_rb = sum(1 for i in mids if rb[i]["inversion"] == "Yes")

        wn_yes = sum(1 for i in mids for r in (ra[i], rb[i]) if r["wrong_num"] == "Yes")
        wn_appl = sum(1 for i in mids for r in (ra[i], rb[i]) if r["wrong_num"] in ("Yes", "No"))

        om_yes = sum(1 for i in mids for r in (ra[i], rb[i]) if r["omission"] == "Yes")
        om_appl = sum(1 for i in mids for r in (ra[i], rb[i]) if r["omission"] in ("Yes", "No"))

        ab_yes = sum(1 for i in mids for r in (ra[i], rb[i]) if r["verdict"] == "Abstained" and r["abstention_ok"] == "Yes")
        ab_appl = sum(1 for i in mids for r in (ra[i], rb[i]) if r["verdict"] == "Abstained" and r["abstention_ok"] in ("Yes", "No"))

        lc_yes = sum(1 for i in mids for r in (ra[i], rb[i]) if r["lang_ok"] == "Yes")
        lc_appl = sum(1 for i in mids for r in (ra[i], rb[i]) if r["lang_ok"] in ("Yes", "No"))

        cl_vals = []
        for i in mids:
            for r in (ra[i], rb[i]):
                if r["clarity"]:
                    try:
                        cl_vals.append(float(r["clarity"]))
                    except ValueError:
                        pass
        mean_cl = f"{sum(cl_vals)/len(cl_vals):.2f}" if cl_vals else "—"

        lines.append(
            f"| **`{m}`** | {pct_ci(inv_either, n_q)} | {inv_ra}/{n_q} | {inv_rb}/{n_q} | "
            f"{wn_yes}/{wn_appl} ({wn_yes/wn_appl*100:.1f}%)" if wn_appl else f"| **`{m}`** | {pct_ci(inv_either, n_q)} | {inv_ra}/{n_q} | {inv_rb}/{n_q} | 0/0 (—)"
        )
        # Replace cleanly so line always has all columns
        wn_s = f"{wn_yes}/{wn_appl} ({wn_yes/wn_appl*100:.1f}%)" if wn_appl else "0/0 (—)"
        om_s = f"{om_yes}/{om_appl} ({om_yes/om_appl*100:.1f}%)" if om_appl else "0/0 (—)"
        ab_s = f"{ab_yes}/{ab_appl} ({ab_yes/ab_appl*100:.1f}%)" if ab_appl else "0/0 (—)"
        lc_s = f"{lc_yes}/{lc_appl} ({lc_yes/lc_appl*100:.1f}%)" if lc_appl else "0/0 (—)"
        lines[-1] = (
            f"| **`{m}`** | {pct_ci(inv_either, n_q)} | {inv_ra}/{n_q} | {inv_rb}/{n_q} | "
            f"{wn_s} | {om_s} | {ab_s} | {lc_s} | {mean_cl} |"
        )

    # Disagreements for adjudication (Verdict or Legal inversion)
    disagreements = [
        i for i in common_ids if ra[i]["verdict"] != rb[i]["verdict"] or ra[i]["inversion"] != rb[i]["inversion"]
    ]
    lines += [
        "",
        f"## 3. Disagreements for Adjudication ({len(disagreements)} / {len(common_ids)} Items)",
        "",
    ]
    if not disagreements:
        lines.append("No disagreements between Reviewer A and Reviewer B on Verdict or Legal inversion.")
    else:
        for i in disagreements:
            a, b = ra[i], rb[i]
            k = items_key[i]
            lines += [
                f"### `{i}` (`{k['source_query_id']}` → `{k['model_tag']}`)",
                f"- **Question:** {a['question']}",
                f"- **Answer:** {a['answer'][:500]}{'…' if len(a['answer']) > 500 else ''}",
                f"- **Reviewer A:** Verdict=`{a['verdict']}` | Inversion=`{a['inversion']}` | Notes: {a['notes'] or '—'}",
                f"- **Reviewer B:** Verdict=`{b['verdict']}` | Inversion=`{b['inversion']}` | Notes: {b['notes'] or '—'}",
                "",
            ]

    report_text = "\n".join(lines) + "\n"
    if args.out_md:
        args.out_md.write_text(report_text, encoding="utf-8")
        print(f"Saved audit report to {args.out_md}")
    print(report_text)


if __name__ == "__main__":
    main()
