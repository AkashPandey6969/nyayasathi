"""Read-only OCR & chunk quality audit across all 8 Acts in output/*_chunks.json."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "ocr_audit.json"


def dev_ratio(s: str) -> float:
    letters = [c for c in s if c.isalpha()]
    return sum(1 for c in letters if "\u0900" <= c <= "\u097f") / len(letters) if letters else 0.0


def main() -> None:
    report = {}
    for dom in ["criminal", "family", "land"]:
        chunks = json.loads((ROOT / "output" / f"{dom}_chunks.json").read_text(encoding="utf-8"))
        by_act: dict[str, list[dict]] = {}
        for ch in chunks:
            act = ch.get("metadata", {}).get("act_name", "UNKNOWN")
            by_act.setdefault(act, []).append(ch)
        report[dom] = {}
        for act, lst in by_act.items():
            ratios = []
            short_stubs = 0
            truncated_tail = 0
            mojibake_suspect = 0
            missing_chapter = 0
            preamble_in_sec = 0
            for ch in lst:
                m = ch.get("metadata", {})
                txt = (ch.get("content") or ch.get("text") or ch.get("page_content") or "").strip()
                r = dev_ratio(txt)
                ratios.append(r)
                if len(txt) < 100:
                    short_stubs += 1
                if re.search(r"(?:तर\s*[-–]?|देहायका.*[:：–-]|देहाय बमोजिम[:：–-]|िर[,\-]?)\s*$", txt):
                    truncated_tail += 1
                # High count of Preeti-scrambled English sequences or Devanagari OCR artifacts
                if re.search(r"ीबलम|ब्अत्र|क्भउत|द्दण्घद्ध|उपदफा \(१९", txt):
                    mojibake_suspect += 1
                if not m.get("chapter") or m.get("chapter") in ("None", "Unknown Chapter"):
                    missing_chapter += 1
                if "प्रस्तावना" in txt[:180] and m.get("section_number", "") not in ("", "Unknown Section"):
                    preamble_in_sec += 1
            report[dom][act] = {
                "chunk_count": len(lst),
                "mean_dev_ratio": round(sum(ratios) / len(ratios), 3) if ratios else 0.0,
                "short_stubs_lt100": short_stubs,
                "truncated_tail": truncated_tail,
                "mojibake_chunks": mojibake_suspect,
                "missing_chapter_meta": missing_chapter,
                "preamble_mislabeled_as_section": preamble_in_sec,
            }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {OUT}")
    for dom, acts in report.items():
        print(f"=== {dom} ===")
        for act, s in acts.items():
            print(f"  {act}: n={s['chunk_count']} dev={s['mean_dev_ratio']:.2f} mojibake={s['mojibake_chunks']} trunc={s['truncated_tail']} stub={s['short_stubs_lt100']} no_ch={s['missing_chapter_meta']} preamb={s['preamble_mislabeled_as_section']}")


if __name__ == "__main__":
    main()
