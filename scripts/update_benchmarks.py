"""Generate final README, Model Card, and LinkedIn benchmark summaries from eval JSON logs.

Usage (after Kaggle T4 / RunPod evaluation):
    python scripts/update_benchmarks.py \
      --raw logs/eval_baseline_raw.json \
      --wrapper logs/eval_baseline_wrapper.json \
      --sutram logs/eval_sutram_4b.json \
      --adapter-dir checkpoints/sutram-4b-v1/final_adapter
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import GOLD_CATEGORIES


def _dir_size_mb(path: Path | None) -> str:
    if path is None or not path.exists():
        return "< 150 MB"
    total_bytes = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return f"{total_bytes / (1024 * 1024):.1f} MB"


def _stress_loop_rate(report: dict[str, Any]) -> str:
    stress = report.get("stress")
    if not stress or "overall" not in stress:
        return "—"
    return f"{stress['overall']['loop_rate_pct']:.2f}%"


def build_overall_table(
    raw: dict[str, Any],
    wrapper: dict[str, Any],
    sutram: dict[str, Any],
    adapter_size: str,
) -> str:
    lines = [
        "### Overall Results (`data/gold_eval.jsonl` + `data/stress_long.jsonl`)",
        "",
        "| System | Gold chrF++ | Gold BLEU | Gold Loop Rate (%) | Long Stress Loop Rate (%) | Adapter Size |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        (
            f"| `sarvamai/sarvam-translate` (Vanilla) | {raw['overall']['chrf_pp']:.2f} | "
            f"{raw['overall']['bleu']:.2f} | {raw['overall']['loop_rate_pct']:.2f}% | "
            f"{_stress_loop_rate(raw)} | — |"
        ),
        (
            f"| `sarvamai/sarvam-translate` + Sutram Wrapper | {wrapper['overall']['chrf_pp']:.2f} | "
            f"{wrapper['overall']['bleu']:.2f} | {wrapper['overall']['loop_rate_pct']:.2f}% | "
            f"{_stress_loop_rate(wrapper)} | — |"
        ),
        (
            f"| **`Sutram-4B` (QLoRA + Sutram Wrapper)** | **{sutram['overall']['chrf_pp']:.2f}** | "
            f"**{sutram['overall']['bleu']:.2f}** | **{sutram['overall']['loop_rate_pct']:.2f}%** | "
            f"**{_stress_loop_rate(sutram)}** | `{adapter_size}` |"
        ),
    ]
    return "\n".join(lines)


def build_category_table(raw: dict[str, Any], sutram: dict[str, Any]) -> str:
    lines = [
        "### Per-Category Breakdown (`data/gold_eval.jsonl`)",
        "",
        "| Category | Vanilla chrF++ | Sutram-4B chrF++ | Δ chrF++ | Vanilla BLEU | Sutram-4B BLEU | Sutram-4B Loop Rate (%) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    raw_cats = raw.get("categories", {})
    sut_cats = sutram.get("categories", {})
    for cat in GOLD_CATEGORIES:
        if cat not in raw_cats or cat not in sut_cats:
            continue
        r = raw_cats[cat]
        s = sut_cats[cat]
        delta = float(s["chrf_pp"]) - float(r["chrf_pp"])
        lines.append(
            f"| `{cat}` | {r['chrf_pp']:.2f} | **{s['chrf_pp']:.2f}** | **{delta:+.2f}** | "
            f"{r['bleu']:.2f} | {s['bleu']:.2f} | {s['loop_rate_pct']:.2f}% |"
        )
    return "\n".join(lines)


def build_qualitative_highlights(raw: dict[str, Any], sutram: dict[str, Any], limit_per_cat: int = 1) -> str:
    raw_by_id = {ex["id"]: ex for ex in raw.get("examples", [])}
    seen_cats: dict[str, int] = {}
    lines = [
        "### Sample Before vs. After Translations (for README / LinkedIn)",
        "",
        "| Category | Manglish Input | Vanilla `sarvam-translate` | `Sutram-4B` |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for ex in sutram.get("examples", []):
        cat = ex["category"]
        if seen_cats.get(cat, 0) >= limit_per_cat:
            continue
        before = raw_by_id.get(ex["id"], {})
        if before.get("prediction", "").strip() == ex.get("prediction", "").strip():
            continue
        seen_cats[cat] = seen_cats.get(cat, 0) + 1
        lines.append(
            f"| `{cat}` | {ex['input']} | {before.get('prediction', '')} | **{ex['prediction']}** |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Format final Sutram benchmark tables from eval JSON logs.")
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--wrapper", type=Path, required=True)
    parser.add_argument("--sutram", type=Path, required=True)
    parser.add_argument("--adapter-dir", type=Path, default=None)
    parser.add_argument("--output-md", type=Path, default=None, help="Optional path to save Markdown report.")
    args = parser.parse_args(argv)

    raw = json.loads(args.raw.read_text(encoding="utf-8"))
    wrapper = json.loads(args.wrapper.read_text(encoding="utf-8"))
    sutram = json.loads(args.sutram.read_text(encoding="utf-8"))
    adapter_size = _dir_size_mb(args.adapter_dir)

    sections = [
        build_overall_table(raw, wrapper, sutram, adapter_size),
        "",
        build_category_table(raw, sutram),
        "",
        build_qualitative_highlights(raw, sutram),
    ]
    rendered = "\n".join(sections)

    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
