"""Evaluation harness and Markdown report generator for Sutram.

Computes overall and per-category:
- chrF++ (`sacrebleu.metrics.CHRF(word_order=2)`)
- BLEU (`sacrebleu.metrics.BLEU()`)
- Repetition Loop Rate (%) via `src/loop_detector.py`

Evaluates vanilla `sarvamai/sarvam-translate`, wrapper-only baseline, or LoRA-adapted
`Sutram-4B` over `data/gold_eval.jsonl` and `data/stress_long.jsonl`, and formats
Before-vs-After Markdown comparison tables ready for README.md.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

from sacrebleu.metrics import BLEU, CHRF

from src import DEFAULT_MODEL_ID, GOLD_CATEGORIES
from src.dataset import validate_eval_jsonl
from src.infer import SutramTranslator
from src.loop_detector import detect_repetition_loop


def compute_corpus_metrics(
    predictions: Sequence[str],
    references: Sequence[str],
) -> dict[str, float | int]:
    """Compute sacrebleu chrF++, BLEU, and Repetition Loop Rate (%) for a set of outputs."""
    if len(predictions) != len(references):
        raise ValueError(
            f"Prediction count ({len(predictions)}) != reference count ({len(references)})."
        )
    if not predictions:
        return {
            "count": 0,
            "chrf_pp": 0.0,
            "bleu": 0.0,
            "loop_count": 0,
            "loop_rate_pct": 0.0,
        }

    chrf_metric = CHRF(word_order=2)
    bleu_metric = BLEU()

    chrf_score = float(chrf_metric.corpus_score(list(predictions), [list(references)]).score)
    bleu_score = float(bleu_metric.corpus_score(list(predictions), [list(references)]).score)

    loop_count = sum(1 for pred in predictions if detect_repetition_loop(pred).is_looping)
    loop_rate_pct = (loop_count / len(predictions)) * 100.0

    return {
        "count": len(predictions),
        "chrf_pp": round(chrf_score, 2),
        "bleu": round(bleu_score, 2),
        "loop_count": loop_count,
        "loop_rate_pct": round(loop_rate_pct, 2),
    }


def evaluate_predictions(
    records: Sequence[dict[str, Any]],
    predictions: Sequence[str],
    tag: str = "run",
) -> dict[str, Any]:
    """Compute overall and per-category metrics from evaluation records and predictions."""
    if len(records) != len(predictions):
        raise ValueError(
            f"Record count ({len(records)}) != prediction count ({len(predictions)})."
        )

    all_refs = [rec["target"] for rec in records]
    overall = compute_corpus_metrics(predictions, all_refs)

    by_category_preds: dict[str, list[str]] = defaultdict(list)
    by_category_refs: dict[str, list[str]] = defaultdict(list)

    per_example: list[dict[str, Any]] = []
    for rec, pred in zip(records, predictions):
        cat = rec["category"]
        by_category_preds[cat].append(pred)
        by_category_refs[cat].append(rec["target"])
        loop_report = detect_repetition_loop(pred)
        per_example.append(
            {
                "id": rec["id"],
                "category": cat,
                "input": rec["input"],
                "target": rec["target"],
                "prediction": pred,
                "is_looping": loop_report.is_looping,
                "loop_reason": loop_report.reason,
            }
        )

    ordered_cats = [c for c in GOLD_CATEGORIES if c in by_category_preds] + sorted(
        c for c in by_category_preds if c not in GOLD_CATEGORIES
    )
    categories: dict[str, dict[str, float | int]] = {
        cat: compute_corpus_metrics(by_category_preds[cat], by_category_refs[cat])
        for cat in ordered_cats
    }

    return {
        "tag": tag,
        "overall": overall,
        "categories": categories,
        "examples": per_example,
    }


def format_single_run_markdown(report: dict[str, Any]) -> str:
    """Format a single evaluation report as a Markdown table."""
    lines = [
        f"### Evaluation Summary: `{report.get('tag', 'run')}`",
        "",
        "| Split / Category | N | chrF++ | BLEU | Loop Rate (%) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    overall = report["overall"]
    lines.append(
        f"| **Overall** | {overall['count']} | **{overall['chrf_pp']:.2f}** | "
        f"**{overall['bleu']:.2f}** | **{overall['loop_rate_pct']:.2f}%** |"
    )
    for cat, metrics in report.get("categories", {}).items():
        lines.append(
            f"| `{cat}` | {metrics['count']} | {metrics['chrf_pp']:.2f} | "
            f"{metrics['bleu']:.2f} | {metrics['loop_rate_pct']:.2f}% |"
        )

    if "stress" in report and report["stress"]:
        st = report["stress"]["overall"]
        lines.append(
            f"| **`stress_long`** | {st['count']} | {st['chrf_pp']:.2f} | "
            f"{st['bleu']:.2f} | **{st['loop_rate_pct']:.2f}%** |"
        )

    return "\n".join(lines)


def format_comparison_markdown(
    before_report: dict[str, Any],
    after_report: dict[str, Any],
) -> str:
    """Format a Before-vs-After Markdown table with chrF++, BLEU, and Loop Rate deltas."""
    before_tag = before_report.get("tag", "Before")
    after_tag = after_report.get("tag", "After")

    lines = [
        f"### Before vs. After: `{before_tag}` -> `{after_tag}`",
        "",
        "| Split / Category | Before chrF++ | After chrF++ | Δ chrF++ | Before BLEU | After BLEU | Δ BLEU | Before Loop % | After Loop % | Δ Loop % |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    def _row(label: str, b: dict[str, Any], a: dict[str, Any]) -> str:
        d_chrf = float(a["chrf_pp"]) - float(b["chrf_pp"])
        d_bleu = float(a["bleu"]) - float(b["bleu"])
        d_loop = float(a["loop_rate_pct"]) - float(b["loop_rate_pct"])
        return (
            f"| {label} | {b['chrf_pp']:.2f} | {a['chrf_pp']:.2f} | {d_chrf:+.2f} | "
            f"{b['bleu']:.2f} | {a['bleu']:.2f} | {d_bleu:+.2f} | "
            f"{b['loop_rate_pct']:.2f}% | {a['loop_rate_pct']:.2f}% | {d_loop:+.2f}% |"
        )

    lines.append(_row("**Overall (Gold)**", before_report["overall"], after_report["overall"]))

    all_cats = list(dict.fromkeys([*before_report.get("categories", {}).keys(), *after_report.get("categories", {}).keys()]))
    for cat in all_cats:
        if cat in before_report.get("categories", {}) and cat in after_report.get("categories", {}):
            lines.append(_row(f"`{cat}`", before_report["categories"][cat], after_report["categories"][cat]))

    if before_report.get("stress") and after_report.get("stress"):
        lines.append(
            _row(
                "**`stress_long`**",
                before_report["stress"]["overall"],
                after_report["stress"]["overall"],
            )
        )

    return "\n".join(lines)


def run_evaluation(
    translator: SutramTranslator,
    eval_file: Path,
    stress_file: Path | None = None,
    tag: str = "eval",
) -> dict[str, Any]:
    """Run translator inference across gold eval (and optional long stress set) and score."""
    gold_records = validate_eval_jsonl(eval_file, require_gold_categories=True)
    gold_preds: list[str] = []
    for idx, rec in enumerate(gold_records, start=1):
        gold_preds.append(translator.translate(rec["input"]).text)
        if idx % 10 == 0 or idx == len(gold_records):
            print(f"[{tag}] Gold eval progress: {idx}/{len(gold_records)}", flush=True)
    report = evaluate_predictions(gold_records, gold_preds, tag=tag)

    if stress_file is not None and stress_file.exists():
        stress_records = validate_eval_jsonl(stress_file, require_gold_categories=False)
        stress_preds: list[str] = []
        for idx, rec in enumerate(stress_records, start=1):
            stress_preds.append(translator.translate(rec["input"]).text)
            print(f"[{tag}] Stress eval progress: {idx}/{len(stress_records)}", flush=True)
        report["stress"] = evaluate_predictions(stress_records, stress_preds, tag=f"{tag}-stress")

    return report


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate Sutram / sarvamai/sarvam-translate on gold_eval.jsonl and stress_long.jsonl."
    )
    parser.add_argument(
        "--compare",
        nargs=2,
        type=Path,
        metavar=("BEFORE_JSON", "AFTER_JSON"),
        default=None,
        help="Compare two saved evaluation JSON files and print a Before-vs-After Markdown table.",
    )
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="Base Hugging Face model ID.")
    parser.add_argument("--adapter", default=None, help="Optional LoRA adapter path or HF ID (e.g. Sutram-4B).")
    parser.add_argument("--eval-file", type=Path, default=Path("data/gold_eval.jsonl"))
    parser.add_argument("--stress-file", type=Path, default=Path("data/stress_long.jsonl"))
    parser.add_argument("--use-wrapper", action="store_true", help="Enable anti-loop chunker + retry wrapper.")
    parser.add_argument("--load-in-4bit", action="store_true", help="Load base model in 4-bit NF4 on CUDA.")
    parser.add_argument("--tag", default=None, help="Run label for reports (auto-generated if omitted).")
    parser.add_argument("--output-json", type=Path, default=None, help="Save full JSON evaluation report.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)

    if args.compare is not None:
        before_path, after_path = args.compare
        before_data = json.loads(before_path.read_text(encoding="utf-8"))
        after_data = json.loads(after_path.read_text(encoding="utf-8"))
        print(format_comparison_markdown(before_data, after_data))
        return 0

    tag = args.tag
    if not tag:
        base = "sutram-lora" if args.adapter else "sarvam-base"
        mode = "wrapper" if args.use_wrapper else "raw"
        tag = f"{base}-{mode}"

    translator = SutramTranslator(
        model_id=args.model_id,
        adapter_path=args.adapter,
        load_in_4bit=args.load_in_4bit,
        anti_loop=args.use_wrapper,
    )
    report = run_evaluation(
        translator=translator,
        eval_file=args.eval_file,
        stress_file=args.stress_file,
        tag=tag,
    )

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(format_single_run_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
