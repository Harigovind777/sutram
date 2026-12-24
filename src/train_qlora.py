"""4-bit QLoRA fine-tuning script for Sutram-4B on sarvamai/sarvam-translate (Gemma-3 4B).

Sized for a 16 GB VRAM GPU (Kaggle T4 / RunPod / Jarvislabs):
- Direct loading via AutoModelForCausalLM + AutoTokenizer (no legacy pipeline("translation"))
- 4-bit NF4 quantization with double quantization via bitsandbytes
- LoRA rank r=16, alpha=32 targeting Gemma-3 attention and MLP linear projections
- Gradient checkpointing + automatic bf16 (Ampere+) / fp16 (T4/Turing) precision selection
- Pre-flight schema and zero-leakage validation against data/gold_eval.jsonl
- Checkpoints saved to checkpoints/<run_name>, CSV metric logs to logs/metrics.csv
- Optional --push-to-hub flag for Sutram-4B (carries GPL-3.0 derived-weights notice)
"""

from __future__ import annotations

import argparse
import csv
import inspect
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src import DEFAULT_MODEL_ID, DEFAULT_SEED
from src.dataset import assert_zero_leakage, validate_chat_jsonl, validate_eval_jsonl

GEMMA3_LORA_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


@dataclass(frozen=True)
class QLoRATrainConfig:
    """Training hyperparameters sized for a 16 GB T4 GPU."""

    model_id: str = DEFAULT_MODEL_ID
    train_file: Path = Path("data/processed/train.jsonl")
    val_file: Path | None = Path("data/processed/val.jsonl")
    gold_eval_file: Path = Path("data/gold_eval.jsonl")
    run_name: str = "sutram-4b"
    output_root: Path = Path("checkpoints")
    metrics_csv: Path = Path("logs/metrics.csv")
    seed: int = DEFAULT_SEED
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    learning_rate: float = 2e-4
    num_train_epochs: float = 3.0
    max_steps: int = -1
    per_device_train_batch_size: int = 2
    per_device_eval_batch_size: int = 2
    gradient_accumulation_steps: int = 8
    max_seq_length: int = 2048
    warmup_ratio: float = 0.05
    logging_steps: int = 10
    save_steps: int = 100
    eval_steps: int = 100
    completion_only_loss: bool = True
    load_best_model_at_end: bool = True
    dry_run: bool = False
    push_to_hub: bool = False
    hub_model_id: str = "Harigovind777/Sutram-4B"


def detect_compute_precision() -> tuple[bool, bool, str]:
    """Return (use_bf16, use_fp16, torch_dtype_name) based on native GPU compute capability."""
    import torch

    if not torch.cuda.is_available():
        return False, False, "float32"
    major, _ = torch.cuda.get_device_capability(0)
    if major >= 8 and torch.cuda.is_bf16_supported():
        return True, False, "bfloat16"
    return False, True, "float16"


def _make_csv_metrics_callback(csv_path: Path) -> Any:
    """Build a Hugging Face TrainerCallback that appends training/eval metrics to CSV."""
    from transformers import TrainerCallback

    fieldnames = ["step", "epoch", "loss", "eval_loss", "learning_rate", "grad_norm"]

    class CSVMetricsCallback(TrainerCallback):
        def __init__(self, path: Path) -> None:
            self.path = path
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if not self.path.exists():
                with self.path.open("w", newline="", encoding="utf-8") as fh:
                    writer = csv.DictWriter(fh, fieldnames=fieldnames)
                    writer.writeheader()

        def on_log(self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kwargs: Any) -> None:
            if not logs:
                return
            row = {
                "step": state.global_step,
                "epoch": logs.get("epoch", state.epoch),
                "loss": logs.get("loss", ""),
                "eval_loss": logs.get("eval_loss", ""),
                "learning_rate": logs.get("learning_rate", ""),
                "grad_norm": logs.get("grad_norm", ""),
            }
            with self.path.open("a", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=fieldnames)
                writer.writerow(row)

    return CSVMetricsCallback(csv_path)


def run_preflight_validation(cfg: QLoRATrainConfig) -> tuple[int, int]:
    """Validate chat JSONL schemas and assert zero leakage against data/gold_eval.jsonl."""
    train_records = validate_chat_jsonl(cfg.train_file)
    val_records = validate_chat_jsonl(cfg.val_file) if cfg.val_file and cfg.val_file.exists() else []
    gold_records = validate_eval_jsonl(cfg.gold_eval_file) if cfg.gold_eval_file.exists() else []

    assert_zero_leakage(train_records, val_records, gold_records)
    return len(train_records), len(val_records)


def train_qlora(cfg: QLoRATrainConfig) -> Path:
    """Execute 4-bit QLoRA fine-tuning and save the resulting LoRA adapter."""
    n_train, n_val = run_preflight_validation(cfg)
    print(f"[Preflight OK] train={n_train}, val={n_val}, zero leakage verified vs {cfg.gold_eval_file}")

    # Lazy imports keep CPU tests and --help fast without torch/bitsandbytes installed.
    import torch
    from datasets import load_dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
    from trl import SFTConfig, SFTTrainer

    set_seed(cfg.seed)
    use_bf16, use_fp16, dtype_name = detect_compute_precision()
    compute_dtype = getattr(torch, dtype_name)
    print(f"[Hardware] CUDA={torch.cuda.is_available()} | precision={dtype_name} (bf16={use_bf16}, fp16={use_fp16})")

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_id,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=compute_dtype,
        attn_implementation="eager",
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    peft_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(GEMMA3_LORA_TARGET_MODULES),
    )

    data_files: dict[str, str] = {"train": str(cfg.train_file)}
    has_val = bool(cfg.val_file and cfg.val_file.exists())
    if has_val:
        data_files["validation"] = str(cfg.val_file)
    dataset = load_dataset("json", data_files=data_files)

    run_dir = cfg.output_root / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    max_steps = 2 if cfg.dry_run else cfg.max_steps
    eval_strategy = "no" if (cfg.dry_run or not has_val) else "steps"
    save_strategy = "no" if cfg.dry_run else "steps"
    logging_steps = 1 if cfg.dry_run else cfg.logging_steps

    sft_sig = inspect.signature(SFTConfig.__init__).parameters
    sft_kwargs: dict[str, Any] = {
        "output_dir": str(run_dir),
        "seed": cfg.seed,
        "data_seed": cfg.seed,
        "num_train_epochs": cfg.num_train_epochs,
        "max_steps": max_steps,
        "per_device_train_batch_size": cfg.per_device_train_batch_size,
        "per_device_eval_batch_size": cfg.per_device_eval_batch_size,
        "gradient_accumulation_steps": cfg.gradient_accumulation_steps,
        "learning_rate": cfg.learning_rate,
        "lr_scheduler_type": "cosine",
        "optim": "paged_adamw_8bit",
        "fp16": use_fp16,
        "bf16": use_bf16,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "logging_steps": logging_steps,
        "save_strategy": save_strategy,
        "save_steps": cfg.save_steps,
        "save_total_limit": 2,
        "report_to": "none",
        "push_to_hub": False if cfg.dry_run else cfg.push_to_hub,
        "hub_model_id": cfg.hub_model_id if (cfg.push_to_hub and not cfg.dry_run) else None,
    }

    # Handle transformers 4.x / 5.x & TRL API differences gracefully
    if "warmup_ratio" in sft_sig:
        sft_kwargs["warmup_ratio"] = cfg.warmup_ratio
    elif "warmup_steps" in sft_sig:
        sft_kwargs["warmup_steps"] = 1 if cfg.dry_run else 10

    if "eval_strategy" in sft_sig:
        sft_kwargs["eval_strategy"] = eval_strategy
    elif "evaluation_strategy" in sft_sig:
        sft_kwargs["evaluation_strategy"] = eval_strategy
    if eval_strategy == "steps":
        sft_kwargs["eval_steps"] = cfg.eval_steps

    if "max_length" in sft_sig:
        sft_kwargs["max_length"] = cfg.max_seq_length
    elif "max_seq_length" in sft_sig:
        sft_kwargs["max_seq_length"] = cfg.max_seq_length

    use_prompt_completion = cfg.completion_only_loss and ("completion_only_loss" in sft_sig)
    if use_prompt_completion:
        def _to_prompt_completion(example: dict[str, Any]) -> dict[str, Any]:
            msgs = example["messages"]
            return {"prompt": msgs[:-1], "completion": [msgs[-1]]}

        dataset = dataset.map(_to_prompt_completion, remove_columns=["messages"])
        sft_kwargs["completion_only_loss"] = True
        print("[SFT] Using prompt/completion format with completion_only_loss=True")
    elif "assistant_only_loss" in sft_sig:
        sft_kwargs["assistant_only_loss"] = False

    if cfg.load_best_model_at_end and has_val and not cfg.dry_run and eval_strategy == "steps" and save_strategy == "steps":
        sft_kwargs["load_best_model_at_end"] = True
        sft_kwargs["metric_for_best_model"] = "eval_loss"
        sft_kwargs["greater_is_better"] = False

    training_args = SFTConfig(
        **{k: v for k, v in sft_kwargs.items() if v is not None and k in sft_sig}
    )

    trainer_sig = inspect.signature(SFTTrainer.__init__).parameters
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": dataset["train"],
        "eval_dataset": dataset["validation"] if (has_val and not cfg.dry_run) else None,
        "peft_config": peft_config,
        "callbacks": [_make_csv_metrics_callback(cfg.metrics_csv)],
    }
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = SFTTrainer(**trainer_kwargs)
    trainer.train()

    final_adapter_dir = run_dir / "final_adapter"
    if not cfg.dry_run:
        trainer.model.save_pretrained(str(final_adapter_dir))
        tokenizer.save_pretrained(str(final_adapter_dir))
        model_card = Path("MODEL_CARD_SUTRAM_4B.md")
        if model_card.exists():
            shutil.copy2(model_card, final_adapter_dir / "README.md")
        print(f"[Saved] Sutram-4B LoRA adapter saved to {final_adapter_dir}")

        if cfg.push_to_hub:
            print(
                f"[Hub] Pushing adapter to {cfg.hub_model_id}. "
                "Reminder: derived Sutram-4B weights carry a GPL-3.0 license notice."
            )
            trainer.model.push_to_hub(cfg.hub_model_id)
            tokenizer.push_to_hub(cfg.hub_model_id)
    else:
        print(f"[Dry Run Complete] 2-step smoke test succeeded; metrics logged to {cfg.metrics_csv}")

    return final_adapter_dir


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="4-bit QLoRA fine-tuning for Sutram-4B (ml-Latn Manglish -> English) on sarvamai/sarvam-translate."
    )
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="Base Hugging Face model ID.")
    parser.add_argument("--train-file", type=Path, default=Path("data/processed/train.jsonl"))
    parser.add_argument("--val-file", type=Path, default=Path("data/processed/val.jsonl"))
    parser.add_argument("--gold-eval", type=Path, default=Path("data/gold_eval.jsonl"))
    parser.add_argument("--run-name", default="sutram-4b", help="Checkpoint subdirectory name.")
    parser.add_argument("--output-root", type=Path, default=Path("checkpoints"))
    parser.add_argument("--metrics-csv", type=Path, default=Path("logs/metrics.csv"))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--eval-steps", type=int, default=100)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--no-completion-only-loss", action="store_true")
    parser.add_argument("--no-load-best-model", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Run a 2-step GPU smoke test without saving checkpoints.")
    parser.add_argument("--push-to-hub", action="store_true", help="Upload trained adapter to Hugging Face Hub.")
    parser.add_argument("--hub-model-id", default="Harigovind777/Sutram-4B")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    cfg = QLoRATrainConfig(
        model_id=args.model_id,
        train_file=args.train_file,
        val_file=args.val_file,
        gold_eval_file=args.gold_eval,
        run_name=args.run_name,
        output_root=args.output_root,
        metrics_csv=args.metrics_csv,
        seed=args.seed,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        learning_rate=args.learning_rate,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        max_seq_length=args.max_seq_length,
        eval_steps=args.eval_steps,
        save_steps=args.save_steps,
        completion_only_loss=not args.no_completion_only_loss,
        load_best_model_at_end=not args.no_load_best_model,
        dry_run=args.dry_run,
        push_to_hub=args.push_to_hub,
        hub_model_id=args.hub_model_id,
    )
    train_qlora(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
