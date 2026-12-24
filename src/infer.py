"""CLI and Python inference wrapper for Sutram (ml-Latn Manglish -> English).

Combines tokenizer-aware semantic chunking (`src/chunker.py`) with repeating-loop
detection and prompt-safe retry recovery (`src/loop_detector.py`).

Loads `sarvamai/sarvam-translate` directly with `AutoModelForCausalLM` + `AutoTokenizer`
(never legacy `pipeline("translation")`) and supports an optional `--adapter` LoRA path.
Designed with a clean `SutramTranslator.translate(text)` interface so future voice
pipelines (Whisper ASR -> SutramTranslator -> Kokoro/Piper TTS) plug in cleanly.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src import DEFAULT_MODEL_ID, DEFAULT_SEED
from src.chunker import chunk_text, merge_chunk_translations
from src.dataset import format_inference_messages
from src.loop_detector import (
    DecodingParams,
    GenerateFn,
    RecoveryResult,
    RetryConfig,
    build_hf_repetition_logits_processor,
    decode_with_loop_recovery,
    detect_repetition_loop,
)


@dataclass(frozen=True)
class TranslationResult:
    """Structured translation result suitable for CLI, JSON APIs, and future TTS hooks."""

    text: str
    num_chunks: int
    loops_detected: int
    loops_recovered: int
    max_split_depth: int
    latency_ms: float
    chunk_reports: list[dict[str, Any]] = field(default_factory=list)


class SutramTranslator:
    """Anti-loop Malayalam-English (ml-Latn Manglish) to English translator.

    Pass a custom `generate_fn` (and optional `tokenizer`) to run completely offline in
    unit tests or integrate with an external vLLM/OpenAI server; otherwise loads
    `sarvamai/sarvam-translate` locally via `AutoModelForCausalLM` + `AutoTokenizer`.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        adapter_path: str | None = None,
        max_input_tokens: int = 1800,
        overlap_sentences: int = 1,
        max_new_tokens: int = 2048,
        load_in_4bit: bool = False,
        anti_loop: bool = True,
        deduplicate_overlap: bool = True,
        retry_config: RetryConfig | None = None,
        seed: int = DEFAULT_SEED,
        generate_fn: GenerateFn | None = None,
        tokenizer: Any | None = None,
    ) -> None:
        self.model_id = model_id
        self.adapter_path = adapter_path
        self.max_input_tokens = max_input_tokens
        self.overlap_sentences = overlap_sentences
        self.max_new_tokens = max_new_tokens
        self.load_in_4bit = load_in_4bit
        self.anti_loop = anti_loop
        self.deduplicate_overlap = deduplicate_overlap
        self.retry_config = retry_config or RetryConfig()
        self.seed = seed

        self._custom_generate_fn = generate_fn
        self._tokenizer = tokenizer
        self._model: Any | None = None

    def _ensure_hf_model_loaded(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed

        set_seed(self.seed)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        if torch.cuda.is_available():
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32

        model_kwargs: dict[str, Any] = {
            "device_map": "auto" if torch.cuda.is_available() else None,
            "torch_dtype": dtype,
            "attn_implementation": "eager",
        }
        if self.load_in_4bit and torch.cuda.is_available():
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )

        model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            **{k: v for k, v in model_kwargs.items() if v is not None},
        )
        if self.adapter_path:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, self.adapter_path)

        model.eval()
        self._model = model

    def _hf_generate_chunk(self, chunk_input: str, params: DecodingParams) -> str:
        """Run a single Hugging Face AutoModelForCausalLM generation pass for one chunk.

        Applies RepetitionPenaltyLogitsProcessor(..., prompt_ignore_length=prompt_len)
        on retries so code-switched English words, names, and numbers in the Manglish
        prompt are never penalized. Keeps no_repeat_ngram_size=0 on the initial attempt.
        """
        self._ensure_hf_model_loaded()
        assert self._model is not None and self._tokenizer is not None

        import torch
        from transformers import LogitsProcessorList

        messages = format_inference_messages(chunk_input)
        prompt_text = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self._tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
        device = next(self._model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        prompt_len = int(inputs["input_ids"].shape[-1])

        logits_processor = LogitsProcessorList()
        rep_proc = build_hf_repetition_logits_processor(
            repetition_penalty=params.repetition_penalty,
            prompt_len=prompt_len,
        )
        if rep_proc is not None:
            logits_processor.append(rep_proc)

        # Preserve Gemma-3's <end_of_turn> stop token alongside <eos> so fine-tuned SFT
        # adapters terminate cleanly instead of generating until max_new_tokens.
        eos_ids: list[int] = []
        raw_gen_eos = getattr(getattr(self._model, "generation_config", None), "eos_token_id", None)
        if isinstance(raw_gen_eos, int):
            eos_ids.append(raw_gen_eos)
        elif isinstance(raw_gen_eos, (list, tuple)):
            eos_ids.extend(int(x) for x in raw_gen_eos if x is not None)
        if self._tokenizer.eos_token_id is not None:
            eos_ids.append(int(self._tokenizer.eos_token_id))
        eot_id = self._tokenizer.convert_tokens_to_ids("<end_of_turn>")
        if isinstance(eot_id, int) and eot_id >= 0 and eot_id != self._tokenizer.unk_token_id:
            eos_ids.append(eot_id)
        eos_token_id: Any = list(dict.fromkeys(eos_ids)) if eos_ids else self._tokenizer.eos_token_id

        # Scale max_new_tokens proportionally for short chunks while keeping full budget on long chunks
        chunk_tok_len = max(1, prompt_len - 20)
        effective_max_new = (
            min(self.max_new_tokens, max(192, chunk_tok_len * 3))
            if chunk_tok_len < 400
            else self.max_new_tokens
        )

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": effective_max_new,
            "do_sample": False,
            "pad_token_id": self._tokenizer.pad_token_id,
            "eos_token_id": eos_token_id,
        }
        if logits_processor:
            gen_kwargs["logits_processor"] = logits_processor
        if params.no_repeat_ngram_size > 0:
            gen_kwargs["no_repeat_ngram_size"] = params.no_repeat_ngram_size

        with torch.no_grad():
            output_ids = self._model.generate(**inputs, **gen_kwargs)

        generated_ids = output_ids[0][prompt_len:]
        return str(self._tokenizer.decode(generated_ids, skip_special_tokens=True)).strip()

    def _get_generate_fn(self) -> GenerateFn:
        if self._custom_generate_fn is not None:
            return self._custom_generate_fn
        return self._hf_generate_chunk

    def translate(self, text: str) -> TranslationResult:
        """Translate Malayalam / ml-Latn Manglish text into natural English."""
        t0 = time.perf_counter()
        cleaned = text.strip()
        if not cleaned:
            return TranslationResult(
                text="",
                num_chunks=0,
                loops_detected=0,
                loops_recovered=0,
                max_split_depth=0,
                latency_ms=0.0,
                chunk_reports=[],
            )

        generate_fn = self._get_generate_fn()

        # Raw single-pass mode (useful for apples-to-apples baseline ablation)
        if not self.anti_loop:
            base_params = DecodingParams()
            output = generate_fn(cleaned, base_params)
            report = detect_repetition_loop(output)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return TranslationResult(
                text=output.strip(),
                num_chunks=1,
                loops_detected=1 if report.is_looping else 0,
                loops_recovered=0,
                max_split_depth=0,
                latency_ms=round(elapsed_ms, 2),
                chunk_reports=[
                    {
                        "chunk_index": 0,
                        "attempts": 1,
                        "loop_detected": report.is_looping,
                        "recovered": False,
                        "split_depth": 0,
                        "reason": report.reason,
                    }
                ],
            )

        chunks = chunk_text(
            cleaned,
            max_input_tokens=self.max_input_tokens,
            overlap_sentences=self.overlap_sentences,
            tokenizer=self._tokenizer,
        )

        translated_chunks: list[str] = []
        chunk_reports: list[dict[str, Any]] = []
        loops_detected = 0
        loops_recovered = 0
        max_split_depth = 0

        for chunk in chunks:
            res: RecoveryResult = decode_with_loop_recovery(
                chunk.text,
                generate_fn=generate_fn,
                retry_config=self.retry_config,
                tokenizer=self._tokenizer,
            )
            translated_chunks.append(res.text)
            if res.loop_detected:
                loops_detected += 1
            if res.recovered:
                loops_recovered += 1
            max_split_depth = max(max_split_depth, res.split_depth)
            chunk_reports.append(
                {
                    "chunk_index": chunk.index,
                    "token_count": chunk.token_count,
                    "has_leading_overlap": chunk.has_leading_overlap,
                    "attempts": res.attempts,
                    "loop_detected": res.loop_detected,
                    "recovered": res.recovered,
                    "split_depth": res.split_depth,
                    "final_frequency_penalty": res.final_params.frequency_penalty,
                    "final_hf_repetition_penalty": res.final_params.repetition_penalty,
                    "final_no_repeat_ngram_size": res.final_params.no_repeat_ngram_size,
                    "reason": res.last_report.reason,
                }
            )

        final_text = merge_chunk_translations(
            chunks,
            translated_chunks,
            deduplicate_overlap=self.deduplicate_overlap,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return TranslationResult(
            text=final_text,
            num_chunks=len(chunks),
            loops_detected=loops_detected,
            loops_recovered=loops_recovered,
            max_split_depth=max_split_depth,
            latency_ms=round(elapsed_ms, 2),
            chunk_reports=chunk_reports,
        )


def read_cli_input(
    text_arg: str | None,
    input_file: Path | None,
    stdin_stream: Any = None,
) -> str:
    """Resolve input text from CLI positional argument, --input-file, or stdin."""
    if text_arg is not None and input_file is not None:
        raise ValueError("Provide either a positional text argument OR --input-file, not both.")
    if input_file is not None:
        return input_file.read_text(encoding="utf-8")
    if text_arg is not None:
        return text_arg

    stream = stdin_stream if stdin_stream is not None else sys.stdin
    if stream is not None and not stream.isatty():
        return str(stream.read())

    raise ValueError("No input provided. Pass text as an argument, use --input-file, or pipe via stdin.")


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sutram CLI: Anti-loop Malayalam-English (ml-Latn Manglish) to English translator."
    )
    parser.add_argument("text", nargs="?", default=None, help="Manglish or Malayalam text to translate.")
    parser.add_argument("--input-file", type=Path, default=None, help="Read source text from a UTF-8 file.")
    parser.add_argument("--output-file", type=Path, default=None, help="Write translated output to a UTF-8 file.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="Base Hugging Face model ID.")
    parser.add_argument("--adapter", default=None, help="Optional LoRA adapter path or HF ID (e.g. Sutram-4B).")
    parser.add_argument("--max-input-tokens", type=int, default=1800, help="Maximum input tokens per chunk.")
    parser.add_argument("--overlap-sentences", type=int, default=1, help="Sentence overlap between adjacent chunks.")
    parser.add_argument("--max-new-tokens", type=int, default=2048, help="Max new tokens per chunk generation.")
    parser.add_argument("--load-in-4bit", action="store_true", help="Load base model in 4-bit NF4 on CUDA.")
    parser.add_argument("--no-anti-loop", action="store_true", help="Disable chunking & anti-loop retry wrapper.")
    parser.add_argument("--no-dedup-overlap", action="store_true", help="Keep duplicated boundary overlap sentences.")
    parser.add_argument("--json", action="store_true", help="Emit structured JSON output with diagnostics.")
    return parser


def main(
    argv: list[str] | None = None,
    translator_override: SutramTranslator | None = None,
    stdin_stream: Any = None,
) -> int:
    args = _build_arg_parser().parse_args(argv)
    source_text = read_cli_input(args.text, args.input_file, stdin_stream=stdin_stream)

    translator = translator_override or SutramTranslator(
        model_id=args.model_id,
        adapter_path=args.adapter,
        max_input_tokens=args.max_input_tokens,
        overlap_sentences=args.overlap_sentences,
        max_new_tokens=args.max_new_tokens,
        load_in_4bit=args.load_in_4bit,
        anti_loop=not args.no_anti_loop,
        deduplicate_overlap=not args.no_dedup_overlap,
    )

    result = translator.translate(source_text)
    rendered = json.dumps(asdict(result), ensure_ascii=False, indent=2) if args.json else result.text

    if args.output_file is not None:
        args.output_file.parent.mkdir(parents=True, exist_ok=True)
        args.output_file.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
