"""Gradio demo app for Sutram (deployable directly to Hugging Face Spaces).

Translates colloquial Malayalam-English (ml-Latn Manglish) and mixed-script Malayalam
into natural English using `sarvamai/sarvam-translate` + optional `Sutram-4B` LoRA
adapter, displaying live chunking and anti-loop recovery diagnostics.

Run locally (with GPU or CPU):
    pip install gradio -r requirements.txt
    SUTRAM_ADAPTER_ID=Harigovind777/Sutram-4B python app.py
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

from src import DEFAULT_MODEL_ID
from src.infer import SutramTranslator

DEMO_EXAMPLES: list[list[Any]] = [
    ["Machane innu office-il full pani kitti, aake post aayi irikkuva.", True],
    ["njn ipo evdeya ennu areela, pne vilikkam.", True],
    ["Nalla timing aanu bro, bill varunna nerathu thanne washroom-il poyi.", True],
    ["Deadline naale aanu, pakshe backend deployment ippozhum ready aayittilla bro.", True],
    ["ഈ ട്രാഫിക്കിൽ പെട്ടാൽ ഇന്ന് രാത്രി നമ്മൾ ശരിക്കും vellam kudikkum.", True],
]


@lru_cache(maxsize=2)
def _get_translator(anti_loop: bool) -> SutramTranslator:
    model_id = os.environ.get("SUTRAM_MODEL_ID", DEFAULT_MODEL_ID)
    adapter_id = os.environ.get("SUTRAM_ADAPTER_ID") or None
    load_in_4bit = os.environ.get("SUTRAM_LOAD_IN_4BIT", "1") == "1"
    return SutramTranslator(
        model_id=model_id,
        adapter_path=adapter_id,
        load_in_4bit=load_in_4bit,
        anti_loop=anti_loop,
    )


def translate_ui(text: str, use_anti_loop: bool) -> tuple[str, dict[str, Any]]:
    """Gradio callback returning (english_translation, telemetry_json)."""
    if not text or not text.strip():
        return "", {"status": "empty_input"}

    translator = _get_translator(use_anti_loop)
    res = translator.translate(text)
    diagnostics = {
        "model_id": translator.model_id,
        "adapter": translator.adapter_path or "none (base model)",
        "anti_loop_wrapper": use_anti_loop,
        "num_chunks": res.num_chunks,
        "loops_detected": res.loops_detected,
        "loops_recovered": res.loops_recovered,
        "max_split_depth": res.max_split_depth,
        "latency_ms": res.latency_ms,
    }
    return res.text, diagnostics


def build_demo() -> Any:
    """Build and return the Gradio Blocks interface."""
    import gradio as gr

    with gr.Blocks(title="Sutram — Manglish (ml-Latn) to English") as demo:
        gr.Markdown(
            """
            # Sutram (സൂത്രം) — Malayalam-English (`ml-Latn` Manglish) -> English
            > **Note:** Targets **Kerala Malayalam-English (`ml-Latn` Manglish)** — not Malaysian English.
            Built on `sarvamai/sarvam-translate` (4B) with semantic chunking, prompt-safe repetition recovery, and `Sutram-4B` QLoRA.
            """
        )

        with gr.Row():
            with gr.Column():
                inp = gr.Textbox(
                    label="Manglish / Mixed Malayalam Input",
                    placeholder="e.g., Machane innu office-il full pani kitti, aake post aayi irikkuva.",
                    lines=6,
                )
                use_wrapper = gr.Checkbox(
                    label="Enable Sutram Anti-Loop Wrapper (chunking + retry recovery)",
                    value=True,
                )
                run_btn = gr.Button("Translate to English", variant="primary")

            with gr.Column():
                out = gr.Textbox(label="English Translation", lines=6)
                diag = gr.JSON(label="Chunking & Anti-Loop Diagnostics")

        gr.Examples(
            examples=DEMO_EXAMPLES,
            inputs=[inp, use_wrapper],
            outputs=[out, diag],
            fn=translate_ui,
            cache_examples=False,
        )

        run_btn.click(fn=translate_ui, inputs=[inp, use_wrapper], outputs=[out, diag])

    return demo


if __name__ == "__main__":
    demo = build_demo()
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", "7860")))
