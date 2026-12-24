"""Offline CPU unit test suite for Sutram (ml-Latn Manglish -> English pipeline).

Runs cleanly on CPU without GPU or downloading the 4B sarvamai/sarvam-translate weights.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from src import DEFAULT_SEED, GOLD_CATEGORIES, SYSTEM_PROMPT
from src.chunker import (
    Chunk,
    chunk_text,
    estimate_tokens_offline,
    merge_chunk_translations,
    split_sentences,
)
from src.dataset import (
    DataLeakageError,
    SchemaValidationError,
    assert_zero_leakage,
    format_chat_record,
    normalize_text,
    split_train_val,
    validate_chat_records,
    validate_eval_jsonl,
    validate_eval_records,
)
from src.eval import (
    compute_corpus_metrics,
    evaluate_predictions,
    format_comparison_markdown,
    format_single_run_markdown,
)
from src.infer import SutramTranslator, main as infer_main, read_cli_input
from src.loop_detector import (
    DecodingParams,
    RetryConfig,
    build_hf_repetition_logits_processor,
    decode_with_loop_recovery,
    detect_repetition_loop,
    map_frequency_to_hf_repetition_penalty,
)
from src.noise_aug import ManglishNoiseAugmenter
from src.translit import malayalam_to_manglish

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. Chunker tests
# ---------------------------------------------------------------------------


def test_offline_estimator_weights_malayalam_higher_than_latin() -> None:
    malayalam = "മലയാളം ഭാഷ വളരെ മനോഹരമാണ്."
    latin = "Malayalam bhasha valare man."
    assert estimate_tokens_offline(malayalam) > estimate_tokens_offline(latin)
    assert estimate_tokens_offline("") == 0
    assert estimate_tokens_offline("   ") == 0


def test_split_sentences_preserves_abbreviations_and_punctuation() -> None:
    text = "Dr. Nair vannu. Njn ipo bus standil aanu! Evdeya nee?"
    sents = split_sentences(text)
    assert sents == [
        "Dr. Nair vannu.",
        "Njn ipo bus standil aanu!",
        "Evdeya nee?",
    ]


def test_chunk_text_enforces_token_cap_and_overlap_continuity() -> None:
    sentences = [
        f"Sentence {i}: Machane innu office-il full pani kitti, aake post aayi."
        for i in range(1, 25)
    ]
    doc = " ".join(sentences)
    chunks = chunk_text(doc, max_input_tokens=80, overlap_sentences=1)

    assert len(chunks) >= 3
    for chunk in chunks:
        assert chunk.token_count <= 80

    assert chunks[0].has_leading_overlap is False
    assert chunks[0].overlap_prefix == ""

    for prev_chunk, curr_chunk in zip(chunks, chunks[1:]):
        assert curr_chunk.has_leading_overlap is True
        assert curr_chunk.overlap_sentence_count == 1
        prev_last_sent = split_sentences(prev_chunk.core_text)[-1]
        assert curr_chunk.overlap_prefix == prev_last_sent
        assert curr_chunk.text.startswith(curr_chunk.overlap_prefix)


def test_chunk_text_default_1800_token_cap_on_very_long_mixed_script() -> None:
    para = (
        "കാക്കനാട് ജംഗ്ഷനിൽ വൻ ട്രാഫിക് ബ്ലോക്ക് ആയിരുന്നു, machane aake post aayi. "
        "Client demo 10:30-nu prepone cheythu, server down aayi. "
    ) * 15
    long_doc = "\n\n".join([para] * 12)
    assert estimate_tokens_offline(long_doc) > 2500

    chunks = chunk_text(long_doc, max_input_tokens=1800, overlap_sentences=1)
    assert len(chunks) >= 2
    assert all(c.token_count <= 1800 for c in chunks)


def test_chunk_text_handles_oversized_single_sentence_and_custom_tokenizer() -> None:
    long_sentence = " ".join(f"word{i}" for i in range(60))
    word_tokenizer = lambda s: len(s.split())  # noqa: E731
    chunks = chunk_text(long_sentence, max_input_tokens=15, overlap_sentences=0, tokenizer=word_tokenizer)
    assert len(chunks) == 4
    assert all(c.token_count <= 15 for c in chunks)
    assert all(c.has_leading_overlap is False for c in chunks)


def test_chunk_text_accepts_hf_style_encode_tokenizer() -> None:
    class DummyHFTokenizer:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return list(range(len(text.split())))

    text = "First sentence here. Second sentence here. Third sentence here. Fourth sentence here."
    chunks = chunk_text(text, max_input_tokens=7, overlap_sentences=1, tokenizer=DummyHFTokenizer())
    assert len(chunks) >= 2
    assert all(c.token_count <= 7 for c in chunks)


def test_merge_chunk_translations_fuzzy_dedup_on_paraphrased_overlap() -> None:
    chunks = [
        Chunk(
            index=0,
            text="Sent A. Sent B.",
            core_text="Sent A. Sent B.",
            overlap_prefix="",
            has_leading_overlap=False,
            overlap_sentence_count=0,
            token_count=10,
            starts_new_paragraph=False,
        ),
        Chunk(
            index=1,
            text="Sent B. Sent C.",
            core_text="Sent C.",
            overlap_prefix="Sent B.",
            has_leading_overlap=True,
            overlap_sentence_count=1,
            token_count=10,
            starts_new_paragraph=False,
        ),
    ]
    # Note the slight paraphrase between the boundary translations ("really stuck" vs "completely stuck")
    translations = [
        "I reached the station early. The bus was delayed and I got really stuck there.",
        "The bus was delayed and I got completely stuck there. Finally I caught an auto home.",
    ]
    merged = merge_chunk_translations(chunks, translations, deduplicate_overlap=True)
    assert merged == (
        "I reached the station early. The bus was delayed and I got really stuck there. "
        "Finally I caught an auto home."
    )


def test_merge_chunk_translations_never_trims_when_has_leading_overlap_is_false() -> None:
    chunks = [
        Chunk(
            index=0,
            text="Sent A.",
            core_text="Sent A.",
            overlap_prefix="",
            has_leading_overlap=False,
            overlap_sentence_count=0,
            token_count=5,
            starts_new_paragraph=False,
        ),
        Chunk(
            index=1,
            text="Sent B. Sent C.",
            core_text="Sent B. Sent C.",
            overlap_prefix="",
            has_leading_overlap=False,
            overlap_sentence_count=0,
            token_count=10,
            starts_new_paragraph=False,
        ),
    ]
    # Even if two adjacent chunks coincidentally share identical sentences, never trim when has_leading_overlap=False
    translations = [
        "We waited at the junction.",
        "We waited at the junction. Then it started raining.",
    ]
    merged = merge_chunk_translations(chunks, translations, deduplicate_overlap=True)
    assert merged == "We waited at the junction. We waited at the junction. Then it started raining."


# ---------------------------------------------------------------------------
# 2. Loop detector & recovery tests
# ---------------------------------------------------------------------------


def test_detect_repetition_loop_flags_loops_and_allows_clean_text() -> None:
    clean = (
        "Buddy, it was a very very long day at the office. "
        "We fixed the server issue and went home before nine."
    )
    assert detect_repetition_loop(clean).is_looping is False

    trigram_loop = "I am going to the market " * 4
    report = detect_repetition_loop(trigram_loop)
    assert report.is_looping is True
    assert report.repeat_count >= 3

    unigram_loop = "Okay " + ("wait " * 8)
    assert detect_repetition_loop(unigram_loop).is_looping is True

    char_loop = "Everything was fine and then aaaaaaaaaaaaaaaaaaaa"
    assert detect_repetition_loop(char_loop).is_looping is True


def test_penalty_mapping_and_retry_config_guards() -> None:
    assert map_frequency_to_hf_repetition_penalty(0.0) == 1.0
    assert map_frequency_to_hf_repetition_penalty(0.5) == 1.125
    assert map_frequency_to_hf_repetition_penalty(0.75) == 1.1875
    assert map_frequency_to_hf_repetition_penalty(1.0) == 1.25

    with pytest.raises(ValueError, match="Conservative retry no_repeat_ngram_size"):
        RetryConfig(retry_no_repeat_ngram_sizes=(5, 3, 4))


def test_build_hf_repetition_logits_processor_passes_prompt_ignore_length(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    captured: dict[str, object] = {}

    class FakeRepetitionPenaltyLogitsProcessor:
        def __init__(self, penalty: float, prompt_ignore_length: int = 0) -> None:
            captured["penalty"] = penalty
            captured["prompt_ignore_length"] = prompt_ignore_length

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.RepetitionPenaltyLogitsProcessor = FakeRepetitionPenaltyLogitsProcessor  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    assert build_hf_repetition_logits_processor(1.0, prompt_len=42) is None

    proc = build_hf_repetition_logits_processor(1.1875, prompt_len=42)
    assert isinstance(proc, FakeRepetitionPenaltyLogitsProcessor)
    assert captured == {"penalty": 1.1875, "prompt_ignore_length": 42}


def test_decode_with_loop_recovery_escalates_penalties_with_conservative_ngram_only_on_retries() -> None:
    seen_params: list[DecodingParams] = []

    def mock_generate(text: str, params: DecodingParams) -> str:
        seen_params.append(params)
        if params.frequency_penalty < 0.75:
            return "the bus was late and stuck " * 5
        return "The bus was late, so I caught an auto to the office."

    result = decode_with_loop_recovery("bus late aayi, auto pidichu.", mock_generate)
    assert result.loop_detected is True
    assert result.recovered is True
    assert result.split_depth == 0
    assert result.attempts == 3

    # Verify initial attempt has zero penalty and no_repeat_ngram_size=0
    assert seen_params[0].frequency_penalty == 0.0
    assert seen_params[0].repetition_penalty == 1.0
    assert seen_params[0].no_repeat_ngram_size == 0

    # Verify retries escalate cleanly with conservative no_repeat_ngram_size (5 -> 4)
    assert seen_params[1].frequency_penalty == 0.5
    assert seen_params[1].repetition_penalty == 1.125
    assert seen_params[1].no_repeat_ngram_size == 5

    assert seen_params[2].frequency_penalty == 0.75
    assert seen_params[2].repetition_penalty == 1.1875
    assert seen_params[2].no_repeat_ngram_size == 4


def test_decode_with_loop_recovery_falls_back_to_subchunks() -> None:
    def stubborn_on_long_input(text: str, params: DecodingParams) -> str:
        # Loop whenever input has more than 12 words, even at max penalty; succeed on smaller sub-chunks
        if len(text.split()) > 12:
            return "stuck in traffic forever " * 5
        return f"Translated cleanly: {text}"

    long_chunk = (
        "Sentence one about morning traffic in Kochi. "
        "Sentence two about reaching the office late. "
        "Sentence three about fixing the backend server quickly. "
        "Sentence four about going home in heavy rain."
    )
    cfg = RetryConfig(min_subchunk_tokens=10, max_split_depth=3)
    res = decode_with_loop_recovery(long_chunk, stubborn_on_long_input, retry_config=cfg)
    assert res.loop_detected is True
    assert res.recovered is True
    assert res.split_depth >= 1
    assert "Translated cleanly:" in res.text


# ---------------------------------------------------------------------------
# 3. Phonetic noise augmentation tests
# ---------------------------------------------------------------------------


def test_noise_augmenter_deterministic_and_applies_manglish_rules() -> None:
    aug1 = ManglishNoiseAugmenter(
        seed=DEFAULT_SEED,
        lexical_prob=1.0,
        contraction_prob=1.0,
        consonant_swap_prob=1.0,
        double_vowel_prob=0.5,
        vowel_drop_prob=0.5,
    )
    aug2 = ManglishNoiseAugmenter(
        seed=DEFAULT_SEED,
        lexical_prob=1.0,
        contraction_prob=1.0,
        consonant_swap_prob=1.0,
        double_vowel_prob=0.5,
        vowel_drop_prob=0.5,
    )

    sample = "Njan ippo evide aanu, mazha und. Office meeting https://example.com 10:30 മലയാളം!"
    out1 = aug1.augment_text(sample)
    out2 = aug2.augment_text(sample)

    assert out1 == out2
    assert out1 != sample
    # Protected elements remain intact
    assert "https://example.com" in out1
    assert "10:30" in out1
    assert "മലയാളം" in out1
    assert "Office" in out1
    assert "meeting" in out1
    # Check Kerala vowel-drop transformation occurred on capitalized 'Njan'
    assert out1.startswith("Njn") or out1.startswith("Njan")


def test_noise_augmenter_batch_preserves_targets() -> None:
    aug = ManglishNoiseAugmenter(seed=DEFAULT_SEED, lexical_prob=1.0)
    pairs = [{"id": "p1", "category": "vowel_drops", "input": "njan evide aanu", "target": "Where am I?"}]
    result = aug.augment_pairs(pairs, variants_per_example=2, include_original=True)
    assert len(result) == 3
    assert all(r["target"] == "Where am I?" for r in result)
    assert result[1]["augmented"] is True
    assert result[2]["augmented"] is True


def test_malayalam_to_manglish_transliteration() -> None:
    assert malayalam_to_manglish("ഞാൻ ഇപ്പോൾ എവിടെ ആണ്?") == "njan ippol evide aanu?"
    assert malayalam_to_manglish("വീട്ടിൽ എല്ലാവർക്കും സുഖമാണോ?") == "veettil ellaavarkkum sukhamaano?"
    assert malayalam_to_manglish("നാളെ രാവിലെ എട്ട് മണിക്ക് എത്തണം.") == "naale raavile ettu manikku ethanam."
    assert malayalam_to_manglish("Office-ൽ 10:30 meeting ഉണ്ട്.") == "Office-l 10:30 meeting undu."


# ---------------------------------------------------------------------------
# 4. Dataset schema & zero-leakage tests
# ---------------------------------------------------------------------------


def test_chat_template_formatting_and_validation() -> None:
    rec = format_chat_record("njn ipo evdeya", "Where am I right now?")
    validate_chat_records([rec])
    assert rec["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert rec["messages"][1] == {"role": "user", "content": "njn ipo evdeya"}
    assert rec["messages"][2] == {"role": "assistant", "content": "Where am I right now?"}

    bad_prompt = {
        "messages": [
            {"role": "system", "content": "Translate to English."},
            {"role": "user", "content": "njn ipo evdeya"},
            {"role": "assistant", "content": "Where am I right now?"},
        ]
    }
    with pytest.raises(SchemaValidationError, match="system prompt mismatch"):
        validate_chat_records([bad_prompt])


def test_eval_schema_validation_rejects_duplicate_ids_and_empty_fields() -> None:
    dup_records = [
        {"id": "g1", "category": "kerala_slang", "input": "pani kitti", "target": "got into trouble"},
        {"id": "g1", "category": "kerala_slang", "input": "verum thallu", "target": "pure exaggeration"},
    ]
    with pytest.raises(SchemaValidationError, match="duplicate id"):
        validate_eval_records(dup_records, require_gold_categories=True)

    missing_field = [{"id": "g2", "category": "kerala_slang", "input": "   ", "target": "text"}]
    with pytest.raises(SchemaValidationError, match="missing or empty"):
        validate_eval_records(missing_field)


def test_zero_leakage_catches_exact_normalized_and_train_val_overlap() -> None:
    gold = [
        {"id": "gold-1", "category": "kerala_slang", "input": "Machane innu pani kitti!", "target": "Got screwed today."}
    ]
    clean_train = [format_chat_record("innu nalla mazha und", "It is raining heavily today.")]
    clean_val = [format_chat_record("naale ravile vilikkam", "I will call tomorrow morning.")]

    # Should pass cleanly
    assert_zero_leakage(clean_train, clean_val, gold)

    # Exact overlap with gold
    leaked_exact = [format_chat_record("Machane innu pani kitti!", "Got screwed today.")]
    with pytest.raises(DataLeakageError, match="exact overlap"):
        assert_zero_leakage(leaked_exact, clean_val, gold)

    # Normalized overlap (case + punctuation + extra whitespace) with gold
    assert normalize_text("Machane innu pani kitti!") == normalize_text("  machane   innu pani kitti  ")
    leaked_norm = [format_chat_record("  machane   innu pani kitti  ", "Got screwed today.")]
    with pytest.raises(DataLeakageError, match="normalized overlap"):
        assert_zero_leakage(clean_train, leaked_norm, gold)

    # Train <-> Val overlap
    with pytest.raises(DataLeakageError, match="train <-> val"):
        assert_zero_leakage(clean_train, clean_train, gold)


def test_split_train_val_is_deterministic_and_leak_free() -> None:
    raw = [
        {"id": f"r-{i}", "category": GOLD_CATEGORIES[i % len(GOLD_CATEGORIES)], "input": f"sent {i} manglish", "target": f"Sent {i}."}
        for i in range(20)
    ]
    train1, val1 = split_train_val(raw, val_ratio=0.2, seed=DEFAULT_SEED)
    train2, val2 = split_train_val(raw, val_ratio=0.2, seed=DEFAULT_SEED)
    assert train1 == train2
    assert val1 == val2
    assert len(train1) > 0 and len(val1) > 0
    assert_zero_leakage(train1, val1, [])


def test_repo_gold_and_stress_jsonl_templates_are_valid() -> None:
    from collections import Counter

    gold_path = REPO_ROOT / "data" / "gold_eval.jsonl"
    stress_path = REPO_ROOT / "data" / "stress_long.jsonl"
    raw_seed_path = REPO_ROOT / "data" / "raw" / "manglish_seed.jsonl"
    raw_extra_path = REPO_ROOT / "data" / "raw" / "manglish_extra.jsonl"

    gold_records = validate_eval_jsonl(gold_path, require_gold_categories=True)
    stress_records = validate_eval_jsonl(stress_path, require_gold_categories=False)
    raw_combined = validate_eval_jsonl(raw_seed_path, require_gold_categories=True) + validate_eval_jsonl(
        raw_extra_path, require_gold_categories=True
    )

    assert len(gold_records) == 50
    cat_counts = Counter(r["category"] for r in gold_records)
    assert all(cat_counts[cat] == 10 for cat in GOLD_CATEGORIES)

    assert len(stress_records) == 5
    multi_chunk_stress = [
        r for r in stress_records if len(chunk_text(r["input"], max_input_tokens=1800)) >= 2
    ]
    assert len(multi_chunk_stress) >= 2

    assert len(raw_combined) == 500
    assert_zero_leakage(raw_combined, [], gold_records)
    assert_zero_leakage(raw_combined, [], stress_records)


def test_kaggle_notebook_and_gradio_app_cpu_integrity(tmp_path: Path) -> None:
    nb_path = REPO_ROOT / "notebooks" / "sutram_kaggle_t4.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 8

    import app
    from scripts.pack_gpu_bundle import pack_bundle
    from scripts.update_benchmarks import build_category_table, build_overall_table

    assert len(app.DEMO_EXAMPLES) == 5

    out_zip = tmp_path / "bundle.zip"
    packed_count = pack_bundle(REPO_ROOT, out_zip)
    assert packed_count >= 15
    assert out_zip.exists()

    sample_raw = {
        "overall": {"chrf_pp": 42.1, "bleu": 18.2, "loop_rate_pct": 10.0},
        "stress": {"overall": {"loop_rate_pct": 40.0}},
        "categories": {c: {"chrf_pp": 40.0, "bleu": 15.0, "loop_rate_pct": 10.0} for c in GOLD_CATEGORIES},
    }
    sample_sutram = {
        "overall": {"chrf_pp": 61.5, "bleu": 34.0, "loop_rate_pct": 0.0},
        "stress": {"overall": {"loop_rate_pct": 0.0}},
        "categories": {c: {"chrf_pp": 60.0, "bleu": 32.0, "loop_rate_pct": 0.0} for c in GOLD_CATEGORIES},
    }
    overall_md = build_overall_table(sample_raw, sample_raw, sample_sutram, "68.4 MB")
    cat_md = build_category_table(sample_raw, sample_sutram)
    assert "68.4 MB" in overall_md
    assert "+20.00" in cat_md


# ---------------------------------------------------------------------------
# 5. Evaluation metrics & Markdown table tests
# ---------------------------------------------------------------------------


def test_eval_metrics_and_markdown_comparison_tables() -> None:
    records = [
        {"id": "1", "category": "kerala_slang", "input": "pani kitti", "target": "I got into serious trouble today."},
        {"id": "2", "category": "vowel_drops", "input": "njn ipo evdeya", "target": "Where am I right now?"},
    ]
    before_preds = [
        "trouble trouble trouble trouble trouble trouble trouble",
        "Where is now?",
    ]
    after_preds = [
        "I got into serious trouble today.",
        "Where am I right now?",
    ]

    before_rep = evaluate_predictions(records, before_preds, tag="baseline")
    after_rep = evaluate_predictions(records, after_preds, tag="sutram-4b")

    assert before_rep["overall"]["loop_rate_pct"] == 50.0
    assert after_rep["overall"]["loop_rate_pct"] == 0.0
    assert after_rep["overall"]["chrf_pp"] > before_rep["overall"]["chrf_pp"]
    assert after_rep["overall"]["bleu"] > before_rep["overall"]["bleu"]

    single_md = format_single_run_markdown(after_rep)
    assert "| **Overall** |" in single_md
    assert "`kerala_slang`" in single_md

    compare_md = format_comparison_markdown(before_rep, after_rep)
    assert "Before vs. After" in compare_md
    assert "-50.00%" in compare_md

    empty_metrics = compute_corpus_metrics([], [])
    assert empty_metrics["count"] == 0


# ---------------------------------------------------------------------------
# 6. Inference wrapper & CLI tests (offline mock backend)
# ---------------------------------------------------------------------------


def test_sutram_translator_and_cli_input_modes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    def mock_generate(chunk: str, params: DecodingParams) -> str:
        if params.attempt == 0 and "LOOP_TRIGGER" in chunk:
            return "repeating phrase here " * 5
        return f"EN: {chunk.replace('LOOP_TRIGGER', '').strip()}"

    translator = SutramTranslator(
        max_input_tokens=40,
        overlap_sentences=1,
        generate_fn=mock_generate,
    )

    # 1. Positional CLI arg with JSON output + loop recovery
    rc = infer_main(["LOOP_TRIGGER njn ipo evdeya"], translator_override=translator)
    assert rc == 0
    captured = capsys.readouterr().out.strip()
    assert captured == "EN: njn ipo evdeya"

    # 2. JSON mode exposes telemetry
    rc_json = infer_main(["LOOP_TRIGGER machane post aayi", "--json"], translator_override=translator)
    assert rc_json == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["loops_detected"] == 1
    assert payload["loops_recovered"] == 1
    assert payload["text"] == "EN: machane post aayi"

    # 3. File input & file output
    in_file = tmp_path / "input.txt"
    out_file = tmp_path / "output.txt"
    in_file.write_text("avan verum thallu aanu", encoding="utf-8")
    rc_file = infer_main(
        ["--input-file", str(in_file), "--output-file", str(out_file)],
        translator_override=translator,
    )
    assert rc_file == 0
    assert out_file.read_text(encoding="utf-8").strip() == "EN: avan verum thallu aanu"

    # 4. Stdin input
    fake_stdin = io.StringIO("innu vellam kudikkum")
    fake_stdin.isatty = lambda: False  # type: ignore[method-assign]
    assert read_cli_input(None, None, stdin_stream=fake_stdin) == "innu vellam kudikkum"
    rc_stdin = infer_main([], translator_override=translator, stdin_stream=io.StringIO("innu vellam kudikkum"))
    assert rc_stdin == 0
    assert capsys.readouterr().out.strip() == "EN: innu vellam kudikkum"
