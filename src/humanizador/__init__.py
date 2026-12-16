"""Pacote principal do humanizador-ptbr-ml."""

from humanizador.dataset import (
    DatasetReport,
    TextPair,
    chunk_into_paragraphs,
    fetch_wikipedia_ptbr_extracts,
    load_jsonl,
    save_jsonl,
    split_train_eval,
    to_conversational_records,
    validate_and_deduplicate_pairs,
)
from humanizador.evaluate import (
    detect_repetition_loop,
    evaluate_batch,
    evaluate_single_output,
    extract_numbers,
    generate_ollama,
    has_think_leak,
)
from humanizador.filters import (
    clean_text,
    content_hash,
    count_words,
    detect_non_ptbr_markers,
    estimate_tokens,
    validate_pair,
    validate_text_block,
)
from humanizador.prompts import (
    AI_STYLE_PROMPTS,
    SYSTEM_PROMPT,
    build_inference_messages,
    build_training_messages,
)

__version__ = "0.1.0"

__all__ = [
    "AI_STYLE_PROMPTS",
    "DatasetReport",
    "SYSTEM_PROMPT",
    "TextPair",
    "__version__",
    "build_inference_messages",
    "build_training_messages",
    "chunk_into_paragraphs",
    "clean_text",
    "content_hash",
    "count_words",
    "detect_non_ptbr_markers",
    "detect_repetition_loop",
    "estimate_tokens",
    "evaluate_batch",
    "evaluate_single_output",
    "extract_numbers",
    "fetch_wikipedia_ptbr_extracts",
    "generate_ollama",
    "has_think_leak",
    "load_jsonl",
    "save_jsonl",
    "split_train_eval",
    "to_conversational_records",
    "validate_and_deduplicate_pairs",
    "validate_pair",
    "validate_text_block",
]
