"""Testes unitários para o módulo ``humanizador.dataset``."""

from pathlib import Path

from humanizador.dataset import (
    chunk_into_paragraphs,
    load_jsonl,
    save_jsonl,
    split_train_eval,
    to_conversational_records,
    validate_and_deduplicate_pairs,
)
from humanizador.filters import count_words
from humanizador.prompts import SYSTEM_PROMPT


def _sentence_block(prefix: str, repeat: int) -> str:
    sentence = (
        f"{prefix} apresenta dados consistentes sobre tecnologia brasileira em 2025 "
        "com foco em clareza editorial."
    )
    return " ".join(sentence for _ in range(repeat))


def test_chunk_into_paragraphs_groups_short_and_splits_long_without_breaking_sentences() -> None:
    short_paragraphs = "\n\n".join(
        [
            "== Introdução ==",
            _sentence_block("Parágrafo um", 3),
            _sentence_block("Parágrafo dois", 3),
            _sentence_block("Parágrafo três", 3),
        ]
    )
    chunks = chunk_into_paragraphs(short_paragraphs, min_words=80, max_words=200)
    assert len(chunks) >= 1
    for chunk in chunks:
        assert "== Introdução ==" not in chunk
        assert 80 <= count_words(chunk) <= 200
        assert chunk.endswith(".")

    long_paragraph = _sentence_block("Bloco extenso", 30)
    long_chunks = chunk_into_paragraphs(long_paragraph, min_words=80, max_words=180)
    assert len(long_chunks) >= 2
    for chunk in long_chunks:
        assert count_words(chunk) <= 180
        assert chunk.endswith(".")


def test_validate_and_deduplicate_pairs_filters_invalid_and_duplicates() -> None:
    valid_pair = {
        "ai_input": _sentence_block("Entrada formal", 8),
        "human_output": _sentence_block("Versão humana", 8),
        "source": "teste",
        "style": "corporativo",
    }
    duplicate_pair = {
        "ai_input": _sentence_block("Outra entrada formal", 8),
        "human_output": "  " + _sentence_block("Versão humana", 8) + "  ",
        "source": "teste_dup",
        "style": "explicativo",
    }
    invalid_pair = {
        "ai_input": "Texto curto demais.",
        "human_output": "Também curto.",
        "source": "teste_curto",
    }

    valid, report = validate_and_deduplicate_pairs([valid_pair, duplicate_pair, invalid_pair])
    assert len(valid) == 1
    assert report.total_records == 3
    assert report.valid_records == 1
    assert report.rejected_records == 1
    assert report.duplicate_records == 1
    assert report.rejection_reasons["duplicate_human_output"] == 1


def test_split_train_eval_is_deterministic_and_guarantees_eval_item() -> None:
    records = [{"id": idx} for idx in range(5)]
    train_a, eval_a = split_train_eval(records, eval_ratio=0.1, seed=42)
    train_b, eval_b = split_train_eval(records, eval_ratio=0.1, seed=42)

    assert train_a == train_b
    assert eval_a == eval_b
    assert len(eval_a) == 1
    assert len(train_a) == 4

    all_ids = {item["id"] for item in train_a + eval_a}
    assert all_ids == {0, 1, 2, 3, 4}


def test_to_conversational_records_and_jsonl_roundtrip(tmp_path: Path) -> None:
    pairs = [
        {
            "ai_input": "Texto de entrada.",
            "human_output": "Texto humanizado.",
            "source": "unit_test",
            "style": "academico",
        }
    ]
    conversational = to_conversational_records(pairs)
    assert len(conversational) == 1
    messages = conversational[0]["messages"]
    assert [msg["role"] for msg in messages] == ["system", "user", "assistant"]
    assert messages[0]["content"] == SYSTEM_PROMPT
    assert messages[1]["content"] == "Texto de entrada."
    assert messages[2]["content"] == "Texto humanizado."

    output_path = tmp_path / "nested" / "train.jsonl"
    save_jsonl(conversational, output_path)
    reloaded = load_jsonl(output_path)
    assert reloaded == conversational


def test_sample_pairs_jsonl_is_valid_and_clean() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    sample_path = repo_root / "data" / "examples" / "sample_pairs.jsonl"
    records = load_jsonl(sample_path)
    assert len(records) == 3

    valid_pairs, report = validate_and_deduplicate_pairs(records)
    assert report.total_records == 3
    assert report.valid_records == 3
    assert report.rejected_records == 0
    assert report.duplicate_records == 0
    assert len(valid_pairs) == 3

    for pair in valid_pairs:
        assert 90 <= count_words(pair["ai_input"]) <= 180
        assert 90 <= count_words(pair["human_output"]) <= 180
