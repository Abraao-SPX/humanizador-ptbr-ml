"""Testes unitários para o módulo ``humanizador.dataset``."""

from pathlib import Path
from unittest.mock import MagicMock, patch

from humanizador.dataset import (
    WIKINEWS_PT_API_URL,
    WIKIPEDIA_PT_API_URL,
    chunk_into_paragraphs,
    fetch_random_wiki_titles,
    fetch_wikinews_ptbr_extracts,
    load_jsonl,
    save_jsonl,
    split_train_eval,
    to_conversational_records,
    validate_and_deduplicate_pairs,
)
from humanizador.filters import count_words, detect_non_ptbr_markers
from humanizador.prompts import (
    ACTIVITY_REWRITE_PROMPTS,
    AI_STRUCTURAL_REWRITE_PROMPTS,
    AI_STYLE_PROMPTS,
    SYSTEM_PROMPT,
)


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


def test_chunk_into_paragraphs_strips_plain_wiki_headings() -> None:
    raw = "\n\n".join(
        [
            "Biografia",
            _sentence_block("Trecho um", 4),
            "**História**",
            _sentence_block("Trecho dois", 4),
            "Referências",
        ]
    )
    chunks = chunk_into_paragraphs(raw, min_words=60, max_words=200)
    assert len(chunks) >= 1
    for chunk in chunks:
        assert "Biografia" not in chunk
        assert "História" not in chunk
        assert "Referências" not in chunk


def test_fetch_wikinews_and_random_wiki_titles() -> None:
    extract_response = MagicMock()
    extract_response.json.return_value = {
        "query": {
            "pages": {
                "123": {
                    "title": "Notícia Teste",
                    "extract": "Corpo da notícia em português brasileiro.",
                }
            }
        }
    }

    with patch("humanizador.dataset.requests.get", return_value=extract_response) as mock_get:
        extracts = fetch_wikinews_ptbr_extracts(["Notícia Teste"])

    assert len(extracts) == 1
    assert extracts[0]["source"] == "wikinews_ptbr:Notícia Teste"
    assert extracts[0]["license"] == "CC BY 2.5"
    assert mock_get.call_args[0][0] == WIKINEWS_PT_API_URL

    random_response = MagicMock()
    random_response.json.return_value = {
        "query": {
            "random": [
                {"id": 1, "title": "Artigo A"},
                {"id": 2, "title": "Artigo B"},
                {"id": 3, "title": "Artigo A"},
            ]
        }
    }
    with patch("humanizador.dataset.requests.get", return_value=random_response) as mock_rand:
        titles = fetch_random_wiki_titles(WIKIPEDIA_PT_API_URL, limit=3)

    assert titles == ["Artigo A", "Artigo B"]
    assert mock_rand.call_args[0][0] == WIKIPEDIA_PT_API_URL


def test_prompts_v2_profiles_and_activity_rewrites() -> None:
    assert len(AI_STYLE_PROMPTS) == 7
    expected_ai_keys = {
        "atividade_escolar",
        "academico",
        "explicativo",
        "corporativo",
        "jornalistico",
        "email_robotico",
        "resumo_cliche",
    }
    assert set(AI_STYLE_PROMPTS.keys()) == expected_ai_keys

    expected_activity_keys = {
        "resposta_discursiva",
        "resumo_aula",
        "fichamento",
        "estudo_caso",
        "paragrafo_tcc",
    }
    assert set(ACTIVITY_REWRITE_PROMPTS.keys()) == expected_activity_keys


def test_benchmark_ptbr_jsonl_is_valid_and_pure_ptbr() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    benchmark_path = repo_root / "data" / "examples" / "benchmark_ptbr.jsonl"
    records = load_jsonl(benchmark_path)
    assert len(records) == 20

    school_or_uni = [
        r for r in records if str(r.get("category", "")).startswith(("escola_", "faculdade_"))
    ]
    general = [r for r in records if str(r.get("category", "")).startswith("geral_")]
    assert len(school_or_uni) == 12
    assert len(general) == 8

    for record in records:
        assert "ai_input" in record
        assert "category" in record
        assert "expected_style" in record
        text = str(record["ai_input"])
        assert count_words(text) >= 40
        assert detect_non_ptbr_markers(text) == []


def test_validate_and_deduplicate_pairs_forwards_similarity_thresholds() -> None:
    base_ai = _sentence_block("Entrada formal", 6)
    near_copy_human = _sentence_block("Entrada formal", 6)[:-1] + " adicional."
    off_topic_human = (
        " ".join(["oceano", "floresta", "montanha", "chuva", "vento", "estrela"] * 10) + "."
    )

    records = [
        {"ai_input": base_ai, "human_output": near_copy_human, "source": "copy"},
        {"ai_input": base_ai, "human_output": off_topic_human, "source": "off"},
    ]

    valid, report = validate_and_deduplicate_pairs(
        records,
        min_similarity=0.2,
        max_similarity=0.75,
        check_factual_consistency=False,
    )
    assert valid == []
    assert report.rejected_records == 2
    assert report.rejection_reasons["too_similar_copy_paste"] == 1
    assert report.rejection_reasons["off_topic_too_different"] == 1


def test_prompts_v3_structural_rewrites_and_system_prompt() -> None:
    expected_v3_keys = {
        "bullets_escolar",
        "bullets_academico",
        "chatgpt_discursivo",
        "academico_tcc_ia",
        "corporativo_ia",
        "resumo_ia_cliche",
    }
    assert set(AI_STRUCTURAL_REWRITE_PROMPTS.keys()) == expected_v3_keys
    for prompt in AI_STRUCTURAL_REWRITE_PROMPTS.values():
        assert len(prompt) > 80
        assert detect_non_ptbr_markers(prompt) == []

    assert "reestruturando" in SYSTEM_PROMPT.lower()
    assert "voz ativa" in SYSTEM_PROMPT.lower()
    assert "listas" in SYSTEM_PROMPT.lower()
