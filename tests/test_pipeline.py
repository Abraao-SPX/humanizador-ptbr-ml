"""Testes unitários para o módulo ``humanizador.pipeline``."""

import pytest

from humanizador.evaluate import evaluate_single_output
from humanizador.filters import has_markdown_bullets
from humanizador.pipeline import (
    humanize_with_retry,
    postprocess_output,
    preprocess_ai_input,
    score_candidate,
)


def test_preprocess_ai_input_converts_markdown_lists_preserving_facts() -> None:
    raw = (
        "O sistema oferece benefícios claros em 2025:\n"
        "- **Rapidez:** reduz o tempo de resposta em 30%\n"
        "* **Economia:** corta gastos operacionais da API;\n"
        "• Estabilidade contínua no servidor\n"
        "1. Adoção em 12 estados brasileiros."
    )
    prepared = preprocess_ai_input(raw)
    assert has_markdown_bullets(prepared) is False
    assert "**" not in prepared
    assert "2025" in prepared
    assert "30%" in prepared
    assert "API" in prepared
    assert "12" in prepared
    assert "Rapidez:" in prepared
    assert "Economia:" in prepared

    plain = "Texto corrido sem marcadores em português brasileiro."
    assert preprocess_ai_input(plain) == plain


def test_postprocess_output_cleans_headings_quotes_colons_and_em_dashes() -> None:
    raw = 'Análise do Projeto\n\nO sistema — embora novo — entregou   resultados sólidos em 2025:"'
    cleaned = postprocess_output(raw)
    assert not cleaned.startswith("Análise do Projeto")
    assert "—" not in cleaned
    assert "  " not in cleaned
    assert not cleaned.endswith('"')
    assert cleaned.endswith(".")
    assert "2025." in cleaned

    single_dash = "O relatório — publicado em 2025 — trouxe dados novos."
    assert "—" not in postprocess_output(single_dash)

    one_dash = "O relatório trouxe dados novos — todos verificados em 2025."
    assert "—" in postprocess_output(one_dash)

    normal_multiline = "Primeira frase completa.\n\nSegunda frase completa."
    assert postprocess_output(normal_multiline) == normal_multiline


def test_score_candidate_ranks_quality_correctly() -> None:
    ai_input = (
        "Nesse contexto, o projeto registrou ganho de 20% em 2025 na rede pública "
        "após modernizar sensores e treinar equipes locais."
    )
    great_output = (
        "O projeto avançou 20% em 2025. "
        "A modernização dos sensores na rede pública e o treinamento das equipes locais "
        "explicam esse resultado direto."
    )
    cliche_copy = (
        "Nesse contexto, o projeto registrou ganho robusto de 20% em 2025 na rede pública "
        "após modernizar sensores — com dinamismo — e treinar equipes locais."
    )
    failed_output = "O utilizador abriu o ficheiro sem os números originais."

    great_score = score_candidate(evaluate_single_output(ai_input, great_output))
    cliche_score = score_candidate(evaluate_single_output(ai_input, cliche_copy))
    failed_score = score_candidate(evaluate_single_output(ai_input, failed_output))

    assert great_score > cliche_score > failed_score


def test_humanize_with_retry_rejects_first_attempt_and_picks_second() -> None:
    ai_input = (
        "Em 2025, o sistema de energia solar reduziu custos em 30%:\n"
        "- **Eficiência:** aumentou a geração diária.\n"
        "- **Economia:** diminuiu a conta de luz em 15 unidades."
    )
    attempt_1_bad = (
        "Resumo Geral\n\n"
        "Nesse contexto, em 2025, o sistema de energia solar reduziu custos em 30% "
        "com eficiência que aumentou a geração diária e economia que diminuiu a conta "
        "de luz em 15 unidades."
    )
    attempt_2_good = (
        "A energia solar cortou 30% dos gastos em 2025. "
        "Com geração diária mais alta, 15 unidades passaram a pagar bem menos na conta de luz."
    )

    seen_calls: list[tuple[str, float]] = []

    def fake_generator(prompt: str, temperature: float) -> str:
        seen_calls.append((prompt, temperature))
        return attempt_1_bad if len(seen_calls) == 1 else attempt_2_good

    result = humanize_with_retry(
        text=ai_input,
        generator_fn=fake_generator,
        max_attempts=3,
        temperatures=(0.75, 0.85, 0.92),
        max_similarity=0.65,
    )

    assert result["attempts"] == 2
    assert [temp for _, temp in seen_calls] == [0.75, 0.85]
    assert has_markdown_bullets(seen_calls[0][0]) is False
    assert result["output"] == attempt_2_good
    assert result["metrics"]["passed"] is True
    assert result["metrics"]["ai_cliche_count"] == 0
    assert result["metrics"]["sequence_similarity"] <= 0.65


def test_humanize_with_retry_returns_best_after_exhausting_attempts() -> None:
    ai_input = "Em 2024, o IBGE publicou dados sobre 40% das cidades."
    outputs = [
        "O utilizador viu o ficheiro sem dados.",
        "Nesse contexto, em 2024, o IBGE divulgou dados sobre 40% das cidades.",
        "No cenário atual, em 2024, o IBGE trouxe dados sobre 40% das cidades.",
    ]
    call_idx = 0

    def fake_generator(_prompt: str, _temp: float) -> str:
        nonlocal call_idx
        out = outputs[call_idx]
        call_idx += 1
        return out

    result = humanize_with_retry(ai_input, fake_generator, max_attempts=3)
    assert result["attempts"] == 3
    assert result["metrics"]["passed"] is True
    assert "IBGE" in result["output"]

    with pytest.raises(ValueError, match="max_attempts"):
        humanize_with_retry(ai_input, fake_generator, max_attempts=0)
