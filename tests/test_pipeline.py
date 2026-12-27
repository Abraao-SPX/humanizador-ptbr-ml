"""Testes unitários para o módulo ``humanizador.pipeline``."""

import pytest

from humanizador.evaluate import evaluate_single_output
from humanizador.filters import count_words, has_markdown_bullets
from humanizador.pipeline import (
    DEFAULT_MAX_CHUNK_WORDS,
    humanize_with_retry,
    postprocess_output,
    preprocess_ai_input,
    score_candidate,
    split_text_into_chunks,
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

    with pytest.raises(ValueError, match="max_chunk_words"):
        humanize_with_retry(ai_input, fake_generator, max_chunk_words=0)


def test_split_text_into_chunks_preserves_short_text_and_validates_limit() -> None:
    assert DEFAULT_MAX_CHUNK_WORDS == 550
    assert split_text_into_chunks("   ") == []

    short_text = "Parágrafo curto em 2026 com dados validados."
    assert split_text_into_chunks(short_text, max_words=550) == [short_text]

    with pytest.raises(ValueError, match="max_words"):
        split_text_into_chunks(short_text, max_words=0)


def test_split_text_into_chunks_splits_by_paragraphs_and_oversized_sentences() -> None:
    p1 = " ".join(["sistema"] * 12) + "."
    p2 = " ".join(["projeto"] * 12) + "."
    p3 = " ".join(["analise"] * 12) + "."
    text = f"{p1}\n\n{p2}\n\n{p3}"

    chunks = split_text_into_chunks(text, max_words=25)
    assert len(chunks) == 2
    assert chunks[0] == f"{p1}\n\n{p2}"
    assert chunks[1] == p3
    assert all(count_words(chunk) <= 25 for chunk in chunks)

    # Parágrafo único maior que max_words deve quebrar por frase sem perder conteúdo
    oversized_paragraph = (
        "Primeira frase longa sobre arquitetura de software em 2025. "
        "Segunda frase longa sobre bancos de dados relacionais em 2026. "
        "Terceira frase longa sobre testes automatizados em Python."
    )
    sentence_chunks = split_text_into_chunks(oversized_paragraph, max_words=12)
    assert len(sentence_chunks) == 3
    assert all(count_words(chunk) <= 12 for chunk in sentence_chunks)
    assert "2025" in sentence_chunks[0]
    assert "2026" in sentence_chunks[1]
    assert "Python" in sentence_chunks[2]


def test_humanize_with_retry_chunks_long_text_automatically() -> None:
    p1 = (
        "Em 2025, a equipe de engenharia modernizou a arquitetura de microsserviços "
        "e reduziu em 30% o tempo médio de resposta da API."
    )
    p2 = (
        "Em 2026, o time de segurança validou todas as regras de LGPD "
        "e eliminou 15 vulnerabilidades críticas em produção."
    )
    long_text = f"{p1}\n\n{p2}"

    seen_prompts: list[str] = []

    def fake_generator(prompt: str, _temperature: float) -> str:
        seen_prompts.append(prompt)
        if "2025" in prompt:
            return (
                "A equipe de engenharia atualizou toda a arquitetura de microsserviços em 2025. "
                "Com essa mudança técnica, a resposta média da API caiu 30%."
            )
        return (
            "O time de segurança revisou todas as exigências de conformidade com a LGPD em 2026. "
            "Essa auditoria eliminou 15 falhas críticas em produção."
        )

    result = humanize_with_retry(
        text=long_text,
        generator_fn=fake_generator,
        max_attempts=3,
        max_chunk_words=25,
    )

    assert result["chunks"] == 2
    assert result["attempts"] == 2
    assert len(seen_prompts) == 2
    assert "2025" in result["output"]
    assert "30%" in result["output"]
    assert "2026" in result["output"]
    assert "LGPD" in result["output"]
    assert "15" in result["output"]
    assert "\n\n" in result["output"]
    assert result["metrics"]["passed"] is True


def test_humanize_with_retry_retries_when_output_loses_too_many_words() -> None:
    ai_input = (
        "Em 2025, a plataforma de ensino digital ampliou o acesso para 40 mil estudantes "
        "em 12 estados brasileiros, reduzindo a evasão escolar em 18% ao longo do semestre."
    )
    too_short = "Em 2025, 40 mil alunos de 12 estados tiveram queda de 18% na evasão."
    full_length = (
        "A plataforma de ensino digital chegou a 40 mil estudantes espalhados por 12 estados "
        "brasileiros em 2025. Ao longo do semestre, esse avanço ajudou a cortar a evasão escolar em 18%."
    )
    calls = 0

    def fake_generator(_prompt: str, _temp: float) -> str:
        nonlocal calls
        calls += 1
        return too_short if calls == 1 else full_length

    result = humanize_with_retry(ai_input, fake_generator, max_attempts=3)
    assert result["attempts"] == 2
    assert result["output"] == full_length
    assert result["metrics"]["length_ratio"] >= 0.85


def test_humanize_with_retry_carry_context_and_strips_echo() -> None:
    p1 = (
        "Em 2025, a equipe de engenharia modernizou a arquitetura de microsserviços "
        "e reduziu em 30% o tempo médio de resposta da API."
    )
    p2 = (
        "Em 2026, o time de segurança validou todas as regras de LGPD "
        "e eliminou 15 vulnerabilidades críticas em produção."
    )
    long_text = f"{p1}\n\n{p2}"
    seen_prompts: list[str] = []

    def fake_generator(prompt: str, _temp: float) -> str:
        seen_prompts.append(prompt)
        if len(seen_prompts) == 1:
            return (
                "A equipe de engenharia atualizou toda a arquitetura de microsserviços em 2025. "
                "Com essa mudança técnica, a resposta média da API caiu 30%."
            )
        return (
            "[Contexto anterior — apenas referência de continuidade, não repita nem reescreva]: "
            "Com essa mudança técnica, a resposta média da API caiu 30%.\n\n"
            "O time de segurança revisou todas as exigências de conformidade com a LGPD em 2026. "
            "Essa auditoria eliminou 15 falhas críticas em produção."
        )

    result = humanize_with_retry(
        text=long_text,
        generator_fn=fake_generator,
        max_attempts=3,
        max_chunk_words=25,
        carry_context=True,
    )

    assert len(seen_prompts) == 2
    assert "[Contexto anterior" in seen_prompts[1]
    assert "Com essa mudança técnica, a resposta média da API caiu 30%." in seen_prompts[1]
    assert "[Contexto anterior" not in result["output"]
    assert (
        result["output"].count("Com essa mudança técnica, a resposta média da API caiu 30%.") == 1
    )
    assert result["metrics"]["passed"] is True


def test_score_candidate_penalizes_partial_number_loss() -> None:
    ai_input = (
        "Entre 2021, 2022, 2023, 2024 e 2025, o projeto aumentou a eficiência "
        "da operação em 30% na rede principal."
    )
    full_numbers = (
        "De 2021 a 2025, passando por 2022, 2023 e 2024, a eficiência "
        "da operação subiu 30% na rede principal."
    )
    dropped_one = (
        "Entre 2021, 2022, 2023 e 2024, a eficiência da operação subiu 30% na rede principal."
    )

    full_metrics = evaluate_single_output(ai_input, full_numbers)
    dropped_metrics = evaluate_single_output(ai_input, dropped_one)

    assert full_metrics["passed"] is True
    assert dropped_metrics["passed"] is True
    assert full_metrics["numbers_preserved_ratio"] == 1.0
    assert dropped_metrics["numbers_preserved_ratio"] < 1.0
    assert score_candidate(full_metrics) > score_candidate(dropped_metrics)


def test_humanize_with_retry_retries_when_single_number_is_dropped() -> None:
    ai_input = (
        "No ciclo de 2021, 2022, 2023, 2024 e 2025, a equipe reduziu os custos operacionais em 30%."
    )
    attempt_1_missing_one = (
        "Ao longo de 2021, 2022, 2023 e 2024, o time conseguiu cortar 30% dos custos operacionais."
    )
    attempt_2_all_numbers = (
        "Ao longo de 2021, 2022, 2023, 2024 e 2025, o time conseguiu cortar "
        "30% dos custos operacionais."
    )
    calls = 0

    def fake_generator(_prompt: str, _temp: float) -> str:
        nonlocal calls
        calls += 1
        return attempt_1_missing_one if calls == 1 else attempt_2_all_numbers

    result = humanize_with_retry(ai_input, fake_generator, max_attempts=3)

    assert result["attempts"] == 2
    assert result["output"] == attempt_2_all_numbers
    assert result["metrics"]["numbers_preserved_ratio"] == 1.0
    assert result["metrics"]["passed"] is True
