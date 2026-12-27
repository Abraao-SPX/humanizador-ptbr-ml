"""Testes unitários para o módulo ``humanizador.evaluate``."""

from unittest.mock import MagicMock, patch

import pytest
import requests

from humanizador.evaluate import (
    count_ai_cliches,
    detect_repetition_loop,
    evaluate_batch,
    evaluate_single_output,
    extract_numbers,
    find_hallucinated_acronyms,
    find_hallucinated_numbers,
    generate_ollama,
    has_think_leak,
    sentence_length_std,
)


def test_has_think_leak() -> None:
    clean_text = "O relatório apresentou os resultados finais de forma clara e objetiva."
    leaked_text = "<think>raciocinio</think>Texto final"
    leaked_upper = "Texto com <THINK>bloco</Think> vazado."

    assert has_think_leak(clean_text) is False
    assert has_think_leak(leaked_text) is True
    assert has_think_leak(leaked_upper) is True


def test_detect_repetition_loop() -> None:
    normal_text = (
        "O relatório técnico detalhou os resultados da pesquisa conduzida no Brasil "
        "ao longo de 2024, destacando ganhos reais em confiabilidade e manutenção."
    )
    looping_text = " ".join(["este modelo entrou em loop infinito agora mesmo"] * 4)

    assert detect_repetition_loop(normal_text) is False
    assert detect_repetition_loop(looping_text) is True


def test_extract_numbers() -> None:
    text = "Em 29/05/1919, a taxa foi de 42% com variação de 1,75 e total de 1.200 itens."
    numbers = extract_numbers(text)
    assert numbers == {"29/05/1919", "42%", "1,75", "1.200"}


def test_evaluate_single_output_passing_case() -> None:
    ai_input = (
        "Em 2024, 68% das 150 equipes avaliadas reduziram falhas em 35% após adotar "
        "revisão de código estruturada e testes automatizados."
    )
    model_output = (
        "Ao longo de 2024, 68% das 150 equipes acompanhadas conseguiram cortar 35% das "
        "falhas depois de adotar revisão de código e testes automatizados na rotina."
    )

    result = evaluate_single_output(ai_input, model_output)
    assert result["passed"] is True
    assert result["non_ptbr_markers"] == []
    assert result["has_repetition_loop"] is False
    assert result["has_think_leak"] is False
    assert result["numbers_preserved_ratio"] == 1.0
    assert result["issues"] == []


def test_evaluate_single_output_failure_cases() -> None:
    ai_input = (
        "Em 2025, 80% das empresas investiram 12 milhões em infraestrutura de nuvem "
        "para atender 450 mil clientes ativos."
    )
    bad_output = "O utilizador salvou o ficheiro no telemóvel. " + " ".join(
        ["repetindo a mesma frase sem parar nunca"] * 4
    )

    result = evaluate_single_output(ai_input, bad_output)
    assert result["passed"] is False
    assert "pt-pt:utilizador" in result["non_ptbr_markers"]
    assert result["has_repetition_loop"] is True
    assert result["numbers_preserved_ratio"] == 0.0
    assert "repetition_loop" in result["issues"]
    assert any(issue.startswith("non_ptbr_markers:") for issue in result["issues"])
    assert any(issue.startswith("low_numbers_preservation:") for issue in result["issues"])


def test_evaluate_batch_aggregates_metrics() -> None:
    good_item = {
        "ai_input": "Em 2024, 50% dos times entregaram 10 projetos no prazo previsto.",
        "model_output": "No ano de 2024, 50% das equipes entregaram 10 projetos dentro do prazo.",
    }
    bad_item = {
        "ai_input": "Em 2024, 50% dos times entregaram 10 projetos no prazo previsto.",
        "model_output": "O utilizador abriu o ficheiro no ecrã sem dados.",
    }

    summary = evaluate_batch([good_item, bad_item])
    assert summary["total"] == 2
    assert summary["passed"] == 1
    assert summary["pass_rate"] == 0.5
    assert summary["repetition_loop_rate"] == 0.0
    assert summary["think_leak_rate"] == 0.0
    assert summary["language_violation_rate"] == 0.5
    assert len(summary["details"]) == 2


def test_evaluate_think_leak_fails_single_and_updates_batch_rate() -> None:
    ai_input = "Em 2024, 50% dos times entregaram 10 projetos no prazo previsto."
    clean_output = "No ano de 2024, 50% das equipes entregaram 10 projetos dentro do prazo."
    leaked_output = (
        "<think>Vou reescrever mantendo os números.</think>"
        "No ano de 2024, 50% das equipes entregaram 10 projetos dentro do prazo."
    )

    single = evaluate_single_output(ai_input, leaked_output)
    assert single["passed"] is False
    assert single["has_think_leak"] is True
    assert "vazamento_think_tag" in single["issues"]

    summary = evaluate_batch(
        [
            {"ai_input": ai_input, "model_output": clean_output},
            {"ai_input": ai_input, "model_output": leaked_output},
        ]
    )
    assert summary["total"] == 2
    assert summary["passed"] == 1
    assert summary["think_leak_rate"] == 0.5


def test_generate_ollama_sends_think_false() -> None:
    mock_response = MagicMock()
    mock_response.json.return_value = {"message": {"content": "Texto humanizado final."}}

    with patch("humanizador.evaluate.requests.post", return_value=mock_response) as mock_post:
        output = generate_ollama("Texto gerado por IA.", model="humanizador-ptbr")

    assert output == "Texto humanizado final."
    mock_post.assert_called_once()
    _, kwargs = mock_post.call_args
    assert kwargs["json"]["model"] == "humanizador-ptbr"
    assert kwargs["json"]["stream"] is False
    assert kwargs["json"]["think"] is False


def test_count_ai_cliches_and_hallucination_finders() -> None:
    cliche_text = (
        "Nesse contexto, cabe destacar que o sistema evoluiu. "
        "Vale ressaltar que, por conseguinte, torna-se evidente o ganho. Em suma, funcionou."
    )
    assert count_ai_cliches(cliche_text) == 6
    assert count_ai_cliches("O sistema melhorou bastante depois da atualização.") == 0

    ai_input = "Em 2024, o SUS atendeu 80% das metas previstas."
    model_output = "Em 2024 e 2030, o SUS e a ONU atingiram 80% e 95% das metas."
    assert find_hallucinated_numbers(ai_input, model_output) == {"2030", "95%"}
    assert find_hallucinated_acronyms(ai_input, model_output) == {"ONU"}


def test_evaluate_single_output_and_batch_v2_hallucination_and_headings() -> None:
    ai_input = "Em 2024, o SUS registrou queda de 20% nas filas de espera em 10 estados."
    clean_output = "No ano de 2024, o SUS reduziu em 20% as filas de espera em 10 estados."
    bad_hallucinated = (
        "Resumo\n\n"
        "Nesse contexto, em 2024 e 2029, o SUS e o IBGE reduziram em 20% as filas em 10 estados."
    )

    bad_result = evaluate_single_output(ai_input, bad_hallucinated)
    assert bad_result["passed"] is False
    assert bad_result["hallucinated_numbers"] == ["2029"]
    assert bad_result["hallucinated_acronyms"] == ["IBGE"]
    assert bad_result["has_spurious_heading"] is True
    assert bad_result["ai_cliche_count"] == 1
    assert "numeros_inventados" in bad_result["issues"]
    assert "siglas_inventadas" in bad_result["issues"]
    assert "cabecalho_espurio" in bad_result["issues"]

    summary = evaluate_batch(
        [
            {"ai_input": ai_input, "model_output": clean_output},
            {"ai_input": ai_input, "model_output": bad_hallucinated},
        ]
    )
    assert summary["total"] == 2
    assert summary["passed"] == 1
    assert summary["hallucinated_numbers_rate"] == 0.5
    assert summary["hallucinated_acronyms_rate"] == 0.5
    assert summary["spurious_heading_rate"] == 0.5
    assert summary["avg_ai_cliche_count"] == 0.5


def test_sentence_length_std_burstiness() -> None:
    assert sentence_length_std("") == 0.0
    assert sentence_length_std("Apenas uma frase completa sem divisão.") == 0.0
    assert sentence_length_std("Tres palavras aqui. Outras tres aqui.") == 0.0

    # Frase 1: 2 palavras; Frase 2: 8 palavras -> média 5, desvio padrão populacional 3.0
    varied = "Frase curta. Esta segunda frase possui exatamente oito palavras agora!"
    assert sentence_length_std(varied) == 3.0


def test_evaluate_v3_similarity_burstiness_and_markdown_bullets() -> None:
    ai_input = (
        "O sistema oferece benefícios claros:\n"
        "- **Rapidez:** reduz o tempo em 30%.\n"
        "- **Economia:** corta custos em 2025."
    )
    clean_output = (
        "O sistema acelera a rotina em 30%. "
        "Além de ganhar agilidade no dia a dia, a operação também reduz gastos ao longo de 2025."
    )
    bulleted_output = (
        "Benefícios do sistema em 2025:\n"
        "- **Rapidez:** diminui o tempo em 30%.\n"
        "- **Economia:** reduz custos no ano."
    )

    clean_res = evaluate_single_output(ai_input, clean_output)
    assert clean_res["passed"] is True
    assert clean_res["has_markdown_bullets"] is False
    assert 0.0 < clean_res["sequence_similarity"] < 1.0
    assert clean_res["sentence_length_std"] > 0.0

    bullet_res = evaluate_single_output(ai_input, bulleted_output)
    assert bullet_res["passed"] is False
    assert bullet_res["has_markdown_bullets"] is True
    assert "listas_markdown_nao_convertidas" in bullet_res["issues"]

    summary = evaluate_batch(
        [
            {"ai_input": ai_input, "model_output": clean_output},
            {"ai_input": ai_input, "model_output": bulleted_output},
        ]
    )
    assert summary["markdown_bullets_rate"] == 0.5
    assert 0.0 < summary["avg_sequence_similarity"] < 1.0
    assert summary["avg_sentence_length_std"] > 0.0

    empty_summary = evaluate_batch([])
    assert empty_summary["avg_sequence_similarity"] == 0.0
    assert empty_summary["avg_sentence_length_std"] == 0.0
    assert empty_summary["markdown_bullets_rate"] == 0.0
    assert empty_summary["avg_max_sentence_words"] == 0.0
    assert empty_summary["avg_em_dash_count"] == 0.0
    assert empty_summary["negation_mismatch_rate"] == 0.0


def test_count_ai_cliches_v4_expanded_list() -> None:
    text = (
        "No cenário atual e no mundo acelerado, uma solução robusta com design robusto "
        "pode alavancar e potencializar o dinamismo e a sinergia. "
        "Em contrapartida, cabe elucidar o panorama preconizado."
    )
    assert count_ai_cliches(text) == 12


def test_evaluate_v4_negation_long_sentence_em_dash_and_temperature() -> None:
    ai_input = "O sistema bloqueia entradas não sanitizadas e opera com latência estável."
    inverted_output = "O sistema bloqueia entradas sanitizadas — mantendo — latência estável."

    inv_res = evaluate_single_output(ai_input, inverted_output)
    assert inv_res["passed"] is False
    assert inv_res["has_negation_mismatch"] is True
    assert inv_res["em_dash_count"] == 2
    assert "inversao_negacao" in inv_res["issues"]

    long_sentence = " ".join(["sistema"] * 70) + "."
    long_res = evaluate_single_output(long_sentence, long_sentence)
    assert long_res["passed"] is False
    assert long_res["max_sentence_words"] == 70
    assert "frase_muito_longa" in long_res["issues"]

    summary = evaluate_batch(
        [
            {"ai_input": ai_input, "model_output": inverted_output},
            {
                "ai_input": ai_input,
                "model_output": "O sistema bloqueia entradas sem sanitização e mantém latência estável.",
            },
        ]
    )
    assert summary["negation_mismatch_rate"] == 0.5
    assert summary["avg_em_dash_count"] == 1.0
    assert summary["avg_max_sentence_words"] > 0.0

    mock_response = MagicMock()
    mock_response.json.return_value = {"message": {"content": "Texto final."}}
    with patch("humanizador.evaluate.requests.post", return_value=mock_response) as mock_post:
        generate_ollama("Entrada.", model="humanizador-ptbr", temperature=0.85)
    _, kwargs = mock_post.call_args
    assert kwargs["json"]["options"] == {"temperature": 0.85}

    with patch("humanizador.evaluate.requests.post", return_value=mock_response) as mock_post_no_t:
        generate_ollama("Entrada.", model="humanizador-ptbr")
    _, kwargs_no_t = mock_post_no_t.call_args
    assert "options" not in kwargs_no_t["json"]


def test_evaluate_single_output_normalizes_numbers_and_percent() -> None:
    ai_input = "Em 2025, 1.500 participantes registraram ganho de 10 % em eficiência."
    model_output = "No ano de 2025, 1500 participantes atingiram avanço de 10% em eficiência."
    result = evaluate_single_output(ai_input, model_output)
    assert result["hallucinated_numbers"] == []
    assert result["numbers_preserved_ratio"] == 1.0
    assert result["passed"] is True


def test_generate_ollama_num_ctx_and_network_retries() -> None:
    ok_resp = MagicMock()
    ok_resp.json.return_value = {"message": {"content": "Resposta ok."}}
    ok_resp.raise_for_status.return_value = None

    err_500 = requests.HTTPError("500 Server Error")
    err_500.response = MagicMock(status_code=500)
    resp_500 = MagicMock()
    resp_500.raise_for_status.side_effect = err_500

    with (
        patch(
            "humanizador.evaluate.requests.post",
            side_effect=[requests.ConnectionError("boom"), resp_500, ok_resp],
        ) as mock_post,
        patch("humanizador.evaluate.time.sleep") as mock_sleep,
    ):
        output = generate_ollama(
            "Entrada.",
            model="humanizador-ptbr",
            temperature=0.8,
            num_ctx=4096,
            max_retries=3,
            retry_backoff=0.5,
        )

    assert output == "Resposta ok."
    assert mock_post.call_count == 3
    assert mock_sleep.call_count == 2
    assert mock_post.call_args.kwargs["json"]["options"] == {
        "temperature": 0.8,
        "num_ctx": 4096,
    }

    err_404 = requests.HTTPError("404 Not Found")
    err_404.response = MagicMock(status_code=404)
    resp_404 = MagicMock()
    resp_404.raise_for_status.side_effect = err_404

    with (
        patch("humanizador.evaluate.requests.post", return_value=resp_404) as mock_post_404,
        pytest.raises(requests.HTTPError),
    ):
        generate_ollama("Entrada.", model="inexistente", max_retries=3, retry_backoff=0.1)

    assert mock_post_404.call_count == 1
