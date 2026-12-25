"""Testes unitários para geração de hard negatives de DPO (``humanizador.dpo``)."""

from humanizador.dpo import (
    DPO_FAILURE_MODES,
    build_dpo_rejected,
    corrupt_first_number,
    invert_first_negation,
    select_on_policy_dpo_pair,
    truncate_as_oversummary,
)


def test_corrupt_first_number_changes_years_percentages_and_decimals() -> None:
    assert corrupt_first_number("Em 2025 houve avanço.") == "Em 2024 houve avanço."
    assert corrupt_first_number("A queda foi de 30% no mês.") == "A queda foi de 35% no mês."
    assert corrupt_first_number("A taxa chegou a 99,9%.") == "A taxa chegou a 100,9%."
    assert corrupt_first_number("Texto sem números.") is None


def test_invert_first_negation_removes_negation_marker() -> None:
    inverted = invert_first_negation("O sistema não permite acesso sem token.")
    assert inverted == "O sistema permite acesso sem token."
    assert invert_first_negation("O sistema permite acesso com token.") is None


def test_truncate_as_oversummary_cuts_half_of_sentences() -> None:
    text = (
        "Primeira frase sobre arquitetura em 2025. "
        "Segunda frase sobre bancos relacionais. "
        "Terceira frase sobre segurança e LGPD. "
        "Quarta frase sobre testes automatizados."
    )
    shortened = truncate_as_oversummary(text)
    assert shortened is not None
    assert "Primeira frase" in shortened
    assert "Quarta frase" not in shortened


def test_build_dpo_rejected_covers_all_six_failure_modes() -> None:
    ai_input = "Nesse contexto, em 2025 o sistema não apresentou falhas em 30% dos testes."
    human_output = (
        "Em 2025, o sistema não falhou em 30% dos cenários avaliados. "
        "A equipe validou os resultados em laboratório e confirmou estabilidade contínua."
    )

    seen_modes: set[str] = set()
    for idx in range(len(DPO_FAILURE_MODES)):
        rejected, mode_used = build_dpo_rejected(ai_input, human_output, mode_index=idx)
        assert rejected != human_output
        seen_modes.add(mode_used)

    assert seen_modes == set(DPO_FAILURE_MODES)


def test_build_dpo_rejected_falls_back_gracefully_without_numbers_or_negations() -> None:
    ai_input = "Nesse contexto, o projeto avançou bem."
    human_output = "O projeto avançou rápido. A equipe entregou tudo no prazo."

    rejected_num, mode_num = build_dpo_rejected(ai_input, human_output, mode_index=3)
    assert rejected_num != human_output
    assert mode_num == "over_summarization"

    rejected_neg, mode_neg = build_dpo_rejected(ai_input, human_output, mode_index=4)
    assert rejected_neg != human_output
    assert mode_neg == "over_summarization"


def test_build_dpo_rejected_rotates_templates_to_avoid_shortcut_learning() -> None:
    ai_input = "Nesse contexto, o sistema melhorou em 2025."
    human_output = "O sistema melhorou em 2025. Os resultados foram consistentes."

    heading_1, _ = build_dpo_rejected(ai_input, human_output, mode_index=0)
    heading_2, _ = build_dpo_rejected(ai_input, human_output, mode_index=len(DPO_FAILURE_MODES))
    assert heading_1 != heading_2

    cliche_1, _ = build_dpo_rejected(ai_input, human_output, mode_index=2)
    cliche_2, _ = build_dpo_rejected(ai_input, human_output, mode_index=2 + len(DPO_FAILURE_MODES))
    assert cliche_1 != cliche_2


def test_select_on_policy_dpo_pair_picks_best_passed_vs_worst() -> None:
    ai_input = (
        "Nesse contexto, em 2025, a plataforma de energia solar reduziu custos em 30% "
        "e ampliou o atendimento para 15 unidades escolares."
    )
    good = (
        "A plataforma de energia solar cortou 30% dos gastos em 2025. "
        "Com isso, o atendimento chegou a 15 unidades escolares com operação mais estável."
    )
    bad = (
        "Nesse contexto — vale ressaltar — a plataforma de energia solar reduziu custos "
        "em 45% no ano de 2024 com dinamismo robusto."
    )

    pair = select_on_policy_dpo_pair(ai_input, [bad, good], min_score_gap=15.0)
    assert pair is not None
    chosen, rejected, gap = pair
    assert chosen == good
    assert rejected == bad
    assert gap >= 15.0

    # Se nenhuma candidata passar, retorna None
    assert select_on_policy_dpo_pair(ai_input, [bad, bad + " Extra."]) is None
    # Se todas forem idênticas, retorna None
    assert select_on_policy_dpo_pair(ai_input, [good, good]) is None
