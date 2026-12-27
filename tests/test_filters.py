"""Testes unitários para o módulo ``humanizador.filters``."""

from humanizador.filters import (
    clean_text,
    content_hash,
    count_em_dashes,
    count_words,
    detect_non_ptbr_markers,
    estimate_tokens,
    extract_acronyms,
    extract_numbers,
    has_broken_punctuation,
    has_enem_intervention_cliche,
    has_markdown_bullets,
    has_negation_mismatch,
    has_spurious_heading,
    max_sentence_words,
    normalize_number_token,
    sequence_similarity,
    strip_wiki_headings,
    validate_pair,
    validate_text_block,
)


def _make_ptbr_text(word_count: int, seed_word: str = "texto") -> str:
    """Gera um bloco legítimo em PT-BR com contagem controlada de palavras."""
    base = [
        seed_word,
        "brasileiro",
        "natural",
        "claro",
        "fluido",
        "cotidiano",
        "preciso",
        "informativo",
        "revisado",
        "coerente",
    ]
    words = [base[i % len(base)] for i in range(word_count)]
    sentences = [" ".join(words[i : i + 10]) + "." for i in range(0, len(words), 10)]
    return " ".join(sentences)


def test_clean_text_removes_html_urls_and_scraping_artifacts() -> None:
    raw = (
        "<p>Ol&aacute; mundo &amp; amigos!</p> Veja mais em https://exemplo.com.br/artigo "
        "ou www.site.org/pagina [1] [carece de fontes] duration: 12:34.\r\n\r\n\r\n"
        "Segunda   linha\tcom   espaços."
    )
    cleaned = clean_text(raw)
    assert "<p>" not in cleaned
    assert "https://" not in cleaned
    assert "www." not in cleaned
    assert "[1]" not in cleaned
    assert "carece de fontes" not in cleaned
    assert "duration:" not in cleaned
    assert "Olá mundo & amigos!" in cleaned
    assert "\n\nSegunda linha com espaços." in cleaned


def test_detect_non_ptbr_markers_identifies_ptpt_es_and_fr() -> None:
    ptpt = "O utilizador enviou o ficheiro pelo telemóvel e o projecto ficou óptimo."
    es = "Según el informe, también pueden mejorar después de la reunión."
    fr = "Aujourd'hui, cependant, nous avons beaucoup de travail pour la ville."

    ptpt_markers = detect_non_ptbr_markers(ptpt)
    es_markers = detect_non_ptbr_markers(es)
    fr_markers = detect_non_ptbr_markers(fr)

    assert "pt-pt:utilizador" in ptpt_markers
    assert "pt-pt:ficheiro" in ptpt_markers
    assert "pt-pt:telemóvel" in ptpt_markers
    assert "pt-pt:projecto" in ptpt_markers
    assert "pt-pt:óptimo" in ptpt_markers

    assert "es:según" in es_markers
    assert "es:también" in es_markers
    assert "es:pueden" in es_markers
    assert "es:después" in es_markers

    assert "fr:aujourd'hui" in fr_markers
    assert "fr:cependant" in fr_markers
    assert "fr:beaucoup" in fr_markers
    assert "fr:pour" in fr_markers


def test_detect_non_ptbr_markers_has_no_false_positives_on_legitimate_ptbr() -> None:
    legit_ptbr = (
        "No Brasil, a equipe de engenharia revisou o projeto do aplicativo no celular, "
        "corrigiu o arquivo de configuração na tela principal e manteve o contato direto "
        "com cada usuário. Atualmente, o registro de acessos e a ação de suporte funcionam "
        "de fato com ótimo desempenho no ônibus e no metrô."
    )
    assert detect_non_ptbr_markers(legit_ptbr) == []


def test_word_and_token_estimation() -> None:
    sample = "A equipe brasileira publicou 3 novos modelos em 2025."
    assert count_words(sample) == 9
    assert estimate_tokens(sample) == round(9 * 1.35)
    assert estimate_tokens("") == 0


def test_validate_text_block_bounds_and_language() -> None:
    ok, reasons = validate_text_block(_make_ptbr_text(100))
    assert ok is True
    assert reasons == []

    short_ok, short_reasons = validate_text_block(_make_ptbr_text(20), min_words=80)
    assert short_ok is False
    assert any(reason.startswith("too_short:") for reason in short_reasons)

    long_ok, long_reasons = validate_text_block(_make_ptbr_text(500), max_words=450)
    assert long_ok is False
    assert any(reason.startswith("too_long:") for reason in long_reasons)

    ptpt_text = _make_ptbr_text(90) + " O utilizador salvou o ficheiro."
    lang_ok, lang_reasons = validate_text_block(ptpt_text)
    assert lang_ok is False
    assert any(reason.startswith("non_ptbr_markers:") for reason in lang_reasons)


def test_validate_pair_checks_identity_ratio_and_tokens() -> None:
    ai_text = _make_ptbr_text(110, seed_word="sistema")
    human_text = _make_ptbr_text(115, seed_word="equipe")

    ok, reasons = validate_pair(ai_text, human_text)
    assert ok is True
    assert reasons == []

    same_ok, same_reasons = validate_pair(ai_text, ai_text)
    assert same_ok is False
    assert "identical_input_output" in same_reasons

    ratio_ok, ratio_reasons = validate_pair(
        _make_ptbr_text(85, seed_word="sistema"),
        _make_ptbr_text(250, seed_word="equipe"),
    )
    assert ratio_ok is False
    assert any(r.startswith("length_ratio_out_of_range:") for r in ratio_reasons)

    tok_ok, tok_reasons = validate_pair(
        _make_ptbr_text(120, seed_word="sistema"),
        _make_ptbr_text(120, seed_word="equipe"),
        max_total_tokens=200,
    )
    assert tok_ok is False
    assert any(r.startswith("exceeds_max_total_tokens:") for r in tok_reasons)


def test_content_hash_is_normalized_and_deterministic() -> None:
    first = "Olá   Mundo\n  em PT-BR!"
    second = "  olá mundo em pt-br! "
    assert content_hash(first) == content_hash(second)
    assert len(content_hash(first)) == 64


def test_has_spurious_heading_and_strip_wiki_headings() -> None:
    assert has_spurious_heading("Biografia\n\nTexto biográfico completo.") is True
    assert has_spurious_heading("**Biografia**\n\nTexto biográfico completo.") is True
    assert has_spurious_heading("Referências\n\nConteúdo final.") is True
    assert has_spurious_heading("== História ==\n\nParágrafo inicial.") is True
    assert has_spurious_heading("Resumo\n\nTexto normal em português.") is True
    assert has_spurious_heading("Este parágrafo comum não possui nenhum cabeçalho solto.") is False
    assert (
        has_spurious_heading("- **Fase clara:** ocorre nos tilacoides com absorção de luz.")
        is False
    )

    raw_wiki = (
        "Introdução\n\nPrimeiro parágrafo.\n\n**Biografia**\n\nSegundo parágrafo.\n\nVer também"
    )
    stripped = strip_wiki_headings(raw_wiki)
    assert "Introdução" not in stripped
    assert "Biografia" not in stripped
    assert "Ver também" not in stripped
    assert "Primeiro parágrafo." in stripped
    assert "Segundo parágrafo." in stripped


def test_has_broken_punctuation() -> None:
    assert has_broken_punctuation("Texto com espaço antes do ponto .") is True
    assert has_broken_punctuation("Texto com espaço antes da vírgula , aqui.") is True
    assert has_broken_punctuation("Texto correto, com 1,75 e 1.200 itens.") is False


def test_extract_numbers_and_acronyms() -> None:
    sample = (
        "O SUS e o IBGE divulgaram em 29/05/2025 que 42% dos servidores HTTP e TCP "
        "da ONU operam com PIB estável. OS e DE não entram como siglas."
    )
    assert extract_numbers(sample) == {"29/05/2025", "42%"}
    assert extract_acronyms(sample) == {"SUS", "IBGE", "HTTP", "TCP", "ONU", "PIB"}


def test_validate_text_block_v2_short_threshold_headings_and_punctuation() -> None:
    ok_short, reasons_short = validate_text_block(_make_ptbr_text(45))
    assert ok_short is True
    assert reasons_short == []

    heading_text = "Resumo\n\n" + _make_ptbr_text(50)
    ok_heading, reasons_heading = validate_text_block(heading_text)
    assert ok_heading is False
    assert "spurious_heading" in reasons_heading

    broken_text = _make_ptbr_text(50)[:-1] + " ."
    ok_broken, reasons_broken = validate_text_block(broken_text)
    assert ok_broken is False
    assert "broken_punctuation" in reasons_broken


def test_validate_pair_factual_consistency_numbers_and_acronyms() -> None:
    ai_base = _make_ptbr_text(55, seed_word="sistema") + " Em 2024 o SUS atendeu 80% das metas."
    human_ok = _make_ptbr_text(55, seed_word="equipe") + " No ano de 2024 o SUS bateu 80%."

    ok, reasons = validate_pair(ai_base, human_ok)
    assert ok is True
    assert reasons == []

    human_bad_num = (
        _make_ptbr_text(55, seed_word="equipe") + " Em 2024 e 2030 o SUS atingiu 80% e 99%."
    )
    ok_num, reasons_num = validate_pair(ai_base, human_bad_num)
    assert ok_num is False
    assert any(r.startswith("human_output:hallucinated_numbers:") for r in reasons_num)

    human_bad_acr = (
        _make_ptbr_text(55, seed_word="equipe") + " Em 2024 o SUS e a ONU cumpriram 80%."
    )
    ok_acr, reasons_acr = validate_pair(ai_base, human_bad_acr)
    assert ok_acr is False
    assert any(r.startswith("human_output:hallucinated_acronyms:") for r in reasons_acr)

    ok_disabled, _ = validate_pair(ai_base, human_bad_acr, check_factual_consistency=False)
    assert ok_disabled is True


def test_sequence_similarity() -> None:
    assert sequence_similarity("O sistema funciona bem!", "o sistema funciona bem.") == 1.0
    assert sequence_similarity("sol lua estrela mar", "carro moto trem avião") == 0.0
    assert sequence_similarity("", "texto qualquer") == 0.0
    assert sequence_similarity("", "") == 0.0

    partial = sequence_similarity(
        "O Brasil investiu em energia solar no nordeste.",
        "No nordeste, o Brasil ampliou a energia solar.",
    )
    assert 0.3 < partial < 0.9


def test_has_markdown_bullets() -> None:
    assert has_markdown_bullets("- **Fase clara:** ocorre nos tilacoides.") is True
    assert has_markdown_bullets("* Primeiro ponto importante.") is True
    assert has_markdown_bullets("• Item listado com marcador.") is True
    assert has_markdown_bullets("1. Primeiro argumento da resposta.") is True
    assert (
        has_markdown_bullets(
            "A fotossíntese ocorre em duas etapas principais e converte energia solar em glicose."
        )
        is False
    )


def test_has_enem_intervention_cliche() -> None:
    assert (
        has_enem_intervention_cliche(
            "Portanto, medidas são necessárias para resolver o impasse na educação."
        )
        is True
    )
    assert (
        has_enem_intervention_cliche(
            "Cabe ao Ministério da Educação promover campanhas nas escolas públicas."
        )
        is True
    )
    assert (
        has_enem_intervention_cliche(
            "Em suma, urge que a sociedade adote novas práticas sustentáveis."
        )
        is True
    )
    assert (
        has_enem_intervention_cliche(
            "Na proposta de intervenção, o detalhamento da ação garante clareza."
        )
        is True
    )
    assert (
        has_enem_intervention_cliche(
            "O estudo mostrou queda de 15% nos custos operacionais durante o ano."
        )
        is False
    )


def test_validate_pair_similarity_bounds() -> None:
    ai_text = _make_ptbr_text(60, seed_word="sistema")
    near_copy = _make_ptbr_text(59, seed_word="sistema") + " extra."
    completely_different = (
        " ".join(["montanha", "floresta", "oceano", "vento", "chuva", "areia"] * 10) + "."
    )

    ok_too_similar, reasons_similar = validate_pair(ai_text, near_copy, max_similarity=0.75)
    assert ok_too_similar is False
    assert "too_similar_copy_paste" in reasons_similar

    ok_too_diff, reasons_diff = validate_pair(ai_text, completely_different, min_similarity=0.25)
    assert ok_too_diff is False
    assert "off_topic_too_different" in reasons_diff

    ok_default, reasons_default = validate_pair(ai_text, completely_different)
    assert ok_default is True
    assert reasons_default == []


def test_has_spurious_heading_generalized_short_lines() -> None:
    assert has_spurious_heading("Impacto da tecnologia\n\nO setor cresceu em 2025.") is True
    assert has_spurious_heading("Pontos principais:\nA equipe entregou tudo no prazo.") is True
    assert has_spurious_heading("Texto curto sem ponto final") is False
    assert has_spurious_heading("Uma frase curta completa.\n\nOutro parágrafo normal.") is False
    assert has_spurious_heading("O que mudou?\n\nO desempenho dobrou no trimestre.") is False
    assert (
        has_spurious_heading(
            "Esta linha inicial possui mais de sete palavras sem ponto\nSegundo parágrafo."
        )
        is False
    )


def test_max_sentence_words_and_run_on_sentence() -> None:
    assert max_sentence_words("") == 0
    assert (
        max_sentence_words("Curta aqui. Esta segunda frase tem 1.200 itens e oito palavras!") == 10
    )
    assert max_sentence_words("Linha um com quatro palavras\nLinha dois com duas") == 5

    run_on = " ".join(["palavra"] * 65) + "."
    ok, reasons = validate_text_block(run_on, min_words=40, max_words=450, max_sent_words=60)
    assert ok is False
    assert "run_on_sentence" in reasons


def test_count_em_dashes() -> None:
    assert count_em_dashes("Texto simples em PT-BR sem travessão.") == 0
    assert count_em_dashes("Um ponto — importante — para revisar.") == 2
    assert count_em_dashes("Outro exemplo -- com dois hifens.") == 1


def test_has_negation_mismatch() -> None:
    assert (
        has_negation_mismatch(
            "O ataque explora entradas não sanitizadas no formulário.",
            "O ataque explora entradas sanitizadas no formulário.",
        )
        is True
    )
    assert (
        has_negation_mismatch(
            "O ataque explora entradas não sanitizadas no formulário.",
            "O ataque explora entradas sem sanitização no formulário.",
        )
        is False
    )
    assert (
        has_negation_mismatch(
            "O ataque explora entradas não sanitizadas no formulário.",
            "O ataque explora entradas que não foram sanitizadas no formulário.",
        )
        is False
    )
    assert (
        has_negation_mismatch(
            "O servidor armazenava dados sem criptografia.",
            "O servidor armazenava dados com criptografia.",
        )
        is True
    )
    assert (
        has_negation_mismatch(
            "O servidor armazenava dados sem criptografia.",
            "O servidor nunca aplicava criptografia nos dados.",
        )
        is False
    )


def test_normalize_number_token_and_extract_numbers_normalized() -> None:
    assert normalize_number_token("1.500") == "1500"
    assert normalize_number_token("1.200.000") == "1200000"
    assert normalize_number_token("1.500,25") == "1500,25"
    assert normalize_number_token("10 %") == "10%"
    assert normalize_number_token("1,75") == "1,75"
    assert normalize_number_token("1.3") == "1.3"
    assert normalize_number_token("29/05/1919") == "29/05/1919"

    text = "Em 29/05/1919 foram 1.500 casos, taxa de 10 %, total 1.200.000 e versão 1.3."
    assert extract_numbers(text, normalize=True) == {
        "29/05/1919",
        "1500",
        "10%",
        "1200000",
        "1.3",
    }

    ai_input = (
        "No relatório de 2025, 1.500 empresas participaram da pesquisa e "
        "alcançaram redução de 10 % nos custos operacionais ao longo do ano."
    )
    human_output = (
        "O relatório de 2025 reuniu 1500 empresas brasileiras e apontou queda "
        "de 10% nos custos operacionais durante todo o período avaliado."
    )
    ok, reasons = validate_pair(ai_input, human_output, min_words=10)
    assert ok is True, reasons
