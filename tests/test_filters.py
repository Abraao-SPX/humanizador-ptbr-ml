"""Testes unitários para o módulo ``humanizador.filters``."""

from humanizador.filters import (
    clean_text,
    content_hash,
    count_words,
    detect_non_ptbr_markers,
    estimate_tokens,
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
    return " ".join(words) + "."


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
