"""Limpeza textual, detecção de marcadores fora do PT-BR e validação de pares."""

import difflib
import hashlib
import html
import re

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_DURATION_RE = re.compile(
    r"\b(?:duration|dura[çc][ãa]o)\s*:\s*\d{1,2}:\d{2}(?::\d{2})?\b",
    re.IGNORECASE,
)
_SCRAPING_BRACKETS_RE = re.compile(
    r"\[\s*(?:\d+|nota\s*\d+|carece de fontes|editar(?:\s*\|\s*editar c[óo]digo-fonte)?|"
    r"verifique a fonte|esclarecer|quando\?|quem\?)\s*\]",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"\b\w+(?:[-']\w+)*\b", re.UNICODE)
_NUMBER_RE = re.compile(r"\d+(?:[.,:/]\d+)*%?")
_NUMBER_WITH_SPACED_PERCENT_RE = re.compile(r"\d+(?:[.,:/]\d+)*(?:\s*%)?")
_PTBR_THOUSAND_DOT_RE = re.compile(r"(?<=\d)\.(?=\d{3}(?:\.\d{3})*(?:$|[,%/:]))")
_ACRONYM_RE = re.compile(r"\b[A-Z]{2,6}\b")
_BROKEN_PUNCT_RE = re.compile(r"[ \t]+[.,](?!\d)")
_BOLD_LINE_RE = re.compile(r"^\*\*[^*]+\*\*$")
_WIKI_SECTION_RE = re.compile(r"^=+\s*.+?\s*=+$")
_MARKDOWN_HEADING_RE = re.compile(r"^#{1,6}\s+.+$")
_MARKDOWN_BULLET_RE = re.compile(r"^\s*(?:[-*•]\s+|\d{1,2}[.)]\s+)\S", re.MULTILINE)
_SENTENCE_BREAK_RE = re.compile(r"(?:[.!?]+(?:\s+|$)|\n+)")
_EM_DASH_RE = re.compile(r"—| -- ")
_INPUT_NEGATION_TRIGGERS: frozenset[str] = frozenset({"não", "nao", "sem"})
_OUTPUT_NEGATION_MARKERS: frozenset[str] = frozenset({"não", "nao", "sem", "nunca", "jamais"})
_NEGATION_AUX_STOPWORDS: frozenset[str] = frozenset(
    {
        "dever",
        "devem",
        "devia",
        "estao",
        "estar",
        "estava",
        "estão",
        "fazer",
        "ficar",
        "foram",
        "fosse",
        "fossem",
        "haver",
        "havia",
        "haviam",
        "podem",
        "poder",
        "podia",
        "sejam",
        "sendo",
        "serao",
        "seria",
        "serão",
        "tendo",
        "tenha",
        "tenham",
        "tinha",
        "tinham",
    }
)

_ENEM_INTERVENTION_CLICHES: tuple[str, ...] = (
    "proposta de intervenção",
    "cabe ao ministério",
    "portanto, medidas são necessárias",
    "em suma, urge que",
    "detalhamento da ação",
    "urge, portanto, que",
    "medidas são necessárias para mitigar",
    "medidas são necessárias para combater",
    "cabe ao governo federal, por meio",
    "a fim de mitigar essa problemática",
)
_ENEM_INTERVENTION_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(rf"\b{re.escape(phrase)}\b", re.IGNORECASE) for phrase in _ENEM_INTERVENTION_CLICHES
)

_SPURIOUS_HEADING_TITLES: frozenset[str] = frozenset(
    {
        "resumo",
        "biografia",
        "história",
        "historia",
        "estudo",
        "referências",
        "referencias",
        "ver também",
        "ver tambem",
        "ligações externas",
        "ligacoes externas",
        "notas",
        "introdução",
        "introducao",
        "conclusão",
        "conclusao",
        "bibliografia",
    }
)

_ACRONYM_STOPWORDS: frozenset[str] = frozenset(
    {
        "AO",
        "AOS",
        "AS",
        "COM",
        "DA",
        "DAS",
        "DE",
        "DO",
        "DOS",
        "ELA",
        "ELAS",
        "ELE",
        "ELES",
        "EM",
        "ESSA",
        "ESSE",
        "ESTA",
        "ESTE",
        "EU",
        "ISSO",
        "ISTO",
        "MAS",
        "MEU",
        "MINHA",
        "NA",
        "NAS",
        "NEM",
        "NO",
        "NOS",
        "OS",
        "OU",
        "PARA",
        "POR",
        "QUE",
        "SE",
        "SEM",
        "SEU",
        "SUA",
        "TU",
        "UM",
        "UMA",
        "UMAS",
        "UNS",
    }
)

_NON_PTBR_TERMS: dict[str, tuple[str, ...]] = {
    "pt-pt": (
        "connosco",
        "projecto",
        "facto",
        "blogue",
        "ónus",
        "autocarro",
        "telemóvel",
        "ecrã",
        "ficheiro",
        "utilizador",
        "registo",
        "equipa",
        "contacto",
        "secção",
        "acção",
        "óptimo",
        "actualmente",
    ),
    "es": (
        "también",
        "según",
        "después",
        "ciudad",
        "pero",
        "nosotros",
        "entonces",
        "había",
        "palabra",
        "pueden",
    ),
    "fr": (
        "aujourd'hui",
        "beaucoup",
        "cependant",
        "toujours",
        "pauvreté",
        "avec",
        "dans",
        "pour",
        "c'est",
        "très",
        "évidemment",
    ),
}

_NON_PTBR_PATTERNS: dict[str, list[tuple[str, re.Pattern[str]]]] = {
    lang: [(term, re.compile(rf"\b{re.escape(term)}\b", re.IGNORECASE)) for term in terms]
    for lang, terms in _NON_PTBR_TERMS.items()
}

MIN_LENGTH_RATIO = 0.45
MAX_LENGTH_RATIO = 2.2
PTBR_TOKENS_PER_WORD = 1.35


def clean_text(text: str) -> str:
    """Remove HTML residual, URLs, artefatos de scraping e normaliza espaços."""
    cleaned = html.unescape(text)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = _URL_RE.sub("", cleaned)
    cleaned = _DURATION_RE.sub("", cleaned)
    cleaned = _SCRAPING_BRACKETS_RE.sub("", cleaned)

    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in cleaned.split("\n")]
    normalized = "\n".join(lines)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def detect_non_ptbr_markers(text: str) -> list[str]:
    """Detecta marcadores confiáveis de PT-PT, espanhol e francês no texto.

    Retorna lista ordenada de marcadores encontrados no formato ``"<idioma>:<termo>"``.
    """
    found: list[str] = []
    for lang, patterns in _NON_PTBR_PATTERNS.items():
        for term, pattern in patterns:
            if pattern.search(text):
                found.append(f"{lang}:{term}")
    return sorted(found)


def count_words(text: str) -> int:
    """Conta palavras no texto usando expressão regular compatível com Unicode."""
    return len(_WORD_RE.findall(text))


def estimate_tokens(text: str) -> int:
    """Estima a quantidade de tokens em PT-BR com fator conservador (~1.35x palavras)."""
    words = count_words(text)
    if words == 0:
        return 0
    return int(round(words * PTBR_TOKENS_PER_WORD))


def content_hash(text: str) -> str:
    """Calcula SHA-256 do texto normalizado (minúsculas e espaços simples)."""
    normalized = re.sub(r"\s+", " ", text.strip().lower())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _is_spurious_heading_line(line: str) -> bool:
    """Verifica se uma linha isolada representa um cabeçalho espúrio ou enciclopédico."""
    stripped = line.strip()
    if not stripped:
        return False

    if _WIKI_SECTION_RE.match(stripped):
        return True

    is_bold_isolated = bool(_BOLD_LINE_RE.match(stripped))
    is_md_heading = bool(_MARKDOWN_HEADING_RE.match(stripped))

    plain = re.sub(r"^[#=*_\s]+|[#=*_\s]+$", "", stripped).strip()
    if not plain:
        return False

    if plain[-1] in ".!?;:":
        return False

    words = count_words(plain)
    if not 1 <= words <= 4:
        return False

    if plain.lower() in _SPURIOUS_HEADING_TITLES:
        return True

    return is_bold_isolated or is_md_heading


def has_spurious_heading(text: str) -> bool:
    """Detecta cabeçalhos espúrios de seção/Wikipédia ou linhas curtas isoladas de título."""
    lines = text.splitlines()
    if any(_is_spurious_heading_line(line) for line in lines):
        return True

    if len(lines) < 2:
        return False

    for idx, line in enumerate(lines[:-1]):
        stripped = line.strip()
        if not stripped or _MARKDOWN_BULLET_RE.match(stripped):
            continue
        if not any(next_line.strip() for next_line in lines[idx + 1 :]):
            continue
        if stripped[-1] in ".!?":
            continue
        plain = re.sub(r"^[#=*_\s]+|[#=*_\s:]+$", "", stripped).strip()
        if 1 <= count_words(plain) <= 7:
            return True

    return False


def max_sentence_words(text: str) -> int:
    """Retorna a contagem de palavras da maior frase do texto."""
    stripped = text.strip()
    if not stripped:
        return 0
    segments = _SENTENCE_BREAK_RE.split(stripped)
    return max((count_words(segment) for segment in segments), default=0)


def count_em_dashes(text: str) -> int:
    """Conta ocorrências de travessão (``—`` ou `` -- ``) no texto."""
    return len(_EM_DASH_RE.findall(text))


def has_negation_mismatch(ai_input: str, model_output: str) -> bool:
    """Detecta perda de negação técnica clara (``não/sem + palavra``) na saída."""
    in_tokens = _WORD_RE.findall(ai_input.lower())
    out_tokens = _WORD_RE.findall(model_output.lower())
    if not in_tokens or not out_tokens:
        return False

    occurrences: dict[str, list[bool]] = {}
    for idx, token in enumerate(in_tokens):
        if len(token) < 5 or not token.isalpha() or token in _NEGATION_AUX_STOPWORDS:
            continue
        is_negated = idx > 0 and in_tokens[idx - 1] in _INPUT_NEGATION_TRIGGERS
        occurrences.setdefault(token, []).append(is_negated)

    strictly_negated = {word for word, flags in occurrences.items() if flags and all(flags)}
    if not strictly_negated:
        return False

    for idx, token in enumerate(out_tokens):
        if token not in strictly_negated:
            continue
        window = out_tokens[max(0, idx - 3) : idx]
        has_neg = any(
            prev in _OUTPUT_NEGATION_MARKERS or (prev.startswith("in") and len(prev) >= 4)
            for prev in window
        )
        if not has_neg:
            return True

    return False


def strip_wiki_headings(text: str) -> str:
    """Remove linhas de cabeçalho enciclopédico soltas ao limpar textos da Wikipédia."""
    kept_lines = [line for line in text.splitlines() if not _is_spurious_heading_line(line)]
    cleaned = "\n".join(kept_lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def has_broken_punctuation(text: str) -> bool:
    """Detecta espaço antes de ponto ou vírgula típico de tradução automática quebrada."""
    return bool(_BROKEN_PUNCT_RE.search(text))


def sequence_similarity(text_a: str, text_b: str) -> float:
    """Calcula a similaridade de sequência de palavras entre dois textos (0.0 a 1.0)."""
    tokens_a = _WORD_RE.findall(text_a.lower())
    tokens_b = _WORD_RE.findall(text_b.lower())
    if not tokens_a or not tokens_b:
        return 0.0
    return difflib.SequenceMatcher(None, tokens_a, tokens_b).ratio()


def has_markdown_bullets(text: str) -> bool:
    """Detecta linhas com marcadores de lista markdown (``- ``, ``* ``, ``• ``, ``1. ``)."""
    return bool(_MARKDOWN_BULLET_RE.search(text))


def has_enem_intervention_cliche(text: str) -> bool:
    """Detecta expressões típicas de conclusão/proposta de intervenção do ENEM."""
    return any(pattern.search(text) for pattern in _ENEM_INTERVENTION_PATTERNS)


def normalize_number_token(token: str) -> str:
    """Normaliza separadores de milhar PT-BR (``1.500`` -> ``1500``) e espaço antes de ``%``."""
    compact = re.sub(r"\s+%", "%", token.strip())
    return _PTBR_THOUSAND_DOT_RE.sub("", compact)


def extract_numbers(text: str, *, normalize: bool = False) -> set[str]:
    """Extrai números, datas e percentuais do texto para checagem factual."""
    if not normalize:
        return set(_NUMBER_RE.findall(text))
    return {normalize_number_token(match) for match in _NUMBER_WITH_SPACED_PERCENT_RE.findall(text)}


def extract_acronyms(text: str) -> set[str]:
    """Extrai siglas de 2 a 6 letras maiúsculas ignorando artigos e pronomes comuns."""
    return {match for match in _ACRONYM_RE.findall(text) if match not in _ACRONYM_STOPWORDS}


def validate_text_block(
    text: str,
    min_words: int = 40,
    max_words: int = 450,
    max_sent_words: int = 60,
) -> tuple[bool, list[str]]:
    """Valida um bloco textual individual quanto a tamanho, estrutura e PT-BR."""
    reasons: list[str] = []
    stripped = text.strip()
    if not stripped:
        return False, ["empty_text"]

    words = count_words(stripped)
    if words < min_words:
        reasons.append(f"too_short:{words}<{min_words}")
    if words > max_words:
        reasons.append(f"too_long:{words}>{max_words}")

    markers = detect_non_ptbr_markers(stripped)
    if markers:
        reasons.append(f"non_ptbr_markers:{','.join(markers)}")

    if has_spurious_heading(stripped):
        reasons.append("spurious_heading")

    if has_broken_punctuation(stripped):
        reasons.append("broken_punctuation")

    if max_sentence_words(stripped) > max_sent_words:
        reasons.append("run_on_sentence")

    return len(reasons) == 0, reasons


def validate_pair(
    ai_input: str,
    human_output: str,
    min_words: int = 40,
    max_words: int = 450,
    max_total_tokens: int = 1800,
    check_factual_consistency: bool = True,
    min_similarity: float = 0.0,
    max_similarity: float = 1.0,
) -> tuple[bool, list[str]]:
    """Valida um par (ai_input, human_output) para treino de humanização em PT-BR."""
    reasons: list[str] = []

    ai_ok, ai_reasons = validate_text_block(
        ai_input,
        min_words=min_words,
        max_words=max_words,
    )
    if not ai_ok:
        reasons.extend(f"ai_input:{reason}" for reason in ai_reasons)

    human_ok, human_reasons = validate_text_block(
        human_output,
        min_words=min_words,
        max_words=max_words,
    )
    if not human_ok:
        reasons.extend(f"human_output:{reason}" for reason in human_reasons)

    if ai_input.strip() and human_output.strip():
        if content_hash(ai_input) == content_hash(human_output):
            reasons.append("identical_input_output")

        ai_words = count_words(ai_input)
        human_words = count_words(human_output)
        if ai_words > 0:
            ratio = human_words / ai_words
            if ratio < MIN_LENGTH_RATIO or ratio > MAX_LENGTH_RATIO:
                reasons.append(f"length_ratio_out_of_range:{ratio:.2f}")

        if check_factual_consistency:
            hallucinated_numbers = sorted(
                extract_numbers(human_output, normalize=True)
                - extract_numbers(ai_input, normalize=True)
            )
            if hallucinated_numbers:
                reasons.append(
                    f"human_output:hallucinated_numbers:{','.join(hallucinated_numbers)}"
                )

            hallucinated_acronyms = sorted(
                extract_acronyms(human_output) - extract_acronyms(ai_input)
            )
            if hallucinated_acronyms:
                reasons.append(
                    f"human_output:hallucinated_acronyms:{','.join(hallucinated_acronyms)}"
                )

        if min_similarity > 0.0 or max_similarity < 1.0:
            sim = sequence_similarity(ai_input, human_output)
            if min_similarity > 0.0 and sim < min_similarity:
                reasons.append("off_topic_too_different")
            if max_similarity < 1.0 and sim > max_similarity:
                reasons.append("too_similar_copy_paste")

    total_tokens = estimate_tokens(ai_input) + estimate_tokens(human_output)
    if total_tokens > max_total_tokens:
        reasons.append(f"exceeds_max_total_tokens:{total_tokens}>{max_total_tokens}")

    return len(reasons) == 0, reasons
