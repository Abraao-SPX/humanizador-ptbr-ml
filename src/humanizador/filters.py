"""Limpeza textual, detecção de marcadores fora do PT-BR e validação de pares."""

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


def validate_text_block(
    text: str,
    min_words: int = 80,
    max_words: int = 450,
) -> tuple[bool, list[str]]:
    """Valida um bloco textual individual quanto a tamanho e aderência ao PT-BR."""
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

    return len(reasons) == 0, reasons


def validate_pair(
    ai_input: str,
    human_output: str,
    min_words: int = 80,
    max_words: int = 450,
    max_total_tokens: int = 1800,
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

    total_tokens = estimate_tokens(ai_input) + estimate_tokens(human_output)
    if total_tokens > max_total_tokens:
        reasons.append(f"exceeds_max_total_tokens:{total_tokens}>{max_total_tokens}")

    return len(reasons) == 0, reasons
