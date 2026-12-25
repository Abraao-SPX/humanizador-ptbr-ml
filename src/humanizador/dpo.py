"""Construção de hard negatives factuais, estilométricos e on-policy para treino DPO (v5)."""

import re

from humanizador.evaluate import evaluate_single_output
from humanizador.pipeline import score_candidate

_NUMBER_TOKEN_RE = re.compile(r"(?<!\w)(\d+(?:[.,]\d+)?)(%?)(?!\w)")
_NEGATION_REMOVE_RE = re.compile(r"\b(?:não|nao|nunca|jamais)\s+", re.IGNORECASE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

DPO_FAILURE_MODES: tuple[str, ...] = (
    "spurious_heading",
    "literal_copy",
    "ai_cliche_em_dash",
    "number_corruption",
    "negation_inversion",
    "over_summarization",
)

_SPURIOUS_HEADINGS: tuple[str, ...] = (
    "Resumo do Tema",
    "Análise Geral",
    "Considerações Iniciais",
    "Visão Geral",
    "Introdução",
    "Contexto Atual",
    "Principais Pontos",
    "Síntese do Assunto",
    "Panorama Geral",
    "Aspectos Fundamentais",
    "Pontos Relevantes",
    "Contextualização",
    "## Desenvolvimento",
    "### Análise Técnica",
    "**Resumo Executivo**",
    "Conclusão Geral",
)

_CLICHE_EM_DASH_PREFIXES: tuple[str, ...] = (
    "Nesse contexto — vale ressaltar — ",
    "Cabe destacar — no cenário atual — que ",
    "Diante do exposto — de forma robusta — ",
    "Em síntese — com grande dinamismo — ",
    "Vale ressaltar — por conseguinte — que ",
    "No cenário atual — em contrapartida — ",
    "Torna-se evidente — com sinergia — que ",
    "Além disso, é importante elucidar — de maneira robusta — que ",
    "Nesse panorama — para potencializar resultados — ",
    "Em suma — como preconizado — ",
    "Por conseguinte — ao alavancar esse processo — ",
    "Neste contexto — vale destacar — ",
)


def corrupt_first_number(text: str) -> str | None:
    """Altera sutilmente o primeiro número do texto para criar um hard negative factual."""
    match = _NUMBER_TOKEN_RE.search(text)
    if not match:
        return None

    raw_num, suffix = match.group(1), match.group(2)
    sep = "," if "," in raw_num else ("." if "." in raw_num else "")

    if sep:
        left, right = raw_num.split(sep, 1)
        new_left = str(int(left) + 1) if left.isdigit() else left
        replacement = f"{new_left}{sep}{right}{suffix}"
    else:
        val = int(raw_num)
        delta = -1 if val >= 2000 else (5 if suffix == "%" else 2)
        new_val = max(0, val + delta)
        if new_val == val:
            new_val = val + 1
        replacement = f"{new_val}{suffix}"

    corrupted = text[: match.start()] + replacement + text[match.end() :]
    return corrupted if corrupted != text else None


def invert_first_negation(text: str) -> str | None:
    """Remove a primeira negação explícita do texto para criar hard negative de polaridade."""
    match = _NEGATION_REMOVE_RE.search(text)
    if not match:
        return None
    corrupted = text[: match.start()] + text[match.end() :]
    corrupted = re.sub(r"[ \t]{2,}", " ", corrupted).strip()
    return corrupted if corrupted != text else None


def truncate_as_oversummary(text: str) -> str | None:
    """Corta aproximadamente metade do texto para penalizar resumo excessivo no DPO."""
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text.strip()) if s.strip()]
    if len(sentences) >= 2:
        keep = max(1, len(sentences) // 2)
        shortened = " ".join(sentences[:keep]).strip()
        if shortened and shortened != text.strip():
            return shortened

    words = text.strip().split()
    if len(words) >= 12:
        shortened = " ".join(words[: len(words) // 2]).rstrip(",;:") + "."
        if shortened != text.strip():
            return shortened
    return None


def build_dpo_rejected(
    ai_input: str,
    human_output: str,
    mode_index: int = 0,
) -> tuple[str, str]:
    """Gera uma resposta ``rejected`` para DPO e retorna ``(rejected_text, mode_used)``.

    Alterna entre 6 modos reais de erro (título inventado, cópia literal, clichê+travessão,
    corrupção numérica, inversão de negação e resumo excessivo), com fallback determinístico
    quando o texto não possui número ou negação para corromper.
    """
    clean_input = ai_input.strip()
    clean_output = human_output.strip()
    mode = DPO_FAILURE_MODES[mode_index % len(DPO_FAILURE_MODES)]

    variant_idx = mode_index // len(DPO_FAILURE_MODES)
    cliche_prefix = _CLICHE_EM_DASH_PREFIXES[variant_idx % len(_CLICHE_EM_DASH_PREFIXES)]

    if mode == "spurious_heading":
        heading = _SPURIOUS_HEADINGS[variant_idx % len(_SPURIOUS_HEADINGS)]
        return f"{heading}\n\n{clean_output}", mode

    if mode == "literal_copy":
        if clean_input and clean_input != clean_output:
            return clean_input, mode
        return f"{cliche_prefix}{clean_output}", "ai_cliche_em_dash"

    if mode == "ai_cliche_em_dash":
        return f"{cliche_prefix}{clean_output}", mode

    if mode == "number_corruption":
        corrupted = corrupt_first_number(clean_output)
        if corrupted:
            return corrupted, mode

    if mode == "negation_inversion":
        inverted = invert_first_negation(clean_output)
        if inverted:
            return inverted, mode

    if mode == "over_summarization":
        shortened = truncate_as_oversummary(clean_output)
        if shortened:
            return shortened, mode

    # Fallback determinístico se o texto não tinha número/negação para o modo sorteado
    shortened = truncate_as_oversummary(clean_output)
    if shortened:
        return shortened, "over_summarization"
    return f"{cliche_prefix}{clean_output}", "ai_cliche_em_dash"


def select_on_policy_dpo_pair(
    ai_input: str,
    candidates: list[str],
    min_score_gap: float = 15.0,
) -> tuple[str, str, float] | None:
    """Seleciona um par DPO on-policy ``(chosen, rejected, score_gap)`` a partir de saídas reais.

    Avalia as saídas brutas do modelo pós-SFT (sem mascarar títulos/travessões com
    pós-processamento), exige pelo menos 2 candidatas distintas, que a melhor seja
    aprovada (``passed=True``) e que a diferença de pontuação seja ``>= min_score_gap``.
    """
    unique_candidates: list[str] = []
    seen: set[str] = set()
    for raw in candidates:
        cleaned = raw.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            unique_candidates.append(cleaned)

    if len(unique_candidates) < 2:
        return None

    scored: list[tuple[float, bool, str]] = []
    for cand in unique_candidates:
        metrics = evaluate_single_output(ai_input, cand)
        scored.append((score_candidate(metrics), bool(metrics["passed"]), cand))

    scored.sort(key=lambda item: item[0], reverse=True)
    best_score, best_passed, best_text = scored[0]
    worst_score, _worst_passed, worst_text = scored[-1]
    gap = round(best_score - worst_score, 3)

    if not best_passed or best_text == worst_text or gap < min_score_gap:
        return None

    return best_text, worst_text, gap
