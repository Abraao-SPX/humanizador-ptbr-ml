"""Pipeline de pré-processamento, pós-processamento, ranqueamento e retry para inferência v4."""

import re
from collections.abc import Callable
from typing import Any

from humanizador.evaluate import evaluate_single_output
from humanizador.filters import count_em_dashes, count_words, has_markdown_bullets

_BULLET_LINE_RE = re.compile(r"^\s*(?:[-*•]\s+|\d{1,2}[.)]\s+)(.+)$")
_BOLD_MARKUP_RE = re.compile(r"\*\*([^*]+)\*\*")
_EM_DASH_SPACED_RE = re.compile(r"\s*(?:—| -- )\s*")


def _ensure_sentence_end(segment: str) -> str:
    """Garante pontuação final limpa em um segmento convertido de lista."""
    cleaned = segment.strip()
    if not cleaned:
        return ""
    if cleaned[-1] in ";,:":
        cleaned = cleaned[:-1].rstrip() + "."
    elif cleaned[-1] not in ".!?":
        cleaned = cleaned + "."
    return cleaned


def preprocess_ai_input(text: str) -> str:
    """Converte blocos com listas markdown em frases corridas limpas preservando fatos."""
    stripped = text.strip()
    if not stripped:
        return ""

    if not has_markdown_bullets(stripped):
        return stripped

    lines = stripped.splitlines()
    blocks: list[list[str]] = []
    current_block: list[str] = []

    for line in lines:
        if not line.strip():
            if current_block:
                blocks.append(current_block)
                current_block = []
        else:
            current_block.append(line.strip())
    if current_block:
        blocks.append(current_block)

    converted_paragraphs: list[str] = []
    for block in blocks:
        has_bullet_in_block = any(_BULLET_LINE_RE.match(line) for line in block)
        if not has_bullet_in_block:
            paragraph = " ".join(_BOLD_MARKUP_RE.sub(r"\1", line) for line in block)
            converted_paragraphs.append(re.sub(r"[ \t]+", " ", paragraph).strip())
            continue

        sentences: list[str] = []
        for idx, line in enumerate(block):
            bullet_match = _BULLET_LINE_RE.match(line)
            if bullet_match:
                item_text = _BOLD_MARKUP_RE.sub(r"\1", bullet_match.group(1)).strip()
                item_text = item_text.replace("**", "").strip()
                if item_text:
                    sentences.append(_ensure_sentence_end(item_text))
            else:
                prose_line = _BOLD_MARKUP_RE.sub(r"\1", line).replace("**", "").strip()
                next_is_bullet = idx + 1 < len(block) and bool(
                    _BULLET_LINE_RE.match(block[idx + 1])
                )
                if next_is_bullet and prose_line.endswith(":"):
                    prose_line = prose_line[:-1].rstrip() + "."
                if prose_line:
                    sentences.append(prose_line)

        merged = " ".join(sentences)
        converted_paragraphs.append(re.sub(r"[ \t]+", " ", merged).strip())

    return "\n\n".join(p for p in converted_paragraphs if p)


def postprocess_output(text: str) -> str:
    """Aplica limpeza determinística na saída do modelo sem alterar fatos."""
    cleaned = text.strip()
    if not cleaned:
        return ""

    lines = cleaned.splitlines()
    if len(lines) >= 2:
        first_line = lines[0].strip()
        rest = "\n".join(lines[1:]).strip()
        if (
            first_line
            and rest
            and not _BULLET_LINE_RE.match(first_line)
            and first_line[-1] not in ".!?"
            and 1 <= count_words(re.sub(r"^[#=*_\s]+|[#=*_\s:]+$", "", first_line)) <= 7
        ):
            cleaned = rest

    if count_em_dashes(cleaned) > 1:
        cleaned = _EM_DASH_SPACED_RE.sub(", ", cleaned)
        cleaned = re.sub(r",\s*,", ",", cleaned)
        cleaned = re.sub(r"([.!?])\s*,\s*", r"\1 ", cleaned)

    cleaned = cleaned.strip()
    if cleaned.count('"') % 2 == 1 and cleaned.endswith('"'):
        cleaned = cleaned[:-1].rstrip()

    if cleaned.endswith(":"):
        cleaned = cleaned[:-1].rstrip() + "."

    normalized_lines = [re.sub(r"[ \t]+", " ", line).strip() for line in cleaned.splitlines()]
    cleaned = "\n".join(normalized_lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def score_candidate(metrics: dict[str, Any]) -> float:
    """Calcula pontuação numérica de qualidade para ranquear candidatos de reescrita."""
    score = 100.0 if metrics.get("passed") else 0.0
    score -= len(metrics.get("issues", [])) * 15.0

    if metrics.get("has_spurious_heading"):
        score -= 25.0
    if metrics.get("has_negation_mismatch"):
        score -= 35.0

    ai_cliches = int(metrics.get("ai_cliche_count", 0))
    score -= ai_cliches * 12.0

    em_dashes = int(metrics.get("em_dash_count", 0))
    if em_dashes > 1:
        score -= (em_dashes - 1) * 8.0

    similarity = float(metrics.get("sequence_similarity", 0.0))
    if similarity > 0.65:
        score -= (similarity - 0.65) * 60.0
    elif 0.25 <= similarity <= 0.65:
        score += 10.0

    burstiness = float(metrics.get("sentence_length_std", 0.0))
    score += min(burstiness, 12.0)

    return round(score, 3)


def humanize_with_retry(
    text: str,
    generator_fn: Callable[[str, float], str],
    max_attempts: int = 3,
    temperatures: tuple[float, ...] = (0.75, 0.85, 0.92),
    max_similarity: float = 0.65,
) -> dict[str, Any]:
    """Executa humanização com pré-processamento, pós-processamento e retry guiado por métricas."""
    if max_attempts < 1:
        raise ValueError("max_attempts deve ser >= 1.")

    prepared_text = preprocess_ai_input(text)
    temp_schedule = temperatures if temperatures else (0.75,)

    best_output = ""
    best_metrics: dict[str, Any] = {}
    best_score = float("-inf")

    for attempt in range(1, max_attempts + 1):
        temp = temp_schedule[min(attempt - 1, len(temp_schedule) - 1)]
        raw_output = generator_fn(prepared_text, temp)
        cleaned_output = postprocess_output(raw_output)
        metrics = evaluate_single_output(text, cleaned_output)
        score = score_candidate(metrics)

        if score > best_score:
            best_output = cleaned_output
            best_metrics = metrics
            best_score = score

        if (
            metrics["passed"]
            and metrics["sequence_similarity"] <= max_similarity
            and metrics["ai_cliche_count"] == 0
            and metrics["em_dash_count"] <= 1
        ):
            return {
                "output": cleaned_output,
                "metrics": metrics,
                "attempts": attempt,
                "score": score,
            }

    return {
        "output": best_output,
        "metrics": best_metrics,
        "attempts": max_attempts,
        "score": best_score,
    }
