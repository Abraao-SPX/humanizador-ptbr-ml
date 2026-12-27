"""Pipeline de pré-processamento, pós-processamento, ranqueamento e retry para inferência v4."""

import re
import time
from collections.abc import Callable
from typing import Any

from humanizador.evaluate import evaluate_single_output
from humanizador.filters import count_em_dashes, count_words, has_markdown_bullets

_BULLET_LINE_RE = re.compile(r"^\s*(?:[-*•]\s+|\d{1,2}[.)]\s+)(.+)$")
_BOLD_MARKUP_RE = re.compile(r"\*\*([^*]+)\*\*")
_EM_DASH_SPACED_RE = re.compile(r"\s*(?:—| -- )\s*")
_PARAGRAPH_SPLIT_RE = re.compile(r"\n\s*\n")
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+")
_CONTEXT_PREFIX_RE = re.compile(r"^\[Contexto anterior[^\]]*\]:\s*[^\n]*(?:\n+)?", re.IGNORECASE)
DEFAULT_MAX_CHUNK_WORDS = 550
DEFAULT_MIN_LENGTH_RATIO = 0.85


def _extract_last_sentence(text: str, max_words: int = 35) -> str:
    """Extrai a última frase não vazia de um bloco para continuidade entre chunks."""
    stripped = text.strip()
    if not stripped:
        return ""
    sentences = [s.strip() for s in _SENTENCE_BOUNDARY_RE.split(stripped) if s.strip()]
    if not sentences:
        return ""
    last = sentences[-1]
    words = last.split()
    if len(words) > max_words:
        return " ".join(words[-max_words:])
    return last


def _strip_echoed_context(output: str, prev_sentence: str) -> str:
    """Remove eco acidental do cabeçalho de contexto ou da frase anterior."""
    cleaned = _CONTEXT_PREFIX_RE.sub("", output.strip()).strip()
    if prev_sentence:
        norm_prev = prev_sentence.strip()
        if cleaned.startswith(norm_prev):
            cleaned = cleaned[len(norm_prev) :].lstrip()
    return cleaned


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

    length_ratio = float(metrics.get("length_ratio", 1.0))
    if length_ratio < DEFAULT_MIN_LENGTH_RATIO:
        score -= (DEFAULT_MIN_LENGTH_RATIO - length_ratio) * 80.0
    elif length_ratio > 1.25:
        score -= (length_ratio - 1.25) * 40.0
    elif 0.88 <= length_ratio <= 1.15:
        score += 8.0

    burstiness = float(metrics.get("sentence_length_std", 0.0))
    score += min(burstiness, 12.0)

    numbers_ratio = float(metrics.get("numbers_preserved_ratio", 1.0))
    if numbers_ratio < 1.0:
        score -= (1.0 - numbers_ratio) * 60.0

    return round(score, 3)


def split_text_into_chunks(
    text: str,
    max_words: int = DEFAULT_MAX_CHUNK_WORDS,
) -> list[str]:
    """Divide textos longos em blocos de até ``max_words`` palavras preservando parágrafos."""
    if max_words < 1:
        raise ValueError("max_words deve ser >= 1.")

    stripped = text.strip()
    if not stripped:
        return []

    if count_words(stripped) <= max_words:
        return [stripped]

    paragraphs = [p.strip() for p in _PARAGRAPH_SPLIT_RE.split(stripped) if p.strip()]
    units: list[str] = []

    for paragraph in paragraphs:
        if count_words(paragraph) <= max_words:
            units.append(paragraph)
            continue

        sentences = [s.strip() for s in _SENTENCE_BOUNDARY_RE.split(paragraph) if s.strip()]
        current_sentences: list[str] = []
        current_sentence_words = 0

        for sentence in sentences:
            sentence_words = count_words(sentence)
            if sentence_words > max_words:
                if current_sentences:
                    units.append(" ".join(current_sentences))
                    current_sentences = []
                    current_sentence_words = 0
                raw_words = sentence.split()
                for idx in range(0, len(raw_words), max_words):
                    units.append(" ".join(raw_words[idx : idx + max_words]))
                continue

            if current_sentences and current_sentence_words + sentence_words > max_words:
                units.append(" ".join(current_sentences))
                current_sentences = [sentence]
                current_sentence_words = sentence_words
            else:
                current_sentences.append(sentence)
                current_sentence_words += sentence_words

        if current_sentences:
            units.append(" ".join(current_sentences))

    chunks: list[str] = []
    current_chunk: list[str] = []
    current_words = 0

    for unit in units:
        unit_words = count_words(unit)
        if current_chunk and current_words + unit_words > max_words:
            chunks.append("\n\n".join(current_chunk))
            current_chunk = [unit]
            current_words = unit_words
        else:
            current_chunk.append(unit)
            current_words += unit_words

    if current_chunk:
        chunks.append("\n\n".join(current_chunk))

    return chunks


def _humanize_single_block(
    original_text: str,
    prepared_text: str,
    generator_fn: Callable[[str, float], str],
    max_attempts: int,
    temp_schedule: tuple[float, ...],
    max_similarity: float,
    min_length_ratio: float = DEFAULT_MIN_LENGTH_RATIO,
    context_to_strip: str = "",
) -> dict[str, Any]:
    """Executa retry guiado por métricas para um único bloco de texto."""
    best_output = ""
    best_metrics: dict[str, Any] = {}
    best_score = float("-inf")

    for attempt in range(1, max_attempts + 1):
        temp = temp_schedule[min(attempt - 1, len(temp_schedule) - 1)]
        raw_output = generator_fn(prepared_text, temp)
        cleaned_output = postprocess_output(raw_output)
        if context_to_strip:
            cleaned_output = _strip_echoed_context(cleaned_output, context_to_strip)
        metrics = evaluate_single_output(original_text, cleaned_output)
        score = score_candidate(metrics)

        if score > best_score:
            best_output = cleaned_output
            best_metrics = metrics
            best_score = score

        if (
            metrics["passed"]
            and metrics["numbers_preserved_ratio"] >= 1.0
            and metrics["sequence_similarity"] <= max_similarity
            and metrics["length_ratio"] >= min_length_ratio
            and metrics["ai_cliche_count"] == 0
            and metrics["em_dash_count"] <= 1
        ):
            return {
                "output": cleaned_output,
                "metrics": metrics,
                "attempts": attempt,
                "score": score,
                "chunks": 1,
            }

    return {
        "output": best_output,
        "metrics": best_metrics,
        "attempts": max_attempts,
        "score": best_score,
        "chunks": 1,
    }


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Calcula percentil linearmente interpolado (0..100) sobre lista já ordenada."""
    if not sorted_values:
        return 0.0
    pos = (len(sorted_values) - 1) * (pct / 100.0)
    low = int(pos)
    high = min(low + 1, len(sorted_values) - 1)
    frac = pos - low
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * frac


def compute_slo_metrics(results: list[dict[str, Any]]) -> dict[str, float | int]:
    """Agrega SLOs operacionais (latência p50/p95/p99, retry_rate e pass_rate)."""
    if not results:
        return {
            "total_requests": 0,
            "latency_p50_ms": 0.0,
            "latency_p95_ms": 0.0,
            "latency_p99_ms": 0.0,
            "retry_rate": 0.0,
            "pass_rate": 0.0,
            "avg_chunks": 0.0,
        }

    latencies = sorted(float(item.get("latency_ms", 0.0)) for item in results)
    total = len(results)
    retries = sum(
        1
        for item in results
        if bool(
            item.get("retry_triggered", int(item.get("attempts", 1)) > int(item.get("chunks", 1)))
        )
    )
    passed = sum(1 for item in results if bool(item.get("metrics", {}).get("passed", False)))
    avg_chunks = sum(int(item.get("chunks", 1)) for item in results) / total

    return {
        "total_requests": total,
        "latency_p50_ms": round(_percentile(latencies, 50.0), 2),
        "latency_p95_ms": round(_percentile(latencies, 95.0), 2),
        "latency_p99_ms": round(_percentile(latencies, 99.0), 2),
        "retry_rate": round(retries / total, 4),
        "pass_rate": round(passed / total, 4),
        "avg_chunks": round(avg_chunks, 2),
    }


def humanize_with_retry(
    text: str,
    generator_fn: Callable[[str, float], str],
    max_attempts: int = 3,
    temperatures: tuple[float, ...] = (0.75, 0.85, 0.92),
    max_similarity: float = 0.65,
    max_chunk_words: int | None = DEFAULT_MAX_CHUNK_WORDS,
    min_length_ratio: float = DEFAULT_MIN_LENGTH_RATIO,
    carry_context: bool = False,
) -> dict[str, Any]:
    """Executa humanização com pré-processamento, chunking automático, pós-processamento e retry."""
    if max_attempts < 1:
        raise ValueError("max_attempts deve ser >= 1.")
    if max_chunk_words is not None and max_chunk_words < 1:
        raise ValueError("max_chunk_words deve ser >= 1.")

    prepared_text = preprocess_ai_input(text)
    temp_schedule = temperatures if temperatures else (0.75,)
    started_at = time.perf_counter()

    if max_chunk_words is None or count_words(prepared_text) <= max_chunk_words:
        result = _humanize_single_block(
            original_text=text,
            prepared_text=prepared_text,
            generator_fn=generator_fn,
            max_attempts=max_attempts,
            temp_schedule=temp_schedule,
            max_similarity=max_similarity,
            min_length_ratio=min_length_ratio,
        )
        elapsed_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
        result["latency_ms"] = elapsed_ms
        result["retry_triggered"] = int(result["attempts"]) > 1
        return result

    chunks = split_text_into_chunks(prepared_text, max_words=max_chunk_words)
    chunk_outputs: list[str] = []
    total_attempts = 0

    for idx, chunk in enumerate(chunks):
        prev_sentence = ""
        prepared_block = chunk
        if carry_context and idx > 0 and chunk_outputs:
            prev_sentence = _extract_last_sentence(chunk_outputs[-1])
            if prev_sentence:
                prepared_block = (
                    "[Contexto anterior — apenas referência de continuidade, "
                    f"não repita nem reescreva]: {prev_sentence}\n\n{chunk}"
                )

        chunk_result = _humanize_single_block(
            original_text=chunk,
            prepared_text=prepared_block,
            generator_fn=generator_fn,
            max_attempts=max_attempts,
            temp_schedule=temp_schedule,
            max_similarity=max_similarity,
            min_length_ratio=min_length_ratio,
            context_to_strip=prev_sentence,
        )
        chunk_outputs.append(str(chunk_result["output"]))
        total_attempts += int(chunk_result["attempts"])

    combined_output = "\n\n".join(part for part in chunk_outputs if part).strip()
    final_metrics = evaluate_single_output(text, combined_output)
    final_score = score_candidate(final_metrics)

    elapsed_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
    return {
        "output": combined_output,
        "metrics": final_metrics,
        "attempts": total_attempts,
        "score": final_score,
        "chunks": len(chunks),
        "latency_ms": elapsed_ms,
        "retry_triggered": total_attempts > len(chunks),
    }
