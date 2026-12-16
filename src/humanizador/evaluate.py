"""Avaliação automática de qualidade, loops e preservação factual das saídas."""

import re
from collections import Counter
from typing import Any

import requests

from humanizador.filters import (
    MAX_LENGTH_RATIO,
    MIN_LENGTH_RATIO,
    count_words,
    detect_non_ptbr_markers,
    extract_acronyms,
    extract_numbers,
    has_spurious_heading,
)
from humanizador.prompts import build_inference_messages

_TOKEN_RE = re.compile(r"\b\w+\b", re.UNICODE)
_THINK_TAG_RE = re.compile(r"</?think>", re.IGNORECASE)
_AI_CLICHES: tuple[str, ...] = (
    "nesse contexto",
    "neste contexto",
    "cabe destacar",
    "vale ressaltar",
    "em síntese",
    "diante do exposto",
    "em suma",
    "além disso, é importante",
    "por conseguinte",
    "torna-se evidente",
)
_AI_CLICHE_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(rf"\b{re.escape(cliche)}\b", re.IGNORECASE) for cliche in _AI_CLICHES
)
MIN_NUMBERS_PRESERVED_RATIO = 0.8


def has_think_leak(text: str) -> bool:
    """Detecta vazamento de blocos de raciocínio ``<think>`` ou ``</think>``."""
    return bool(_THINK_TAG_RE.search(text))


def detect_repetition_loop(
    text: str,
    ngram_size: int = 5,
    max_repeats: int = 3,
) -> bool:
    """Detecta loops de repetição de n-gramas típicos de GGUF ou template quebrado."""
    if ngram_size <= 0 or max_repeats <= 1:
        raise ValueError("ngram_size deve ser >= 1 e max_repeats >= 2.")

    tokens = [token.lower() for token in _TOKEN_RE.findall(text)]
    if len(tokens) < ngram_size:
        return False

    ngrams = (tuple(tokens[idx : idx + ngram_size]) for idx in range(len(tokens) - ngram_size + 1))
    counts = Counter(ngrams)
    return any(count >= max_repeats for count in counts.values())


def find_hallucinated_numbers(ai_input: str, model_output: str) -> set[str]:
    """Retorna números presentes em ``model_output`` que não existem em ``ai_input``."""
    return extract_numbers(model_output) - extract_numbers(ai_input)


def find_hallucinated_acronyms(ai_input: str, model_output: str) -> set[str]:
    """Retorna siglas presentes em ``model_output`` que não existem em ``ai_input``."""
    return extract_acronyms(model_output) - extract_acronyms(ai_input)


def count_ai_cliches(text: str) -> int:
    """Conta ocorrências case-insensitive de clichês discursivos típicos de IA."""
    return sum(len(pattern.findall(text)) for pattern in _AI_CLICHE_PATTERNS)


def evaluate_single_output(ai_input: str, model_output: str) -> dict[str, Any]:
    """Avalia uma única reescrita quanto a idioma, loops, proporção, alucinação e clichês."""
    issues: list[str] = []
    cleaned_input = ai_input.strip()
    cleaned_output = model_output.strip()

    non_ptbr_markers = detect_non_ptbr_markers(cleaned_output)
    has_repetition_loop = detect_repetition_loop(cleaned_output)
    think_leak = has_think_leak(cleaned_output)
    hallucinated_numbers = sorted(find_hallucinated_numbers(cleaned_input, cleaned_output))
    hallucinated_acronyms = sorted(find_hallucinated_acronyms(cleaned_input, cleaned_output))
    spurious_heading = has_spurious_heading(cleaned_output)
    ai_cliche_count = count_ai_cliches(cleaned_output)

    input_words = count_words(cleaned_input)
    output_words = count_words(cleaned_output)
    length_ratio = round(output_words / input_words, 3) if input_words > 0 else 0.0

    input_numbers = extract_numbers(cleaned_input)
    output_numbers = extract_numbers(cleaned_output)
    if not input_numbers:
        numbers_preserved_ratio = 1.0
    else:
        preserved = len(input_numbers & output_numbers)
        numbers_preserved_ratio = round(preserved / len(input_numbers), 3)

    if not cleaned_output:
        issues.append("empty_output")
    if non_ptbr_markers:
        issues.append(f"non_ptbr_markers:{','.join(non_ptbr_markers)}")
    if has_repetition_loop:
        issues.append("repetition_loop")
    if think_leak:
        issues.append("vazamento_think_tag")
    if hallucinated_numbers:
        issues.append("numeros_inventados")
    if hallucinated_acronyms:
        issues.append("siglas_inventadas")
    if spurious_heading:
        issues.append("cabecalho_espurio")
    if input_words > 0 and (length_ratio < MIN_LENGTH_RATIO or length_ratio > MAX_LENGTH_RATIO):
        issues.append(f"length_ratio_out_of_range:{length_ratio:.3f}")
    if input_numbers and numbers_preserved_ratio < MIN_NUMBERS_PRESERVED_RATIO:
        issues.append(f"low_numbers_preservation:{numbers_preserved_ratio:.3f}")

    return {
        "passed": len(issues) == 0,
        "non_ptbr_markers": non_ptbr_markers,
        "has_repetition_loop": has_repetition_loop,
        "has_think_leak": think_leak,
        "hallucinated_numbers": hallucinated_numbers,
        "hallucinated_acronyms": hallucinated_acronyms,
        "has_spurious_heading": spurious_heading,
        "ai_cliche_count": ai_cliche_count,
        "length_ratio": length_ratio,
        "numbers_preserved_ratio": numbers_preserved_ratio,
        "issues": issues,
    }


def evaluate_batch(items: list[dict[str, str]]) -> dict[str, Any]:
    """Calcula métricas agregadas de avaliação para um lote de pares."""
    if not items:
        return {
            "total": 0,
            "passed": 0,
            "pass_rate": 0.0,
            "avg_length_ratio": 0.0,
            "repetition_loop_rate": 0.0,
            "think_leak_rate": 0.0,
            "language_violation_rate": 0.0,
            "avg_numbers_preserved_ratio": 0.0,
            "hallucinated_numbers_rate": 0.0,
            "hallucinated_acronyms_rate": 0.0,
            "spurious_heading_rate": 0.0,
            "avg_ai_cliche_count": 0.0,
            "details": [],
        }

    details: list[dict[str, Any]] = []
    for index, item in enumerate(items):
        result = evaluate_single_output(
            ai_input=item.get("ai_input", ""),
            model_output=item.get("model_output", ""),
        )
        result["index"] = index
        details.append(result)

    total = len(details)
    passed_count = sum(1 for item in details if item["passed"])
    loop_count = sum(1 for item in details if item["has_repetition_loop"])
    think_leak_count = sum(1 for item in details if item["has_think_leak"])
    lang_violation_count = sum(1 for item in details if item["non_ptbr_markers"])
    hallucinated_numbers_count = sum(1 for item in details if item["hallucinated_numbers"])
    hallucinated_acronyms_count = sum(1 for item in details if item["hallucinated_acronyms"])
    spurious_heading_count = sum(1 for item in details if item["has_spurious_heading"])
    avg_length_ratio = round(
        sum(float(item["length_ratio"]) for item in details) / total,
        3,
    )
    avg_numbers_ratio = round(
        sum(float(item["numbers_preserved_ratio"]) for item in details) / total,
        3,
    )
    avg_ai_cliche_count = round(
        sum(int(item["ai_cliche_count"]) for item in details) / total,
        3,
    )

    return {
        "total": total,
        "passed": passed_count,
        "pass_rate": round(passed_count / total, 3),
        "avg_length_ratio": avg_length_ratio,
        "repetition_loop_rate": round(loop_count / total, 3),
        "think_leak_rate": round(think_leak_count / total, 3),
        "language_violation_rate": round(lang_violation_count / total, 3),
        "avg_numbers_preserved_ratio": avg_numbers_ratio,
        "hallucinated_numbers_rate": round(hallucinated_numbers_count / total, 3),
        "hallucinated_acronyms_rate": round(hallucinated_acronyms_count / total, 3),
        "spurious_heading_rate": round(spurious_heading_count / total, 3),
        "avg_ai_cliche_count": avg_ai_cliche_count,
        "details": details,
    }


def generate_ollama(
    ai_input: str,
    model: str = "humanizador-ptbr",
    host: str = "http://localhost:11434",
    timeout: int = 120,
) -> str:
    """Gera reescrita via endpoint ``/api/chat`` do Ollama."""
    url = f"{host.rstrip('/')}/api/chat"
    payload = {
        "model": model,
        "messages": build_inference_messages(ai_input),
        "stream": False,
        "think": False,
    }
    response = requests.post(url, json=payload, timeout=timeout)
    response.raise_for_status()
    data = response.json()
    message = data.get("message", {})
    content = message.get("content")
    if not isinstance(content, str):
        raise ValueError("Resposta inesperada do Ollama: campo 'message.content' ausente.")
    return content.strip()
