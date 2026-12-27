"""Avaliação automática de qualidade, loops e preservação factual das saídas."""

import math
import re
import statistics
import time
from collections import Counter
from collections.abc import Callable
from typing import Any

import requests

from humanizador.filters import (
    MAX_LENGTH_RATIO,
    MIN_LENGTH_RATIO,
    count_em_dashes,
    count_words,
    detect_non_ptbr_markers,
    extract_acronyms,
    extract_numbers,
    has_markdown_bullets,
    has_negation_mismatch,
    has_spurious_heading,
    max_sentence_words,
    sequence_similarity,
)
from humanizador.prompts import build_inference_messages

_TOKEN_RE = re.compile(r"\b\w+\b", re.UNICODE)
_SENTENCE_SPLIT_RE = re.compile(r"[.!?]+(?:\s+|$)")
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
    "no cenário atual",
    "no mundo acelerado",
    "robusto",
    "robusta",
    "alavancar",
    "elucidar",
    "panorama",
    "dinamismo",
    "sinergia",
    "potencializar",
    "preconizado",
    "em contrapartida",
)
_AI_CLICHE_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(rf"\b{re.escape(cliche)}\b", re.IGNORECASE) for cliche in _AI_CLICHES
)
MIN_NUMBERS_PRESERVED_RATIO = 0.8
MAX_OUTPUT_SENTENCE_WORDS = 65
_PTBR_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "ao",
        "aos",
        "as",
        "com",
        "como",
        "da",
        "das",
        "de",
        "do",
        "dos",
        "e",
        "em",
        "entre",
        "essa",
        "esse",
        "esta",
        "este",
        "foi",
        "mais",
        "mas",
        "na",
        "nas",
        "no",
        "nos",
        "o",
        "os",
        "ou",
        "para",
        "pela",
        "pelas",
        "pelo",
        "pelos",
        "por",
        "que",
        "se",
        "sem",
        "ser",
        "sua",
        "suas",
        "seu",
        "seus",
        "também",
        "um",
        "uma",
        "umas",
        "uns",
    }
)


def _cosine_vectors(vec_a: list[float], vec_b: list[float]) -> float:
    """Calcula similaridade do cosseno entre dois vetores densos."""
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (norm_a * norm_b)))


def _lexical_semantic_cosine(text_a: str, text_b: str) -> float:
    """Fallback leve: cosseno sobre termos de conteúdo (independente da ordem sintática)."""
    tokens_a = [
        t.lower()
        for t in _TOKEN_RE.findall(text_a)
        if len(t) > 2 and t.lower() not in _PTBR_STOPWORDS
    ]
    tokens_b = [
        t.lower()
        for t in _TOKEN_RE.findall(text_b)
        if len(t) > 2 and t.lower() not in _PTBR_STOPWORDS
    ]
    if not tokens_a or not tokens_b:
        return 0.0
    counts_a = Counter(tokens_a)
    counts_b = Counter(tokens_b)
    vocab = sorted(set(counts_a) | set(counts_b))
    vec_a = [float(counts_a.get(tok, 0)) for tok in vocab]
    vec_b = [float(counts_b.get(tok, 0)) for tok in vocab]
    return _cosine_vectors(vec_a, vec_b)


def make_bge_m3_embedder(model_name: str = "BAAI/bge-m3") -> Callable[[str], list[float]]:
    """Cria função de embedding denso usando ``sentence_transformers`` (ex.: BAAI/bge-m3)."""
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Instale `sentence-transformers` para usar embeddings densos bge-m3."
        ) from exc

    encoder = SentenceTransformer(model_name)

    def _embed(text: str) -> list[float]:
        vector = encoder.encode(text, normalize_embeddings=True)
        return [float(val) for val in vector.tolist()]

    return _embed


def make_ollama_embedder(
    model: str = "bge-m3",
    host: str = "http://localhost:11434",
    timeout: int = 60,
) -> Callable[[str], list[float]]:
    """Cria função de embedding consultando o endpoint ``/api/embeddings`` do Ollama."""
    url = f"{host.rstrip('/')}/api/embeddings"

    def _embed(text: str) -> list[float]:
        response = requests.post(
            url,
            json={"model": model, "prompt": text},
            timeout=timeout,
        )
        response.raise_for_status()
        embedding = response.json().get("embedding")
        if not isinstance(embedding, list) or not embedding:
            raise ValueError("Resposta inesperada do Ollama: campo 'embedding' ausente.")
        return [float(val) for val in embedding]

    return _embed


def semantic_cosine_similarity(
    text_a: str,
    text_b: str,
    *,
    embedding_fn: Callable[[str], list[float]] | None = None,
) -> float:
    """Calcula preservação semântica por cosseno (embeddings densos ou fallback lexical)."""
    stripped_a = text_a.strip()
    stripped_b = text_b.strip()
    if not stripped_a or not stripped_b:
        return 0.0
    if embedding_fn is not None:
        return round(_cosine_vectors(embedding_fn(stripped_a), embedding_fn(stripped_b)), 3)
    return round(_lexical_semantic_cosine(stripped_a, stripped_b), 3)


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
    return extract_numbers(model_output, normalize=True) - extract_numbers(ai_input, normalize=True)


def find_hallucinated_acronyms(ai_input: str, model_output: str) -> set[str]:
    """Retorna siglas presentes em ``model_output`` que não existem em ``ai_input``."""
    return extract_acronyms(model_output) - extract_acronyms(ai_input)


def count_ai_cliches(text: str) -> int:
    """Conta ocorrências case-insensitive de clichês discursivos típicos de IA."""
    return sum(len(pattern.findall(text)) for pattern in _AI_CLICHE_PATTERNS)


def sentence_length_std(text: str) -> float:
    """Calcula o desvio padrão populacional de palavras por frase (burstiness)."""
    stripped = text.strip()
    if not stripped:
        return 0.0
    sentences = [segment.strip() for segment in _SENTENCE_SPLIT_RE.split(stripped)]
    word_counts = [count_words(sentence) for sentence in sentences if count_words(sentence) > 0]
    if len(word_counts) < 2:
        return 0.0
    return float(statistics.pstdev(word_counts))


def evaluate_single_output(
    ai_input: str,
    model_output: str,
    *,
    embedding_fn: Callable[[str], list[float]] | None = None,
) -> dict[str, Any]:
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
    markdown_bullets = has_markdown_bullets(cleaned_output)
    ai_cliche_count = count_ai_cliches(cleaned_output)
    sim_score = round(sequence_similarity(cleaned_input, cleaned_output), 3)
    semantic_sim = semantic_cosine_similarity(
        cleaned_input,
        cleaned_output,
        embedding_fn=embedding_fn,
    )
    burstiness = round(sentence_length_std(cleaned_output), 2)
    longest_sentence = max_sentence_words(cleaned_output)
    em_dash_count = count_em_dashes(cleaned_output)
    negation_mismatch = has_negation_mismatch(cleaned_input, cleaned_output)

    input_words = count_words(cleaned_input)
    output_words = count_words(cleaned_output)
    length_ratio = round(output_words / input_words, 3) if input_words > 0 else 0.0

    input_numbers = extract_numbers(cleaned_input, normalize=True)
    output_numbers = extract_numbers(cleaned_output, normalize=True)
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
    if markdown_bullets:
        issues.append("listas_markdown_nao_convertidas")
    if negation_mismatch:
        issues.append("inversao_negacao")
    if longest_sentence > MAX_OUTPUT_SENTENCE_WORDS:
        issues.append("frase_muito_longa")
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
        "has_markdown_bullets": markdown_bullets,
        "ai_cliche_count": ai_cliche_count,
        "length_ratio": length_ratio,
        "numbers_preserved_ratio": numbers_preserved_ratio,
        "sequence_similarity": sim_score,
        "semantic_similarity": semantic_sim,
        "sentence_length_std": burstiness,
        "max_sentence_words": longest_sentence,
        "em_dash_count": em_dash_count,
        "has_negation_mismatch": negation_mismatch,
        "issues": issues,
    }


def evaluate_batch(
    items: list[dict[str, str]],
    *,
    embedding_fn: Callable[[str], list[float]] | None = None,
) -> dict[str, Any]:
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
            "markdown_bullets_rate": 0.0,
            "avg_ai_cliche_count": 0.0,
            "avg_sequence_similarity": 0.0,
            "avg_semantic_similarity": 0.0,
            "avg_sentence_length_std": 0.0,
            "avg_max_sentence_words": 0.0,
            "avg_em_dash_count": 0.0,
            "negation_mismatch_rate": 0.0,
            "details": [],
        }

    details: list[dict[str, Any]] = []
    for index, item in enumerate(items):
        result = evaluate_single_output(
            ai_input=item.get("ai_input", ""),
            model_output=item.get("model_output", ""),
            embedding_fn=embedding_fn,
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
    markdown_bullets_count = sum(1 for item in details if item["has_markdown_bullets"])
    negation_mismatch_count = sum(1 for item in details if item["has_negation_mismatch"])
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
    avg_sequence_similarity = round(
        sum(float(item["sequence_similarity"]) for item in details) / total,
        3,
    )
    avg_semantic_similarity = round(
        sum(float(item["semantic_similarity"]) for item in details) / total,
        3,
    )
    avg_sentence_length_std = round(
        sum(float(item["sentence_length_std"]) for item in details) / total,
        2,
    )
    avg_max_sentence_words = round(
        sum(int(item["max_sentence_words"]) for item in details) / total,
        2,
    )
    avg_em_dash_count = round(
        sum(int(item["em_dash_count"]) for item in details) / total,
        2,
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
        "markdown_bullets_rate": round(markdown_bullets_count / total, 3),
        "avg_ai_cliche_count": avg_ai_cliche_count,
        "avg_sequence_similarity": avg_sequence_similarity,
        "avg_semantic_similarity": avg_semantic_similarity,
        "avg_sentence_length_std": avg_sentence_length_std,
        "avg_max_sentence_words": avg_max_sentence_words,
        "avg_em_dash_count": avg_em_dash_count,
        "negation_mismatch_rate": round(negation_mismatch_count / total, 3),
        "details": details,
    }


def generate_ollama(
    ai_input: str,
    model: str = "humanizador-ptbr",
    host: str = "http://localhost:11434",
    timeout: int = 120,
    temperature: float | None = None,
    num_ctx: int | None = None,
    max_retries: int = 3,
    retry_backoff: float = 1.0,
) -> str:
    """Gera reescrita via endpoint ``/api/chat`` do Ollama com retry de rede."""
    if max_retries < 1:
        raise ValueError("max_retries deve ser >= 1.")

    url = f"{host.rstrip('/')}/api/chat"
    payload: dict[str, Any] = {
        "model": model,
        "messages": build_inference_messages(ai_input),
        "stream": False,
        "think": False,
    }
    options: dict[str, Any] = {}
    if temperature is not None:
        options["temperature"] = temperature
    if num_ctx is not None:
        options["num_ctx"] = num_ctx
    if options:
        payload["options"] = options

    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            response = requests.post(url, json=payload, timeout=timeout)
            response.raise_for_status()
            data = response.json()
            message = data.get("message", {})
            content = message.get("content")
            if not isinstance(content, str):
                raise ValueError("Resposta inesperada do Ollama: campo 'message.content' ausente.")
            return content.strip()
        except requests.HTTPError as exc:
            status_code = exc.response.status_code if exc.response is not None else None
            if status_code is not None and 400 <= status_code < 500:
                raise
            last_error = exc
        except requests.RequestException as exc:
            last_error = exc

        if attempt < max_retries and retry_backoff > 0:
            time.sleep(retry_backoff * (2 ** (attempt - 1)))

    assert last_error is not None
    raise last_error
