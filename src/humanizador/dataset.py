"""Coleta, segmentação, validação, deduplicação e exportação de datasets."""

import json
import random
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import requests

from humanizador.filters import (
    clean_text,
    content_hash,
    count_words,
    strip_wiki_headings,
    validate_pair,
)
from humanizador.prompts import build_training_messages

WIKIPEDIA_PT_API_URL = "https://pt.wikipedia.org/w/api.php"
WIKINEWS_PT_API_URL = "https://pt.wikinews.org/w/api.php"
WIKIPEDIA_USER_AGENT = (
    "humanizador-ptbr-ml/0.1.0 (https://github.com/humanizador-ptbr-ml; "
    "open-source PT-BR NLP research)"
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_WIKI_HEADING_RE = re.compile(r"^=+\s*.*\s*=+$")


@dataclass(slots=True)
class TextPair:
    """Representa um par de textos para o pipeline de humanização."""

    ai_input: str
    human_output: str
    source: str = "unknown"
    style: str = "unspecified"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Converte o par em dicionário serializável."""
        return asdict(self)


@dataclass(slots=True)
class DatasetReport:
    """Relatório agregado da validação e deduplicação de um dataset."""

    total_records: int
    valid_records: int
    rejected_records: int
    duplicate_records: int
    rejection_reasons: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Converte o relatório em dicionário serializável."""
        return asdict(self)


def _fetch_mediawiki_extracts(
    titles: list[str],
    api_url: str,
    source_prefix: str,
    license_name: str,
    timeout: int = 15,
) -> list[dict[str, str]]:
    """Baixa extratos em texto puro de uma instância MediaWiki."""
    clean_titles = [title.strip() for title in titles if title.strip()]
    if not clean_titles:
        return []

    extracts: list[dict[str, str]] = []
    headers = {"User-Agent": WIKIPEDIA_USER_AGENT}
    batch_size = 20

    for start in range(0, len(clean_titles), batch_size):
        batch = clean_titles[start : start + batch_size]
        params: dict[str, str | int] = {
            "action": "query",
            "prop": "extracts",
            "explaintext": 1,
            "exsectionformat": "plain",
            "redirects": 1,
            "format": "json",
            "titles": "|".join(batch),
        }
        response = requests.get(
            api_url,
            params=params,
            headers=headers,
            timeout=timeout,
        )
        response.raise_for_status()
        payload = response.json()
        pages = payload.get("query", {}).get("pages", {})

        for page in pages.values():
            if "missing" in page:
                continue
            extract_text = str(page.get("extract", "")).strip()
            page_title = str(page.get("title", "")).strip()
            if not extract_text or not page_title:
                continue
            extracts.append(
                {
                    "title": page_title,
                    "text": extract_text,
                    "source": f"{source_prefix}:{page_title}",
                    "license": license_name,
                }
            )

    return extracts


def fetch_wikipedia_ptbr_extracts(
    titles: list[str],
    timeout: int = 15,
) -> list[dict[str, str]]:
    """Baixa extratos em texto puro da Wikipédia PT-BR (CC BY-SA 4.0)."""
    return _fetch_mediawiki_extracts(
        titles=titles,
        api_url=WIKIPEDIA_PT_API_URL,
        source_prefix="wikipedia_ptbr",
        license_name="CC BY-SA 4.0",
        timeout=timeout,
    )


def fetch_wikinews_ptbr_extracts(
    titles: list[str],
    timeout: int = 15,
) -> list[dict[str, str]]:
    """Baixa extratos em texto puro do Wikinews PT (CC BY 2.5)."""
    return _fetch_mediawiki_extracts(
        titles=titles,
        api_url=WIKINEWS_PT_API_URL,
        source_prefix="wikinews_ptbr",
        license_name="CC BY 2.5",
        timeout=timeout,
    )


def fetch_random_wiki_titles(
    api_url: str,
    limit: int = 50,
    timeout: int = 15,
) -> list[str]:
    """Busca títulos aleatórios no namespace principal de uma API MediaWiki."""
    if limit <= 0:
        return []

    headers = {"User-Agent": WIKIPEDIA_USER_AGENT}
    titles: list[str] = []
    seen: set[str] = set()
    remaining = limit

    while remaining > 0:
        batch_limit = min(remaining, 500)
        params: dict[str, str | int] = {
            "action": "query",
            "list": "random",
            "rnnamespace": 0,
            "rnlimit": batch_limit,
            "format": "json",
        }
        response = requests.get(
            api_url,
            params=params,
            headers=headers,
            timeout=timeout,
        )
        response.raise_for_status()
        payload = response.json()
        random_items = payload.get("query", {}).get("random", [])
        if not random_items:
            break

        for item in random_items:
            title = str(item.get("title", "")).strip()
            if title and title not in seen:
                seen.add(title)
                titles.append(title)

        remaining -= batch_limit

    return titles


def _split_long_paragraph(paragraph: str, max_words: int) -> list[str]:
    """Divide um parágrafo longo respeitando fronteiras de frases."""
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(paragraph) if s.strip()]
    if not sentences:
        return []

    chunks: list[str] = []
    current: list[str] = []
    current_words = 0

    for sentence in sentences:
        sentence_words = count_words(sentence)
        if current and current_words + sentence_words > max_words:
            chunks.append(" ".join(current))
            current = [sentence]
            current_words = sentence_words
        else:
            current.append(sentence)
            current_words += sentence_words

    if current:
        chunks.append(" ".join(current))
    return chunks


def chunk_into_paragraphs(
    text: str,
    min_words: int = 100,
    max_words: int = 350,
) -> list[str]:
    """Agrupa parágrafos curtos até a faixa ideal sem cortar frases no meio."""
    stripped_text = strip_wiki_headings(text)
    raw_paragraphs = [
        part.strip()
        for part in re.split(r"\n{2,}", stripped_text)
        if part.strip() and not _WIKI_HEADING_RE.match(part.strip())
    ]
    if not raw_paragraphs:
        return []

    units: list[str] = []
    for paragraph in raw_paragraphs:
        if count_words(paragraph) > max_words:
            units.extend(_split_long_paragraph(paragraph, max_words=max_words))
        else:
            units.append(paragraph)

    chunks: list[str] = []
    buffer: list[str] = []
    buffer_words = 0

    for unit in units:
        unit_words = count_words(unit)
        if buffer and buffer_words + unit_words > max_words:
            if buffer_words >= min_words:
                chunks.append("\n\n".join(buffer))
            buffer = [unit]
            buffer_words = unit_words
        else:
            buffer.append(unit)
            buffer_words += unit_words
            if buffer_words >= min_words:
                chunks.append("\n\n".join(buffer))
                buffer = []
                buffer_words = 0

    if buffer and buffer_words >= min_words:
        chunks.append("\n\n".join(buffer))

    return chunks


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Carrega registros de um arquivo JSONL ignorando linhas em branco."""
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"JSON inválido na linha {line_number} de {path}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Linha {line_number} de {path} não é um objeto JSON.")
            records.append(record)
    return records


def save_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    """Salva uma lista de dicionários em formato JSONL UTF-8."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _normalize_reason_key(reason: str) -> str:
    """Agrupa motivos detalhados em chaves legíveis para o relatório."""
    parts = reason.split(":")
    if len(parts) >= 2 and parts[0] in {"ai_input", "human_output"}:
        return f"{parts[0]}:{parts[1]}"
    return parts[0]


def validate_and_deduplicate_pairs(
    records: list[dict[str, Any]],
    min_words: int = 40,
    max_words: int = 450,
    max_total_tokens: int = 1800,
    check_factual_consistency: bool = True,
    min_similarity: float = 0.0,
    max_similarity: float = 1.0,
) -> tuple[list[dict[str, Any]], DatasetReport]:
    """Limpa, valida e deduplica pares por hash do texto humano."""
    valid_pairs: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    reason_counts: Counter[str] = Counter()
    duplicate_records = 0
    rejected_records = 0

    for record in records:
        raw_ai = record.get("ai_input")
        raw_human = record.get("human_output")
        if not isinstance(raw_ai, str) or not isinstance(raw_human, str):
            rejected_records += 1
            reason_counts["missing_required_fields"] += 1
            continue

        cleaned_ai = clean_text(raw_ai)
        cleaned_human = clean_text(raw_human)

        ok, reasons = validate_pair(
            cleaned_ai,
            cleaned_human,
            min_words=min_words,
            max_words=max_words,
            max_total_tokens=max_total_tokens,
            check_factual_consistency=check_factual_consistency,
            min_similarity=min_similarity,
            max_similarity=max_similarity,
        )
        if not ok:
            rejected_records += 1
            for reason in reasons:
                reason_counts[_normalize_reason_key(reason)] += 1
            continue

        human_hash = content_hash(cleaned_human)
        if human_hash in seen_hashes:
            duplicate_records += 1
            reason_counts["duplicate_human_output"] += 1
            continue

        seen_hashes.add(human_hash)
        cleaned_record = dict(record)
        cleaned_record["ai_input"] = cleaned_ai
        cleaned_record["human_output"] = cleaned_human
        cleaned_record.setdefault("source", "unknown")
        cleaned_record.setdefault("style", "unspecified")
        valid_pairs.append(cleaned_record)

    report = DatasetReport(
        total_records=len(records),
        valid_records=len(valid_pairs),
        rejected_records=rejected_records,
        duplicate_records=duplicate_records,
        rejection_reasons=dict(sorted(reason_counts.items())),
    )
    return valid_pairs, report


def split_train_eval(
    records: list[dict[str, Any]],
    eval_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Divide registros em treino e avaliação de forma determinística."""
    if not 0.0 <= eval_ratio < 1.0:
        raise ValueError("eval_ratio deve estar no intervalo [0.0, 1.0).")

    if not records:
        return [], []

    shuffled = list(records)
    rng = random.Random(seed)
    rng.shuffle(shuffled)

    if eval_ratio == 0.0 or len(shuffled) < 2:
        return shuffled, []

    eval_size = max(1, int(round(len(shuffled) * eval_ratio)))
    eval_size = min(eval_size, len(shuffled) - 1)
    eval_records = shuffled[:eval_size]
    train_records = shuffled[eval_size:]
    return train_records, eval_records


def to_conversational_records(pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Converte pares validados para o formato conversacional ``messages``."""
    conversational: list[dict[str, Any]] = []
    for pair in pairs:
        conversational.append(
            {
                "messages": build_training_messages(
                    ai_input=str(pair["ai_input"]),
                    human_output=str(pair["human_output"]),
                ),
                "source": pair.get("source", "unknown"),
                "style": pair.get("style", "unspecified"),
            }
        )
    return conversational
