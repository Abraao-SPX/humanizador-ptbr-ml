"""CLI para preparar um corpus de textos humanos em PT-BR a partir de arquivos ou Wikipédia."""

import argparse
from collections import Counter
from pathlib import Path
from typing import Any

from humanizador.dataset import (
    chunk_into_paragraphs,
    fetch_wikipedia_ptbr_extracts,
    save_jsonl,
)
from humanizador.filters import clean_text, content_hash, validate_text_block


def _load_titles(raw_titles: list[str]) -> list[str]:
    """Carrega títulos diretamente da CLI ou de arquivos de texto (um título por linha)."""
    titles: list[str] = []
    for item in raw_titles:
        candidate = Path(item)
        if candidate.is_file():
            for line in candidate.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if stripped and not stripped.startswith("#"):
                    titles.append(stripped)
        else:
            stripped = item.strip()
            if stripped:
                titles.append(stripped)
    return titles


def _collect_local_texts(input_dir: Path) -> list[dict[str, str]]:
    """Lê arquivos ``.txt`` de um diretório local de forma recursiva."""
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Diretório não encontrado: {input_dir}")

    documents: list[dict[str, str]] = []
    for txt_path in sorted(input_dir.rglob("*.txt")):
        text = txt_path.read_text(encoding="utf-8")
        documents.append(
            {
                "text": text,
                "source": f"local:{txt_path.relative_to(input_dir)}",
            }
        )
    return documents


def build_parser() -> argparse.ArgumentParser:
    """Constrói o parser de argumentos da CLI."""
    parser = argparse.ArgumentParser(
        description="Prepara blocos de texto humano em PT-BR para o pipeline invertido."
    )
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--input-dir",
        type=Path,
        help="Diretório com arquivos .txt locais em português brasileiro.",
    )
    source_group.add_argument(
        "--wikipedia-titles",
        nargs="+",
        help="Títulos de artigos da Wikipédia PT-BR ou caminho para arquivo .txt com títulos.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Caminho do arquivo JSONL de saída.",
    )
    parser.add_argument(
        "--min-words",
        type=int,
        default=100,
        help="Mínimo de palavras por bloco (padrão: 100).",
    )
    parser.add_argument(
        "--max-words",
        type=int,
        default=350,
        help="Máximo de palavras por bloco (padrão: 350).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=15,
        help="Timeout em segundos para chamadas à API da Wikipédia (padrão: 15).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Executa a coleta, segmentação, limpeza, validação e deduplicação do corpus."""
    args = build_parser().parse_args(argv)

    if args.input_dir is not None:
        documents = _collect_local_texts(args.input_dir)
    else:
        titles = _load_titles(args.wikipedia_titles)
        documents = fetch_wikipedia_ptbr_extracts(titles, timeout=args.timeout)

    records: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    rejected: Counter[str] = Counter()
    duplicates = 0

    for doc in documents:
        cleaned = clean_text(doc["text"])
        chunks = chunk_into_paragraphs(
            cleaned,
            min_words=args.min_words,
            max_words=args.max_words,
        )
        for chunk in chunks:
            ok, reasons = validate_text_block(
                chunk,
                min_words=args.min_words,
                max_words=args.max_words,
            )
            if not ok:
                for reason in reasons:
                    rejected[reason.split(":")[0]] += 1
                continue

            digest = content_hash(chunk)
            if digest in seen_hashes:
                duplicates += 1
                continue

            seen_hashes.add(digest)
            record: dict[str, Any] = {
                "human_output": chunk,
                "source": doc["source"],
            }
            if "license" in doc:
                record["license"] = doc["license"]
            records.append(record)

    save_jsonl(records, args.output)

    print(f"Documentos processados: {len(documents)}")
    print(f"Blocos válidos salvos:  {len(records)} -> {args.output}")
    print(f"Blocos duplicados:      {duplicates}")
    if rejected:
        print("Motivos de rejeição:")
        for reason, count in sorted(rejected.items()):
            print(f"  - {reason}: {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
