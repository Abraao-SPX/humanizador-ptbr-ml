"""CLI de produção para humanização de textos em PT-BR via Ollama (pipeline v4/v6)."""

import argparse
import json
import sys
from pathlib import Path

from humanizador.dataset import load_jsonl, save_jsonl
from humanizador.evaluate import generate_ollama
from humanizador.pipeline import DEFAULT_MAX_CHUNK_WORDS, humanize_with_retry


def build_parser() -> argparse.ArgumentParser:
    """Constrói o parser de argumentos da CLI de humanização."""
    parser = argparse.ArgumentParser(
        description="Humaniza textos em PT-BR via Ollama usando pré/pós-processamento e retry."
    )
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--text",
        type=str,
        help="Texto direto para humanização.",
    )
    input_group.add_argument(
        "--input",
        type=Path,
        help="Arquivo .txt ou .jsonl contendo o(s) texto(s) de entrada.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Caminho opcional para salvar o resultado (.txt ou .jsonl).",
    )
    parser.add_argument(
        "--ollama-model",
        type=str,
        default="humanizador-ptbr",
        help="Nome do modelo no Ollama (padrão: humanizador-ptbr).",
    )
    parser.add_argument(
        "--ollama-host",
        type=str,
        default="http://localhost:11434",
        help="URL base do servidor Ollama (padrão: http://localhost:11434).",
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=3,
        help="Número máximo de tentativas com temperaturas progressivas (padrão: 3).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="Timeout em segundos por chamada ao Ollama (padrão: 120).",
    )
    parser.add_argument(
        "--max-chunk-words",
        type=int,
        default=DEFAULT_MAX_CHUNK_WORDS,
        help=(
            "Máximo de palavras por bloco antes de dividir automaticamente por parágrafos "
            f"(padrão: {DEFAULT_MAX_CHUNK_WORDS})."
        ),
    )
    parser.add_argument(
        "--show-metrics",
        action="store_true",
        help="Exibe métricas de qualidade, tentativas e score no stderr.",
    )
    return parser


def _print_metrics(result: dict[str, object], label: str | None = None) -> None:
    """Imprime métricas resumidas de uma humanização em stderr."""
    metrics = result["metrics"]
    assert isinstance(metrics, dict)
    prefix = f"[{label}] " if label else ""
    print(
        f"{prefix}passed={metrics['passed']} chunks={result.get('chunks', 1)} "
        f"attempts={result['attempts']} "
        f"score={result['score']} sim={metrics['sequence_similarity']} "
        f"cliches={metrics['ai_cliche_count']} em_dashes={metrics['em_dash_count']} "
        f"max_sent={metrics['max_sentence_words']} std={metrics['sentence_length_std']} "
        f"issues={metrics['issues']}",
        file=sys.stderr,
    )


def main(argv: list[str] | None = None) -> int:
    """Executa a CLI de humanização para texto único, arquivo .txt ou lote .jsonl."""
    args = build_parser().parse_args(argv)

    def _generator(prompt: str, temperature: float) -> str:
        return generate_ollama(
            ai_input=prompt,
            model=args.ollama_model,
            host=args.ollama_host,
            timeout=args.timeout,
            temperature=temperature,
        )

    if args.text is not None:
        result = humanize_with_retry(
            text=args.text,
            generator_fn=_generator,
            max_attempts=args.max_attempts,
            max_chunk_words=args.max_chunk_words,
        )
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(str(result["output"]) + "\n", encoding="utf-8")
        else:
            print(result["output"])

        if args.show_metrics:
            _print_metrics(result)
        return 0

    input_path: Path = args.input
    if input_path.suffix.lower() == ".jsonl":
        records = load_jsonl(input_path)
        enriched: list[dict[str, object]] = []
        for idx, record in enumerate(records):
            source_text = str(record.get("ai_input") or record.get("text") or "")
            result = humanize_with_retry(
                text=source_text,
                generator_fn=_generator,
                max_attempts=args.max_attempts,
                max_chunk_words=args.max_chunk_words,
            )
            out_record: dict[str, object] = {
                **record,
                "humanized_output": result["output"],
                "chunks": result.get("chunks", 1),
                "attempts": result["attempts"],
                "score": result["score"],
            }
            if args.show_metrics:
                out_record["metrics"] = result["metrics"]
                _print_metrics(result, label=f"item {idx}")
            enriched.append(out_record)

        if args.output is not None:
            save_jsonl(enriched, args.output)
        else:
            for item in enriched:
                print(json.dumps(item, ensure_ascii=False))
        return 0

    raw_text = input_path.read_text(encoding="utf-8")
    result = humanize_with_retry(
        text=raw_text,
        generator_fn=_generator,
        max_attempts=args.max_attempts,
        max_chunk_words=args.max_chunk_words,
    )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(str(result["output"]) + "\n", encoding="utf-8")
    else:
        print(result["output"])

    if args.show_metrics:
        _print_metrics(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
