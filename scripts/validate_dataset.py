"""CLI para validar, deduplicar e exportar pares no formato conversacional."""

import argparse
from pathlib import Path

from humanizador.dataset import (
    load_jsonl,
    save_jsonl,
    split_train_eval,
    to_conversational_records,
    validate_and_deduplicate_pairs,
)


def build_parser() -> argparse.ArgumentParser:
    """Constrói o parser de argumentos da CLI."""
    parser = argparse.ArgumentParser(
        description="Valida e deduplica um JSONL de pares e exporta train.jsonl/eval.jsonl."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Arquivo JSONL com pares (ai_input, human_output).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Diretório para salvar train.jsonl e eval.jsonl no formato conversacional.",
    )
    parser.add_argument(
        "--eval-ratio",
        type=float,
        default=0.1,
        help="Proporção reservada para avaliação (padrão: 0.1).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Semente aleatória para split determinístico (padrão: 42).",
    )
    parser.add_argument(
        "--min-words",
        type=int,
        default=80,
        help="Mínimo de palavras por lado (padrão: 80).",
    )
    parser.add_argument(
        "--max-words",
        type=int,
        default=450,
        help="Máximo de palavras por lado (padrão: 450).",
    )
    parser.add_argument(
        "--max-total-tokens",
        type=int,
        default=1800,
        help="Limite estimado de tokens somados por par (padrão: 1800).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Apenas valida e exibe o relatório sem gravar arquivos.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Executa a validação de pares e opcionalmente grava os splits conversacionais."""
    args = build_parser().parse_args(argv)
    records = load_jsonl(args.input)

    valid_pairs, report = validate_and_deduplicate_pairs(
        records,
        min_words=args.min_words,
        max_words=args.max_words,
        max_total_tokens=args.max_total_tokens,
    )

    print(f"Total lidos:       {report.total_records}")
    print(f"Pares válidos:     {report.valid_records}")
    print(f"Pares rejeitados:  {report.rejected_records}")
    print(f"Duplicados:        {report.duplicate_records}")
    if report.rejection_reasons:
        print("Motivos de descarte:")
        for reason, count in report.rejection_reasons.items():
            print(f"  - {reason}: {count}")

    if args.output_dir is not None and not args.dry_run:
        train_pairs, eval_pairs = split_train_eval(
            valid_pairs,
            eval_ratio=args.eval_ratio,
            seed=args.seed,
        )
        train_path = args.output_dir / "train.jsonl"
        eval_path = args.output_dir / "eval.jsonl"
        save_jsonl(to_conversational_records(train_pairs), train_path)
        save_jsonl(to_conversational_records(eval_pairs), eval_path)
        print(f"Salvos: {len(train_pairs)} treino -> {train_path}")
        print(f"Salvos: {len(eval_pairs)} eval   -> {eval_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
