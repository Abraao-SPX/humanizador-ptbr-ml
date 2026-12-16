"""CLI para avaliar saídas do modelo via Ollama ou a partir de predições prontas."""

import argparse
import json
from pathlib import Path

from humanizador.dataset import load_jsonl
from humanizador.evaluate import evaluate_batch, generate_ollama


def build_parser() -> argparse.ArgumentParser:
    """Constrói o parser de argumentos da CLI."""
    parser = argparse.ArgumentParser(
        description="Avalia a qualidade de reescritas PT-BR via Ollama ou campo pré-gerado."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Arquivo JSONL contendo ao menos o campo ai_input.",
    )
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--ollama-model",
        type=str,
        help="Nome do modelo no Ollama para gerar reescritas sob demanda.",
    )
    mode_group.add_argument(
        "--predictions-field",
        type=str,
        help="Nome do campo no JSONL que já contém a saída gerada (ex.: model_output).",
    )
    parser.add_argument(
        "--ollama-host",
        type=str,
        default="http://localhost:11434",
        help="URL base do servidor Ollama (padrão: http://localhost:11434).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="Timeout em segundos por chamada ao Ollama (padrão: 120).",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Caminho opcional para salvar o relatório detalhado em JSON.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Executa a avaliação em lote e imprime resumo legível."""
    args = build_parser().parse_args(argv)
    records = load_jsonl(args.input)

    items: list[dict[str, str]] = []
    for idx, record in enumerate(records):
        ai_input = str(record.get("ai_input", ""))
        if args.ollama_model is not None:
            model_output = generate_ollama(
                ai_input=ai_input,
                model=args.ollama_model,
                host=args.ollama_host,
                timeout=args.timeout,
            )
        else:
            field_name = str(args.predictions_field)
            if field_name not in record:
                raise KeyError(f"Campo '{field_name}' ausente no registro {idx} de {args.input}.")
            model_output = str(record[field_name])

        items.append({"ai_input": ai_input, "model_output": model_output})

    summary = evaluate_batch(items)

    print(f"Total avaliado:           {summary['total']}")
    print(f"Aprovados:                {summary['passed']} ({summary['pass_rate'] * 100:.1f}%)")
    print(f"Razão média de tamanho:   {summary['avg_length_ratio']:.3f}")
    print(f"Taxa de loops:            {summary['repetition_loop_rate'] * 100:.1f}%")
    print(f"Vazamento de <think>:     {summary['think_leak_rate'] * 100:.1f}%")
    print(f"Violações de idioma:      {summary['language_violation_rate'] * 100:.1f}%")
    print(f"Preservação de números:   {summary['avg_numbers_preserved_ratio'] * 100:.1f}%")
    print(f"Números inventados:       {summary['hallucinated_numbers_rate'] * 100:.1f}%")
    print(f"Siglas inventadas:        {summary['hallucinated_acronyms_rate'] * 100:.1f}%")
    print(f"Cabeçalhos espúrios:      {summary['spurious_heading_rate'] * 100:.1f}%")
    print(f"Listas markdown:          {summary['markdown_bullets_rate'] * 100:.1f}%")
    print(f"Média de clichês de IA:   {summary['avg_ai_cliche_count']:.2f}")
    print(f"Similaridade média:       {summary['avg_sequence_similarity']:.3f}")
    print(f"Burstiness médio (std):   {summary['avg_sentence_length_std']:.2f}")
    print(f"Maior frase média (pal.): {summary['avg_max_sentence_words']:.2f}")
    print(f"Travessões médios:        {summary['avg_em_dash_count']:.2f}")
    print(f"Inversão de negação:      {summary['negation_mismatch_rate'] * 100:.1f}%")

    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Relatório salvo em:       {args.report}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
