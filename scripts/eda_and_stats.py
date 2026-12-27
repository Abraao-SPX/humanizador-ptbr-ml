"""CLI para EDA pós-filtro, auditoria de balanceamento e testes estatísticos pareados."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from humanizador.dataset import load_jsonl
from humanizador.stats import (
    format_eda_markdown,
    generate_eda_report,
    paired_bootstrap_test,
    wilcoxon_signed_rank_test,
)


def _extract_scores(path: Path, metric: str) -> list[float]:
    """Extrai série numérica de um relatório JSON do evaluate_model.py ou JSONL."""
    raw = path.read_text(encoding="utf-8").strip()
    if path.suffix == ".json":
        payload = json.loads(raw)
        details = payload.get("details")
        if isinstance(details, list):
            return [float(item[metric]) for item in details]
        if isinstance(payload, list):
            return [float(item[metric] if isinstance(item, dict) else item) for item in payload]
        raise ValueError(f"Formato JSON não suportado para extração de métrica em {path}.")

    records = load_jsonl(path)
    return [float(record[metric]) for record in records]


def build_parser() -> argparse.ArgumentParser:
    """Constrói o parser CLI para EDA e testes estatísticos."""
    parser = argparse.ArgumentParser(
        description="Gera EDA pós-filtro ou compara dois modelos via Wilcoxon + Bootstrap pareado."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Arquivo JSONL para análise exploratória (EDA) e balanceamento.",
    )
    parser.add_argument(
        "--compare-baseline",
        type=Path,
        default=None,
        help="Relatório JSON (evaluate_model.py) ou JSONL do modelo baseline.",
    )
    parser.add_argument(
        "--compare-candidate",
        type=Path,
        default=None,
        help="Relatório JSON (evaluate_model.py) ou JSONL do modelo candidato.",
    )
    parser.add_argument(
        "--metric",
        type=str,
        default="semantic_similarity",
        help="Campo numérico a comparar nos relatórios pareados (padrão: semantic_similarity).",
    )
    parser.add_argument(
        "--resamples",
        type=int,
        default=2000,
        help="Número de reamostragens do teste bootstrap (padrão: 2000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed fixa do bootstrap pareado (padrão: 42).",
    )
    parser.add_argument(
        "--format",
        dest="output_format",
        choices=("markdown", "json"),
        default="markdown",
        help="Formato da saída (markdown ou json).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Executa EDA e/ou comparação estatística pareada."""
    args = build_parser().parse_args(argv)
    if args.dataset is None and (args.compare_baseline is None or args.compare_candidate is None):
        raise SystemExit("Informe --dataset ou o par --compare-baseline + --compare-candidate.")

    result: dict[str, Any] = {}
    markdown_parts: list[str] = []

    if args.dataset is not None:
        records = load_jsonl(args.dataset)
        eda = generate_eda_report(records)
        result["eda"] = eda
        markdown_parts.append(format_eda_markdown(eda))

    if args.compare_baseline is not None and args.compare_candidate is not None:
        baseline_scores = _extract_scores(args.compare_baseline, args.metric)
        candidate_scores = _extract_scores(args.compare_candidate, args.metric)
        wilcoxon = wilcoxon_signed_rank_test(baseline_scores, candidate_scores)
        bootstrap = paired_bootstrap_test(
            baseline_scores,
            candidate_scores,
            n_resamples=args.resamples,
            seed=args.seed,
        )
        result["comparison"] = {
            "metric": args.metric,
            "wilcoxon": wilcoxon,
            "bootstrap": bootstrap,
        }
        markdown_parts.append(
            "\n".join(
                [
                    f"## Comparação Estatística Pareada (`{args.metric}`)",
                    "",
                    f"- **Wilcoxon signed-rank:** W={wilcoxon['statistic']}, "
                    f"p={wilcoxon['p_value']}, mediana_diff={wilcoxon['median_diff']}, "
                    f"significativo={wilcoxon['significant']}",
                    f"- **Bootstrap pareado ({args.resamples}x, seed={args.seed}):** "
                    f"mean_diff={bootstrap['mean_diff']}, "
                    f"IC95%=[{bootstrap['ci_low']}, {bootstrap['ci_high']}], "
                    f"p={bootstrap['p_value']}, significativo={bootstrap['significant']}",
                ]
            )
        )

    if args.output_format == "json":
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print("\n\n".join(markdown_parts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
