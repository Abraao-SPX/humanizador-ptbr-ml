"""CLI para planejamento e agregação de estudos de ablação multi-seed."""

from __future__ import annotations

import argparse
import itertools
import json
import statistics
from pathlib import Path
from typing import Any

from humanizador.stats import paired_bootstrap_test, wilcoxon_signed_rank_test

DEFAULT_ABLATION_SEEDS: tuple[int, ...] = (42, 1337, 2026)
DEFAULT_LORA_RANKS: tuple[int, ...] = (16, 32)
DEFAULT_LEARNING_RATES: tuple[float, ...] = (1e-4, 1.5e-4)
DEFAULT_DPO_BETAS: tuple[float, ...] = (0.05, 0.1)


def build_ablation_matrix(
    *,
    seeds: tuple[int, ...] = DEFAULT_ABLATION_SEEDS,
    lora_ranks: tuple[int, ...] = DEFAULT_LORA_RANKS,
    learning_rates: tuple[float, ...] = DEFAULT_LEARNING_RATES,
    dpo_betas: tuple[float, ...] = DEFAULT_DPO_BETAS,
) -> list[dict[str, Any]]:
    """Gera a grade determinística de execuções de ablação multi-seed."""
    runs: list[dict[str, Any]] = []
    for idx, (rank, lr, beta, seed) in enumerate(
        itertools.product(lora_ranks, learning_rates, dpo_betas, seeds),
        start=1,
    ):
        runs.append(
            {
                "run_id": f"ablation_{idx:03d}_r{rank}_lr{lr:g}_b{beta:g}_s{seed}",
                "lora_r": rank,
                "learning_rate": lr,
                "dpo_beta": beta,
                "seed": seed,
            }
        )
    return runs


def aggregate_seed_runs(
    results: list[dict[str, Any]],
    *,
    metric_key: str = "pass_rate",
    group_by: tuple[str, ...] = ("lora_r", "learning_rate", "dpo_beta"),
) -> list[dict[str, Any]]:
    """Agrega execuções multi-seed por configuração (média, desvio padrão e n_seeds)."""
    grouped: dict[tuple[Any, ...], list[float]] = {}
    for row in results:
        key = tuple(row.get(field) for field in group_by)
        grouped.setdefault(key, []).append(float(row[metric_key]))

    summary: list[dict[str, Any]] = []
    for key, values in grouped.items():
        entry: dict[str, Any] = {field: val for field, val in zip(group_by, key, strict=True)}
        entry["metric"] = metric_key
        entry["n_seeds"] = len(values)
        entry["mean"] = round(statistics.fmean(values), 4)
        entry["pstdev"] = round(statistics.pstdev(values), 4)
        entry["min"] = round(min(values), 4)
        entry["max"] = round(max(values), 4)
        summary.append(entry)

    summary.sort(key=lambda item: float(item["mean"]), reverse=True)
    return summary


def compare_ablation_configs(
    baseline_scores: list[float],
    candidate_scores: list[float],
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Compara duas configurações da ablação com Wilcoxon + Bootstrap pareado."""
    return {
        "wilcoxon": wilcoxon_signed_rank_test(baseline_scores, candidate_scores),
        "bootstrap": paired_bootstrap_test(baseline_scores, candidate_scores, seed=seed),
    }


def build_parser() -> argparse.ArgumentParser:
    """Constrói o parser da CLI de ablação multi-seed."""
    parser = argparse.ArgumentParser(
        description="Gera plano de ablação multi-seed ou agrega resultados existentes."
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_ABLATION_SEEDS),
        help="Lista de seeds fixas para reprodutibilidade (padrão: 42 1337 2026).",
    )
    parser.add_argument(
        "--lora-ranks",
        type=int,
        nargs="+",
        default=list(DEFAULT_LORA_RANKS),
        help="Valores de rank LoRA (padrão: 16 32).",
    )
    parser.add_argument(
        "--learning-rates",
        type=float,
        nargs="+",
        default=list(DEFAULT_LEARNING_RATES),
        help="Taxas de aprendizado a testar (padrão: 1e-4 1.5e-4).",
    )
    parser.add_argument(
        "--dpo-betas",
        type=float,
        nargs="+",
        default=list(DEFAULT_DPO_BETAS),
        help="Valores de beta do DPO (padrão: 0.05 0.1).",
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=None,
        help="JSON com lista de execuções para agregação multi-seed.",
    )
    parser.add_argument(
        "--metric",
        type=str,
        default="pass_rate",
        help="Métrica a agregar quando --results for informado (padrão: pass_rate).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Caminho opcional para salvar a saída JSON.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Executa geração de matriz de ablação ou agregação de resultados."""
    args = build_parser().parse_args(argv)
    if args.results is not None:
        raw_results = json.loads(args.results.read_text(encoding="utf-8"))
        payload: Any = {
            "aggregated": aggregate_seed_runs(raw_results, metric_key=args.metric),
        }
    else:
        runs = build_ablation_matrix(
            seeds=tuple(args.seeds),
            lora_ranks=tuple(args.lora_ranks),
            learning_rates=tuple(args.learning_rates),
            dpo_betas=tuple(args.dpo_betas),
        )
        payload = {
            "total_runs": len(runs),
            "seeds": args.seeds,
            "runs": runs,
        }

    rendered = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
