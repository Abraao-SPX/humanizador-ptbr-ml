"""Estatística descritiva, EDA pós-filtro e testes de significância pareados."""

from __future__ import annotations

import math
import random
import statistics
from typing import Any

from humanizador.audit import check_class_balance, compute_numeric_eda
from humanizador.filters import count_words


def pearson_correlation(xs: list[float], ys: list[float]) -> float:
    """Calcula o coeficiente de correlação linear de Pearson entre duas séries."""
    if len(xs) != len(ys) or len(xs) < 2:
        return 0.0
    mean_x = statistics.fmean(xs)
    mean_y = statistics.fmean(ys)
    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True))
    den_x = math.sqrt(sum((x - mean_x) ** 2 for x in xs))
    den_y = math.sqrt(sum((y - mean_y) ** 2 for y in ys))
    if den_x == 0.0 or den_y == 0.0:
        return 0.0
    return round(num / (den_x * den_y), 4)


def paired_bootstrap_test(
    baseline: list[float],
    candidate: list[float],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Executa teste pareado de bootstrap (candidate - baseline) com IC bilateral."""
    if len(baseline) != len(candidate):
        raise ValueError("baseline e candidate devem ter o mesmo tamanho.")
    if not baseline:
        raise ValueError("As amostras não podem ser vazias.")
    if n_resamples < 100:
        raise ValueError("n_resamples deve ser >= 100.")
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence deve estar entre 0 e 1.")

    diffs = [float(c) - float(b) for b, c in zip(baseline, candidate, strict=True)]
    n = len(diffs)
    observed_diff = statistics.fmean(diffs)

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(n_resamples):
        sample = [diffs[rng.randrange(n)] for _ in range(n)]
        boot_means.append(statistics.fmean(sample))

    boot_means.sort()
    alpha = 1.0 - confidence
    low_idx = max(0, int((alpha / 2.0) * n_resamples))
    high_idx = min(n_resamples - 1, int((1.0 - alpha / 2.0) * n_resamples))
    ci_low = boot_means[low_idx]
    ci_high = boot_means[high_idx]

    # P-valor bilateral baseado na distribuição centrada sob H0 (média = 0)
    abs_obs = abs(observed_diff)
    extreme_count = sum(1 for value in boot_means if abs(value - observed_diff) >= abs_obs)
    p_value = (extreme_count + 1) / (n_resamples + 1)

    return {
        "test": "paired_bootstrap",
        "n": n,
        "n_resamples": n_resamples,
        "seed": seed,
        "mean_diff": round(observed_diff, 4),
        "ci_low": round(ci_low, 4),
        "ci_high": round(ci_high, 4),
        "p_value": round(p_value, 4),
        "significant": bool(p_value < alpha and (ci_low > 0.0 or ci_high < 0.0)),
    }


def _assign_midranks(abs_values: list[float]) -> tuple[list[float], float]:
    """Atribui postos médios (midranks) para empates e retorna termo de correção de empates."""
    indexed = sorted(enumerate(abs_values), key=lambda item: item[1])
    ranks = [0.0] * len(abs_values)
    tie_correction = 0.0
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j + 2) / 2.0  # 1-indexed
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        tie_size = j - i + 1
        if tie_size > 1:
            tie_correction += tie_size**3 - tie_size
        i = j + 1
    return ranks, tie_correction


def wilcoxon_signed_rank_test(
    baseline: list[float],
    candidate: list[float],
) -> dict[str, Any]:
    """Teste não paramétrico de postos sinalizados de Wilcoxon (pareado, bilateral)."""
    if len(baseline) != len(candidate):
        raise ValueError("baseline e candidate devem ter o mesmo tamanho.")
    if not baseline:
        raise ValueError("As amostras não podem ser vazias.")

    diffs = [float(c) - float(b) for b, c in zip(baseline, candidate, strict=True)]
    nonzero = [d for d in diffs if d != 0.0]
    n_nonzero = len(nonzero)
    median_diff = statistics.median(diffs)

    if n_nonzero == 0:
        return {
            "test": "wilcoxon_signed_rank",
            "n": len(diffs),
            "n_nonzero": 0,
            "statistic": 0.0,
            "z_score": 0.0,
            "p_value": 1.0,
            "median_diff": round(median_diff, 4),
            "significant": False,
        }

    abs_vals = [abs(d) for d in nonzero]
    ranks, tie_correction = _assign_midranks(abs_vals)
    w_plus = sum(rank for rank, diff in zip(ranks, nonzero, strict=True) if diff > 0.0)
    w_minus = sum(rank for rank, diff in zip(ranks, nonzero, strict=True) if diff < 0.0)
    statistic = min(w_plus, w_minus)

    mean_w = n_nonzero * (n_nonzero + 1) / 4.0
    var_w = (n_nonzero * (n_nonzero + 1) * (2 * n_nonzero + 1) - tie_correction / 2.0) / 24.0
    if var_w <= 0.0:
        z_score = 0.0
        p_value = 1.0
    else:
        # Correção de continuidade para aproximação normal bilateral
        z_score = (abs(statistic - mean_w) - 0.5) / math.sqrt(var_w)
        z_score = max(0.0, z_score)
        p_value = math.erfc(z_score / math.sqrt(2.0))

    return {
        "test": "wilcoxon_signed_rank",
        "n": len(diffs),
        "n_nonzero": n_nonzero,
        "statistic": round(statistic, 4),
        "z_score": round(z_score, 4),
        "p_value": round(p_value, 4),
        "median_diff": round(median_diff, 4),
        "significant": bool(p_value < 0.05),
    }


def generate_eda_report(
    records: list[dict[str, Any]],
    *,
    categorical_fields: tuple[str, ...] = ("style", "source", "expected_style", "category"),
) -> dict[str, Any]:
    """Gera relatório completo de EDA (descritiva, IQR, correlação e balanceamento)."""
    ai_words = [float(count_words(str(r.get("ai_input", "")))) for r in records]
    human_words = [
        float(count_words(str(r.get("human_output", ""))))
        for r in records
        if str(r.get("human_output", "")).strip()
    ]
    paired_ai: list[float] = []
    paired_human: list[float] = []
    ratios: list[float] = []
    for record in records:
        in_w = float(count_words(str(record.get("ai_input", ""))))
        out_raw = str(record.get("human_output", "")).strip()
        if in_w > 0 and out_raw:
            out_w = float(count_words(out_raw))
            paired_ai.append(in_w)
            paired_human.append(out_w)
            ratios.append(out_w / in_w)

    balance: dict[str, Any] = {}
    for field_name in categorical_fields:
        if any(field_name in record for record in records):
            balance[field_name] = check_class_balance(records, field_name)

    return {
        "total_records": len(records),
        "ai_input_words": compute_numeric_eda(ai_words),
        "human_output_words": compute_numeric_eda(human_words),
        "length_ratio": compute_numeric_eda(ratios),
        "length_pearson_corr": pearson_correlation(paired_ai, paired_human),
        "balance": balance,
    }


def format_eda_markdown(eda: dict[str, Any]) -> str:
    """Formata o relatório de EDA em Markdown legível."""
    lines = [
        "# Relatório de EDA e Balanceamento",
        "",
        f"- **Total de registros:** {eda['total_records']}",
        f"- **Correlação Pearson (palavras entrada × saída):** {eda['length_pearson_corr']:.4f}",
        "",
        "| Variável | Contagem | Mediana | Média | Desvio | Q1 | Q3 | IQR | Outliers IQR |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, key in (
        ("ai_input (palavras)", "ai_input_words"),
        ("human_output (palavras)", "human_output_words"),
        ("length_ratio", "length_ratio"),
    ):
        stats = eda.get(key, {})
        if stats.get("count", 0) == 0:
            continue
        lines.append(
            f"| {label} | {stats['count']} | {stats['median']} | {stats['mean']} | "
            f"{stats['pstdev']} | {stats['q1']} | {stats['q3']} | {stats['iqr']} | "
            f"{stats['iqr_outliers']} |"
        )

    balance = eda.get("balance", {})
    if balance:
        lines.extend(["", "## Balanceamento por Categoria"])
        for field_name, info in balance.items():
            status = "DESBALANCEADO" if info["imbalanced"] else "OK"
            lines.append(
                f"- **`{field_name}`**: {info['num_classes']} classes, "
                f"razão max/min = {info['max_to_min_ratio']} (**{status}**)"
            )
    return "\n".join(lines)
