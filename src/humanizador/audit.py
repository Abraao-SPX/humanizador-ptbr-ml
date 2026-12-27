"""Auditoria contínua de boas práticas de ML, Prompt Engineering, QA e Arquitetura/SLOs."""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from humanizador.dataset import load_jsonl, validate_and_deduplicate_pairs
from humanizador.filters import content_hash, count_words
from humanizador.prompts import SYSTEM_PROMPT

STATUS_PASS = "PASS"
STATUS_WARN = "WARN"
STATUS_FAIL = "FAIL"

_EXCLUDED_SCAN_FILES = {"audit.py", "audit_ml_practices.py", "test_audit.py"}
_STAT_TEST_PATTERN = re.compile(
    r"\b(?:wilcoxon|mannwhitneyu|ttest_rel|ttest_ind|bootstrap)\b", re.IGNORECASE
)
_HOLDOUT_SEALED_PATTERN = re.compile(r"(?:test_holdout|test_sealed)", re.IGNORECASE)
_SEED_PATTERN = re.compile(r"\b(?:seed|random_state)\b", re.IGNORECASE)
_MULTI_SEED_PATTERN = re.compile(
    r"(?:\bseeds\b|for\s+seed\s+in|\bablation\b|\babla[çc][ãa]o\b)", re.IGNORECASE
)
_SEMANTIC_METRIC_PATTERN = re.compile(
    r"\b(?:sentence_transformers|bge-m3|bertscore|nli|entailment|cosine_similarity)\b",
    re.IGNORECASE,
)
_SLO_PATTERN = re.compile(r"\b(?:p95|p99|retry_rate|slo)\b", re.IGNORECASE)
_DEFAULT_DATASET_REL = Path("data/examples/sample_pairs.jsonl")
_DEFAULT_DEV_REL = Path("data/examples/benchmark_ptbr.jsonl")
_DEFAULT_TEST_REL = Path("data/examples/test_holdout_ptbr.jsonl")
_DEFAULT_TRAIN_NB_REL = Path("notebooks/02_treinar_unsloth_colab_pro.ipynb")


@dataclass(slots=True)
class AuditCheck:
    """Resultado de verificação de um pilar da auditoria."""

    pillar: str
    title: str
    status: str
    summary: str
    evidence: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Converte o check em dicionário serializável."""
        return asdict(self)


@dataclass(slots=True)
class AuditReport:
    """Relatório consolidado dos 6 pilares auditados no repositório."""

    repo_root: str
    checks: list[AuditCheck]

    @property
    def passed_count(self) -> int:
        """Quantidade de pilares com status PASS."""
        return sum(1 for check in self.checks if check.status == STATUS_PASS)

    @property
    def warn_count(self) -> int:
        """Quantidade de pilares com status WARN."""
        return sum(1 for check in self.checks if check.status == STATUS_WARN)

    @property
    def fail_count(self) -> int:
        """Quantidade de pilares com status FAIL."""
        return sum(1 for check in self.checks if check.status == STATUS_FAIL)

    @property
    def overall_status(self) -> str:
        """Status global derivado dos checks individuais."""
        if self.fail_count > 0:
            return STATUS_FAIL
        if self.warn_count > 0:
            return STATUS_WARN
        return STATUS_PASS

    def to_dict(self) -> dict[str, Any]:
        """Converte o relatório em dicionário serializável."""
        return {
            "repo_root": self.repo_root,
            "overall_status": self.overall_status,
            "passed_count": self.passed_count,
            "warn_count": self.warn_count,
            "fail_count": self.fail_count,
            "checks": [check.to_dict() for check in self.checks],
        }

    def to_markdown(self) -> str:
        """Renderiza o relatório como tabela e detalhes em Markdown."""
        lines = [
            "# Auditoria de Boas Práticas — ML, Prompt, QA e Arquitetura",
            "",
            f"- **Repositório:** `{self.repo_root}`",
            f"- **Status geral:** **{self.overall_status}** "
            f"({self.passed_count} PASS · {self.warn_count} WARN · {self.fail_count} FAIL)",
            "",
            "| Pilar | Status | Resumo |",
            "| :--- | :---: | :--- |",
        ]
        for check in self.checks:
            lines.append(f"| {check.title} | **{check.status}** | {check.summary} |")

        for check in self.checks:
            lines.extend(["", f"## {check.title} (`{check.pillar}`) — {check.status}"])
            if check.evidence:
                lines.append("")
                lines.append("**Evidências:**")
                for item in check.evidence:
                    lines.append(f"- {item}")
            if check.recommendations:
                lines.append("")
                lines.append("**Recomendações:**")
                for rec in check.recommendations:
                    lines.append(f"- {rec}")

        return "\n".join(lines)


def _quantile(sorted_values: list[float], q: float) -> float:
    """Calcula quantil linearmente interpolado sobre uma lista já ordenada."""
    pos = (len(sorted_values) - 1) * q
    low = int(pos)
    high = min(low + 1, len(sorted_values) - 1)
    frac = pos - low
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * frac


def compute_numeric_eda(values: list[float]) -> dict[str, float | int]:
    """Calcula estatísticas descritivas e contagem de outliers via regra IQR."""
    if not values:
        return {"count": 0}

    sorted_values = sorted(float(value) for value in values)
    count = len(sorted_values)
    q1 = _quantile(sorted_values, 0.25)
    median = _quantile(sorted_values, 0.50)
    q3 = _quantile(sorted_values, 0.75)
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr
    iqr_outliers = sum(
        1 for value in sorted_values if iqr > 0 and (value < lower_fence or value > upper_fence)
    )

    return {
        "count": count,
        "mean": round(statistics.fmean(sorted_values), 4),
        "median": round(median, 4),
        "pstdev": round(statistics.pstdev(sorted_values), 4),
        "min": round(sorted_values[0], 4),
        "q1": round(q1, 4),
        "q3": round(q3, 4),
        "iqr": round(iqr, 4),
        "max": round(sorted_values[-1], 4),
        "iqr_outliers": iqr_outliers,
    }


def check_class_balance(records: list[dict[str, Any]], field: str) -> dict[str, Any]:
    """Analisa a distribuição e o desbalanceamento de um campo categórico."""
    if not records:
        return {
            "field": field,
            "total": 0,
            "num_classes": 0,
            "counts": {},
            "percentages": {},
            "max_to_min_ratio": 0.0,
            "imbalanced": False,
        }

    counter: Counter[str] = Counter()
    for record in records:
        raw_value = record.get(field)
        value = str(raw_value).strip() if raw_value is not None else ""
        counter[value if value else "<ausente>"] += 1

    total = len(records)
    counts = dict(counter.most_common())
    percentages = {key: round((cnt / total) * 100.0, 2) for key, cnt in counts.items()}
    num_classes = len(counts)
    min_count = min(counts.values())
    max_count = max(counts.values())
    max_to_min_ratio = round(max_count / min_count, 4) if min_count > 0 else 0.0
    min_pct = min(percentages.values())

    imbalanced = total >= 20 and num_classes >= 2 and (max_to_min_ratio > 3.0 or min_pct < 5.0)
    return {
        "field": field,
        "total": total,
        "num_classes": num_classes,
        "counts": counts,
        "percentages": percentages,
        "max_to_min_ratio": max_to_min_ratio,
        "imbalanced": imbalanced,
    }


def check_data_leakage(
    train_records: list[dict[str, Any]],
    eval_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Verifica sobreposição textual exata (normalizada) entre treino e avaliação."""
    train_hashes: set[str] = set()
    for record in train_records:
        for key in ("ai_input", "human_output"):
            raw = record.get(key)
            if isinstance(raw, str) and raw.strip():
                train_hashes.add(content_hash(raw))

    leaked_indices: list[int] = []
    for idx, record in enumerate(eval_records):
        for key in ("ai_input", "human_output"):
            raw = record.get(key)
            if isinstance(raw, str) and raw.strip() and content_hash(raw) in train_hashes:
                leaked_indices.append(idx)
                break

    eval_count = len(eval_records)
    overlap_count = len(leaked_indices)
    overlap_rate = round(overlap_count / eval_count, 4) if eval_count > 0 else 0.0
    return {
        "train_count": len(train_records),
        "eval_count": eval_count,
        "overlap_count": overlap_count,
        "overlap_rate": overlap_rate,
        "leaked_indices": leaked_indices,
    }


def _read_text_safe(path: Path) -> str | None:
    """Lê texto UTF-8 de um arquivo se ele existir; caso contrário retorna None."""
    if not path.is_file():
        return None
    return path.read_text(encoding="utf-8")


def _extract_pyproject_version(pyproject_text: str) -> str | None:
    """Extrai a versão declarada na seção ``[project]`` do ``pyproject.toml``."""
    in_project = False
    for line in pyproject_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            in_project = stripped == "[project]"
            continue
        if in_project:
            match = re.match(r'^version\s*=\s*"([^"]+)"$', stripped)
            if match:
                return match.group(1)
    return None


def _extract_init_version(init_text: str) -> str | None:
    """Extrai ``__version__`` de ``src/humanizador/__init__.py``."""
    match = re.search(r'^__version__\s*=\s*"([^"]+)"$', init_text, flags=re.MULTILINE)
    return match.group(1) if match else None


def _extract_modelfile_system(modelfile_text: str) -> str | None:
    """Extrai o bloco ``SYSTEM \"\"\"...\"\"\"`` do ``ollama/Modelfile``."""
    match = re.search(r'^SYSTEM\s+"""(.*?)"""$', modelfile_text, flags=re.MULTILINE | re.DOTALL)
    return match.group(1) if match else None


def _iter_scannable_files(directories: list[Path], suffixes: tuple[str, ...]) -> list[Path]:
    """Lista arquivos existentes nos diretórios alvo excluindo os módulos de auditoria."""
    files: list[Path] = []
    for directory in directories:
        if not directory.is_dir():
            continue
        for path in sorted(directory.rglob("*")):
            if path.is_file() and path.suffix in suffixes and path.name not in _EXCLUDED_SCAN_FILES:
                files.append(path)
    return files


def _check_pattern_in_files(files: list[Path], pattern: re.Pattern[str]) -> list[Path]:
    """Retorna os arquivos cujo conteúdo casa com ``pattern``."""
    hits: list[Path] = []
    for path in files:
        text = _read_text_safe(path)
        if text and pattern.search(text):
            hits.append(path)
    return hits


def _safe_load_jsonl(path: Path) -> tuple[list[dict[str, Any]] | None, str | None]:
    """Carrega JSONL capturando ausência de arquivo ou erros de schema."""
    if not path.is_file():
        return None, f"Arquivo não encontrado: {path}"
    try:
        return load_jsonl(path), None
    except ValueError as exc:
        return None, str(exc)


def _audit_preprocessing(repo_root: Path, dataset_path: Path) -> AuditCheck:
    """Pilar 1: Pré-processamento, limpeza, deduplicação e consistência factual."""
    filters_path = repo_root / "src/humanizador/filters.py"
    dataset_mod_path = repo_root / "src/humanizador/dataset.py"
    evidence: list[str] = []
    recommendations: list[str] = []
    missing_modules = [p for p in (filters_path, dataset_mod_path) if not p.is_file()]

    records, error = _safe_load_jsonl(dataset_path)
    if error is not None or records is None:
        return AuditCheck(
            pillar="preprocessing",
            title="1. Pré-processamento & Dados (Aula 2 ML)",
            status=STATUS_FAIL,
            summary=f"Dataset indisponível ou inválido: {dataset_path.name}",
            evidence=[error or f"Falha ao ler {dataset_path}"],
            recommendations=["Forneça um arquivo JSONL válido com campos ai_input/human_output."],
        )

    valid_pairs, report = validate_and_deduplicate_pairs(
        records,
        check_factual_consistency=True,
    )
    evidence.append(
        f"Dataset `{dataset_path.name}`: {report.valid_records}/{report.total_records} válidos, "
        f"{report.duplicate_records} duplicados, {report.rejected_records} rejeitados."
    )
    if report.rejection_reasons:
        evidence.append(f"Motivos de rejeição: {report.rejection_reasons}")
    if missing_modules:
        evidence.append(
            "Módulos ausentes: " + ", ".join(str(p.relative_to(repo_root)) for p in missing_modules)
        )
        recommendations.append("Restaure os módulos src/humanizador/filters.py e dataset.py.")
    else:
        evidence.append("Módulos filters.py e dataset.py presentes.")

    metrics = {
        "dataset_path": str(dataset_path),
        "valid_records": len(valid_pairs),
        **report.to_dict(),
    }

    if missing_modules or report.valid_records == 0:
        return AuditCheck(
            pillar="preprocessing",
            title="1. Pré-processamento & Dados (Aula 2 ML)",
            status=STATUS_FAIL,
            summary="Nenhum par válido ou módulos centrais ausentes.",
            evidence=evidence,
            recommendations=recommendations
            or ["Corrija os pares rejeitados para manter ao menos 1 registro válido."],
            metrics=metrics,
        )

    if report.duplicate_records > 0 or report.rejected_records > 0:
        recommendations.append(
            "Remova duplicatas e revise os registros rejeitados pelo filtro factual."
        )
        return AuditCheck(
            pillar="preprocessing",
            title="1. Pré-processamento & Dados (Aula 2 ML)",
            status=STATUS_WARN,
            summary=(
                f"{report.valid_records} válidos, mas há "
                f"{report.duplicate_records} duplicados e {report.rejected_records} rejeitados."
            ),
            evidence=evidence,
            recommendations=recommendations,
            metrics=metrics,
        )

    return AuditCheck(
        pillar="preprocessing",
        title="1. Pré-processamento & Dados (Aula 2 ML)",
        status=STATUS_PASS,
        summary=f"{report.valid_records}/{report.total_records} pares válidos, 0 duplicados e 0 rejeições.",
        evidence=evidence,
        metrics=metrics,
    )


def _audit_eda_and_balance(
    repo_root: Path,
    dataset_path: Path,
    test_path: Path,
) -> AuditCheck:
    """Pilar 2: EDA descritiva, detecção de outliers IQR, balanceamento e testes estatísticos."""
    evidence: list[str] = []
    recommendations: list[str] = []
    metrics: dict[str, Any] = {}

    records, _ = _safe_load_jsonl(dataset_path)
    test_records, _ = _safe_load_jsonl(test_path)
    imbalanced_found = False

    if records:
        ai_words = [float(count_words(str(r.get("ai_input", "")))) for r in records]
        eda_ai = compute_numeric_eda(ai_words)
        metrics["ai_input_words_eda"] = eda_ai
        evidence.append(
            f"EDA `{dataset_path.name}` (ai_input palavras): mediana={eda_ai['median']}, "
            f"IQR={eda_ai['iqr']}, outliers={eda_ai['iqr_outliers']}."
        )

        human_words = [
            float(count_words(str(r.get("human_output", ""))))
            for r in records
            if str(r.get("human_output", "")).strip()
        ]
        if human_words:
            eda_human = compute_numeric_eda(human_words)
            metrics["human_output_words_eda"] = eda_human
            ratios = [
                float(count_words(str(r.get("human_output", ""))))
                / float(count_words(str(r.get("ai_input", ""))))
                for r in records
                if count_words(str(r.get("ai_input", ""))) > 0
                and str(r.get("human_output", "")).strip()
            ]
            if ratios:
                eda_ratio = compute_numeric_eda(ratios)
                metrics["length_ratio_eda"] = eda_ratio
                evidence.append(
                    f"EDA length_ratio: mediana={eda_ratio['median']}, "
                    f"min={eda_ratio['min']}, max={eda_ratio['max']}, "
                    f"outliers={eda_ratio['iqr_outliers']}."
                )

        for field_name in ("style", "source"):
            balance = check_class_balance(records, field_name)
            metrics[f"dataset_balance_{field_name}"] = balance
            if balance["imbalanced"]:
                imbalanced_found = True
                evidence.append(
                    f"Desbalanceamento em `{dataset_path.name}` ({field_name}): "
                    f"razão max/min={balance['max_to_min_ratio']}."
                )
    else:
        evidence.append(f"Sem registros carregados de `{dataset_path.name}` para EDA.")

    if test_records:
        for field_name in ("expected_style", "category"):
            balance = check_class_balance(test_records, field_name)
            metrics[f"test_balance_{field_name}"] = balance
            if balance["imbalanced"]:
                imbalanced_found = True
                evidence.append(
                    f"Desbalanceamento em `{test_path.name}` ({field_name}): "
                    f"razão max/min={balance['max_to_min_ratio']}."
                )

    code_files = _iter_scannable_files(
        [repo_root / "src/humanizador", repo_root / "scripts"],
        (".py",),
    )
    stat_hits = _check_pattern_in_files(code_files, _STAT_TEST_PATTERN)
    eda_notebooks = [
        p
        for p in sorted((repo_root / "notebooks").glob("*.ipynb"))
        if "eda" in p.name.lower() or "analise" in p.name.lower()
    ]
    metrics["stat_test_files"] = [str(p.relative_to(repo_root)) for p in stat_hits]
    metrics["eda_notebooks"] = [str(p.relative_to(repo_root)) for p in eda_notebooks]

    if stat_hits:
        evidence.append(
            "Testes estatísticos encontrados em: "
            + ", ".join(str(p.relative_to(repo_root)) for p in stat_hits)
        )
    else:
        evidence.append(
            "Nenhum teste estatístico (Wilcoxon/bootstrap/t-test) encontrado em src/ ou scripts/."
        )
        recommendations.append(
            "Adicione teste estatístico pareado (ex.: Wilcoxon ou bootstrap) para validar ganhos entre versões."
        )

    if eda_notebooks:
        evidence.append(
            "Notebooks de EDA encontrados: "
            + ", ".join(str(p.relative_to(repo_root)) for p in eda_notebooks)
        )
    else:
        evidence.append("Nenhum notebook de EDA pós-filtro encontrado em notebooks/.")
        recommendations.append(
            "Crie um notebook/script de EDA pós-filtro (distribuições, quartis/IQR e correlações)."
        )

    if imbalanced_found:
        recommendations.append(
            "Rebalanceie classes/estilos sub-representados após a filtragem do dataset."
        )

    if imbalanced_found or not stat_hits or not eda_notebooks:
        return AuditCheck(
            pillar="eda_balance",
            title="2. EDA, Estatística & Balanceamento (Aula 4 / AV2 Q6)",
            status=STATUS_WARN,
            summary=(
                "EDA básica calculada, mas há lacuna em "
                + ", ".join(
                    label
                    for flag, label in (
                        (imbalanced_found, "balanceamento"),
                        (not stat_hits, "testes estatísticos"),
                        (not eda_notebooks, "notebook de EDA"),
                    )
                    if flag
                )
                + "."
            ),
            evidence=evidence,
            recommendations=recommendations,
            metrics=metrics,
        )

    return AuditCheck(
        pillar="eda_balance",
        title="2. EDA, Estatística & Balanceamento (Aula 4 / AV2 Q6)",
        status=STATUS_PASS,
        summary="Distribuição balanceada, EDA dedicada e testes estatísticos presentes.",
        evidence=evidence,
        metrics=metrics,
    )


def _audit_holdout_leakage(
    repo_root: Path,
    train_path: Path,
    test_path: Path,
) -> AuditCheck:
    """Pilar 3: Holdout independente e ausência de vazamento entre treino e avaliação."""
    train_records, train_err = _safe_load_jsonl(train_path)
    test_records, test_err = _safe_load_jsonl(test_path)
    if (
        train_err is not None
        or train_records is None
        or test_err is not None
        or test_records is None
    ):
        return AuditCheck(
            pillar="holdout_leakage",
            title="3. Holdout & Zero Data Leakage (AV1 Q3 / AV2 Q1)",
            status=STATUS_FAIL,
            summary="Splits de treino ou avaliação ausentes/inválidos.",
            evidence=[err for err in (train_err, test_err) if err],
            recommendations=["Garanta arquivos JSONL válidos para treino e teste."],
        )

    leakage = check_data_leakage(train_records, test_records)
    evidence = [
        f"Comparação `{train_path.name}` ({leakage['train_count']}) vs "
        f"`{test_path.name}` ({leakage['eval_count']}): "
        f"{leakage['overlap_count']} sobreposição(ões) ({leakage['overlap_rate'] * 100:.1f}%)."
    ]
    recommendations: list[str] = []

    train_nb_text = _read_text_safe(repo_root / _DEFAULT_TRAIN_NB_REL) or ""
    reuses_benchmark = (
        "benchmark_ptbr.jsonl" in train_nb_text
        and not _HOLDOUT_SEALED_PATTERN.search(train_nb_text)
    )
    small_eval = leakage["eval_count"] < 100
    metrics = {
        **leakage,
        "reuses_benchmark_without_sealed_test": reuses_benchmark,
        "small_eval_set": small_eval,
    }

    if leakage["overlap_count"] > 0:
        evidence.append(f"Índices vazados no conjunto de avaliação: {leakage['leaked_indices']}")
        recommendations.append(
            "Remova do conjunto de avaliação todos os textos presentes no conjunto de treino."
        )
        return AuditCheck(
            pillar="holdout_leakage",
            title="3. Holdout & Zero Data Leakage (AV1 Q3 / AV2 Q1)",
            status=STATUS_FAIL,
            summary=f"Vazamento detectado: {leakage['overlap_count']} registro(s) em comum.",
            evidence=evidence,
            recommendations=recommendations,
            metrics=metrics,
        )

    if small_eval:
        evidence.append(
            f"Conjunto de avaliação possui apenas {leakage['eval_count']} textos (< 100 recomendados)."
        )
        recommendations.append(
            "Construa um test set selado com >= 100 textos deduplicados contra o treino."
        )
    if reuses_benchmark:
        evidence.append(
            "`notebooks/02_treinar_unsloth_colab_pro.ipynb` referencia `benchmark_ptbr.jsonl` "
            "sem um conjunto `test_holdout`/`test_sealed` separado."
        )
        recommendations.append(
            "Separe dev set (seleção/rollback DPO) de test set selado (relatório final)."
        )

    if small_eval or reuses_benchmark:
        return AuditCheck(
            pillar="holdout_leakage",
            title="3. Holdout & Zero Data Leakage (AV1 Q3 / AV2 Q1)",
            status=STATUS_WARN,
            summary="0 vazamentos diretos, mas falta holdout selado (>= 100 textos) separado do dev set.",
            evidence=evidence,
            recommendations=recommendations,
            metrics=metrics,
        )

    return AuditCheck(
        pillar="holdout_leakage",
        title="3. Holdout & Zero Data Leakage (AV1 Q3 / AV2 Q1)",
        status=STATUS_PASS,
        summary=f"0 vazamentos e holdout robusto ({leakage['eval_count']} textos).",
        evidence=evidence,
        metrics=metrics,
    )


def _audit_optimization_repro(repo_root: Path) -> AuditCheck:
    """Pilar 4: Consistência de versões, seeds fixas, early stopping e ablação multi-seed."""
    evidence: list[str] = []
    recommendations: list[str] = []

    pyproject_text = _read_text_safe(repo_root / "pyproject.toml") or ""
    init_text = _read_text_safe(repo_root / "src/humanizador/__init__.py") or ""
    pyproject_ver = _extract_pyproject_version(pyproject_text)
    init_ver = _extract_init_version(init_text)
    version_mismatch = pyproject_ver != init_ver or pyproject_ver is None

    if version_mismatch:
        evidence.append(
            f"Versão divergente: pyproject.toml={pyproject_ver!r} vs __init__.py={init_ver!r}."
        )
        recommendations.append(
            "Sincronize `version` em pyproject.toml e `__version__` em __init__.py."
        )
    else:
        evidence.append(f"Versões sincronizadas: `{pyproject_ver}`.")

    train_nb_path = repo_root / _DEFAULT_TRAIN_NB_REL
    train_nb_text = _read_text_safe(train_nb_path)
    has_seed = bool(train_nb_text and _SEED_PATTERN.search(train_nb_text))
    has_early_stopping = bool(train_nb_text and "EarlyStoppingCallback" in train_nb_text)
    if train_nb_text is None:
        evidence.append(f"Notebook de treino não encontrado: {_DEFAULT_TRAIN_NB_REL}.")
        recommendations.append("Adicione ou aponte o notebook de treino para validar seeds.")
    else:
        evidence.append(
            f"Notebook `{_DEFAULT_TRAIN_NB_REL.name}`: seed={'ok' if has_seed else 'ausente'}, "
            f"EarlyStoppingCallback={'ok' if has_early_stopping else 'ausente'}."
        )
        if not has_seed:
            recommendations.append("Defina seed/random_state explícito no notebook de treino.")
        if not has_early_stopping:
            recommendations.append("Configure EarlyStoppingCallback para reduzir overfitting.")

    scan_targets = _iter_scannable_files(
        [repo_root / "notebooks", repo_root / "scripts"],
        (".ipynb", ".py"),
    )
    multi_seed_hits = _check_pattern_in_files(scan_targets, _MULTI_SEED_PATTERN)
    metrics = {
        "pyproject_version": pyproject_ver,
        "init_version": init_ver,
        "version_mismatch": version_mismatch,
        "has_seed": has_seed,
        "has_early_stopping": has_early_stopping,
        "multi_seed_or_ablation_files": [str(p.relative_to(repo_root)) for p in multi_seed_hits],
    }

    if version_mismatch or not has_seed:
        return AuditCheck(
            pillar="optimization_repro",
            title="4. Otimização, Seeds & Reprodutibilidade (Aula 8 ML / AV2 Q2)",
            status=STATUS_FAIL,
            summary="Falha de reprodutibilidade (versões divergentes ou seed ausente).",
            evidence=evidence,
            recommendations=recommendations,
            metrics=metrics,
        )

    if not multi_seed_hits or not has_early_stopping:
        if not multi_seed_hits:
            evidence.append("Nenhuma rotina de ablação ou execução multi-seed encontrada.")
            recommendations.append(
                "Execute ablação curta controlada em dev set (ex.: lr/rank/beta com 2+ seeds)."
            )
        return AuditCheck(
            pillar="optimization_repro",
            title="4. Otimização, Seeds & Reprodutibilidade (Aula 8 ML / AV2 Q2)",
            status=STATUS_WARN,
            summary="Versões e seed OK, mas falta ablação/busca sistemática multi-seed.",
            evidence=evidence,
            recommendations=recommendations,
            metrics=metrics,
        )

    evidence.append(
        "Ablação/multi-seed encontrada em: "
        + ", ".join(str(p.relative_to(repo_root)) for p in multi_seed_hits)
    )
    return AuditCheck(
        pillar="optimization_repro",
        title="4. Otimização, Seeds & Reprodutibilidade (Aula 8 ML / AV2 Q2)",
        status=STATUS_PASS,
        summary="Versões alinhadas, seed fixa, early stopping e ablação/multi-seed presentes.",
        evidence=evidence,
        metrics=metrics,
    )


def _audit_metrics_prompt_qa(repo_root: Path) -> AuditCheck:
    """Pilar 5: Sincronismo de prompts, gates de CI/segurança e métricas semânticas."""
    evidence: list[str] = []
    recommendations: list[str] = []
    has_failure = False

    hf_system_text = _read_text_safe(repo_root / "ollama/hf/system")
    modelfile_text = _read_text_safe(repo_root / "ollama/Modelfile")
    modelfile_system = _extract_modelfile_system(modelfile_text) if modelfile_text else None

    hf_matches = hf_system_text is not None and hf_system_text.strip() == SYSTEM_PROMPT
    modelfile_matches = modelfile_system is not None and modelfile_system == SYSTEM_PROMPT

    if hf_matches and modelfile_matches:
        evidence.append("SYSTEM_PROMPT sincronizado com `ollama/hf/system` e `ollama/Modelfile`.")
    else:
        has_failure = True
        if not hf_matches:
            evidence.append("Divergência ou ausência em `ollama/hf/system` vs SYSTEM_PROMPT.")
        if not modelfile_matches:
            evidence.append("Divergência ou ausência no bloco SYSTEM de `ollama/Modelfile`.")
        recommendations.append(
            "Sincronize SYSTEM_PROMPT, `ollama/hf/system` e `ollama/Modelfile` antes de publicar."
        )

    ci_text = _read_text_safe(repo_root / ".github/workflows/ci.yml") or ""
    ci_lower = ci_text.lower()
    missing_ci_tools = [tool for tool in ("ruff", "pytest", "gitleaks") if tool not in ci_lower]
    if missing_ci_tools:
        has_failure = True
        evidence.append(
            "Ausente no CI (`.github/workflows/ci.yml`): " + ", ".join(missing_ci_tools)
        )
        recommendations.append("Configure ruff, pytest e gitleaks em `.github/workflows/ci.yml`.")
    else:
        evidence.append("CI contém Ruff, Pytest e Gitleaks.")

    evaluate_text = _read_text_safe(repo_root / "src/humanizador/evaluate.py") or ""
    has_semantic_metric = bool(_SEMANTIC_METRIC_PATTERN.search(evaluate_text))
    metrics = {
        "hf_system_synced": hf_matches,
        "modelfile_system_synced": modelfile_matches,
        "missing_ci_tools": missing_ci_tools,
        "has_semantic_metric": has_semantic_metric,
    }

    if has_failure:
        return AuditCheck(
            pillar="metrics_prompt_qa",
            title="5. Métricas, Prompt Profissional & QA/CI (AV1 Q6 / AV2 QA)",
            status=STATUS_FAIL,
            summary="Falha de sincronismo de prompt ou gate de CI/segurança ausente.",
            evidence=evidence,
            recommendations=recommendations,
            metrics=metrics,
        )

    if not has_semantic_metric:
        evidence.append(
            "`src/humanizador/evaluate.py` não referencia métrica semântica (embeddings/NLI)."
        )
        recommendations.append(
            "Adicione avaliação semântica (ex.: bge-m3/cosine ou NLI) além das heurísticas atuais."
        )
        return AuditCheck(
            pillar="metrics_prompt_qa",
            title="5. Métricas, Prompt Profissional & QA/CI (AV1 Q6 / AV2 QA)",
            status=STATUS_WARN,
            summary="Prompt e CI OK, mas avaliação ainda depende apenas de heurísticas.",
            evidence=evidence,
            recommendations=recommendations,
            metrics=metrics,
        )

    evidence.append("Métrica semântica detectada em `src/humanizador/evaluate.py`.")
    return AuditCheck(
        pillar="metrics_prompt_qa",
        title="5. Métricas, Prompt Profissional & QA/CI (AV1 Q6 / AV2 QA)",
        status=STATUS_PASS,
        summary="Prompt sincronizado, CI completo e métrica semântica presente.",
        evidence=evidence,
        metrics=metrics,
    )


def _audit_architecture_slos(repo_root: Path) -> AuditCheck:
    """Pilar 6: Táticas de resiliência arquitetural e medição/documentação de SLOs."""
    evidence: list[str] = []
    recommendations: list[str] = []

    pipeline_text = _read_text_safe(repo_root / "src/humanizador/pipeline.py") or ""
    required_tactics = ("humanize_with_retry", "split_text_into_chunks", "_extract_last_sentence")
    missing_tactics = [tactic for tactic in required_tactics if tactic not in pipeline_text]

    if missing_tactics:
        evidence.append(
            "Táticas ausentes em `src/humanizador/pipeline.py`: " + ", ".join(missing_tactics)
        )
        recommendations.append(
            "Garanta retry, chunking e continuidade de contexto em `src/humanizador/pipeline.py`."
        )
    else:
        evidence.append(
            "Táticas de resiliência presentes (`humanize_with_retry`, "
            "`split_text_into_chunks`, `_extract_last_sentence`)."
        )

    slo_targets = [
        repo_root / "src/humanizador/pipeline.py",
        repo_root / "src/humanizador/evaluate.py",
    ]
    if (repo_root / "docs").is_dir():
        slo_targets.extend(sorted((repo_root / "docs").rglob("*.md")))
    slo_hits = _check_pattern_in_files(slo_targets, _SLO_PATTERN)

    metrics = {
        "missing_tactics": missing_tactics,
        "slo_files": [str(p.relative_to(repo_root)) for p in slo_hits],
    }

    if missing_tactics:
        return AuditCheck(
            pillar="architecture_slos",
            title="6. Arquitetura & SLOs Mensuráveis (Atributos de Qualidade)",
            status=STATUS_FAIL,
            summary="Táticas essenciais de resiliência ausentes no pipeline.",
            evidence=evidence,
            recommendations=recommendations,
            metrics=metrics,
        )

    if not slo_hits:
        evidence.append("Nenhuma medição ou documentação de SLO (p95/p99/retry_rate) encontrada.")
        recommendations.append(
            "Defina e meça SLOs formais (latência p50/p95 por chunk na T4/CPU e taxa de retry)."
        )
        return AuditCheck(
            pillar="architecture_slos",
            title="6. Arquitetura & SLOs Mensuráveis (Atributos de Qualidade)",
            status=STATUS_WARN,
            summary="Resiliência implementada, mas faltam SLOs medidos (p95/p99/retry_rate).",
            evidence=evidence,
            recommendations=recommendations,
            metrics=metrics,
        )

    evidence.append(
        "SLOs encontrados em: " + ", ".join(str(p.relative_to(repo_root)) for p in slo_hits)
    )
    return AuditCheck(
        pillar="architecture_slos",
        title="6. Arquitetura & SLOs Mensuráveis (Atributos de Qualidade)",
        status=STATUS_PASS,
        summary="Táticas de resiliência e métricas/documentação de SLO presentes.",
        evidence=evidence,
        metrics=metrics,
    )


def audit_repository(
    repo_root: Path,
    *,
    dataset_path: Path | None = None,
    train_path: Path | None = None,
    test_path: Path | None = None,
) -> AuditReport:
    """Executa a auditoria completa dos 6 pilares no repositório especificado."""
    resolved_root = repo_root.resolve()
    effective_dataset = (
        dataset_path.resolve() if dataset_path is not None else resolved_root / _DEFAULT_DATASET_REL
    )
    effective_train = (
        train_path.resolve() if train_path is not None else resolved_root / _DEFAULT_DATASET_REL
    )
    effective_test = (
        test_path.resolve()
        if test_path is not None
        else (
            resolved_root / _DEFAULT_TEST_REL
            if (resolved_root / _DEFAULT_TEST_REL).is_file()
            else resolved_root / _DEFAULT_DEV_REL
        )
    )

    checks = [
        _audit_preprocessing(resolved_root, effective_dataset),
        _audit_eda_and_balance(resolved_root, effective_dataset, effective_test),
        _audit_holdout_leakage(resolved_root, effective_train, effective_test),
        _audit_optimization_repro(resolved_root),
        _audit_metrics_prompt_qa(resolved_root),
        _audit_architecture_slos(resolved_root),
    ]
    return AuditReport(repo_root=str(resolved_root), checks=checks)


def _default_repo_root() -> Path:
    """Resolve a raiz padrão do projeto a partir deste módulo ou do cwd."""
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "pyproject.toml").is_file():
        return candidate
    return Path.cwd()


def build_parser() -> argparse.ArgumentParser:
    """Cria o parser de linha de comando para a auditoria do repositório."""
    parser = argparse.ArgumentParser(
        description=(
            "Audita o humanizador-ptbr-ml nos 6 pilares de ML, Prompt Engineering, "
            "QA/CI e Arquitetura/SLOs."
        )
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=_default_repo_root(),
        help="Diretório raiz do repositório a auditar.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Caminho opcional de dataset JSONL para pré-processamento e EDA.",
    )
    parser.add_argument(
        "--train",
        type=Path,
        default=None,
        help="Caminho opcional do split de treino para checagem de data leakage.",
    )
    parser.add_argument(
        "--test",
        type=Path,
        default=None,
        help="Caminho opcional do split de teste/avaliação para checagem de data leakage.",
    )
    parser.add_argument(
        "--format",
        dest="output_format",
        choices=("markdown", "json"),
        default="markdown",
        help="Formato de saída do relatório (markdown ou json).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Retorna código de saída 1 caso algum pilar apresente FAIL.",
    )
    parser.add_argument(
        "--fail-on-warn",
        action="store_true",
        help="Retorna código de saída 1 caso algum pilar apresente WARN ou FAIL.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Ponto de entrada CLI para executar a auditoria de boas práticas."""
    args = build_parser().parse_args(argv)
    report = audit_repository(
        args.repo_root,
        dataset_path=args.dataset,
        train_path=args.train,
        test_path=args.test,
    )
    if args.output_format == "json":
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(report.to_markdown())

    if args.fail_on_warn and (report.fail_count > 0 or report.warn_count > 0):
        return 1
    if args.strict and report.fail_count > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
