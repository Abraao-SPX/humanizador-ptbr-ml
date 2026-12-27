"""Testes unitários e de integração do auditor contínuo de ML, QA e Arquitetura."""

import json
import subprocess
import sys
from pathlib import Path

from humanizador.audit import (
    STATUS_FAIL,
    audit_repository,
    check_class_balance,
    check_data_leakage,
    compute_numeric_eda,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
AUDIT_SCRIPT = REPO_ROOT / "scripts" / "audit_ml_practices.py"
EXPECTED_PILLARS = {
    "preprocessing",
    "eda_balance",
    "holdout_leakage",
    "optimization_repro",
    "metrics_prompt_qa",
    "architecture_slos",
}


def test_compute_numeric_eda_detects_iqr_outlier() -> None:
    assert compute_numeric_eda([]) == {"count": 0}

    single = compute_numeric_eda([42.0])
    assert single["count"] == 1
    assert single["median"] == 42.0
    assert single["iqr"] == 0.0
    assert single["iqr_outliers"] == 0

    stats = compute_numeric_eda([10.0, 11.0, 12.0, 12.0, 13.0, 14.0, 100.0])
    assert stats["count"] == 7
    assert stats["median"] == 12.0
    assert stats["q1"] == 11.5
    assert stats["q3"] == 13.5
    assert stats["iqr"] == 2.0
    assert stats["iqr_outliers"] >= 1


def test_check_class_balance_balanced_vs_imbalanced() -> None:
    balanced_records = [{"style": "a"} for _ in range(10)] + [{"style": "b"} for _ in range(10)]
    balanced = check_class_balance(balanced_records, "style")
    assert balanced["num_classes"] == 2
    assert balanced["max_to_min_ratio"] == 1.0
    assert balanced["imbalanced"] is False

    imbalanced_records = [{"style": "a"} for _ in range(19)] + [{"style": "b"}]
    imbalanced = check_class_balance(imbalanced_records, "style")
    assert imbalanced["num_classes"] == 2
    assert imbalanced["max_to_min_ratio"] == 19.0
    assert imbalanced["imbalanced"] is True


def test_check_data_leakage_detects_overlap() -> None:
    train = [{"ai_input": "Texto original de treino.", "human_output": "Saída de treino."}]
    disjoint_eval = [{"ai_input": "Texto completamente diferente de avaliação."}]
    clean = check_data_leakage(train, disjoint_eval)
    assert clean["overlap_count"] == 0
    assert clean["leaked_indices"] == []

    leaked_eval = [{"ai_input": "  texto   ORIGINAL de treino.  "}]
    leaked = check_data_leakage(train, leaked_eval)
    assert leaked["overlap_count"] == 1
    assert leaked["overlap_rate"] == 1.0
    assert leaked["leaked_indices"] == [0]


def test_audit_repository_current_project_runs_cleanly() -> None:
    report = audit_repository(REPO_ROOT)
    assert {check.pillar for check in report.checks} == EXPECTED_PILLARS
    assert report.fail_count == 0

    markdown = report.to_markdown()
    assert "| Pilar | Status | Resumo |" in markdown
    for pillar in EXPECTED_PILLARS:
        assert pillar in markdown

    serialized = json.dumps(report.to_dict(), ensure_ascii=False)
    parsed = json.loads(serialized)
    assert parsed["overall_status"] == report.overall_status
    assert len(parsed["checks"]) == 6


def test_audit_repository_flags_leakage_and_prompt_drift_as_fail(tmp_path: Path) -> None:
    shared_text = (
        "Este texto de exemplo possui palavras suficientes para validar o fluxo de auditoria "
        "automatizada em português brasileiro sem erros de schema ou vazamento silencioso entre "
        "os conjuntos utilizados no pipeline de avaliação e de treinamento do modelo em 2026."
    )
    data_dir = tmp_path / "data" / "examples"
    data_dir.mkdir(parents=True)
    pair_line = json.dumps(
        {
            "ai_input": shared_text,
            "human_output": shared_text,
            "source": "teste",
            "style": "academico",
        },
        ensure_ascii=False,
    )
    (data_dir / "sample_pairs.jsonl").write_text(pair_line + "\n", encoding="utf-8")
    (data_dir / "benchmark_ptbr.jsonl").write_text(pair_line + "\n", encoding="utf-8")

    (tmp_path / "ollama" / "hf").mkdir(parents=True)
    (tmp_path / "ollama" / "hf" / "system").write_text("prompt divergente", encoding="utf-8")
    (tmp_path / "ollama" / "Modelfile").write_text('SYSTEM """outro prompt"""\n', encoding="utf-8")

    report = audit_repository(tmp_path)
    by_pillar = {check.pillar: check for check in report.checks}
    assert by_pillar["holdout_leakage"].status == STATUS_FAIL
    assert by_pillar["metrics_prompt_qa"].status == STATUS_FAIL


def test_audit_cli_script_json_output() -> None:
    proc = subprocess.run(
        [sys.executable, str(AUDIT_SCRIPT), "--format", "json", "--strict"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    payload = json.loads(proc.stdout)
    assert "overall_status" in payload
    assert len(payload["checks"]) == 6
