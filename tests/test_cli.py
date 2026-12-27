"""Testes unitários offline para os scripts CLI do repositório."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

from humanizador import cli as humanizar_cli
from scripts import evaluate_model, prepare_human_corpus, validate_dataset


def _make_clean_ptbr_text(marker: str) -> str:
    return (
        f"Durante o projeto {marker} realizado em 2025, a equipe acompanhou 120 indicadores "
        "de qualidade e publicou resultados claros toda semana. Os dados mostraram redução "
        "de 25% no retrabalho técnico após a revisão de processos internos. Além disso, "
        "os times passaram a registrar cada decisão em documentação objetiva e acessível "
        "para novos integrantes. A rotina ficou mais leve e os prazos de entrega ganharam "
        "previsibilidade real ao longo de todo o semestre. No fechamento do ciclo, a "
        "coordenação validou os números em conjunto com todas as áreas envolvidas e "
        "manteve o mesmo padrão nas etapas seguintes. Com isso, o ambiente colaborativo "
        "cresceu sem perder rigor técnico e sem aumentar o custo operacional da equipe."
    )


def test_prepare_human_corpus_cli_local_dir(tmp_path: Path) -> None:
    input_dir = tmp_path / "raw"
    input_dir.mkdir()
    text = _make_clean_ptbr_text("alfa")
    (input_dir / "doc1.txt").write_text(text, encoding="utf-8")
    (input_dir / "doc2_dup.txt").write_text(text, encoding="utf-8")
    output_path = tmp_path / "out" / "corpus.jsonl"

    rc = prepare_human_corpus.main(
        [
            "--input-dir",
            str(input_dir),
            "--output",
            str(output_path),
            "--min-words",
            "50",
            "--max-words",
            "250",
        ]
    )

    assert rc == 0
    lines = [
        json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines() if line
    ]
    assert len(lines) == 1
    assert lines[0]["source"].startswith("local:")
    assert "human_output" in lines[0]


def test_validate_dataset_cli_dry_run_and_export(tmp_path: Path) -> None:
    input_path = tmp_path / "pairs.jsonl"
    out_dir = tmp_path / "splits"
    pair1 = {
        "ai_input": _make_clean_ptbr_text("beta"),
        "human_output": (
            "No trabalho beta feito em 2025, o time mediu 120 indicadores e divulgou "
            "balanços diretos semanalmente. Depois de ajustar processos internos, o "
            "retrabalho caiu 25%. Cada escolha passou a ficar registrada em guias curtos "
            "que ajudam quem chega agora. As entregas ficaram mais previsíveis e o dia a "
            "dia ganhou fôlego durante o semestre inteiro. No fim do ciclo, todos os "
            "setores conferiram os resultados juntos e mantiveram o padrão nas fases "
            "posteriores. A colaboração avançou com rigor técnico e custo controlado."
        ),
        "source": "teste:1",
    }
    pair2 = {
        "ai_input": _make_clean_ptbr_text("gama"),
        "human_output": (
            "No ciclo gama de 2025, a equipe acompanhou 120 métricas e soltou relatórios "
            "semanais claros. Após revisar fluxos internos, o retrabalho encolheu 25%. "
            "As decisões viraram notas objetivas fáceis de consultar por novos colegas. "
            "Os prazos ganharam constância e a rotina ficou bem mais tranquila durante o "
            "semestre. Ao encerrar a etapa, as áreas validaram os números em conjunto e "
            "sustentaram o ritmo nas fases seguintes. O grupo evoluiu com firmeza técnica "
            "e sem elevar os custos operacionais."
        ),
        "source": "teste:2",
    }
    input_path.write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in (pair1, pair2)) + "\n",
        encoding="utf-8",
    )

    rc_dry = validate_dataset.main(
        [
            "--input",
            str(input_path),
            "--output-dir",
            str(out_dir),
            "--min-words",
            "50",
            "--dry-run",
        ]
    )
    assert rc_dry == 0
    assert not out_dir.exists()

    rc_export = validate_dataset.main(
        [
            "--input",
            str(input_path),
            "--output-dir",
            str(out_dir),
            "--min-words",
            "50",
        ]
    )
    assert rc_export == 0
    assert (out_dir / "train.jsonl").is_file()
    assert (out_dir / "eval.jsonl").is_file()


def test_evaluate_model_cli_predictions_field_and_report(tmp_path: Path) -> None:
    input_path = tmp_path / "eval_in.jsonl"
    report_path = tmp_path / "report.json"
    record = {
        "ai_input": "Em 2025, 1.500 empresas aumentaram a eficiência em 20 %.",
        "model_output": "Ao longo de 2025, 1500 empresas elevaram a eficiência em 20%.",
    }
    input_path.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")

    rc = evaluate_model.main(
        [
            "--input",
            str(input_path),
            "--predictions-field",
            "model_output",
            "--report",
            str(report_path),
        ]
    )

    assert rc == 0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["total"] == 1
    assert report["passed"] == 1
    assert report["hallucinated_numbers_rate"] == 0.0


def test_humanizar_cli_text_txt_and_jsonl_resume(tmp_path: Path, capsys) -> None:
    input_txt = tmp_path / "entrada.txt"
    input_txt.write_text("Em 2025, a taxa caiu 10%.", encoding="utf-8")
    out_txt = tmp_path / "saida.txt"

    calls: list[dict[str, object]] = []

    def fake_ollama(
        ai_input: str,
        model: str = "humanizador-ptbr",
        host: str = "http://localhost:11434",
        timeout: int = 120,
        temperature: float | None = None,
        num_ctx: int | None = None,
        max_retries: int = 3,
        retry_backoff: float = 1.0,
    ) -> str:
        calls.append(
            {
                "ai_input": ai_input,
                "num_ctx": num_ctx,
                "max_retries": max_retries,
            }
        )
        return f"Reescrito ({ai_input})"

    with patch.object(humanizar_cli, "generate_ollama", side_effect=fake_ollama):
        rc_text = humanizar_cli.main(
            [
                "--text",
                "Em 2025, 10% subiu.",
                "--num-ctx",
                "4096",
                "--network-retries",
                "2",
            ]
        )
        assert rc_text == 0
        assert "Reescrito" in capsys.readouterr().out
        assert calls[-1]["num_ctx"] == 4096
        assert calls[-1]["max_retries"] == 2

        rc_file = humanizar_cli.main(
            [
                "--input",
                str(input_txt),
                "--output",
                str(out_txt),
                "--carry-context",
            ]
        )
        assert rc_file == 0
        assert out_txt.is_file()

        # Modo --resume em lote .jsonl: ignora o item 0 já salvo e processa apenas o item 1
        in_jsonl = tmp_path / "batch.jsonl"
        out_jsonl = tmp_path / "batch_out.jsonl"
        in_jsonl.write_text(
            "\n".join(
                [
                    json.dumps({"id": 0, "ai_input": "Item zero 2025."}, ensure_ascii=False),
                    json.dumps({"id": 1, "ai_input": "Item um 2026."}, ensure_ascii=False),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        out_jsonl.write_text(
            json.dumps(
                {"id": 0, "ai_input": "Item zero 2025.", "humanized_output": "Já pronto."},
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )

        calls.clear()
        rc_resume = humanizar_cli.main(
            [
                "--input",
                str(in_jsonl),
                "--output",
                str(out_jsonl),
                "--resume",
                "--max-attempts",
                "1",
            ]
        )
        assert rc_resume == 0
        assert len(calls) == 1
        assert "Item um 2026" in str(calls[0]["ai_input"])

        saved = [
            json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line
        ]
        assert len(saved) == 2
        assert saved[0]["humanized_output"] == "Já pronto."
        assert saved[1]["id"] == 1
    assert sys.modules["scripts.evaluate_model"] is evaluate_model
