"""Testes das melhorias dos 6 pilares: estatística, holdout, ablação, semântica e SLOs."""

from pathlib import Path

from humanizador.audit import check_class_balance, check_data_leakage
from humanizador.dataset import load_jsonl
from humanizador.evaluate import (
    evaluate_batch,
    evaluate_single_output,
    semantic_cosine_similarity,
)
from humanizador.filters import count_words, detect_non_ptbr_markers
from humanizador.pipeline import compute_slo_metrics, humanize_with_retry
from humanizador.stats import (
    format_eda_markdown,
    generate_eda_report,
    paired_bootstrap_test,
    pearson_correlation,
    wilcoxon_signed_rank_test,
)
from scripts.run_ablation_study import aggregate_seed_runs, build_ablation_matrix

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_wilcoxon_and_bootstrap_detect_significant_gain() -> None:
    baseline = [0.60, 0.62, 0.58, 0.61, 0.59, 0.63, 0.60, 0.57, 0.61, 0.62]
    candidate = [0.80, 0.83, 0.79, 0.82, 0.81, 0.84, 0.80, 0.78, 0.83, 0.82]

    w_res = wilcoxon_signed_rank_test(baseline, candidate)
    assert w_res["significant"] is True
    assert w_res["p_value"] < 0.05
    assert w_res["median_diff"] > 0.15

    b_res = paired_bootstrap_test(baseline, candidate, n_resamples=500, seed=42)
    assert b_res["significant"] is True
    assert b_res["ci_low"] > 0.0
    assert b_res["mean_diff"] > 0.15


def test_eda_report_and_pearson_correlation() -> None:
    assert pearson_correlation([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]) == 1.0
    records = load_jsonl(REPO_ROOT / "data" / "examples" / "sample_pairs.jsonl")
    eda = generate_eda_report(records)
    assert eda["total_records"] == 3
    assert eda["ai_input_words"]["count"] == 3
    markdown = format_eda_markdown(eda)
    assert "# Relatório de EDA e Balanceamento" in markdown
    assert "ai_input (palavras)" in markdown


def test_sealed_holdout_has_100_balanced_ptbr_texts_and_zero_leakage() -> None:
    holdout = load_jsonl(REPO_ROOT / "data" / "examples" / "test_holdout_ptbr.jsonl")
    sample = load_jsonl(REPO_ROOT / "data" / "examples" / "sample_pairs.jsonl")
    dev = load_jsonl(REPO_ROOT / "data" / "examples" / "benchmark_ptbr.jsonl")

    assert len(holdout) == 100
    balance = check_class_balance(holdout, "expected_style")
    assert balance["num_classes"] == 5
    assert balance["max_to_min_ratio"] == 1.0
    assert balance["imbalanced"] is False

    assert check_data_leakage(sample, holdout)["overlap_count"] == 0
    assert check_data_leakage(dev, holdout)["overlap_count"] == 0

    for item in holdout:
        text = str(item["ai_input"])
        assert count_words(text) >= 45
        assert detect_non_ptbr_markers(text) == []


def test_ablation_matrix_and_aggregation() -> None:
    runs = build_ablation_matrix(
        seeds=(42, 1337),
        lora_ranks=(16, 32),
        learning_rates=(1.5e-4,),
        dpo_betas=(0.1,),
    )
    assert len(runs) == 4
    fake_results = [
        {"lora_r": 16, "learning_rate": 1.5e-4, "dpo_beta": 0.1, "seed": 42, "pass_rate": 0.70},
        {"lora_r": 16, "learning_rate": 1.5e-4, "dpo_beta": 0.1, "seed": 1337, "pass_rate": 0.74},
        {"lora_r": 32, "learning_rate": 1.5e-4, "dpo_beta": 0.1, "seed": 42, "pass_rate": 0.82},
        {"lora_r": 32, "learning_rate": 1.5e-4, "dpo_beta": 0.1, "seed": 1337, "pass_rate": 0.86},
    ]
    agg = aggregate_seed_runs(fake_results)
    assert agg[0]["lora_r"] == 32
    assert agg[0]["mean"] == 0.84
    assert agg[0]["n_seeds"] == 2


def test_semantic_cosine_similarity_lexical_and_custom_embedder() -> None:
    src = "A pesquisa da USP em 2025 avaliou 320 pacientes e reduziu falhas em 40%."
    reordered = (
        "Em 2025, 320 pacientes participaram da pesquisa da USP com redução de 40% nas falhas."
    )
    unrelated = "O campeonato de futebol terminou com chuva intensa no estádio lotado."

    sim_related = semantic_cosine_similarity(src, reordered)
    sim_unrelated = semantic_cosine_similarity(src, unrelated)
    assert sim_related > sim_unrelated
    assert sim_related >= 0.6

    # Com embedding_fn customizado (simulando bge-m3)
    custom = semantic_cosine_similarity(
        src,
        reordered,
        embedding_fn=lambda text: [1.0, 0.0] if "USP" in text else [0.0, 1.0],
    )
    assert custom == 1.0

    single = evaluate_single_output(src, reordered)
    assert "semantic_similarity" in single
    batch = evaluate_batch([{"ai_input": src, "model_output": reordered}])
    assert batch["avg_semantic_similarity"] == single["semantic_similarity"]


def test_pipeline_emits_latency_and_computes_slo_metrics() -> None:
    text = "Em 2025, a equipe reduziu 20% das falhas com testes automatizados."

    def _gen(_prompt: str, _temp: float) -> str:
        return "Com testes automatizados, o time cortou em 20% as falhas ao longo de 2025."

    res1 = humanize_with_retry(text, _gen, max_attempts=2)
    assert res1["latency_ms"] >= 0.0
    assert res1["retry_triggered"] is False

    slos = compute_slo_metrics(
        [
            {
                "latency_ms": 100.0,
                "retry_triggered": False,
                "chunks": 1,
                "metrics": {"passed": True},
            },
            {
                "latency_ms": 200.0,
                "retry_triggered": True,
                "chunks": 2,
                "metrics": {"passed": True},
            },
            {
                "latency_ms": 500.0,
                "retry_triggered": False,
                "chunks": 1,
                "metrics": {"passed": False},
            },
        ]
    )
    assert slos["total_requests"] == 3
    assert slos["latency_p50_ms"] == 200.0
    assert slos["latency_p95_ms"] >= 400.0
    assert slos["retry_rate"] == round(1 / 3, 4)
    assert slos["pass_rate"] == round(2 / 3, 4)
