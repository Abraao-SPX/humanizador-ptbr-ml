"""Testes de sincronismo entre prompts, Modelfile, arquivos HF/Ollama, Model Card e CLI."""

import json
import re
import subprocess
import sys
from pathlib import Path

from humanizador.cli import build_parser
from humanizador.prompts import SYSTEM_PROMPT

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELFILE_PATH = REPO_ROOT / "ollama" / "Modelfile"
HF_SYSTEM_PATH = REPO_ROOT / "ollama" / "hf" / "system"
HF_TEMPLATE_PATH = REPO_ROOT / "ollama" / "hf" / "template"
HF_PARAMS_PATH = REPO_ROOT / "ollama" / "hf" / "params"
MODEL_CARD_PATH = REPO_ROOT / "docs" / "HF_MODEL_CARD.md"
PUBLISH_SCRIPT_PATH = REPO_ROOT / "scripts" / "publish_hf_metadata.py"


def _extract_triple_quoted_block(text: str, directive: str) -> str:
    pattern = rf'^{directive}\s+"""(.*?)"""$'
    match = re.search(pattern, text, flags=re.MULTILINE | re.DOTALL)
    assert match is not None, f"Bloco {directive} não encontrado em ollama/Modelfile"
    return match.group(1)


def _parse_modelfile_parameters(text: str) -> dict[str, object]:
    params: dict[str, object] = {}
    stops: list[str] = []
    for line in text.splitlines():
        match = re.match(r"^PARAMETER\s+(\S+)\s+(.+)$", line.strip())
        if not match:
            continue
        key, raw_value = match.group(1), match.group(2).strip()
        if key == "stop":
            stops.append(json.loads(raw_value))
        elif re.fullmatch(r"-?\d+", raw_value):
            params[key] = int(raw_value)
        else:
            params[key] = float(raw_value)
    if stops:
        params["stop"] = stops
    return params


def _parse_yaml_frontmatter_keys(markdown_text: str) -> dict[str, object]:
    """Parser simples e sem dependências externas para validar o frontmatter YAML."""
    assert markdown_text.startswith("---\n"), "Frontmatter YAML ausente no início do Model Card."
    end_idx = markdown_text.find("\n---\n", 4)
    assert end_idx != -1, "Fechamento '---' do frontmatter YAML não encontrado."
    raw = markdown_text[4:end_idx]

    data: dict[str, object] = {}
    current_key: str | None = None
    for line in raw.splitlines():
        if not line.strip():
            continue
        if line.startswith("- "):
            assert current_key is not None, f"Item de lista sem chave no YAML: {line!r}"
            existing = data[current_key]
            assert isinstance(existing, list)
            existing.append(line[2:].strip())
        else:
            assert ":" in line, f"Linha inválida no frontmatter YAML: {line!r}"
            key, val = line.split(":", 1)
            current_key = key.strip()
            val = val.strip()
            data[current_key] = val if val else []
    return data


def test_hf_system_matches_prompt() -> None:
    assert HF_SYSTEM_PATH.read_text(encoding="utf-8").strip() == SYSTEM_PROMPT


def test_modelfile_system_matches_prompt() -> None:
    modelfile_text = MODELFILE_PATH.read_text(encoding="utf-8")
    system_block = _extract_triple_quoted_block(modelfile_text, "SYSTEM")
    assert system_block == SYSTEM_PROMPT


def test_modelfile_template_matches_hf_template() -> None:
    modelfile_text = MODELFILE_PATH.read_text(encoding="utf-8")
    template_block = _extract_triple_quoted_block(modelfile_text, "TEMPLATE")
    hf_template = HF_TEMPLATE_PATH.read_text(encoding="utf-8")
    assert template_block == hf_template


def test_hf_params_matches_modelfile_parameters() -> None:
    modelfile_text = MODELFILE_PATH.read_text(encoding="utf-8")
    modelfile_params = _parse_modelfile_parameters(modelfile_text)
    hf_params = json.loads(HF_PARAMS_PATH.read_text(encoding="utf-8"))
    assert hf_params == modelfile_params
    assert set(hf_params) == {
        "temperature",
        "top_p",
        "top_k",
        "repeat_penalty",
        "num_ctx",
        "stop",
    }


def test_modelfile_references_v6_gguf() -> None:
    modelfile_text = MODELFILE_PATH.read_text(encoding="utf-8")
    from_lines = [
        line.strip() for line in modelfile_text.splitlines() if line.strip().startswith("FROM ")
    ]
    assert from_lines == ["FROM ./Qwen3-8B-v6.Q8_0.gguf"]
    assert "humanizador-ptbr-q4_k_m.gguf" not in modelfile_text


def test_model_card_frontmatter_is_valid() -> None:
    frontmatter = _parse_yaml_frontmatter_keys(MODEL_CARD_PATH.read_text(encoding="utf-8"))
    required_keys = {
        "license",
        "language",
        "base_model",
        "tags",
        "library_name",
        "pipeline_tag",
        "datasets",
    }
    assert required_keys.issubset(frontmatter.keys())
    assert frontmatter["license"] == "apache-2.0"
    assert frontmatter["base_model"] == "Qwen/Qwen3-8B"
    assert frontmatter["library_name"] == "gguf"
    assert frontmatter["pipeline_tag"] == "text-generation"
    assert isinstance(frontmatter["datasets"], list) and len(frontmatter["datasets"]) >= 3
    assert isinstance(frontmatter["tags"], list) and "brazilian-portuguese" in frontmatter["tags"]


def test_cli_build_parser_supports_text_and_metrics() -> None:
    parser = build_parser()
    args = parser.parse_args(["--text", "Teste rápido.", "--show-metrics", "--max-attempts", "2"])
    assert args.text == "Teste rápido."
    assert args.show_metrics is True
    assert args.max_attempts == 2


def test_publish_hf_metadata_dry_run() -> None:
    completed = subprocess.run(
        [sys.executable, str(PUBLISH_SCRIPT_PATH), "--dry-run"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    for target in ("-> system", "-> template", "-> params", "-> Modelfile", "-> README.md"):
        assert target in completed.stdout
