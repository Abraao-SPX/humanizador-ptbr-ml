"""Publica arquivos leves de configuração e Model Card no Hugging Face Hub."""

import argparse
import getpass
import os
import sys
from pathlib import Path

DEFAULT_REPO_ID = "Abraao-SPX/humanizador-ptbr-qwen3-8b-gguf"
DEFAULT_COMMIT_MESSAGE = "feat(hf): sincroniza system, template, params, Modelfile e Model Card"
REPO_ROOT = Path(__file__).resolve().parents[1]

HF_METADATA_FILES: list[tuple[Path, str]] = [
    (REPO_ROOT / "ollama" / "hf" / "system", "system"),
    (REPO_ROOT / "ollama" / "hf" / "template", "template"),
    (REPO_ROOT / "ollama" / "hf" / "params", "params"),
    (REPO_ROOT / "ollama" / "Modelfile", "Modelfile"),
    (REPO_ROOT / "docs" / "HF_MODEL_CARD.md", "README.md"),
]


def build_parser() -> argparse.ArgumentParser:
    """Constrói o parser de argumentos para publicação de metadados no Hugging Face."""
    parser = argparse.ArgumentParser(
        description=(
            "Publica apenas os 5 arquivos leves (system, template, params, Modelfile e README.md) "
            "no repositório do Hugging Face Hub sem reenviar arquivos GGUF."
        )
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default=DEFAULT_REPO_ID,
        help=f"ID do repositório no Hugging Face (padrão: {DEFAULT_REPO_ID}).",
    )
    parser.add_argument(
        "--commit-message",
        type=str,
        default=DEFAULT_COMMIT_MESSAGE,
        help="Mensagem de commit usada nos uploads.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Valida os arquivos locais e exibe o plano de upload sem acessar a API.",
    )
    return parser


def validate_metadata_files() -> list[tuple[Path, str]]:
    """Garante que todos os 5 arquivos locais existem antes do upload."""
    missing = [str(local) for local, _ in HF_METADATA_FILES if not local.is_file()]
    if missing:
        raise FileNotFoundError(
            "Arquivos obrigatórios ausentes para publicação no Hugging Face:\n- "
            + "\n- ".join(missing)
        )
    return HF_METADATA_FILES


def main(argv: list[str] | None = None) -> int:
    """Valida e envia (ou simula) os metadados nativos HF ↔ Ollama."""
    args = build_parser().parse_args(argv)
    files = validate_metadata_files()

    if args.dry_run:
        print(f"[DRY-RUN] Repositório alvo: https://huggingface.co/{args.repo_id}")
        print(f"[DRY-RUN] Mensagem de commit: {args.commit_message}")
        for local_path, remote_path in files:
            size_bytes = local_path.stat().st_size
            print(
                f"[DRY-RUN] {local_path.relative_to(REPO_ROOT)} -> {remote_path} ({size_bytes} B)"
            )
        return 0

    try:
        from huggingface_hub import HfApi
    except ImportError:
        print(
            "Erro: pacote 'huggingface_hub' não encontrado. "
            "Instale com: pip install huggingface_hub",
            file=sys.stderr,
        )
        return 1

    hf_token = os.getenv("HF_TOKEN")
    if not hf_token:
        hf_token = getpass.getpass("Cole seu HF_TOKEN (permissão Write): ").strip()
    if not hf_token:
        print("Erro: HF_TOKEN vazio. Operação cancelada.", file=sys.stderr)
        return 1

    api = HfApi(token=hf_token)
    api.create_repo(repo_id=args.repo_id, repo_type="model", exist_ok=True, private=False)

    for local_path, remote_path in files:
        print(f"Enviando {local_path.relative_to(REPO_ROOT)} -> {remote_path}...")
        api.upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=remote_path,
            repo_id=args.repo_id,
            repo_type="model",
            commit_message=args.commit_message,
        )

    print(f"\nMetadados publicados com sucesso em: https://huggingface.co/{args.repo_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
