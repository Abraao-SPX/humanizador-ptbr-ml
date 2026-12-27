"""Wrapper compatível para a CLI de humanização (`humanizar`)."""

from humanizador.cli import _print_metrics, build_parser, main

__all__ = ["_print_metrics", "build_parser", "main"]

if __name__ == "__main__":
    raise SystemExit(main())
