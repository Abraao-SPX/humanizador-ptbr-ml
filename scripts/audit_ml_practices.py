"""Wrapper compatível para a CLI de auditoria (`humanizar-auditar`)."""

from humanizador.audit import build_parser, main

__all__ = ["build_parser", "main"]

if __name__ == "__main__":
    raise SystemExit(main())
