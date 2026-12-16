"""Coleta textos humanos públicos em PT-BR (Wikipédia CC BY-SA 4.0) já higienizados."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import requests
from tqdm import tqdm

from scripts.validar_dataset import limpar_texto, validar_texto_humano

WIKI_API_URL = "https://pt.wikipedia.org/w/api.php"
USER_AGENT = "humanizador-ptbr-ml/0.1 (https://github.com/Abraao-SPX/humanizador-ptbr-ml)"


def segmentar_em_blocos(texto: str, min_palavras: int = 130, max_palavras: int = 340) -> list[str]:
    """Agrupa parágrafos coesos em blocos dentro da janela alvo de palavras."""
    paragrafos = [p.strip() for p in limpar_texto(texto).split("\n\n") if p.strip()]
    blocos: list[str] = []
    atual: list[str] = []
    contagem = 0

    for paragrafo in paragrafos:
        if paragrafo.startswith("==") or len(paragrafo.split()) < 25:
            continue
        qtd = len(paragrafo.split())
        if contagem + qtd > max_palavras and atual:
            if contagem >= min_palavras:
                blocos.append("\n\n".join(atual))
            atual = [paragrafo]
            contagem = qtd
        else:
            atual.append(paragrafo)
            contagem += qtd

    if atual and contagem >= min_palavras:
        blocos.append("\n\n".join(atual))

    return blocos


def buscar_lote_wikipedia(session: requests.Session, quantidade: int = 20) -> list[dict]:
    """Busca artigos aleatórios do domínio principal da Wikipédia em Português."""
    params = {
        "action": "query",
        "format": "json",
        "generator": "random",
        "grnnamespace": 0,
        "grnlimit": min(quantidade, 20),
        "prop": "extracts|info",
        "explaintext": 1,
        "exsectionformat": "plain",
        "inprop": "url",
    }
    resp = session.get(WIKI_API_URL, params=params, timeout=20)
    resp.raise_for_status()
    paginas = resp.json().get("query", {}).get("pages", {})
    return list(paginas.values())


def coletar_wikipedia(
    saida: Path,
    alvo_blocos: int = 1000,
    min_palavras: int = 130,
    max_palavras: int = 340,
    pausa_segundos: float = 0.5,
) -> int:
    """Coleta blocos humanos limpos em PT-BR com atribuição CC BY-SA 4.0."""
    saida.parent.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    coletados = 0
    titulos_vistos: set[str] = set()

    with (
        saida.open("w", encoding="utf-8") as f,
        tqdm(total=alvo_blocos, desc="Coletando PT-BR") as pbar,
    ):
        while coletados < alvo_blocos:
            try:
                paginas = buscar_lote_wikipedia(session, quantidade=20)
            except requests.RequestException as exc:
                print(f"[aviso] Falha temporária na API da Wikipédia: {exc}")
                time.sleep(2.0)
                continue

            for pagina in paginas:
                titulo = pagina.get("title", "")
                extrato = pagina.get("extract", "")
                url = pagina.get("fullurl", "")
                if not extrato or titulo in titulos_vistos:
                    continue
                titulos_vistos.add(titulo)

                for bloco in segmentar_em_blocos(
                    extrato, min_palavras=min_palavras, max_palavras=max_palavras
                ):
                    ok, _ = validar_texto_humano(
                        bloco, min_palavras=min_palavras, max_palavras=max_palavras
                    )
                    if not ok:
                        continue
                    registro = {
                        "human": bloco,
                        "fonte": "wikipedia-pt",
                        "licenca": "CC BY-SA 4.0",
                        "titulo": titulo,
                        "url": url,
                    }
                    f.write(json.dumps(registro, ensure_ascii=False) + "\n")
                    coletados += 1
                    pbar.update(1)
                    if coletados >= alvo_blocos:
                        break
                if coletados >= alvo_blocos:
                    break

            time.sleep(pausa_segundos)

    return coletados


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Coleta blocos humanos limpos em PT-BR da Wikipédia."
    )
    parser.add_argument("--saida", type=Path, default=Path("data/raw/textos_humanos_ptbr.jsonl"))
    parser.add_argument("--alvo", type=int, default=1000, help="Número alvo de blocos limpos.")
    parser.add_argument("--min-palavras", type=int, default=130)
    parser.add_argument("--max-palavras", type=int, default=340)
    args = parser.parse_args()

    total = coletar_wikipedia(
        saida=args.saida,
        alvo_blocos=args.alvo,
        min_palavras=args.min_palavras,
        max_palavras=args.max_palavras,
    )
    print(f"Coleta concluída: {total} blocos limpos salvos em {args.saida}")


if __name__ == "__main__":
    main()
