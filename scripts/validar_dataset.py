"""Validação, higienização e split treino/validação de datasets PT-BR."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import random
import re
from pathlib import Path

SYSTEM_PROMPT_PTBR = (
    "Você é um editor especializado em reescrever textos gerados por IA para um "
    "Português do Brasil natural, fluido e claro. Preserve integralmente todos os "
    "fatos, nomes, números e argumentos originais, sem inventar informações e sem "
    "responder em outro idioma."
)

# Marcadores lexicais fortes de Português Europeu (PT-PT)
MARCADORES_PTPT = {
    "connosco",
    "blogue",
    "projecto",
    "projectos",
    "ónus",
    "facto",
    "factos",
    "autocarro",
    "telemóvel",
    "telemóveis",
    "ecrã",
    "ecrãs",
    "ficheiro",
    "ficheiros",
    "utilizador",
    "utilizadores",
    "descarregar",
    "equipa",
    "equipas",
    "registo",
    "registos",
    "freguesia",
    "concelho",
    "actores",
    "actrizes",
    "câmara municipal",
    "encarregados de educação",
    "pequeno-almoço",
    "comboio",
    "comboios",
    "rapariga",
    "desporto",
}

# Padrões comuns de vazamento de espanhol, francês ou inglês
PADROES_OUTRO_IDIOMA = [
    re.compile(r"\b(the|however|therefore|furthermore|moreover|although|because|which)\b", re.I),
    re.compile(r"\b(fue|según|también|entonces|mientras|porque|donde|palabra|estudio)\b", re.I),
    re.compile(r"\b(pauvreté|l'avenir|pourquoi|cependant|beaucoup|toujours|avec|dans ce)\b", re.I),
]

RE_CITACAO_WIKI = re.compile(r"\[\s*(?:\d+|nota\s*\d+|carece de fontes)\s*\]", re.I)
RE_URL = re.compile(r"https?://\S+|www\.\S+", re.I)
RE_ESPACOS = re.compile(r"[ \t]+")
RE_QUEBRAS = re.compile(r"\n{3,}")


def limpar_texto(texto: str) -> str:
    """Remove entidades HTML, citações numéricas, URLs e espaços anômalos."""
    if not texto:
        return ""
    limpo = html.unescape(texto)
    limpo = RE_CITACAO_WIKI.sub("", limpo)
    limpo = RE_URL.sub("", limpo)
    limpo = limpo.replace("\r\n", "\n").replace("\r", "\n")
    limpo = "\n".join(RE_ESPACOS.sub(" ", linha).strip() for linha in limpo.split("\n"))
    limpo = RE_QUEBRAS.sub("\n\n", limpo)
    return limpo.strip()


def contem_marcadores_ptpt(texto: str) -> bool:
    """Identifica marcadores lexicais fortes de Português de Portugal."""
    texto_lower = texto.lower()
    for termo in MARCADORES_PTPT:
        if " " in termo:
            if termo in texto_lower:
                return True
        elif re.search(rf"\b{re.escape(termo)}\b", texto_lower):
            return True
    return False


def contem_outro_idioma(texto: str, limite_ocorrencias: int = 3) -> bool:
    """Detecta vazamento relevante de inglês, espanhol ou francês."""
    ocorrencias = 0
    for padrao in PADROES_OUTRO_IDIOMA:
        ocorrencias += len(padrao.findall(texto))
        if ocorrencias >= limite_ocorrencias:
            return True
    return False


def estimar_tokens(texto: str) -> int:
    """Estimativa conservadora de tokens BPE para Português (~1.35 token/palavra)."""
    palavras = len(texto.split())
    return int(palavras * 1.35) + 1


def validar_texto_humano(
    texto: str,
    min_palavras: int = 80,
    max_palavras: int = 420,
) -> tuple[bool, str]:
    """Valida se um texto humano está limpo, completo e em PT-BR."""
    limpo = limpar_texto(texto)
    if not limpo:
        return False, "texto_vazio"

    palavras = len(limpo.split())
    if palavras < min_palavras:
        return False, f"muito_curto ({palavras} palavras)"
    if palavras > max_palavras:
        return False, f"muito_longo ({palavras} palavras)"

    if limpo[-1] not in ".!?»\"')":
        return False, "frase_truncada"

    if contem_marcadores_ptpt(limpo):
        return False, "marcador_ptpt"

    if contem_outro_idioma(limpo):
        return False, "outro_idioma"

    if re.search(r"&[a-z]{2,8};|<\/?[a-z]+>", limpo, re.I):
        return False, "residuo_html"

    return True, "ok"


def validar_par(
    texto_ia: str,
    texto_humano: str,
    min_palavras: int = 80,
    max_palavras: int = 420,
    max_tokens_total: int = 1800,
) -> tuple[bool, str]:
    """Valida um par (entrada IA, saída humana) quanto à qualidade e janela de contexto."""
    ia_limpo = limpar_texto(texto_ia)
    hum_limpo = limpar_texto(texto_humano)

    ok_hum, motivo = validar_texto_humano(
        hum_limpo, min_palavras=min_palavras, max_palavras=max_palavras
    )
    if not ok_hum:
        return False, f"humano_{motivo}"

    if not ia_limpo:
        return False, "ia_vazio"

    palavras_ia = len(ia_limpo.split())
    palavras_hum = len(hum_limpo.split())
    razao = palavras_hum / max(palavras_ia, 1)
    if razao < 0.55 or razao > 1.85:
        return False, f"proporcao_invalida ({razao:.2f})"

    if contem_outro_idioma(ia_limpo):
        return False, "ia_outro_idioma"

    tokens_totais = (
        estimar_tokens(SYSTEM_PROMPT_PTBR) + estimar_tokens(ia_limpo) + estimar_tokens(hum_limpo)
    )
    if tokens_totais > max_tokens_total:
        return False, f"excede_janela ({tokens_totais} tokens)"

    if ia_limpo.lower() == hum_limpo.lower():
        return False, "identico_entrada_saida"

    return True, "ok"


def construir_exemplo_chat(texto_ia: str, texto_humano: str, tom: str = "natural") -> dict:
    """Formata um par validado no padrão messages (compatível com Qwen2.5/Llama-3.1)."""
    instrucao_tom = {
        "natural": "Reescreva o texto abaixo em Português do Brasil natural e fluido, mantendo todos os fatos:",
        "academico": "Reescreva o texto abaixo em Português do Brasil claro, natural e com tom acadêmico acessível, mantendo todos os fatos:",
        "casual": "Reescreva o texto abaixo em Português do Brasil leve e conversacional, mantendo todos os fatos:",
    }.get(
        tom,
        "Reescreva o texto abaixo em Português do Brasil natural e fluido, mantendo todos os fatos:",
    )

    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT_PTBR},
            {"role": "user", "content": f"{instrucao_tom}\n\n{limpar_texto(texto_ia)}"},
            {"role": "assistant", "content": limpar_texto(texto_humano)},
        ]
    }


def _hash_normalizado(texto: str) -> str:
    normalizado = re.sub(r"\W+", "", texto.lower())
    return hashlib.sha256(normalizado.encode("utf-8")).hexdigest()


def deduplicar_e_dividir(
    registros: list[dict],
    eval_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    """Remove duplicatas pela saída humana e divide de forma determinística em treino/validação."""
    vistos: set[str] = set()
    unicos: list[dict] = []

    for item in registros:
        mensagens = item.get("messages", [])
        saida = next((m["content"] for m in mensagens if m.get("role") == "assistant"), "")
        chave = _hash_normalizado(saida)
        if chave and chave not in vistos:
            vistos.add(chave)
            unicos.append(item)

    rng = random.Random(seed)
    rng.shuffle(unicos)

    if len(unicos) < 2:
        return unicos, []

    qtd_eval = max(1, int(round(len(unicos) * eval_ratio)))
    qtd_eval = min(qtd_eval, len(unicos) - 1)
    return unicos[qtd_eval:], unicos[:qtd_eval]


def processar_arquivo(
    entrada: Path,
    saida_dir: Path,
    min_palavras: int = 80,
    max_palavras: int = 420,
    max_tokens_total: int = 1800,
    eval_ratio: float = 0.1,
    seed: int = 42,
) -> dict[str, int]:
    """Lê um JSONL de pares brutos, filtra, deduplica e grava train.jsonl e eval.jsonl."""
    validos: list[dict] = []
    rejeicoes: dict[str, int] = {}
    total_lidos = 0

    with entrada.open("r", encoding="utf-8") as f:
        for linha in f:
            linha = linha.strip()
            if not linha:
                continue
            total_lidos += 1
            try:
                dado = json.loads(linha)
            except json.JSONDecodeError:
                rejeicoes["json_invalido"] = rejeicoes.get("json_invalido", 0) + 1
                continue

            texto_ia = dado.get("text_input") or dado.get("input") or ""
            texto_humano = dado.get("output") or dado.get("human") or ""
            tom = dado.get("tom", "natural")

            ok, motivo = validar_par(
                texto_ia,
                texto_humano,
                min_palavras=min_palavras,
                max_palavras=max_palavras,
                max_tokens_total=max_tokens_total,
            )
            if not ok:
                chave_motivo = motivo.split(" ")[0]
                rejeicoes[chave_motivo] = rejeicoes.get(chave_motivo, 0) + 1
                continue

            validos.append(construir_exemplo_chat(texto_ia, texto_humano, tom=tom))

    treino, validacao = deduplicar_e_dividir(validos, eval_ratio=eval_ratio, seed=seed)
    saida_dir.mkdir(parents=True, exist_ok=True)

    with (saida_dir / "train.jsonl").open("w", encoding="utf-8") as f:
        for item in treino:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    with (saida_dir / "eval.jsonl").open("w", encoding="utf-8") as f:
        for item in validacao:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    return {
        "total_lidos": total_lidos,
        "validos_unicos": len(treino) + len(validacao),
        "treino": len(treino),
        "validacao": len(validacao),
        **{f"rejeitado_{k}": v for k, v in sorted(rejeicoes.items())},
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Valida e divide dataset PT-BR em train/eval JSONL."
    )
    parser.add_argument(
        "--entrada", type=Path, required=True, help="JSONL com pares brutos (text_input/output)."
    )
    parser.add_argument(
        "--saida-dir", type=Path, default=Path("data/processed"), help="Diretório de saída."
    )
    parser.add_argument("--min-palavras", type=int, default=80)
    parser.add_argument("--max-palavras", type=int, default=420)
    parser.add_argument("--max-tokens", type=int, default=1800)
    parser.add_argument("--eval-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    resumo = processar_arquivo(
        entrada=args.entrada,
        saida_dir=args.saida_dir,
        min_palavras=args.min_palavras,
        max_palavras=args.max_palavras,
        max_tokens_total=args.max_tokens,
        eval_ratio=args.eval_ratio,
        seed=args.seed,
    )
    print(json.dumps(resumo, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
