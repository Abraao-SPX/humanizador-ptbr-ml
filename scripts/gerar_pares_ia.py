"""Gera pares realistas (texto estilo IA -> texto humano PT-BR) via API (Groq ou Gemini)."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv
from tqdm import tqdm

from scripts.validar_dataset import validar_par

PROMPT_GERAR_ESTILO_IA = """Reescreva o texto em Português do Brasil abaixo adotando o estilo típico de um modelo de linguagem (IA):
- Tom neutro, impessoal e bem estruturado.
- Frases com ritmo mais uniforme e uso natural de conectivos típicos de IA (ex.: "Além disso", "Nesse contexto", "Vale ressaltar", "Em resumo").
- Preserve 100% dos fatos, datas, nomes e números originais.
- NÃO use corporativês caricatural nem invente informações.
- Responda APENAS com o texto reescrito em Português do Brasil, sem comentários extras.

Texto original:
{texto_humano}"""


def chamar_groq(texto_humano: str, api_key: str, modelo: str = "llama-3.3-70b-versatile") -> str:
    """Chama a API compatível com OpenAI da Groq."""
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": modelo,
        "temperature": 0.6,
        "messages": [
            {
                "role": "system",
                "content": "Você é um assistente de reescrita em Português do Brasil.",
            },
            {"role": "user", "content": PROMPT_GERAR_ESTILO_IA.format(texto_humano=texto_humano)},
        ],
    }
    resp = requests.post(url, headers=headers, json=payload, timeout=60)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def chamar_gemini(texto_humano: str, api_key: str, modelo: str = "gemini-2.5-flash") -> str:
    """Chama a API REST do Google Gemini."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{modelo}:generateContent"
    params = {"key": api_key}
    payload = {
        "contents": [
            {"parts": [{"text": PROMPT_GERAR_ESTILO_IA.format(texto_humano=texto_humano)}]}
        ],
        "generationConfig": {"temperature": 0.6},
    }
    resp = requests.post(url, params=params, json=payload, timeout=60)
    resp.raise_for_status()
    candidatos = resp.json().get("candidates", [])
    if not candidatos:
        return ""
    partes = candidatos[0].get("content", {}).get("parts", [])
    return "".join(p.get("text", "") for p in partes).strip()


def contar_linhas_existentes(caminho: Path) -> int:
    if not caminho.exists():
        return 0
    with caminho.open("r", encoding="utf-8") as f:
        return sum(1 for linha in f if linha.strip())


def gerar_pares(
    entrada: Path,
    saida: Path,
    provedor: str = "groq",
    modelo: str | None = None,
    pausa_segundos: float = 1.0,
    limite: int | None = None,
) -> int:
    """Gera pares (text_input IA, output humano) com suporte a retomada."""
    load_dotenv()

    if provedor == "groq":
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        modelo_final = modelo or "llama-3.3-70b-versatile"
    elif provedor == "gemini":
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        modelo_final = modelo or "gemini-2.5-flash"
    else:
        raise ValueError(f"Provedor não suportado: {provedor}")

    if not api_key:
        raise RuntimeError(
            f"Variável de ambiente da chave para '{provedor}' não encontrada. "
            "Configure o arquivo .env (veja .env.example)."
        )

    with entrada.open("r", encoding="utf-8") as f:
        registros = [json.loads(linha) for linha in f if linha.strip()]

    if limite is not None:
        registros = registros[:limite]

    ja_processados = contar_linhas_existentes(saida)
    saida.parent.mkdir(parents=True, exist_ok=True)
    gerados = 0

    with saida.open("a", encoding="utf-8") as out:
        for item in tqdm(registros[ja_processados:], desc=f"Gerando pares ({provedor})"):
            texto_humano = item.get("human") or item.get("output") or ""
            if not texto_humano:
                continue

            try:
                if provedor == "groq":
                    texto_ia = chamar_groq(texto_humano, api_key, modelo=modelo_final)
                else:
                    texto_ia = chamar_gemini(texto_humano, api_key, modelo=modelo_final)
            except requests.RequestException as exc:
                print(f"[aviso] Erro na API ({provedor}): {exc}")
                time.sleep(3.0)
                continue

            ok, motivo = validar_par(texto_ia, texto_humano)
            if not ok:
                print(f"[descartado] {motivo}")
                continue

            par = {
                "text_input": texto_ia,
                "output": texto_humano,
                "tom": "natural",
                "fonte": item.get("fonte", "desconhecida"),
                "licenca": item.get("licenca", ""),
            }
            out.write(json.dumps(par, ensure_ascii=False) + "\n")
            out.flush()
            gerados += 1
            time.sleep(pausa_segundos)

    return gerados


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Gera pares sintéticos realistas (IA -> Humano PT-BR)."
    )
    parser.add_argument("--entrada", type=Path, default=Path("data/raw/textos_humanos_ptbr.jsonl"))
    parser.add_argument("--saida", type=Path, default=Path("data/raw/pares_brutos_ptbr.jsonl"))
    parser.add_argument("--provedor", choices=["groq", "gemini"], default="groq")
    parser.add_argument("--modelo", type=str, default=None)
    parser.add_argument("--pausa", type=float, default=1.0)
    parser.add_argument("--limite", type=int, default=None)
    args = parser.parse_args()

    total = gerar_pares(
        entrada=args.entrada,
        saida=args.saida,
        provedor=args.provedor,
        modelo=args.modelo,
        pausa_segundos=args.pausa,
        limite=args.limite,
    )
    print(f"Geração concluída: {total} novos pares salvos em {args.saida}")


if __name__ == "__main__":
    main()
