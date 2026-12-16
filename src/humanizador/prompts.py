"""Prompts de sistema, estilos de geração sintética e formatação conversacional."""

SYSTEM_PROMPT = (
    "Você é um editor especializado em português brasileiro (PT-BR). "
    "Reescreva o texto recebido para que soe natural, fluido, claro e humano em PT-BR, "
    "preservando integralmente todos os fatos, dados, números, datas, siglas, citações "
    "e termos técnicos da matéria. "
    "Não invente dados, fontes ou estatísticas, não omita informações relevantes, "
    "não insira títulos, subtítulos ou seções de 'Referências' e converta listas robóticas "
    "em texto corrido natural quando fizer sentido. "
    "Não utilize vocabulário ou construções de português europeu (PT-PT) e responda "
    "apenas com o texto reescrito, sem prefácios ou comentários."
)

AI_STYLE_PROMPTS: dict[str, str] = {
    "atividade_escolar": (
        "Reescreva o texto a seguir em português brasileiro como uma resposta discursiva "
        "típica de assistente de IA (como ChatGPT) para atividade escolar ou universitária: "
        "abra contextualizando o tema de forma genérica, use marcadores em lista com termos "
        "em **negrito** quando houver mais de um ponto e encerre com um fechamento clichê "
        "(como 'Diante do exposto...' ou 'Em suma...'). Preserve todos os fatos, números, "
        "datas e siglas originais sem inventar nada e responda apenas com o texto."
    ),
    "academico": (
        "Reescreva o texto a seguir em português brasileiro com tom acadêmico engessado "
        "típico de modelos de linguagem em TCCs e artigos: construções impessoais, "
        "vocabulário excessivamente formal, progressão linear previsível e conclusão "
        "sintetizadora. Preserve todos os fatos, datas, siglas e números originais sem "
        "inventar conteúdo e responda apenas com o texto."
    ),
    "explicativo": (
        "Reescreva o texto a seguir em português brasileiro no formato didático padronizado "
        "de assistentes de IA: introduza o assunto de maneira direta, desenvolva os pontos "
        "em ordem lógica com transições explícitas ('além disso', 'dessa forma') e feche "
        "com uma frase de síntese. Preserve fielmente todos os fatos, siglas e números, "
        "sem comentários externos."
    ),
    "corporativo": (
        "Reescreva o texto a seguir em português brasileiro com tom corporativo engessado "
        "típico de publicações de LinkedIn geradas por IA: frases estruturadas de forma "
        "previsível, conectivos formais ('nesse contexto', 'além disso', 'portanto'), foco "
        "em clareza executiva e tom institucional. Mantenha exatamente os mesmos fatos, "
        "siglas e números, sem inventar informações e sem adicionar comentários extras."
    ),
    "jornalistico": (
        "Reescreva o texto a seguir em português brasileiro como uma nota informativa "
        "artificial gerada por IA: abertura padronizada em estilo lide, parágrafos "
        "excessivamente simétricos, tom institucional e transições regulares entre as "
        "informações. Não altere nem invente fatos, nomes, siglas ou números e entregue "
        "apenas o texto reescrito."
    ),
    "email_robotico": (
        "Reescreva o texto a seguir em português brasileiro como um e-mail formal e "
        "robótico típico de IA: saudação padronizada ('Prezado(a), espero que este e-mail "
        "o encontre bem'), desenvolvimento excessivamente protocolar com conectivos rígidos "
        "e despedida automática ('Atenciosamente', 'Coloco-me à disposição'). Preserve "
        "integralmente todos os fatos, datas, siglas e números sem inventar nada."
    ),
    "resumo_cliche": (
        "Reescreva o texto a seguir em português brasileiro como um resumo gerado por IA "
        "repleto de clichês discursivos, empregando expressões como 'Nesse contexto', "
        "'Cabe destacar', 'Vale ressaltar' e 'Em síntese'. Mantenha rigorosamente todos "
        "os fatos, datas, siglas e números originais sem inventar informações e responda "
        "apenas com o texto."
    ),
}

ACTIVITY_REWRITE_PROMPTS: dict[str, str] = {
    "resposta_discursiva": (
        "Transforme o trecho factual a seguir em uma resposta discursiva humana, clara e "
        "natural para uma atividade escolar ou universitária em português brasileiro. "
        "Mantenha 100% dos fatos, números, datas, siglas e termos técnicos do texto original, "
        "sem inventar dados nem fontes, sem usar subtítulos ou marcadores artificiais e "
        "respondendo apenas com o texto final."
    ),
    "resumo_aula": (
        "Transforme o trecho factual a seguir em um resumo de aula escrito por um estudante "
        "em português brasileiro natural e direto, com boa fluidez entre as frases. "
        "Preserve integralmente todos os fatos, números, datas, siglas e termos técnicos, "
        "sem inventar informações, sem inserir títulos ou subtítulos e respondendo apenas "
        "com o texto."
    ),
    "fichamento": (
        "Transforme o trecho factual a seguir em um parágrafo de fichamento acadêmico "
        "escrito de forma humana, objetiva e articulada em português brasileiro. "
        "Conserve 100% dos fatos, números, datas, siglas e termos técnicos presentes no "
        "original, sem acrescentar dados inventados, sem subtítulos ou listas e entregando "
        "apenas o texto corrido."
    ),
    "estudo_caso": (
        "Transforme o trecho factual a seguir em uma análise de estudo de caso redigida de "
        "maneira humana, coesa e natural em português brasileiro para trabalho universitário. "
        "Mantenha todos os fatos, números, datas, siglas e termos técnicos exatamente como "
        "fornecidos, sem inventar estatísticas ou referências, sem subtítulos e respondendo "
        "apenas com o texto."
    ),
    "paragrafo_tcc": (
        "Transforme o trecho factual a seguir em um parágrafo de TCC bem escrito por um "
        "pesquisador brasileiro: linguagem formal na medida certa, fluida e sem clichês "
        "robóticos de IA. Preserve 100% dos fatos, números, datas, siglas e termos técnicos "
        "do original, sem inventar citações, fontes ou dados, sem subtítulos e respondendo "
        "apenas com o texto."
    ),
}


def build_training_messages(
    ai_input: str,
    human_output: str,
    system_prompt: str = SYSTEM_PROMPT,
) -> list[dict[str, str]]:
    """Monta a lista de mensagens no formato conversacional padrão para treino SFT."""
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": ai_input.strip()},
        {"role": "assistant", "content": human_output.strip()},
    ]


def build_inference_messages(
    ai_input: str,
    system_prompt: str = SYSTEM_PROMPT,
) -> list[dict[str, str]]:
    """Monta a lista de mensagens no formato conversacional padrão para inferência."""
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": ai_input.strip()},
    ]
