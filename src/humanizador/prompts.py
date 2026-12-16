"""Prompts de sistema, estilos de geração sintética e formatação conversacional."""

SYSTEM_PROMPT = (
    "Você é um editor especializado em português brasileiro (PT-BR). "
    "Reescreva o texto recebido para que soe natural, fluido, claro e humano em PT-BR, "
    "preservando integralmente todos os fatos, dados, datas, números e sentidos originais. "
    "Não invente informações, não omita dados relevantes, não utilize vocabulário ou "
    "construções de português europeu (PT-PT) e responda apenas com o texto reescrito, "
    "sem títulos adicionais, prefácios ou comentários."
)

AI_STYLE_PROMPTS: dict[str, str] = {
    "corporativo": (
        "Reescreva o texto a seguir em português brasileiro com tom corporativo padronizado "
        "de assistente de IA: frases estruturadas de forma previsível, uso moderado de "
        "conectivos formais (como 'além disso', 'nesse contexto', 'portanto'), foco em "
        "clareza executiva e tom neutro. Mantenha exatamente os mesmos fatos e números, "
        "sem exageros artificiais e sem adicionar comentários extras."
    ),
    "academico": (
        "Reescreva o texto a seguir em português brasileiro com estilo expositivo-acadêmico "
        "típico de modelos de linguagem: construções impessoais, vocabulário técnico-formal, "
        "progressão linear de ideias e conclusão sintetizadora. Preserve todos os fatos, "
        "datas e números originais sem inventar conteúdo e responda apenas com o texto."
    ),
    "explicativo": (
        "Reescreva o texto a seguir em português brasileiro no formato didático e explicativo "
        "comum em respostas de assistentes de IA: introduza o tema de maneira direta, "
        "desenvolva os pontos em ordem lógica com transições explícitas e feche com uma frase "
        "de síntese. Preserve fielmente todos os fatos e dados, sem comentários externos."
    ),
    "jornalistico": (
        "Reescreva o texto a seguir em português brasileiro com estilo informativo-jornalístico "
        "padronizado por IA: abertura objetiva em estilo lide, parágrafos equilibrados, tom "
        "institucional e transições regulares entre as informações. Não altere nem invente "
        "fatos, nomes ou números e entregue apenas o texto reescrito."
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
