"""
Merchant Copilot — Router Agent
==================================

Responsável por decidir, para cada pergunta do lojista, qual(is) agente(s) devem
ser acionados: RAG Agent (política), Analytics Agent (dados do próprio lojista),
ou Escalation Agent (encaminhar para humano).

Este agente não responde nada sobre o conteúdo da pergunta — sua única função é
CLASSIFICAR. É por isso que ele usa uma lista fechada de categorias (em vez de
deixar o LLM decidir livremente): classificação com categorias fixas é muito mais
fácil de validar e testar do que texto livre.

## Decisão de design: classificação multi-rótulo

Uma pergunta pode misturar dois temas na mesma frase (ex: "qual minha taxa de
chargeback e quanto tempo tenho pra contestar" — a primeira parte é Analytics, a
segunda é RAG). Por isso o Router retorna uma LISTA de intenções, não uma única
categoria — o grafo (próximo passo do projeto) pode acionar mais de um agente e
combinar as respostas quando necessário.

## Rede de segurança: fallback determinístico

Se o LLM devolver algo fora do esperado (categoria inválida, JSON malformado,
lista vazia), o Router NÃO tenta adivinhar — ele cai em "escalonar" por padrão.
Escalar demais é um problema de custo operacional; responder errado por adivinhação
é um problema de confiança do lojista no produto. Entre os dois, preferimos o
primeiro.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

from openai import OpenAI

LLM_MODEL = "databricks-meta-llama-3-3-70b-instruct"

# Categorias fechadas — qualquer coisa fora disso é tratada como erro de
# classificação, não como uma categoria nova a ser inventada.
INTENCOES_VALIDAS = {"politica", "dados_lojista", "escalonar"}

SYSTEM_PROMPT_ROUTER = """\
Você classifica perguntas de lojistas de uma adquirente de pagamentos em uma ou \
mais das categorias abaixo:

- "politica": dúvidas sobre REGRAS gerais (prazo de chargeback, MED, antecipação, \
taxas, requisitos de credenciamento, bloqueio de repasse). São perguntas cuja \
resposta é igual para qualquer lojista.
- "dados_lojista": perguntas sobre a OPERAÇÃO do próprio lojista que está \
perguntando (quanto vendeu, taxa de chargeback dele, ticket médio, repasses \
recebidos). São perguntas cuja resposta depende de dados específicos da conta.
- "escalonar": a pergunta pede explicitamente para falar com um humano/atendente, \
foge completamente do domínio de pagamentos (ex: reclamação sobre funcionário, \
questão jurídica complexa), ou expressa forte insatisfação/urgência que merece \
atenção humana.

Regras:
- Uma pergunta pode ter MAIS DE UMA categoria (ex: pergunta que mistura regra \
geral e dado específico do lojista).
- Se a pergunta pedir claramente para escalar, retorne SOMENTE "escalonar" \
(não combine com as outras).
- Se não tiver certeza, prefira "escalonar" a arriscar uma classificação errada.

Responda APENAS com um JSON no formato: {"intencoes": ["categoria1", "categoria2"]}
Sem nenhum texto antes ou depois do JSON.
"""


def _running_inside_databricks() -> bool:
    return "DATABRICKS_RUNTIME_VERSION" in os.environ


def _get_llm_client() -> OpenAI:
    if _running_inside_databricks():
        from databricks.sdk import WorkspaceClient
        w = WorkspaceClient()
        return OpenAI(
            api_key=w.tokens.create(comment="router-agent-session").token_value,
            base_url=f"{w.config.host}/serving-endpoints",
        )
    else:
        return OpenAI(
            api_key=os.environ["DATABRICKS_TOKEN"],
            base_url=f"{os.environ['DATABRICKS_HOST'].rstrip('/')}/serving-endpoints",
        )


_llm_client = None


def _llm_client_singleton() -> OpenAI:
    global _llm_client
    if _llm_client is None:
        _llm_client = _get_llm_client()
    return _llm_client


@dataclass
class RouterResult:
    intencoes: list[str]
    bruto_llm: str  # guardamos a resposta crua do LLM, útil pra debug/avaliação


def _classificar_via_llm(pergunta: str) -> str:
    client = _llm_client_singleton()
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT_ROUTER},
            {"role": "user", "content": pergunta},
        ],
        temperature=0.0,  # classificação não deve ter variação
        max_tokens=100,
    )
    return response.choices[0].message.content.strip()


def _parsear_e_validar(resposta_bruta: str) -> list[str]:
    """Parseia o JSON e valida contra a lista fechada de categorias. Qualquer
    problema (JSON inválido, categoria desconhecida, lista vazia) cai no
    fallback determinístico ["escalonar"] — nunca tentamos adivinhar.
    """
    try:
        dados = json.loads(resposta_bruta)
        intencoes = dados["intencoes"]

        if not isinstance(intencoes, list) or len(intencoes) == 0:
            return ["escalonar"]

        intencoes_validas = [i for i in intencoes if i in INTENCOES_VALIDAS]

        if len(intencoes_validas) == 0:
            return ["escalonar"]

        # "escalonar" nunca vem combinado com outras categorias, mesmo que o
        # LLM tenha tentado — reforça a regra do prompt de forma programática.
        if "escalonar" in intencoes_validas:
            return ["escalonar"]

        return intencoes_validas

    except (json.JSONDecodeError, KeyError, TypeError):
        return ["escalonar"]


def router_agent(pergunta: str) -> RouterResult:
    """Ponto de entrada único do Router Agent.

    Retorna uma lista de 1+ intenções dentre {"politica", "dados_lojista",
    "escalonar"}. O grafo (próximo passo) usa essa lista para decidir quais
    agentes acionar e em que ordem.
    """
    resposta_bruta = _classificar_via_llm(pergunta)
    intencoes = _parsear_e_validar(resposta_bruta)
    return RouterResult(intencoes=intencoes, bruto_llm=resposta_bruta)
