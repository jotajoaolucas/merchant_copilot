"""
Merchant Copilot — Grafo LangGraph
=====================================

Conecta os 4 agentes (Router, RAG, Analytics, Escalation) num único grafo de
execução. Esse é o componente que justifica o uso de LangGraph em vez de uma
corrente linear simples (LangChain "chain"): o fluxo tem RAMIFICAÇÃO condicional
(uma pergunta pode acionar RAG, Analytics, os dois, ou nenhum) e um FALLBACK
automático (se RAG/Analytics não conseguirem responder bem, o grafo redireciona
sozinho para o Escalation, sem o usuário precisar perguntar de novo).

Fluxo:

    START
      │
      ▼
   router ──── intenção contém "escalonar"? ────► escalation ──► END
      │ não
      ▼
  executar_agentes (chama RAG e/ou Analytics conforme as intenções)
      │
      ▼
  alguma resposta veio "insuficiente"? ──── sim ────► escalation ──► END
      │ não
      ▼
   aggregate ──► END

Decisão de design: a execução de múltiplos agentes (quando a pergunta é mista)
acontece DENTRO do node `executar_agentes`, em Python simples, em vez de usar
fan-out paralelo nativo do LangGraph. Isso é uma escolha pragmática: o volume de
chamadas é pequeno (no máximo 2 agentes por pergunta) e manter a lógica num único
node deixa o grafo mais fácil de ler e depurar — a ramificação que realmente
importa mostrar (condicional + fallback) já fica clara nas arestas do grafo.
"""

from __future__ import annotations

from typing import TypedDict

import json
from openai import OpenAI
from langgraph.graph import StateGraph, START, END

from src.agents.router_agent import router_agent
from src.agents.rag_agent import rag_agent
from src.agents.analytics_agent import analytics_agent
from src.agents.escalation_agent import escalation_agent

LLM_MODEL = "databricks-meta-llama-3-3-70b-instruct"

# Frases que sinalizam que um agente não conseguiu responder de verdade —
# usadas para decidir se deve cair no fallback de Escalation. Heurística simples
# por substring; um backlog razoável seria trocar por um classificador de
# confiança mais robusto (ver notebook de avaliação, mais adiante).
MARCADORES_RESPOSTA_INSUFICIENTE = [
    "não encontrei",
    "não consigo responder",
    "não tenho essa informação",
]

SYSTEM_PROMPT_DECOMPOSICAO = """\
Uma pergunta de lojista foi classificada como contendo mais de um assunto ao \
mesmo tempo: "politica" (regra geral) e/ou "dados_lojista" (dado específico da \
operação dele).

Separe a pergunta original em sub-perguntas independentes, uma para cada \
assunto presente. Cada sub-pergunta deve poder ser respondida sozinha, sem a \
outra parte, e sem se referir a "essa pergunta" ou depender de contexto externo.

Responda APENAS com um JSON no formato:
{"politica": "sub-pergunta sobre regra, ou null se não aplicável",
 "dados_lojista": "sub-pergunta sobre dado do lojista, ou null se não aplicável"}
"""


def _get_llm_client() -> OpenAI:
    from src.agents.rag_agent import _running_inside_databricks
    if _running_inside_databricks():
        from databricks.sdk import WorkspaceClient
        w = WorkspaceClient()
        return OpenAI(
            api_key=w.tokens.create(comment="graph-decomposicao-session").token_value,
            base_url=f"{w.config.host}/serving-endpoints",
        )
    else:
        import os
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


def decompor_pergunta(pergunta: str, intencoes: list[str]) -> dict[str, str]:
    """Separa uma pergunta mista em sub-perguntas, uma por intenção.

    Se houver só uma intenção, não há nada pra separar — devolve a pergunta
    original inteira pra essa intenção, sem gastar uma chamada de LLM à toa.
    Essa função é a correção da causa raiz do bug documentado abaixo: antes,
    cada agente recebia a pergunta inteira mesmo quando só uma parte era da
    competência dele, o que causava respostas erradas/inventadas.
    """
    if len(intencoes) <= 1:
        return {intencoes[0]: pergunta} if intencoes else {}

    client = _llm_client_singleton()
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT_DECOMPOSICAO},
            {"role": "user", "content": pergunta},
        ],
        temperature=0.0,
        max_tokens=200,
    )
    bruto = response.choices[0].message.content.strip()

    try:
        dados = json.loads(bruto)
        subperguntas = {}
        for intencao in intencoes:
            valor = dados.get(intencao)
            if valor and valor.lower() != "null":
                subperguntas[intencao] = valor
        # Fallback: se a decomposição não veio como esperado, usa a pergunta
        # original inteira pra cada intenção — pior do que uma decomposição
        # boa, mas não pior do que o comportamento anterior à correção.
        if not subperguntas:
            return {intencao: pergunta for intencao in intencoes}
        return subperguntas
    except (json.JSONDecodeError, AttributeError):
        return {intencao: pergunta for intencao in intencoes}


class GraphState(TypedDict):
    pergunta: str
    merchant_id: str
    intencoes: list[str]
    resposta_rag: str | None
    resposta_analytics: str | None
    resposta_final: str
    ticket: dict | None


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------

def node_router(state: GraphState) -> dict:
    resultado = router_agent(state["pergunta"])
    return {"intencoes": resultado.intencoes}


def node_executar_agentes(state: GraphState) -> dict:
    """Antes de chamar cada agente, decompõe a pergunta em sub-perguntas quando
    há mais de uma intenção — cada agente recebe só a parte que lhe cabe, em
    vez da pergunta inteira (ver decompor_pergunta e a nota sobre o bug
    corrigido, mais abaixo no notebook de teste / README).
    """
    subperguntas = decompor_pergunta(state["pergunta"], state["intencoes"])
    atualizacoes: dict = {}

    if "politica" in subperguntas:
        resultado_rag = rag_agent(subperguntas["politica"])
        atualizacoes["resposta_rag"] = resultado_rag.resposta

    if "dados_lojista" in subperguntas:
        resultado_analytics = analytics_agent(subperguntas["dados_lojista"], state["merchant_id"])
        atualizacoes["resposta_analytics"] = resultado_analytics.resposta

    return atualizacoes


def node_aggregate(state: GraphState) -> dict:
    """Combina as respostas dos agentes acionados numa única resposta final,
    rotulando cada parte para não misturar os dois assuntos num bloco só de
    texto (o que gerava confusão antes da correção).
    """
    partes = []
    if state.get("resposta_rag"):
        partes.append(f"Sobre a política: {state['resposta_rag']}")
    if state.get("resposta_analytics"):
        partes.append(f"Sobre seus dados: {state['resposta_analytics']}")

    resposta_final = "\n\n".join(partes)
    return {"resposta_final": resposta_final}


def node_escalation(state: GraphState) -> dict:
    ticket = escalation_agent(state["pergunta"], state["merchant_id"])
    resposta_final = (
        f"Encaminhei sua solicitação para nossa equipe de suporte "
        f"(protocolo {ticket.ticket_id}). Em breve alguém vai entrar em contato."
    )
    return {
        "ticket": {
            "ticket_id": ticket.ticket_id,
            "motivo": ticket.motivo,
            "prioridade": ticket.prioridade,
        },
        "resposta_final": resposta_final,
    }


# ---------------------------------------------------------------------------
# Arestas condicionais
# ---------------------------------------------------------------------------

def decidir_apos_router(state: GraphState) -> str:
    if "escalonar" in state["intencoes"]:
        return "escalation"
    return "executar_agentes"


def decidir_apos_agentes(state: GraphState) -> str:
    """Decide se segue pro aggregate ou cai no fallback de Escalation.

    Importante: só escala quando NENHUMA resposta prestou. Perguntas mistas
    acionam dois agentes, e não é porque um deles tropeça que a resposta boa do
    outro deve ser descartada — ver notebook de teste para o caso real que
    revelou esse bug (pergunta mista, Analytics respondeu "não consigo
    responder" e derrubava o RAG, que tinha respondido corretamente).
    """
    respostas = [state.get("resposta_rag"), state.get("resposta_analytics")]
    respostas_geradas = [r for r in respostas if r is not None]

    if not respostas_geradas:
        return "escalation"

    todas_insuficientes = all(
        any(marcador in resposta.lower() for marcador in MARCADORES_RESPOSTA_INSUFICIENTE)
        for resposta in respostas_geradas
    )

    if todas_insuficientes:
        return "escalation"

    return "aggregate"


# ---------------------------------------------------------------------------
# Montagem do grafo
# ---------------------------------------------------------------------------

def build_graph():
    grafo = StateGraph(GraphState)

    grafo.add_node("router", node_router)
    grafo.add_node("executar_agentes", node_executar_agentes)
    grafo.add_node("aggregate", node_aggregate)
    grafo.add_node("escalation", node_escalation)

    grafo.add_edge(START, "router")
    grafo.add_conditional_edges(
        "router", decidir_apos_router, {"escalation": "escalation", "executar_agentes": "executar_agentes"}
    )
    grafo.add_conditional_edges(
        "executar_agentes", decidir_apos_agentes, {"escalation": "escalation", "aggregate": "aggregate"}
    )
    grafo.add_edge("aggregate", END)
    grafo.add_edge("escalation", END)

    return grafo.compile()


# ---------------------------------------------------------------------------
# Ponto de entrada público
# ---------------------------------------------------------------------------

def merchant_copilot(pergunta: str, merchant_id: str) -> GraphState:
    """Executa o grafo completo para uma pergunta de um lojista."""
    app = build_graph()
    estado_inicial: GraphState = {
        "pergunta": pergunta,
        "merchant_id": merchant_id,
        "intencoes": [],
        "resposta_rag": None,
        "resposta_analytics": None,
        "resposta_final": "",
        "ticket": None,
    }
    return app.invoke(estado_inicial)
