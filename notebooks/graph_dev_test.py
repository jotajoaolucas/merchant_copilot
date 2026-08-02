# Databricks notebook source
# MAGIC %md
# MAGIC # Merchant Copilot — Teste do Grafo Completo (LangGraph)
# MAGIC
# MAGIC ## O que estamos fazendo nesta etapa
# MAGIC
# MAGIC Com os 4 agentes validados isoladamente, esta etapa conecta todos num único
# MAGIC grafo LangGraph — o componente que transforma 4 funções separadas num sistema
# MAGIC multi-agente de verdade, com decisão automática de qual(is) agente(s) acionar
# MAGIC e fallback automático para humano quando necessário.
# MAGIC
# MAGIC ## Por que LangGraph e não uma corrente simples (chain)
# MAGIC
# MAGIC Uma "chain" tradicional executa passos em sequência fixa — não tem como
# MAGIC expressar "se a resposta não for boa, volte e tente outro caminho" sem
# MAGIC recorrer a gambiarra. O grafo abaixo tem duas arestas condicionais reais:
# MAGIC
# MAGIC 1. Depois do Router: vai direto pro Escalation, ou executa RAG/Analytics?
# MAGIC 2. Depois de RAG/Analytics: a resposta veio boa (segue pro aggregate) ou
# MAGIC    insuficiente (redireciona pro Escalation, sem o lojista precisar perguntar
# MAGIC    de novo)?
# MAGIC
# MAGIC Isso é o que justifica LangGraph no seu portfólio — não é só "orquestrar
# MAGIC chamadas de LLM", é modelar um fluxo com decisão e fallback de verdade.
# MAGIC
# MAGIC ## Onde estamos no plano geral
# MAGIC
# MAGIC | Etapa | Status |
# MAGIC |---|---|
# MAGIC | 4 agentes individuais (RAG, Analytics, Router, Escalation) | ✅ |
# MAGIC | **Grafo completo (LangGraph)** | 🔵 Estamos aqui |
# MAGIC | Empacotar com MLflow + Model Serving endpoint | Próximo |
# MAGIC | Avaliação fim a fim com MLflow Evaluate | Depois |
# MAGIC | Servidor MCP | Pode entrar em paralelo, refatorando as tools de dado |

# COMMAND ----------

# MAGIC %pip install -U langgraph openai databricks-ai-search tabulate
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Código do grafo e dos 4 agentes
# MAGIC
# MAGIC Para rodar num notebook único (sem depender de estrutura de pacote `src/`),
# MAGIC colamos aqui as versões dos 4 agentes já validadas + o código do grafo. No
# MAGIC repositório GitHub, o grafo importa os agentes de `src/agents/` normalmente
# MAGIC (`from src.agents.rag_agent import rag_agent`, etc.) — a versão em pacote é a
# MAGIC que vai ser usada quando empacotarmos com MLflow.

# COMMAND ----------

# ---- RAG Agent ----
from __future__ import annotations
import os, json, re, uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TypedDict

import pandas as pd
from openai import OpenAI
from langgraph.graph import StateGraph, START, END

LLM_MODEL = "databricks-meta-llama-3-3-70b-instruct"


def _running_inside_databricks() -> bool:
    return "DATABRICKS_RUNTIME_VERSION" in os.environ


def _get_llm_client() -> OpenAI:
    from databricks.sdk import WorkspaceClient
    w = WorkspaceClient()
    return OpenAI(
        api_key=w.tokens.create(comment="graph-session").token_value,
        base_url=f"{w.config.host}/serving-endpoints",
    )


_llm_client = None
def _llm_client_singleton() -> OpenAI:
    global _llm_client
    if _llm_client is None:
        _llm_client = _get_llm_client()
    return _llm_client


# RAG
from databricks.ai_search.client import VectorSearchClient

VS_ENDPOINT_NAME = "merchant_copilot_vs"
VS_INDEX_NAME = "merchant_copilot.silver.policy_docs_index"
NUM_RESULTS = 5

SYSTEM_PROMPT_RAG = """\
Você é o assistente de suporte a lojistas de uma adquirente de pagamentos.
Responda SOMENTE com base nos trechos de documentação fornecidos abaixo. Se a
resposta não estiver claramente nos documentos, diga que não tem essa informação
disponível — nunca invente prazos, taxas ou regras. Responda em português do Brasil.
"""

_vs_index = None
def _vs_index_singleton():
    global _vs_index
    if _vs_index is None:
        vsc = VectorSearchClient()
        _vs_index = vsc.get_index(endpoint_name=VS_ENDPOINT_NAME, index_name=VS_INDEX_NAME)
    return _vs_index


@dataclass
class RagResult:
    resposta: str
    documentos_usados: list = field(default_factory=list)


def rag_agent(pergunta: str) -> RagResult:
    index = _vs_index_singleton()
    resultado = index.similarity_search(
        query_text=pergunta, columns=["doc_id", "titulo", "categoria", "conteudo"],
        num_results=NUM_RESULTS,
    )
    docs = resultado["result"]["data_array"]
    if not docs:
        return RagResult(resposta="Não encontrei nenhuma política relacionada a essa pergunta.")

    contexto = "\n\n---\n\n".join(f"[{d[1]}]\n{d[3]}" for d in docs)
    client = _llm_client_singleton()
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT_RAG},
            {"role": "user", "content": f"Trechos:\n\n{contexto}\n\nPergunta: {pergunta}"},
        ],
        temperature=0.1, max_tokens=400,
    )
    return RagResult(resposta=response.choices[0].message.content, documentos_usados=[d[1] for d in docs])


# Analytics
CATALOG = "merchant_copilot"
ALLOWED_TABLES = {"merchant_360", "merchant_monthly_summary"}

SCHEMA_DESCRIPTION = """\
Tabela: merchant_360 (uma linha por lojista, já filtrada para o lojista atual)
Colunas: merchant_id, nome_fantasia, segmento, uf, meses_de_casa, plano_taxas,
total_transacoes, total_aprovadas, total_negadas, total_estornadas,
valor_total_aprovado, ticket_medio, total_chargebacks, chargebacks_perdidos,
valor_total_repassado, taxa_aprovacao_pct, taxa_chargeback_pct, nivel_risco_chargeback

Tabela: merchant_monthly_summary (uma linha por mês, já filtrada para o lojista atual)
Colunas: merchant_id, ano_mes, qtd_transacoes_aprovadas, valor_transacionado, ticket_medio
"""

SYSTEM_PROMPT_SQL = f"""\
Você traduz perguntas de um lojista em SQL (Spark SQL) sobre este esquema:
{SCHEMA_DESCRIPTION}
Regras: APENAS SELECT, apenas as tabelas listadas, sem prefixo de catálogo/schema,
não filtre por merchant_id (já vem filtrado). Responda só o SQL, sem markdown.
Se não for aplicável, responda: NAO_APLICAVEL
"""

SYSTEM_PROMPT_SUMMARY = """\
Você é o assistente de suporte a lojistas. Os dados recebidos são SEMPRE apenas do
lojista da sessão atual, mesmo que a pergunta mencione outros lojistas — nesse caso,
deixe isso claro na resposta. Responda direto, citando os números, em português.
"""


class SqlSecurityError(Exception):
    pass


def gerar_sql(pergunta: str):
    client = _llm_client_singleton()
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "system", "content": SYSTEM_PROMPT_SQL}, {"role": "user", "content": pergunta}],
        temperature=0.0, max_tokens=300,
    )
    sql = response.choices[0].message.content.strip()
    return None if sql == "NAO_APLICAVEL" else sql


def validar_sql(sql: str) -> None:
    sql_norm = sql.strip().rstrip(";")
    if not re.match(r"^\s*SELECT\b", sql_norm, re.IGNORECASE):
        raise SqlSecurityError("SQL não é SELECT.")
    if re.search(r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|TRUNCATE|MERGE)\b", sql_norm, re.IGNORECASE):
        raise SqlSecurityError("Palavra-chave proibida.")
    tabelas = {t.strip("`").lower() for t in re.findall(r"(?:FROM|JOIN)\s+([a-zA-Z0-9_.`]+)", sql_norm, re.IGNORECASE)}
    if not tabelas.issubset(ALLOWED_TABLES):
        raise SqlSecurityError(f"Tabela não permitida: {tabelas - ALLOWED_TABLES}")


def _montar_sql_com_escopo(sql_llm: str, merchant_id: str) -> str:
    sql_sem_pv = sql_llm.strip().rstrip(";")
    return f"""
WITH merchant_360 AS (SELECT * FROM {CATALOG}.gold.merchant_360 WHERE merchant_id = '{merchant_id}'),
merchant_monthly_summary AS (SELECT * FROM {CATALOG}.gold.merchant_monthly_summary WHERE merchant_id = '{merchant_id}')
{sql_sem_pv}
""".strip()


@dataclass
class AnalyticsResult:
    resposta: str
    sql_executado: str = None
    dataframe: pd.DataFrame = None


def analytics_agent(pergunta: str, merchant_id: str) -> AnalyticsResult:
    sql_bruto = gerar_sql(pergunta)
    if sql_bruto is None:
        return AnalyticsResult(resposta="Não consigo responder essa pergunta com os dados de operação disponíveis.")
    validar_sql(sql_bruto)
    sql_final = _montar_sql_com_escopo(sql_bruto, merchant_id)
    df = spark.sql(sql_final).toPandas()
    if df.empty:
        return AnalyticsResult(resposta="Não encontrei dados para responder essa pergunta.", sql_executado=sql_final, dataframe=df)
    client = _llm_client_singleton()
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT_SUMMARY},
            {"role": "user", "content": f"Pergunta: {pergunta}\n\nResultado:\n{df.to_markdown(index=False)}"},
        ],
        temperature=0.2, max_tokens=300,
    )
    return AnalyticsResult(resposta=response.choices[0].message.content, sql_executado=sql_final, dataframe=df)


# Router
INTENCOES_VALIDAS = {"politica", "dados_lojista", "escalonar"}

SYSTEM_PROMPT_ROUTER = """\
Classifique a pergunta do lojista em uma ou mais categorias: "politica" (regra
geral), "dados_lojista" (dado específico da operação dele), "escalonar" (pedido
explícito de humano, fora de escopo, ou forte insatisfação — nesse caso retorne
SOMENTE "escalonar"). Responda só JSON: {"intencoes": ["categoria1", ...]}
"""


@dataclass
class RouterResult:
    intencoes: list
    bruto_llm: str = ""


def router_agent(pergunta: str) -> RouterResult:
    client = _llm_client_singleton()
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "system", "content": SYSTEM_PROMPT_ROUTER}, {"role": "user", "content": pergunta}],
        temperature=0.0, max_tokens=100,
    )
    bruto = response.choices[0].message.content.strip()
    try:
        intencoes = [i for i in json.loads(bruto)["intencoes"] if i in INTENCOES_VALIDAS]
        if not intencoes:
            return RouterResult(["escalonar"], bruto)
        if "escalonar" in intencoes:
            return RouterResult(["escalonar"], bruto)
        return RouterResult(intencoes, bruto)
    except Exception:
        return RouterResult(["escalonar"], bruto)


# Escalation
TICKETS_TABLE = f"{CATALOG}.gold.tickets"
SYSTEM_PROMPT_ESCALATION = """\
Resuma a situação do lojista para um atendente humano: resumo objetivo (2-3
frases), motivo (categoria curta) e prioridade (baixa/media/alta). Responda só
JSON: {"resumo": "...", "motivo": "...", "prioridade": "..."}
"""


@dataclass
class Ticket:
    ticket_id: str
    merchant_id: str
    pergunta_original: str
    resumo: str
    motivo: str
    prioridade: str
    status: str
    criado_em: str


def escalation_agent(pergunta: str, merchant_id: str) -> Ticket:
    client = _llm_client_singleton()
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "system", "content": SYSTEM_PROMPT_ESCALATION}, {"role": "user", "content": pergunta}],
        temperature=0.1, max_tokens=200,
    )
    try:
        dados = json.loads(response.choices[0].message.content.strip())
        prioridade = dados.get("prioridade", "media")
        if prioridade not in {"baixa", "media", "alta"}:
            prioridade = "media"
        resumo, motivo = dados.get("resumo", pergunta), dados.get("motivo", "nao_classificado")
    except Exception:
        resumo, motivo, prioridade = pergunta, "nao_classificado", "media"

    ticket = Ticket(
        ticket_id=str(uuid.uuid4()), merchant_id=merchant_id, pergunta_original=pergunta,
        resumo=resumo, motivo=motivo, prioridade=prioridade, status="aberto",
        criado_em=datetime.now(timezone.utc).isoformat(),
    )
    spark.sql(f"""
        CREATE TABLE IF NOT EXISTS {TICKETS_TABLE} (
            ticket_id STRING, merchant_id STRING, pergunta_original STRING,
            resumo STRING, motivo STRING, prioridade STRING, status STRING, criado_em TIMESTAMP
        ) USING DELTA
    """)
    spark.createDataFrame([ticket.__dict__]).write.mode("append").saveAsTable(TICKETS_TABLE)
    return ticket

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. O grafo em si

# COMMAND ----------

MARCADORES_RESPOSTA_INSUFICIENTE = ["não encontrei", "não consigo responder", "não tenho essa informação"]

SYSTEM_PROMPT_DECOMPOSICAO = """\
Uma pergunta de lojista foi classificada como contendo mais de um assunto ao
mesmo tempo: "politica" (regra geral) e/ou "dados_lojista" (dado específico da
operação dele).

Separe a pergunta original em sub-perguntas independentes, uma para cada
assunto presente. Cada sub-pergunta deve poder ser respondida sozinha, sem a
outra parte, e sem se referir a "essa pergunta" ou depender de contexto externo.

Responda APENAS com um JSON no formato:
{"politica": "sub-pergunta sobre regra, ou null se não aplicável",
 "dados_lojista": "sub-pergunta sobre dado do lojista, ou null se não aplicável"}
"""


def decompor_pergunta(pergunta: str, intencoes: list) -> dict:
    """Separa uma pergunta mista em sub-perguntas, uma por intenção. Se houver
    só uma intenção, devolve a pergunta original inteira, sem gastar chamada
    de LLM à toa.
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
        temperature=0.0, max_tokens=200,
    )
    bruto = response.choices[0].message.content.strip()
    try:
        dados = json.loads(bruto)
        subperguntas = {i: dados.get(i) for i in intencoes if dados.get(i) and dados.get(i).lower() != "null"}
        return subperguntas if subperguntas else {i: pergunta for i in intencoes}
    except Exception:
        return {i: pergunta for i in intencoes}


class GraphState(TypedDict):
    pergunta: str
    merchant_id: str
    intencoes: list
    resposta_rag: str
    resposta_analytics: str
    resposta_final: str
    ticket: dict


def node_router(state: GraphState) -> dict:
    resultado = router_agent(state["pergunta"])
    return {"intencoes": resultado.intencoes}


def node_executar_agentes(state: GraphState) -> dict:
    subperguntas = decompor_pergunta(state["pergunta"], state["intencoes"])
    atualizacoes = {}
    if "politica" in subperguntas:
        atualizacoes["resposta_rag"] = rag_agent(subperguntas["politica"]).resposta
    if "dados_lojista" in subperguntas:
        atualizacoes["resposta_analytics"] = analytics_agent(subperguntas["dados_lojista"], state["merchant_id"]).resposta
    return atualizacoes


def node_aggregate(state: GraphState) -> dict:
    partes = []
    if state.get("resposta_rag"):
        partes.append(f"Sobre a política: {state['resposta_rag']}")
    if state.get("resposta_analytics"):
        partes.append(f"Sobre seus dados: {state['resposta_analytics']}")
    return {"resposta_final": "\n\n".join(partes)}


def node_escalation(state: GraphState) -> dict:
    ticket = escalation_agent(state["pergunta"], state["merchant_id"])
    resposta_final = f"Encaminhei sua solicitação para nossa equipe de suporte (protocolo {ticket.ticket_id})."
    return {
        "ticket": {"ticket_id": ticket.ticket_id, "motivo": ticket.motivo, "prioridade": ticket.prioridade},
        "resposta_final": resposta_final,
    }


def decidir_apos_router(state: GraphState) -> str:
    return "escalation" if "escalonar" in state["intencoes"] else "executar_agentes"


def decidir_apos_agentes(state: GraphState) -> str:
    respostas = [r for r in [state.get("resposta_rag"), state.get("resposta_analytics")] if r]
    if not respostas:
        return "escalation"
    todas_insuficientes = all(
        any(m in r.lower() for m in MARCADORES_RESPOSTA_INSUFICIENTE) for r in respostas
    )
    return "escalation" if todas_insuficientes else "aggregate"


def build_graph():
    grafo = StateGraph(GraphState)
    grafo.add_node("router", node_router)
    grafo.add_node("executar_agentes", node_executar_agentes)
    grafo.add_node("aggregate", node_aggregate)
    grafo.add_node("escalation", node_escalation)
    grafo.add_edge(START, "router")
    grafo.add_conditional_edges("router", decidir_apos_router, {"escalation": "escalation", "executar_agentes": "executar_agentes"})
    grafo.add_conditional_edges("executar_agentes", decidir_apos_agentes, {"escalation": "escalation", "aggregate": "aggregate"})
    grafo.add_edge("aggregate", END)
    grafo.add_edge("escalation", END)
    return grafo.compile()


def merchant_copilot(pergunta: str, merchant_id: str) -> GraphState:
    app = build_graph()
    estado_inicial = {
        "pergunta": pergunta, "merchant_id": merchant_id, "intencoes": [],
        "resposta_rag": None, "resposta_analytics": None, "resposta_final": "", "ticket": None,
    }
    return app.invoke(estado_inicial)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Selecionar um lojista de teste

# COMMAND ----------

df_amostra = spark.sql("SELECT merchant_id, nome_fantasia FROM merchant_copilot.gold.merchant_360 LIMIT 1").toPandas()
merchant_id_teste = df_amostra.iloc[0]["merchant_id"]
print(f"Lojista de teste: {df_amostra.iloc[0]['nome_fantasia']} ({merchant_id_teste})")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Bateria de testes — cobrindo os 5 caminhos possíveis do grafo

# COMMAND ----------

casos_teste = [
    ("Quanto tempo tenho pra contestar um chargeback?", "só RAG (política)"),
    ("Qual minha taxa de chargeback?", "só Analytics (dado do lojista)"),
    ("Qual minha taxa de chargeback e quanto tempo tenho pra contestar?", "RAG + Analytics (mista)"),
    ("Quero falar com um atendente humano agora", "Escalation direto (Router)"),
    ("Qual a taxa de juros pra empréstimo pessoal?", "Escalation por fallback (RAG não encontrou)"),
]

for pergunta, caminho_esperado in casos_teste:
    print(f"\n{'=' * 80}")
    print(f"PERGUNTA: {pergunta}")
    print(f"CAMINHO ESPERADO: {caminho_esperado}")
    print(f"{'=' * 80}")

    resultado = merchant_copilot(pergunta, merchant_id=merchant_id_teste)

    print(f"Intenções do Router: {resultado['intencoes']}")
    print(f"Ticket aberto: {resultado['ticket']}")
    print(f"\nRESPOSTA FINAL:\n{resultado['resposta_final']}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. O que observar em cada cenário
# MAGIC
# MAGIC - **Casos 1 e 2** (RAG ou Analytics sozinho): `ticket` deve vir `None`, resposta
# MAGIC   vinda de um único agente
# MAGIC - **Caso 3** (mista): `intencoes` deve ter as duas categorias, e a resposta final
# MAGIC   deve trazer as duas partes claramente separadas
# MAGIC - **Caso 4** (escalonamento direto): `ticket` deve vir preenchido, sem passar por
# MAGIC   RAG/Analytics
# MAGIC - **Caso 5** (fallback): pergunta fora de escopo classificada como "politica" — o
# MAGIC   RAG não encontra nada, e o Escalation deve ser acionado automaticamente, mesmo
# MAGIC   sem o Router ter mandado pra lá direto
# MAGIC
# MAGIC ## Evolução do Caso 3 (pergunta mista) — duas falhas encontradas e corrigidas
# MAGIC
# MAGIC **Pergunta de teste:** *"Qual minha taxa de chargeback e quanto tempo tenho pra
# MAGIC contestar?"*
# MAGIC
# MAGIC ### Falha 1 — o grafo escalava pra humano em vez de responder
# MAGIC
# MAGIC Na primeira versão, essa pergunta abria um ticket de escalonamento, mesmo o RAG
# MAGIC tendo a resposta certa sobre o prazo. Causa: `decidir_apos_agentes` escalava
# MAGIC assim que **qualquer** agente retornava uma resposta insuficiente — e o
# MAGIC Analytics, recebendo a pergunta inteira (incluindo a parte que não era dele),
# MAGIC tropeçava e retornava "não consigo responder", derrubando a resposta boa do RAG
# MAGIC junto.
# MAGIC
# MAGIC **Correção aplicada:** a condicional passou a escalar só quando **todas** as
# MAGIC respostas forem insuficientes, não quando apenas uma falhar.
# MAGIC
# MAGIC ### Falha 2 — corrigido o escalonamento indevido, a resposta ainda vinha errada
# MAGIC
# MAGIC Com a Falha 1 corrigida, o grafo parou de escalar à toa — mas a resposta final
# MAGIC ainda saía problemática:
# MAGIC
# MAGIC > *"Não tenho essa informação disponível... No entanto, posso dizer que o prazo
# MAGIC > geral para contestação de chargeback é de 15 dias corridos... Sua taxa de
# MAGIC > chargeback é de 0% e seu nível de risco é considerado 'normal'..."*
# MAGIC
# MAGIC O RAG, ao receber a pergunta inteira, tentou "ser útil" e **inventou** um número
# MAGIC de taxa de chargeback — informação que só o Analytics tem acesso, não o RAG. A
# MAGIC causa raiz nunca tinha sido tratada: cada agente recebia a pergunta **completa**,
# MAGIC mesmo quando só uma parte era da competência dele.
# MAGIC
# MAGIC **Correção aplicada:** criamos `decompor_pergunta`, que usa o LLM para separar a
# MAGIC pergunta mista em sub-perguntas independentes — uma por intenção detectada pelo
# MAGIC Router — **antes** de despachar para os agentes. O RAG passou a receber só
# MAGIC *"quanto tempo tenho pra contestar um chargeback?"*, e o Analytics só *"qual
# MAGIC minha taxa de chargeback?"*. O `node_aggregate` também passou a rotular cada
# MAGIC parte da resposta final, no formato:
# MAGIC
# MAGIC > *"Sobre a política: [resposta do RAG, só sobre prazo]*
# MAGIC >
# MAGIC > *Sobre seus dados: [resposta do Analytics, só sobre a taxa]"*
# MAGIC
# MAGIC ### Lição prática
# MAGIC
# MAGIC Corrigir apenas o efeito visível (o grafo escalando sem necessidade) teria
# MAGIC deixado passar um problema mais sério e menos óbvio: respostas erradas ou
# MAGIC inventadas sendo entregues como se fossem corretas. Vale sempre perguntar "por
# MAGIC que o agente errou", não só "o sistema tratou o erro direito".
# MAGIC
# MAGIC ## Próximo passo
# MAGIC
# MAGIC Com o grafo validado fim a fim — incluindo as duas correções acima — seguimos
# MAGIC para empacotar com MLflow (`mlflow.langchain.log_model` / `pyfunc`) e publicar
# MAGIC como Model Serving endpoint, a peça que transforma isso num serviço de IA em
# MAGIC tempo real de verdade, com observabilidade nativa via inference tables.