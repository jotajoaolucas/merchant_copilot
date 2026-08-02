# Databricks notebook source
# MAGIC %md
# MAGIC # Merchant Copilot — Teste do Escalation Agent
# MAGIC
# MAGIC ## O que estamos fazendo nesta etapa
# MAGIC
# MAGIC O **Escalation Agent** é o mais simples dos quatro: não faz retrieval nem SQL,
# MAGIC só resume a pergunta do lojista em formato estruturado (resumo, motivo,
# MAGIC prioridade) e simula a abertura de um ticket, persistindo numa tabela Delta
# MAGIC (`merchant_copilot.gold.tickets`).
# MAGIC
# MAGIC Ele não decide **se** deve escalar — isso já foi decidido antes (pelo Router,
# MAGIC ou por um fallback do RAG/Analytics quando não conseguem responder). A única
# MAGIC responsabilidade dele é transformar a situação num ticket bem formado.
# MAGIC
# MAGIC ## Decisão de escopo assumida
# MAGIC
# MAGIC Optamos pela versão mais completa: além de gerar o resumo estruturado, o
# MAGIC agente também simula a persistência do ticket numa tabela Delta — isso deixa
# MAGIC o fluxo fim a fim mais demonstrável (dá pra consultar os tickets abertos depois,
# MAGIC como um mini-CRM de suporte).
# MAGIC
# MAGIC ## Onde estamos no plano geral
# MAGIC
# MAGIC | Etapa | Status |
# MAGIC |---|---|
# MAGIC | Dados sintéticos + Medallion | ✅ |
# MAGIC | Vector Search | ✅ |
# MAGIC | RAG Agent | ✅ |
# MAGIC | Analytics Agent | ✅ |
# MAGIC | Router Agent | ✅ |
# MAGIC | **Escalation Agent** | 🔵 Estamos aqui |
# MAGIC | Grafo completo (LangGraph) | Próximo |
# MAGIC | Empacotar com MLflow + Model Serving endpoint | Depois |
# MAGIC | Avaliação fim a fim com MLflow Evaluate | Depois |
# MAGIC | Servidor MCP | Em paralelo, antes do grafo |
# MAGIC
# MAGIC Com este agente validado, os **4 agentes individuais estarão prontos** — o
# MAGIC próximo passo de verdade é a montagem do grafo em LangGraph, conectando tudo.

# COMMAND ----------

# MAGIC %pip install -U openai
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Código do Escalation Agent
# MAGIC
# MAGIC Idêntico ao `src/agents/escalation_agent.py` do repositório.

# COMMAND ----------

from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

from openai import OpenAI

CATALOG = "merchant_copilot"
TICKETS_TABLE = f"{CATALOG}.gold.tickets"
LLM_MODEL = "databricks-meta-llama-3-3-70b-instruct"

PRIORIDADES_VALIDAS = {"baixa", "media", "alta"}

SYSTEM_PROMPT_ESCALATION = """\
Você resume a situação de um lojista para um atendente humano de uma adquirente \
de pagamentos assumir o caso.

Gere um resumo objetivo (2-3 frases) da pergunta/problema, classifique o motivo \
em uma palavra ou expressão curta (ex: "chargeback", "reclamação", "fora_de_escopo", \
"pedido_explicito_humano", "dúvida_complexa") e defina a prioridade:
- "alta": urgência clara, insatisfação forte, risco de perda do lojista, questão \
jurídica/financeira sensível
- "media": dúvida legítima que o sistema não conseguiu resolver, sem urgência aparente
- "baixa": pedido de contato humano sem motivo aparente de urgência

Responda APENAS com um JSON no formato:
{"resumo": "...", "motivo": "...", "prioridade": "baixa|media|alta"}
Sem nenhum texto antes ou depois do JSON.
"""


def _running_inside_databricks() -> bool:
    return "DATABRICKS_RUNTIME_VERSION" in os.environ


def _get_llm_client() -> OpenAI:
    if _running_inside_databricks():
        from databricks.sdk import WorkspaceClient
        w = WorkspaceClient()
        return OpenAI(
            api_key=w.tokens.create(comment="escalation-agent-session").token_value,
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
class Ticket:
    ticket_id: str
    merchant_id: str
    pergunta_original: str
    resumo: str
    motivo: str
    prioridade: str
    status: str
    criado_em: str


# Passo 1: LLM resume a situação em formato estruturado
def _resumir_situacao(pergunta: str) -> dict:
    client = _llm_client_singleton()
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT_ESCALATION},
            {"role": "user", "content": pergunta},
        ],
        temperature=0.1,
        max_tokens=200,
    )
    bruto = response.choices[0].message.content.strip()

    try:
        dados = json.loads(bruto)
        prioridade = dados.get("prioridade", "media")
        if prioridade not in PRIORIDADES_VALIDAS:
            prioridade = "media"
        return {
            "resumo": dados.get("resumo", pergunta),
            "motivo": dados.get("motivo", "nao_classificado"),
            "prioridade": prioridade,
        }
    except (json.JSONDecodeError, AttributeError):
        return {"resumo": pergunta, "motivo": "nao_classificado", "prioridade": "media"}


# Passo 2: garante que a tabela de tickets existe
def _garantir_tabela_tickets() -> None:
    spark.sql(f"""
        CREATE TABLE IF NOT EXISTS {TICKETS_TABLE} (
            ticket_id STRING,
            merchant_id STRING,
            pergunta_original STRING,
            resumo STRING,
            motivo STRING,
            prioridade STRING,
            status STRING,
            criado_em TIMESTAMP
        ) USING DELTA
    """)


# Passo 3: persiste o ticket como uma nova linha (append)
def _salvar_ticket(ticket: Ticket) -> None:
    df = spark.createDataFrame([{
        "ticket_id": ticket.ticket_id,
        "merchant_id": ticket.merchant_id,
        "pergunta_original": ticket.pergunta_original,
        "resumo": ticket.resumo,
        "motivo": ticket.motivo,
        "prioridade": ticket.prioridade,
        "status": ticket.status,
        "criado_em": ticket.criado_em,
    }])
    df.write.mode("append").saveAsTable(TICKETS_TABLE)


# Função pública do agente
def escalation_agent(pergunta: str, merchant_id: str) -> Ticket:
    situacao = _resumir_situacao(pergunta)

    ticket = Ticket(
        ticket_id=str(uuid.uuid4()),
        merchant_id=merchant_id,
        pergunta_original=pergunta,
        resumo=situacao["resumo"],
        motivo=situacao["motivo"],
        prioridade=situacao["prioridade"],
        status="aberto",
        criado_em=datetime.now(timezone.utc).isoformat(),
    )

    _garantir_tabela_tickets()
    _salvar_ticket(ticket)

    return ticket

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Selecionar um lojista de teste

# COMMAND ----------

df_amostra = spark.sql(
    "SELECT merchant_id, nome_fantasia FROM merchant_copilot.gold.merchant_360 LIMIT 1"
).toPandas()
merchant_id_teste = df_amostra.iloc[0]["merchant_id"]
print(f"Lojista de teste: {df_amostra.iloc[0]['nome_fantasia']} ({merchant_id_teste})")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Bateria de testes — três motivos diferentes de escalonamento

# COMMAND ----------

casos_teste = [
    "Quero falar com um atendente humano agora, isso é urgente!",
    "Meu funcionário está me processando na justiça trabalhista, o que eu faço?",
    "Não estou satisfeito com as respostas, preciso de ajuda com meu caso específico.",
]

tickets_criados = []
for pergunta in casos_teste:
    print(f"\n{'=' * 80}")
    print(f"PERGUNTA: {pergunta}")
    print(f"{'=' * 80}")

    ticket = escalation_agent(pergunta, merchant_id=merchant_id_teste)
    tickets_criados.append(ticket)

    print(f"Ticket ID: {ticket.ticket_id}")
    print(f"Resumo: {ticket.resumo}")
    print(f"Motivo: {ticket.motivo}")
    print(f"Prioridade: {ticket.prioridade}")
    print(f"Status: {ticket.status}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Conferir a persistência na tabela Delta

# COMMAND ----------

display(
    spark.sql(f"""
        SELECT * FROM merchant_copilot.gold.tickets
        WHERE merchant_id = '{merchant_id_teste}'
        ORDER BY criado_em DESC
    """)
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. O que observar
# MAGIC
# MAGIC - Cada um dos 3 casos deve ter uma **prioridade diferente** condizente com o
# MAGIC   tom da pergunta (o primeiro, mais urgente, deveria vir "alta"; os outros
# MAGIC   variam conforme o julgamento do LLM)
# MAGIC - O `motivo` deve refletir a natureza de cada caso, não vir genérico
# MAGIC   ("nao_classificado") — se vier genérico com frequência, o JSON está
# MAGIC   quebrando e vale investigar o prompt
# MAGIC - A célula 4 deve mostrar as 3 linhas persistidas na tabela `tickets`,
# MAGIC   confirmando que a escrita Delta funcionou
# MAGIC
# MAGIC ## Próximo passo
# MAGIC
# MAGIC Com os 4 agentes individuais validados, a próxima etapa é montar o
# MAGIC `src/graph/merchant_copilot_graph.py` — conectando Router, RAG, Analytics e
# MAGIC Escalation num único grafo LangGraph, incluindo a aresta de fallback (RAG ou
# MAGIC Analytics sem resposta boa → Escalation) que discutimos antes.