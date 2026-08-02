"""
Merchant Copilot — Escalation Agent
======================================

O mais simples dos quatro agentes: não faz retrieval nem SQL — apenas resume a
pergunta (ou conversa) do lojista em um formato estruturado e simula a abertura
de um ticket para atendimento humano, persistindo em uma tabela Delta.

É acionado em dois cenários (decisão tomada no grafo, não aqui):
1. Diretamente pelo Router, quando a pergunta já chega fora de escopo ou pede
   explicitamente por um humano.
2. Como fallback, quando o RAG ou o Analytics Agent não conseguem responder com
   confiança suficiente.

Este agente NÃO decide se deve escalar — essa decisão já foi tomada antes dele
ser chamado. A única responsabilidade dele é transformar a situação em um ticket
bem formado, com prioridade e categoria, para o atendente humano não perder tempo
reconstruindo o contexto.
"""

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


# ---------------------------------------------------------------------------
# Etapa 1 — Resumir a situação em formato estruturado
# ---------------------------------------------------------------------------

def _resumir_situacao(pergunta: str) -> dict:
    """Chama o LLM para gerar resumo/motivo/prioridade. Fallback seguro caso o
    JSON venha malformado: prioridade "media" e motivo genérico, nunca falha
    silenciosamente sem abrir o ticket — melhor um ticket com metadado pobre do
    que nenhum ticket.
    """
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
        return {
            "resumo": pergunta,
            "motivo": "nao_classificado",
            "prioridade": "media",
        }


# ---------------------------------------------------------------------------
# Etapa 2 — Persistir o ticket (Delta, append)
# ---------------------------------------------------------------------------

def _garantir_tabela_tickets() -> None:
    """Cria a tabela de tickets se ainda não existir. Roda uma vez por sessão
    na prática (custo de um CREATE TABLE IF NOT EXISTS é desprezível).
    """
    if _running_inside_databricks():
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
    # Fora do Databricks, assumimos que a tabela já existe (criada via notebook) —
    # rodar DDL a partir de um serviço externo a cada chamada seria desnecessário.


def _salvar_ticket(ticket: Ticket) -> None:
    if _running_inside_databricks():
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
    else:
        from databricks import sql as databricks_sql

        with databricks_sql.connect(
            server_hostname=os.environ["DATABRICKS_HOST"].replace("https://", ""),
            http_path=os.environ["DATABRICKS_SQL_HTTP_PATH"],
            access_token=os.environ["DATABRICKS_TOKEN"],
        ) as conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    f"""
                    INSERT INTO {TICKETS_TABLE}
                    (ticket_id, merchant_id, pergunta_original, resumo, motivo,
                     prioridade, status, criado_em)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ticket.ticket_id, ticket.merchant_id, ticket.pergunta_original,
                        ticket.resumo, ticket.motivo, ticket.prioridade,
                        ticket.status, ticket.criado_em,
                    ),
                )


# ---------------------------------------------------------------------------
# Função pública do agente
# ---------------------------------------------------------------------------

def escalation_agent(pergunta: str, merchant_id: str) -> Ticket:
    """Ponto de entrada único do Escalation Agent: resume a situação, monta o
    ticket e persiste na tabela Delta de tickets.
    """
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
