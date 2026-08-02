"""
Merchant Copilot — Analytics Agent (Text2SQL)
================================================

Responsável por responder perguntas sobre a OPERAÇÃO do próprio lojista (volume
transacionado, ticket médio, taxa de chargeback, repasses), traduzindo linguagem
natural em SQL sobre as tabelas Gold (`merchant_360`, `merchant_monthly_summary`).

Mesma dualidade de autenticação do rag_agent.py: detecta automaticamente se está
rodando dentro de um notebook/job Databricks ou em ambiente externo.

## Decisão de design: isolamento por merchant_id na ORIGEM dos dados

Primeira versão deste agente tentava filtrar o resultado do LLM por fora (envolvendo
o SQL gerado como subquery e aplicando WHERE merchant_id = ...). Isso quebrou na
prática: se o LLM não incluísse a coluna merchant_id no SELECT, o filtro por fora
não tinha o que filtrar, e a query falhava.

A versão atual resolve isso de forma estrutural: o LLM nunca enxerga as tabelas reais.
Ele gera SQL contra nomes de tabela "lógicos" (merchant_360, merchant_monthly_summary,
sem catálogo/schema). Antes de executar, envolvemos essa query em CTEs que JÁ vêm
filtradas por merchant_id, lendo das tabelas reais. Ou seja: o filtro de segurança
acontece antes do LLM entrar em cena, não depois — não depende de nenhum
comportamento do modelo para funcionar.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

import pandas as pd
from openai import OpenAI

CATALOG = "merchant_copilot"

# Nomes "lógicos" que o LLM enxerga — únicos e reaproveitados em prompt e validação,
# pra não duplicar essa lista em mais de um lugar do código.
ALLOWED_TABLES = {"merchant_360", "merchant_monthly_summary"}

LLM_MODEL = "databricks-meta-llama-3-3-70b-instruct"

SCHEMA_DESCRIPTION = """\
Tabela: merchant_360 (uma linha por lojista, dados totalizados, já filtrada para o \
lojista da sessão atual)
Colunas: merchant_id, nome_fantasia, segmento, uf, meses_de_casa, plano_taxas,
total_transacoes, total_aprovadas, total_negadas, total_estornadas,
valor_total_aprovado, ticket_medio, data_ultima_transacao, total_chargebacks,
chargebacks_perdidos, valor_total_repassado, data_ultimo_repasse,
taxa_aprovacao_pct, taxa_chargeback_pct, nivel_risco_chargeback

Tabela: merchant_monthly_summary (uma linha por mês, já filtrada para o lojista da \
sessão atual)
Colunas: merchant_id, ano_mes, qtd_transacoes_aprovadas, valor_transacionado,
ticket_medio
"""

SYSTEM_PROMPT_SQL = f"""\
Você traduz perguntas de um lojista sobre a própria operação financeira em SQL \
para o Databricks (dialeto Spark SQL).

Esquema disponível (as tabelas já contêm apenas os dados do lojista consultante,
use apenas o nome da tabela, sem catálogo/schema):
{SCHEMA_DESCRIPTION}

Regras OBRIGATÓRIAS:
- Gere APENAS uma instrução SELECT. Nunca gere INSERT, UPDATE, DELETE, DROP, ALTER \
ou qualquer DDL/DML.
- Use APENAS os nomes de tabela merchant_360 e merchant_monthly_summary.
- Não é necessário filtrar por merchant_id — as tabelas já vêm filtradas.
- Responda APENAS com o SQL, sem explicações, sem markdown, sem ponto e vírgula final.
- Se a pergunta não puder ser respondida com o esquema disponível, responda \
exatamente: NAO_APLICAVEL
"""

SYSTEM_PROMPT_SUMMARY = """\
Você é o assistente de suporte a lojistas de uma adquirente de pagamentos.
Você recebeu o resultado de uma consulta aos dados financeiros do próprio lojista —
os dados retornados SEMPRE pertencem apenas ao lojista autenticado na sessão atual,
nunca a outros lojistas, mesmo que a pergunta original mencione "todos os lojistas"
ou cite outro lojista.

Explique o resultado de forma direta e natural, como um atendente falando com o
lojista. Regras:
- Responda apenas sobre os dados DO PRÓPRIO lojista — nunca amplie a resposta pra
  sugerir que o número representa outros lojistas ou o total da rede.
- Se a pergunta original pedir dados de outros lojistas ou de "todos os lojistas",
  deixe claro na resposta que você só tem acesso aos dados do lojista atual.
- Não descreva a tabela, responda a pergunta diretamente, citando os números.
- Responda em português do Brasil.
"""


class SqlSecurityError(Exception):
    """Levantada quando o SQL gerado pelo LLM viola alguma regra de segurança."""


def _running_inside_databricks() -> bool:
    # Databricks define essa variável de ambiente automaticamente em clusters/jobs.
    return "DATABRICKS_RUNTIME_VERSION" in os.environ


def _get_llm_client() -> OpenAI:
    if _running_inside_databricks():
        from databricks.sdk import WorkspaceClient
        w = WorkspaceClient()
        return OpenAI(
            api_key=w.tokens.create(comment="analytics-agent-session").token_value,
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


# ---------------------------------------------------------------------------
# Etapa 1 — Geração do SQL (o LLM só vê os nomes lógicos das tabelas)
# ---------------------------------------------------------------------------

def gerar_sql(pergunta: str) -> str | None:
    """Traduz a pergunta em SQL. Retorna None se o LLM julgar não aplicável."""
    client = _llm_client_singleton()
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT_SQL},
            {"role": "user", "content": pergunta},
        ],
        temperature=0.0,  # zero — geração de SQL não deve ter variação
        max_tokens=300,
    )
    sql = response.choices[0].message.content.strip()
    if sql == "NAO_APLICAVEL":
        return None
    return sql


# ---------------------------------------------------------------------------
# Etapa 2 — Validação de segurança do SQL gerado
# ---------------------------------------------------------------------------

_FORBIDDEN_KEYWORDS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|TRUNCATE|MERGE|GRANT|REVOKE)\b",
    re.IGNORECASE,
)


def validar_sql(sql: str) -> None:
    """Levanta SqlSecurityError se o SQL violar qualquer regra. Não corrige nada
    sozinho — validação é "passa ou explode", nunca tenta consertar por conta própria.
    """
    sql_normalizado = sql.strip().rstrip(";")

    if not re.match(r"^\s*SELECT\b", sql_normalizado, re.IGNORECASE):
        raise SqlSecurityError("SQL gerado não é um SELECT.")

    if _FORBIDDEN_KEYWORDS.search(sql_normalizado):
        raise SqlSecurityError("SQL gerado contém palavra-chave não permitida.")

    if sql_normalizado.count(";") > 0:
        raise SqlSecurityError("SQL gerado contém múltiplas instruções.")

    tabelas_referenciadas = set(re.findall(
        r"(?:FROM|JOIN)\s+([a-zA-Z0-9_.`]+)", sql_normalizado, re.IGNORECASE
    ))
    tabelas_referenciadas = {t.strip("`").lower() for t in tabelas_referenciadas}

    if not tabelas_referenciadas.issubset(ALLOWED_TABLES):
        tabelas_invalidas = tabelas_referenciadas - ALLOWED_TABLES
        raise SqlSecurityError(f"SQL referencia tabela não permitida: {tabelas_invalidas}")


def _montar_sql_com_escopo(sql_llm: str, merchant_id: str) -> str:
    """Envolve o SQL do LLM em CTEs já filtradas por merchant_id. O filtro
    acontece na origem dos dados, antes da query do LLM rodar — por isso não
    depende de nenhuma coluna específica estar presente no SELECT final.
    """
    sql_sem_ponto_virgula = sql_llm.strip().rstrip(";")
    # merchant_id vem da sessão autenticada, nunca da pergunta do usuário —
    # por isso é seguro interpolar diretamente aqui.
    return f"""
WITH merchant_360 AS (
    SELECT * FROM {CATALOG}.gold.merchant_360 WHERE merchant_id = '{merchant_id}'
),
merchant_monthly_summary AS (
    SELECT * FROM {CATALOG}.gold.merchant_monthly_summary WHERE merchant_id = '{merchant_id}'
)
{sql_sem_ponto_virgula}
""".strip()


# ---------------------------------------------------------------------------
# Etapa 3 — Execução (dupla implementação: Spark dentro do notebook, SQL
# connector fora)
# ---------------------------------------------------------------------------

def executar_sql(sql: str) -> pd.DataFrame:
    if _running_inside_databricks():
        return spark.sql(sql).toPandas()  # noqa: F821 — `spark` já existe no notebook
    else:
        from databricks import sql as databricks_sql

        with databricks_sql.connect(
            server_hostname=os.environ["DATABRICKS_HOST"].replace("https://", ""),
            http_path=os.environ["DATABRICKS_SQL_HTTP_PATH"],
            access_token=os.environ["DATABRICKS_TOKEN"],
        ) as conn:
            with conn.cursor() as cursor:
                cursor.execute(sql)
                return cursor.fetchall_arrow().to_pandas()


# ---------------------------------------------------------------------------
# Etapa 4 — Resumo em linguagem natural do resultado tabular
# ---------------------------------------------------------------------------

def resumir_resultado(pergunta: str, df: pd.DataFrame) -> str:
    if df.empty:
        return "Não encontrei dados para responder essa pergunta com as informações disponíveis."

    client = _llm_client_singleton()
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT_SUMMARY},
            {"role": "user", "content": (
                f"Pergunta do lojista: {pergunta}\n\n"
                f"Resultado da consulta (formato tabular):\n{df.to_markdown(index=False)}"
            )},
        ],
        temperature=0.2,
        max_tokens=300,
    )
    return response.choices[0].message.content


# ---------------------------------------------------------------------------
# Função pública do agente
# ---------------------------------------------------------------------------

@dataclass
class AnalyticsResult:
    resposta: str
    sql_executado: str | None
    dataframe: pd.DataFrame | None


def analytics_agent(pergunta: str, merchant_id: str) -> AnalyticsResult:
    """Ponto de entrada único do Analytics Agent.

    `merchant_id` é OBRIGATÓRIO e deve vir da sessão autenticada do lojista —
    nunca deve ser extraído da pergunta em linguagem natural. É essa separação,
    combinada com o escopo aplicado em `_montar_sql_com_escopo`, que garante
    que o agente não pode ser manipulado via prompt injection para vazar dados
    de outro lojista.
    """
    # 1. LLM traduz a pergunta em SQL, sem saber qual é o lojista
    sql_bruto = gerar_sql(pergunta)
    if sql_bruto is None:
        return AnalyticsResult(
            resposta=(
                "Não consigo responder essa pergunta com os dados de operação "
                "disponíveis. Posso ajudar com dúvidas sobre suas transações, "
                "repasses ou taxa de chargeback."
            ),
            sql_executado=None,
            dataframe=None,
        )

    # 2. Validação de segurança do SQL gerado (só SELECT, só tabelas permitidas)
    validar_sql(sql_bruto)

    # 3. Escopo por lojista aplicado na origem, via CTEs
    sql_final = _montar_sql_com_escopo(sql_bruto, merchant_id)

    # 4. Executa e traduz o resultado tabular de volta pra linguagem natural
    df = executar_sql(sql_final)
    resposta = resumir_resultado(pergunta, df)

    return AnalyticsResult(resposta=resposta, sql_executado=sql_final, dataframe=df)
