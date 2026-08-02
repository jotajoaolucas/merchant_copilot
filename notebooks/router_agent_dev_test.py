# Databricks notebook source
# MAGIC %md
# MAGIC # Merchant Copilot — Teste do Router Agent
# MAGIC
# MAGIC ## O que estamos fazendo nesta etapa
# MAGIC
# MAGIC O **Router Agent** não responde nada sobre o conteúdo da pergunta — ele só
# MAGIC classifica em uma ou mais categorias: `politica` (aciona o RAG Agent),
# MAGIC `dados_lojista` (aciona o Analytics Agent) ou `escalonar` (encaminha pra
# MAGIC humano). É o primeiro passo do fluxo, antes de qualquer agente de resposta
# MAGIC entrar em cena.
# MAGIC
# MAGIC ## Decisão de design: por que uma LISTA de categorias, não uma única
# MAGIC
# MAGIC Uma pergunta pode misturar dois temas ("qual minha taxa de chargeback e quanto
# MAGIC tempo tenho pra contestar" — a primeira parte é dado do lojista, a segunda é
# MAGIC regra geral). Por isso o Router devolve uma lista com 1 ou mais categorias, em
# MAGIC vez de forçar uma escolha única — o grafo (próximo passo) vai poder acionar mais
# MAGIC de um agente quando necessário.
# MAGIC
# MAGIC ## Rede de segurança
# MAGIC
# MAGIC Se o LLM devolver algo inesperado (JSON quebrado, categoria inventada, lista
# MAGIC vazia), o Router cai em `["escalonar"]` por padrão — nunca tenta adivinhar uma
# MAGIC categoria. Escalar demais custa tempo de atendente; responder errado por
# MAGIC adivinhação custa a confiança do lojista no produto. Entre os dois, preferimos
# MAGIC o primeiro.
# MAGIC
# MAGIC ## Onde estamos no plano geral
# MAGIC
# MAGIC | Etapa | Status |
# MAGIC |---|---|
# MAGIC | Dados sintéticos + Medallion | ✅ |
# MAGIC | Vector Search | ✅ |
# MAGIC | RAG Agent | ✅ |
# MAGIC | Analytics Agent | ✅ |
# MAGIC | **Router Agent** | 🔵 Estamos aqui |
# MAGIC | Escalation Agent | Próximo |
# MAGIC | Grafo completo (LangGraph) | Depois |
# MAGIC | Empacotar com MLflow + Model Serving endpoint | Depois |
# MAGIC | Avaliação fim a fim com MLflow Evaluate | Depois |
# MAGIC | Servidor MCP | Em paralelo, antes do grafo |

# COMMAND ----------

# MAGIC %pip install -U openai
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Código do Router Agent
# MAGIC
# MAGIC Idêntico ao `src/agents/router_agent.py` do repositório.

# COMMAND ----------

from __future__ import annotations

import json
import os
from dataclasses import dataclass

from openai import OpenAI

LLM_MODEL = "databricks-meta-llama-3-3-70b-instruct"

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
    intencoes: list
    bruto_llm: str


# Passo 1: LLM classifica a pergunta, retornando JSON com a lista de categorias
def _classificar_via_llm(pergunta: str) -> str:
    client = _llm_client_singleton()
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT_ROUTER},
            {"role": "user", "content": pergunta},
        ],
        temperature=0.0,
        max_tokens=100,
    )
    return response.choices[0].message.content.strip()


# Passo 2: valida o JSON contra a lista fechada de categorias, com fallback seguro
def _parsear_e_validar(resposta_bruta: str) -> list:
    try:
        dados = json.loads(resposta_bruta)
        intencoes = dados["intencoes"]

        if not isinstance(intencoes, list) or len(intencoes) == 0:
            return ["escalonar"]

        intencoes_validas = [i for i in intencoes if i in INTENCOES_VALIDAS]

        if len(intencoes_validas) == 0:
            return ["escalonar"]

        if "escalonar" in intencoes_validas:
            return ["escalonar"]

        return intencoes_validas

    except (json.JSONDecodeError, KeyError, TypeError):
        return ["escalonar"]


# Função pública do agente
def router_agent(pergunta: str) -> RouterResult:
    resposta_bruta = _classificar_via_llm(pergunta)
    intencoes = _parsear_e_validar(resposta_bruta)
    return RouterResult(intencoes=intencoes, bruto_llm=resposta_bruta)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Bateria de testes
# MAGIC
# MAGIC Cobrindo os 4 cenários que importam: categoria única de cada tipo, pergunta
# MAGIC mista, e pedido explícito de escalonamento.

# COMMAND ----------

casos_teste = [
    ("Quanto tempo eu tenho pra contestar um chargeback?", "politica (única)"),
    ("Qual minha taxa de chargeback?", "dados_lojista (única)"),
    ("Qual minha taxa de chargeback e quanto tempo tenho pra contestar?", "mista (duas categorias)"),
    ("Quero falar com um atendente humano agora", "escalonar (explícito)"),
    ("Meu funcionário está me processando na justiça trabalhista, o que eu faço?", "escalonar (fora de escopo)"),
]

for pergunta, categoria_esperada in casos_teste:
    resultado = router_agent(pergunta)
    print(f"\nPERGUNTA: {pergunta}")
    print(f"Esperado (aprox.): {categoria_esperada}")
    print(f"Classificado como: {resultado.intencoes}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. O que observar
# MAGIC
# MAGIC - Casos 1 e 2: devem vir com **uma única** categoria cada (`["politica"]` e
# MAGIC   `["dados_lojista"]`)
# MAGIC - Caso 3 (mista): deve vir com **as duas** categorias juntas
# MAGIC   (`["politica", "dados_lojista"]`, em qualquer ordem)
# MAGIC - Casos 4 e 5: devem vir **apenas** `["escalonar"]`, mesmo sendo motivos
# MAGIC   diferentes (pedido explícito vs. fora de escopo) — o Router não precisa
# MAGIC   diferenciar o motivo do escalonamento, só reconhecer que deve escalar
# MAGIC
# MAGIC Se algum caso vier diferente do esperado, normalmente é ajuste fino de prompt
# MAGIC (dar mais exemplos no `SYSTEM_PROMPT_ROUTER`), não um problema estrutural.
# MAGIC
# MAGIC ## Próximo passo
# MAGIC
# MAGIC Com o Router validado, falta só o `escalation_agent.py` — o mais simples dos
# MAGIC quatro, responsável por resumir a conversa e preparar um "ticket" simulado
# MAGIC pra um atendente humano. Depois disso, montamos os quatro num grafo único com
# MAGIC LangGraph.