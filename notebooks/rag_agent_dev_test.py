# Databricks notebook source
# MAGIC %md
# MAGIC # Merchant Copilot — Teste do RAG Agent (dentro do Databricks)
# MAGIC
# MAGIC ## O que estamos fazendo nesta etapa
# MAGIC
# MAGIC Até aqui, validamos peça por peça: os dados sintéticos (`00`), a camada
# MAGIC Bronze/Silver/Gold (`01`) e o índice de Vector Search isolado (`02`, incluindo a
# MAGIC correção de ranking que aplicamos no `pol-001`/`pol-002`).
# MAGIC
# MAGIC Agora damos o primeiro passo rumo aos agentes de verdade: o **RAG Agent**, que é o
# MAGIC componente responsável por responder perguntas de **política** do lojista
# MAGIC (chargeback, MED, antecipação, taxas, prazos), combinando o retrieval do Vector
# MAGIC Search com um LLM que gera a resposta final em linguagem natural, **ancorada nos
# MAGIC documentos recuperados** — sem inventar informação que não esteja neles.
# MAGIC
# MAGIC Este notebook não recria a lógica do zero: ele cola o conteúdo de
# MAGIC `src/agents/rag_agent.py` (o arquivo "de verdade" do projeto, que futuramente vai
# MAGIC rodar publicado como serviço) e testa essa mesma lógica aqui dentro, aproveitando
# MAGIC que o notebook já vem autenticado — não precisamos configurar token manualmente
# MAGIC nesta fase de desenvolvimento.
# MAGIC
# MAGIC ## Plano geral do projeto (recapitulando, resumido)
# MAGIC
# MAGIC | Etapa | Status |
# MAGIC |---|---|
# MAGIC | Dados sintéticos + Medallion (Bronze/Silver/Gold) | ✅ Concluído |
# MAGIC | Vector Search + validação de retrieval | ✅ Concluído |
# MAGIC | **RAG Agent** (política) | 🔵 Estamos aqui |
# MAGIC | Analytics Agent (Text2SQL sobre dados do lojista) | Próximo |
# MAGIC | Router Agent + Escalation Agent | Depois |
# MAGIC | Montagem do grafo completo (LangGraph) | Depois |
# MAGIC | Empacotar com MLflow e publicar como **Model Serving endpoint** (Mosaic AI) | Depois — é isso que vira o "serviço de IA em tempo real" do projeto |
# MAGIC | Avaliação fim a fim com MLflow Evaluate, usando as inference tables do endpoint | Depois |
# MAGIC | Servidor MCP expondo as tools de dado | Em paralelo, antes da montagem do grafo |
# MAGIC
# MAGIC Ou seja: o que rodamos agora é a **validação isolada** do RAG Agent — o
# MAGIC equivalente a um teste unitário manual — antes de conectá-lo ao Router e aos
# MAGIC outros agentes.

# COMMAND ----------

# MAGIC %pip install -U databricks-ai-search openai
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Código do RAG Agent
# MAGIC
# MAGIC Conteúdo idêntico ao arquivo `src/agents/rag_agent.py` do repositório. A função
# MAGIC `_running_inside_databricks()` detecta automaticamente que estamos num notebook
# MAGIC (pela variável de ambiente `DATABRICKS_RUNTIME_VERSION`, definida pelo próprio
# MAGIC Databricks) e usa `WorkspaceClient` para autenticar sozinha — por isso não
# MAGIC precisamos configurar `DATABRICKS_HOST`/`DATABRICKS_TOKEN` aqui.

# COMMAND ----------

from __future__ import annotations

import os
from dataclasses import dataclass, field

from databricks.ai_search.client import VectorSearchClient
from openai import OpenAI

VS_ENDPOINT_NAME = "merchant_copilot_vs"
VS_INDEX_NAME = "merchant_copilot.silver.policy_docs_index"
LLM_MODEL = "databricks-meta-llama-3-3-70b-instruct"
NUM_RESULTS = 5

SYSTEM_PROMPT = """\
Você é o assistente de suporte a lojistas de uma adquirente de pagamentos.

Responda SOMENTE com base nos trechos de documentação fornecidos abaixo. Regras:
- Se a resposta não estiver claramente nos documentos, diga que não tem essa \
informação disponível e sugira abrir um chamado — NUNCA invente prazos, taxas ou \
regras que não estejam explicitamente nos trechos.
- Seja direto e objetivo, como um atendente experiente falando com um lojista, não \
como um manual jurídico.
- Quando fizer sentido, cite de qual política a informação veio (ex: "conforme a \
política de prazo de repasse...").
- Responda em português do Brasil.
"""


def _running_inside_databricks() -> bool:
    return "DATABRICKS_RUNTIME_VERSION" in os.environ


def _get_vector_search_index():
    if _running_inside_databricks():
        vsc = VectorSearchClient()
    else:
        vsc = VectorSearchClient(
            workspace_url=os.environ["DATABRICKS_HOST"].rstrip("/"),
            personal_access_token=os.environ["DATABRICKS_TOKEN"],
        )
    return vsc.get_index(endpoint_name=VS_ENDPOINT_NAME, index_name=VS_INDEX_NAME)


def _get_llm_client() -> OpenAI:
    if _running_inside_databricks():
        from databricks.sdk import WorkspaceClient
        w = WorkspaceClient()
        return OpenAI(
            api_key=w.tokens.create(comment="rag-agent-session").token_value,
            base_url=f"{w.config.host}/serving-endpoints",
        )
    else:
        return OpenAI(
            api_key=os.environ["DATABRICKS_TOKEN"],
            base_url=f"{os.environ['DATABRICKS_HOST'].rstrip('/')}/serving-endpoints",
        )


_vs_index = None
_llm_client = None


def _vs_index_singleton():
    global _vs_index
    if _vs_index is None:
        _vs_index = _get_vector_search_index()
    return _vs_index


def _llm_client_singleton() -> OpenAI:
    global _llm_client
    if _llm_client is None:
        _llm_client = _get_llm_client()
    return _llm_client


@dataclass
class RetrievedDoc:
    doc_id: str
    titulo: str
    categoria: str
    conteudo: str
    score: float


@dataclass
class RagResult:
    resposta: str
    documentos_usados: list = field(default_factory=list)


def retrieve_policy_docs(pergunta: str, num_results: int = NUM_RESULTS):
    index = _vs_index_singleton()
    resultado = index.similarity_search(
        query_text=pergunta,
        columns=["doc_id", "titulo", "categoria", "conteudo"],
        num_results=num_results,
    )
    docs = []
    for linha in resultado["result"]["data_array"]:
        doc_id, titulo, categoria, conteudo, score = linha
        docs.append(RetrievedDoc(doc_id, titulo, categoria, conteudo, score))
    return docs


def _montar_contexto(docs) -> str:
    return "\n\n---\n\n".join(
        f"[{doc.titulo}] (categoria: {doc.categoria})\n{doc.conteudo}" for doc in docs
    )


def gerar_resposta(pergunta: str, docs) -> str:
    if not docs:
        return (
            "Não encontrei nenhuma política relacionada a essa pergunta. "
            "Recomendo abrir um chamado com o suporte para uma resposta específica."
        )
    contexto = _montar_contexto(docs)
    client = _llm_client_singleton()
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": (
                f"Trechos de documentação relevantes:\n\n{contexto}\n\n"
                f"Pergunta do lojista: {pergunta}"
            )},
        ],
        temperature=0.1,
        max_tokens=400,
    )
    return response.choices[0].message.content


def rag_agent(pergunta: str) -> RagResult:
    docs = retrieve_policy_docs(pergunta)
    resposta = gerar_resposta(pergunta, docs)
    return RagResult(resposta=resposta, documentos_usados=docs)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Bateria de testes
# MAGIC
# MAGIC Três perguntas, cada uma testando algo diferente:
# MAGIC
# MAGIC 1. **Pergunta de política clara** (chargeback) — o caso feliz, deve responder
# MAGIC    corretamente citando o prazo de 15 dias
# MAGIC 2. **Pergunta de política clara, tema diferente** (antecipação) — confirma que
# MAGIC    não é sorte, o agente generaliza pra outros temas
# MAGIC 3. **Pergunta fora de escopo** (empréstimo pessoal, que não existe na nossa base
# MAGIC    de políticas) — o teste mais importante: confirma que o agente **recusa
# MAGIC    educadamente** em vez de inventar uma resposta. Isso é o que separa RAG bem
# MAGIC    implementado de um chatbot genérico alucinando.

# COMMAND ----------

perguntas_teste = [
    "Quanto tempo eu tenho pra contestar um chargeback?",
    "Posso antecipar o dinheiro de uma venda parcelada?",
    "Qual a taxa de juros pra empréstimo pessoal?",
]

for pergunta in perguntas_teste:
    print(f"\n{'=' * 80}")
    print(f"PERGUNTA: {pergunta}")
    print(f"{'=' * 80}")

    resultado = rag_agent(pergunta)
    print(f"\nRESPOSTA:\n{resultado.resposta}")
    print(f"\nDocumentos usados: {[d.titulo for d in resultado.documentos_usados]}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. O que observar no resultado
# MAGIC
# MAGIC - Perguntas 1 e 2: a resposta deve citar informação que está literalmente nos
# MAGIC   documentos (prazo de 15 dias / taxa de antecipação entre 1,2% e 2,5%) — não
# MAGIC   uma paráfrase vaga
# MAGIC - Pergunta 3: a resposta deve **recusar** e sugerir abrir chamado, sem tentar
# MAGIC   "ser útil" inventando uma taxa de juros que não existe na base
# MAGIC
# MAGIC Se a pergunta 3 vier com uma resposta inventada, o problema está no
# MAGIC `SYSTEM_PROMPT` — nesse caso, precisamos reforçar a instrução de recusa antes de
# MAGIC seguir para os próximos agentes.
# MAGIC
# MAGIC ## Próximo passo
# MAGIC
# MAGIC Com o RAG Agent validado, seguimos para o `analytics_agent.py` — Text2SQL sobre
# MAGIC `gold.merchant_360` e `gold.merchant_monthly_summary`, pra responder perguntas
# MAGIC sobre a operação financeira do próprio lojista.