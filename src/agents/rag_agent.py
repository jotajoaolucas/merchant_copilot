"""
Merchant Copilot — RAG Agent
=============================

Responsável por responder perguntas de POLÍTICA/REGRA do lojista (chargeback, MED,
antecipação, taxas, prazos de repasse, KYC), usando o índice de Vector Search
(`merchant_copilot.silver.policy_docs_index`) validado nos notebooks 00-02.

Autenticação dupla (detecção automática de ambiente):
- Rodando DENTRO de um notebook/job Databricks: usa `WorkspaceClient`, que já vem
  autenticado automaticamente — não precisa configurar nada.
- Rodando FORA (ambiente local, container, futuro Model Serving/FastAPI): usa
  `DATABRICKS_HOST` + `DATABRICKS_TOKEN` via variável de ambiente.

Essa dualidade existe de propósito: a lógica de negócio do agente (retrieval + geração
de resposta) é IDÊNTICA nos dois casos — só a forma de obter credenciais muda. Isso é
o que permite testar rápido dentro de um notebook agora, e reaproveitar exatamente o
mesmo código quando o agente for empacotado com MLflow e publicado como Model Serving
endpoint mais adiante (ver plano no notebook de teste que acompanha este arquivo).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from databricks.ai_search.client import VectorSearchClient
from openai import OpenAI

# ---------------------------------------------------------------------------
# Configuração
# ---------------------------------------------------------------------------

VS_ENDPOINT_NAME = "merchant_copilot_vs"
VS_INDEX_NAME = "merchant_copilot.silver.policy_docs_index"
LLM_MODEL = "databricks-meta-llama-3-3-70b-instruct"

NUM_RESULTS = 5  # aumentado de 3 pra 5, conforme melhoria #3 do backlog do notebook 02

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
    """Databricks define essa variável de ambiente automaticamente em clusters/jobs."""
    return "DATABRICKS_RUNTIME_VERSION" in os.environ


def _get_vector_search_index():
    if _running_inside_databricks():
        vsc = VectorSearchClient()  # autentica sozinho dentro do notebook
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


# ---------------------------------------------------------------------------
# Estruturas de dados
# ---------------------------------------------------------------------------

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
    documentos_usados: list[RetrievedDoc] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Etapa 1 — Retrieval
# ---------------------------------------------------------------------------

def retrieve_policy_docs(pergunta: str, num_results: int = NUM_RESULTS) -> list[RetrievedDoc]:
    """Busca os documentos de política mais relevantes para a pergunta do lojista.

    Candidata natural a virar uma tool de servidor MCP (`search_policy_docs`) no
    próximo passo do projeto — assinatura simples (string entra, lista estruturada
    sai), sem estado interno.
    """
    index = _vs_index_singleton()
    resultado = index.similarity_search(
        query_text=pergunta,
        columns=["doc_id", "titulo", "categoria", "conteudo"],
        num_results=num_results,
    )

    docs = []
    for linha in resultado["result"]["data_array"]:
        doc_id, titulo, categoria, conteudo, score = linha
        docs.append(RetrievedDoc(
            doc_id=doc_id, titulo=titulo, categoria=categoria,
            conteudo=conteudo, score=score,
        ))
    return docs


# ---------------------------------------------------------------------------
# Etapa 2 — Geração da resposta ancorada no contexto recuperado
# ---------------------------------------------------------------------------

def _montar_contexto(docs: list[RetrievedDoc]) -> str:
    blocos = []
    for doc in docs:
        blocos.append(f"[{doc.titulo}] (categoria: {doc.categoria})\n{doc.conteudo}")
    return "\n\n---\n\n".join(blocos)


def gerar_resposta(pergunta: str, docs: list[RetrievedDoc]) -> str:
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
        temperature=0.1,  # baixa — queremos respostas consistentes, não criativas
        max_tokens=400,
    )
    return response.choices[0].message.content


# ---------------------------------------------------------------------------
# Função pública do agente (ponto de entrada usado pelo grafo LangGraph)
# ---------------------------------------------------------------------------

def rag_agent(pergunta: str) -> RagResult:
    """Ponto de entrada único do RAG Agent: recupera contexto e gera resposta.

    Interface simples (string entra, RagResult sai) de propósito — quando este
    módulo virar um node do LangGraph, o node será só um adaptador fino em cima
    desta função, sem lógica de negócio duplicada.
    """
    docs = retrieve_policy_docs(pergunta)
    resposta = gerar_resposta(pergunta, docs)
    return RagResult(resposta=resposta, documentos_usados=docs)
