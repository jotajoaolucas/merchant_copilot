# Databricks notebook source
# MAGIC %md
# MAGIC # Merchant Copilot — 02. Vector Search Setup
# MAGIC
# MAGIC ## Objetivo deste notebook
# MAGIC
# MAGIC Até aqui temos os `policy_docs` como uma tabela Delta comum (`silver.policy_docs`) —
# MAGIC uma tabela relacional não serve pra busca semântica. Este notebook:
# MAGIC
# MAGIC 1. Habilita **Change Data Feed** na tabela de origem (pré-requisito do Vector Search
# MAGIC    pra manter o índice sincronizado automaticamente quando os docs mudarem)
# MAGIC 2. Cria um **índice de Vector Search gerenciado** (Databricks calcula os embeddings
# MAGIC    pra você, usando um modelo de embedding hospedado — não precisamos rodar nada
# MAGIC    de embedding manualmente)
# MAGIC 3. Testa uma consulta de retrieval isolada, **sem envolver nenhum agente ainda** —
# MAGIC    é importante validar que a busca semântica funciona bem antes de conectar ao
# MAGIC    RAG Agent, senão fica difícil saber se um erro futuro é do índice ou do agente
# MAGIC
# MAGIC O endpoint `merchant_copilot_vs` já foi criado e validado no teste de viabilidade
# MAGIC inicial (está `ONLINE`) — aqui só criamos o índice dentro dele.

# COMMAND ----------

#%pip install -U databricks-ai-search
#dbutils.library.restartPython()

# COMMAND ----------

CATALOG = "merchant_copilot"
ENDPOINT_NAME = "merchant_copilot_vs"
SOURCE_TABLE = f"{CATALOG}.silver.policy_docs"
INDEX_NAME = f"{CATALOG}.silver.policy_docs_index"

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Habilitar Change Data Feed na tabela de origem
# MAGIC
# MAGIC O índice de Vector Search do tipo "Delta Sync" acompanha mudanças na tabela via CDF.
# MAGIC Sem isso, o índice não sabe quando um documento novo foi inserido ou um existente
# MAGIC foi alterado.

# COMMAND ----------

spark.sql(f"""
    ALTER TABLE {SOURCE_TABLE}
    SET TBLPROPERTIES (delta.enableChangeDataFeed = true)
""")

print(f"Change Data Feed habilitado em {SOURCE_TABLE}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Criar o índice de Vector Search
# MAGIC
# MAGIC Usamos `pipeline_type="TRIGGERED"` (sincronização sob demanda, mais barata e
# MAGIC suficiente pro nosso caso — os documentos de política não mudam com frequência)
# MAGIC em vez de `CONTINUOUS` (que ficaria consumindo recursos o tempo todo, sem
# MAGIC necessidade aqui).
# MAGIC
# MAGIC `embedding_source_column` aponta pra coluna `conteudo`, que é o texto que será
# MAGIC vetorizado. `primary_key` é o `doc_id`, que já criamos no notebook `00`.

# COMMAND ----------

from databricks.ai_search.client import VectorSearchClient

vsc = VectorSearchClient()
resposta = vsc.list_indexes(ENDPOINT_NAME)
print(resposta)

# COMMAND ----------

resposta = vsc.list_indexes(ENDPOINT_NAME)
existing_indexes = [
    idx["name"] for idx in resposta.get("vector_indexes", [])
]

if INDEX_NAME in existing_indexes:
    print(f"Índice {INDEX_NAME} já existe — pulando criação.")
else:
    vsc.create_delta_sync_index(
        endpoint_name=ENDPOINT_NAME,
        index_name=INDEX_NAME,
        source_table_name=SOURCE_TABLE,
        pipeline_type="TRIGGERED",
        primary_key="doc_id",
        embedding_source_column="conteudo",
        embedding_model_endpoint_name="databricks-gte-large-en",
    )
    print(f"Índice {INDEX_NAME} criado — sincronização inicial pode levar alguns minutos.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Verificar status do índice
# MAGIC
# MAGIC A sincronização inicial é assíncrona. Rode esta célula algumas vezes até o status
# MAGIC ficar `ONLINE` antes de testar o retrieval.

# COMMAND ----------

index = vsc.get_index(endpoint_name=ENDPOINT_NAME, index_name=INDEX_NAME)
status = index.describe()
print(f"Estado: {status['status']['detailed_state']}")
print(f"Pronto para consulta: {status['status']['ready']}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Teste de retrieval isolado
# MAGIC
# MAGIC Antes de conectar isso a qualquer agente, validamos que a busca semântica traz os
# MAGIC documentos certos pra perguntas típicas de lojista. Se o retrieval já vier ruim
# MAGIC aqui, o problema NÃO está no LangGraph — está no índice ou nos documentos, e é
# MAGIC muito mais fácil debugar isolado do que dentro do grafo de agentes.

# COMMAND ----------

perguntas_teste = [
    "Quanto tempo eu tenho pra contestar um chargeback?",
    "Posso antecipar o dinheiro de uma venda parcelada?",
    "Quais documentos preciso pra me credenciar?",
    "Por que meu repasse foi bloqueado?",
]

for pergunta in perguntas_teste:
    resultados = index.similarity_search(
        query_text=pergunta,
        columns=["doc_id", "titulo", "categoria", "conteudo"],
        num_results=3,
    )
    print(f"\n{'=' * 80}")
    print(f"PERGUNTA: {pergunta}")
    print(f"{'=' * 80}")
    for linha in resultados["result"]["data_array"]:
        doc_id, titulo, categoria, conteudo, score = linha
        print(f"  [{score:.3f}] {titulo} ({categoria})")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. O que observar nesse teste
# MAGIC
# MAGIC Pra cada pergunta, o documento mais relevante deveria aparecer em 1º lugar (score
# MAGIC mais alto). Por exemplo, "quanto tempo pra contestar chargeback" deve trazer
# MAGIC `pol-001` (Prazo de resposta a chargebacks) no topo. Se isso não acontecer:
# MAGIC
# MAGIC - Verifique se o índice terminou de sincronizar (`ready: true` na célula 3)
# MAGIC - Revise se o texto do documento realmente contém a resposta de forma explícita
# MAGIC   (RAG não "infere" — ele recupera o que está escrito)
# MAGIC - Considere aumentar `num_results` pra ver se o documento certo aparece em 2º/3º
# MAGIC   lugar, o que indicaria um problema de ranqueamento e não de ausência de conteúdo

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Achado do teste de retrieval e correção aplicada
# MAGIC
# MAGIC Das 4 perguntas testadas, 3 trouxeram o documento certo em 1º lugar. A exceção foi
# MAGIC a pergunta sobre prazo de chargeback: o documento correto (`pol-001`) veio em 2º
# MAGIC lugar (0.688), atrás de `pol-002` (0.766), por compartilhar vocabulário
# MAGIC ("chargeback", "contestação") com um documento vizinho — o dado que diferenciava
# MAGIC os dois, o prazo de 15 dias, estava no meio do texto em vez de na abertura.

# COMMAND ----------

# MAGIC %md
# MAGIC O que isso me diz:
# MAGIC
# MAGIC O retrieval está funcionando, mas a pergunta 1 mostra um problema comum de RAG: quando dois documentos competem no mesmo tema, o de resposta mais direta pode perder pro de conteúdo mais "denso" em palavras-chave. Isso é resolvível de duas formas, que podemos aplicar mais adiante (não precisa agora):
# MAGIC
# MAGIC 1. Reescrever o título/início do documento pra reforçar a palavra-chave central (ex: começar pol-001 com "Prazo: 15 dias corridos...")
# MAGIC 2. Aumentar num_results pra 5 no RAG Agent (não só 3) — mesmo não vindo em 1º, o documento certo está no top 3, então o agente ainda vai enxergá-lo e pode sintetizar a resposta certa combinando os dois

# COMMAND ----------

# MAGIC %md
# MAGIC **Correção:** reescrevemos `pol-001` trazendo o termo discriminante para a primeira
# MAGIC frase e resincronizamos o índice. Retrieval semântico rankeia por similaridade de
# MAGIC tema, não por relevância direta à pergunta — por isso onde a resposta aparece no
# MAGIC texto importa tanto quanto o conteúdo em si.

# COMMAND ----------

from pyspark.sql import functions as F

# Identificação do problema (documentado no notebook 02, seção 5):
# a pergunta "quanto tempo pra contestar chargeback" trouxe pol-001 em 2º lugar (0.688),
# atrás de pol-002 "Motivos de contestação" (0.766), porque os dois documentos compartilham
# vocabulário de chargeback/contestação e o texto original de pol-001 só menciona "15 dias"
# no meio da segunda frase, não logo no início.

novo_texto_pol001 = (
    "Prazo de 15 dias corridos para contestação de chargeback. O lojista tem até 15 dias "
    "corridos, a partir da data de abertura da contestação, para enviar a documentação "
    "comprobatória da venda (nota fiscal, comprovante de entrega ou assinatura do portador). "
    "Caso o prazo não seja cumprido, o chargeback é automaticamente considerado perdido pelo "
    "lojista e o valor é debitado do próximo repasse disponível."
)

for schema in ["bronze", "silver"]:
    df = spark.table(f"{CATALOG}.{schema}.policy_docs")
    df_atualizado = df.withColumn(
        "conteudo",
        F.when(F.col("doc_id") == "pol-001", F.lit(novo_texto_pol001)).otherwise(F.col("conteudo")),
    )
    if schema == "silver":
        df_atualizado = df_atualizado.withColumn("tamanho_caracteres", F.length("conteudo"))
    df_atualizado.write.mode("overwrite").saveAsTable(f"{CATALOG}.{schema}.policy_docs")

print("pol-001 atualizado em bronze e silver.")

# COMMAND ----------

index = vsc.get_index(endpoint_name=ENDPOINT_NAME, index_name=INDEX_NAME)
index.sync()

# COMMAND ----------

resultado = index.similarity_search(
    query_text="Quanto tempo eu tenho pra contestar um chargeback?",
    columns=["doc_id", "titulo", "categoria", "conteudo"],
    num_results=3,
)
for linha in resultado["result"]["data_array"]:
    doc_id, titulo, categoria, conteudo, score = linha
    print(f"[{score:.3f}] {titulo} ({categoria})")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Correção não foi suficiente na primeira tentativa
# MAGIC
# MAGIC Depois de reescrever `pol-001`, o gap entre ele e `pol-002` caiu de 0.078 para 0.004
# MAGIC (0.766 vs 0.762) — melhora real, mas ainda um empate técnico, e `pol-002` seguiu na
# MAGIC frente. O motivo: `pol-002` ainda usava vocabulário genérico de "chargeback" e
# MAGIC "contestação", competindo com `pol-001` pelo mesmo espaço semântico.
# MAGIC
# MAGIC **Segunda correção:** reescrevemos `pol-002` para remover a sobreposição — o texto
# MAGIC passou a focar explicitamente na categorização dos motivos, deixando claro que "não
# MAGIC trata de prazos". Resincronizamos o índice (`index.sync()`, aguardando o
# MAGIC `last_processed_commit_version` avançar) e testamos novamente.
# MAGIC

# COMMAND ----------

spark.sql(f"""
    SELECT conteudo
    FROM {CATALOG}.silver.policy_docs
    WHERE doc_id = 'pol-002'
""").show(truncate=False)

# COMMAND ----------

# Texto original do pol-002, antes da correção de ranking (notebook 02):
#
# texto_antigo_pol002 = (
#     "Os motivos mais frequentes de chargeback são: transação não reconhecida pelo "
#     "portador, produto não recebido, produto divergente do anunciado, cancelamento "
#     "não processado pelo lojista, cobrança em duplicidade e suspeita de fraude por "
#     "cartão clonado. Cada motivo exige um tipo diferente de documento comprobatório "
#     "para contestação."
# )

from pyspark.sql import functions as F

novo_texto_pol002 = (
    "Classificação dos motivos de chargeback: transação não reconhecida, produto não "
    "recebido, produto divergente do anunciado, cancelamento não processado, cobrança "
    "em duplicidade e fraude por cartão clonado. Cada categoria de motivo exige um tipo "
    "diferente de documento comprobatório na contestação — não trata de prazos, apenas "
    "da tipificação do motivo alegado pelo portador do cartão."
)

for schema in ["bronze", "silver"]:
    df = spark.table(f"{CATALOG}.{schema}.policy_docs")
    df_atualizado = df.withColumn(
        "conteudo",
        F.when(F.col("doc_id") == "pol-002", F.lit(novo_texto_pol002)).otherwise(F.col("conteudo")),
    )
    if schema == "silver":
        df_atualizado = df_atualizado.withColumn("tamanho_caracteres", F.length("conteudo"))
    df_atualizado.write.mode("overwrite").saveAsTable(f"{CATALOG}.{schema}.policy_docs")

print("pol-002 atualizado em bronze e silver.")

# COMMAND ----------

index.sync()

# COMMAND ----------

import time
time.sleep(60)

status = index.describe()
print(f"last_processed_commit_version: {status['status']['triggered_update_status']['last_processed_commit_version']}")
print(f"ready: {status['status']['ready']}")

# COMMAND ----------

resultado = index.similarity_search(
    query_text="Quanto tempo eu tenho pra contestar um chargeback?",
    columns=["doc_id", "titulo", "categoria", "conteudo"],
    num_results=3,
)
for linha in resultado["result"]["data_array"]:
    doc_id, titulo, categoria, conteudo, score = linha
    print(f"[{score:.3f}] {titulo} ({categoria})")

# COMMAND ----------

# MAGIC %md
# MAGIC **Resultado:** `pol-001` assumiu o 1º lugar com folga (0.762 vs 0.687, gap de 0.075).
# MAGIC A lição prática: quando dois documentos competem por ranking, ajustar só o que deveria
# MAGIC "ganhar" pode não bastar — às vezes é preciso também afastar explicitamente o
# MAGIC concorrente do mesmo espaço semântico.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Próximo passo
# MAGIC
# MAGIC Com o retrieval validado isoladamente, partimos pro `03_agent_evaluation_mlflow`
# MAGIC — mas antes disso, no `src/`, vamos: (1) construir os 4 agentes (Router, RAG,
# MAGIC Analytics, Escalation), (2) montar o grafo no LangGraph, e (3) expor as tools de
# MAGIC dados (esta busca de policy_docs incluída) via servidor MCP, em vez de chamar o
# MAGIC índice diretamente do código do agente.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Melhorias possíveis (backlog, não aplicadas nesta versão)
# MAGIC
# MAGIC | # | Melhoria | Impacto |
# MAGIC |---|---|---|
# MAGIC | 1 | Trocar `databricks-gte-large-en` (inglês) por embedding multilíngue | Alto |
# MAGIC | 2 | Filtro por metadata (`categoria`) quando o Router já souber o tema | Médio |
# MAGIC | 3 | Aumentar `num_results` para 5 no RAG Agent | Baixo esforço / alto retorno |
# MAGIC | 4 | Reranking (cross-encoder ou LLM) nos top-5 antes do contexto final | Médio |
# MAGIC | 5 | Hybrid search (keyword + vetorial) para termos exatos (MED, KYC) | Médio |
# MAGIC | 6 | Avaliação formal com MLflow (precision@k, groundedness) | Planejado p/ notebook 03 |
# MAGIC | 7 | Estratégia de chunking documentada, caso a base cresça | Governança |