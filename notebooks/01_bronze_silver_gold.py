# Databricks notebook source
# MAGIC %md
# MAGIC # Merchant Copilot — 01. Silver e Gold (Arquitetura Medallion)
# MAGIC
# MAGIC ## Objetivo deste notebook
# MAGIC
# MAGIC No notebook `00` geramos os dados sintéticos crus e salvamos como Bronze
# MAGIC (`merchant_copilot.bronze.*`). Aqui aplicamos as duas próximas camadas:
# MAGIC
# MAGIC - **Silver**: limpeza, tipagem correta, remoção de duplicidades/nulos indevidos e
# MAGIC   enriquecimento básico (ex.: juntar transação com o lojista dono dela)
# MAGIC - **Gold**: métricas agregadas por lojista — a "visão 360" que o **Analytics Agent**
# MAGIC   vai consultar via Text2SQL quando o lojista perguntar coisas como *"quanto eu
# MAGIC   recebi esse mês"* ou *"qual minha taxa de chargeback"*
# MAGIC
# MAGIC Esse é o mesmo padrão de Medallion que você já usou no projeto Olist — a diferença
# MAGIC aqui é que a camada Gold é desenhada pensando em **ser consumida por um agente de IA**,
# MAGIC não por um dashboard de BI. Isso muda um pouco o design: preferimos poucas tabelas
# MAGIC largas e bem documentadas (com nomes de coluna autoexplicativos) a um modelo estrela
# MAGIC complexo, porque é isso que o Text2SQL do LangGraph vai enxergar quando gerar SQL.

# COMMAND ----------

CATALOG = "merchant_copilot"

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.window import Window

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.silver")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.gold")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Silver — `merchants`
# MAGIC
# MAGIC Tipagem de datas, normalização de texto (segmento/UF em maiúsculo consistente) e
# MAGIC flag de "tempo de casa" que vai ser útil pro agente contextualizar respostas
# MAGIC (ex.: lojista novo tende a ter mais dúvida de política do que lojista antigo).

# COMMAND ----------

df_merchants_bronze = spark.table(f"{CATALOG}.bronze.merchants")

df_merchants_silver = (
    df_merchants_bronze
    .withColumn("data_credenciamento", F.to_date("data_credenciamento"))
    .withColumn("uf", F.upper(F.col("uf")))
    .withColumn(
        "meses_de_casa",
        F.months_between(F.current_date(), F.col("data_credenciamento")).cast("int"),
    )
    .dropDuplicates(["merchant_id"])
    .filter(F.col("cnpj").isNotNull())
)

df_merchants_silver.write.mode("overwrite").saveAsTable(f"{CATALOG}.silver.merchants")
print(f"silver.merchants: {df_merchants_silver.count()} linhas")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Silver — `transactions`
# MAGIC
# MAGIC Aqui fazemos o enriquecimento principal: cada transação passa a carregar o nome do
# MAGIC lojista e o segmento junto, evitando que o Analytics Agent precise sempre fazer join
# MAGIC em tempo de consulta. Também tratamos valores negativos/nulos que não fazem sentido
# MAGIC de negócio (proteção defensiva, mesmo em dado sintético — é o hábito certo).

# COMMAND ----------

df_transactions_bronze = spark.table(f"{CATALOG}.bronze.transactions")

df_transactions_silver = (
    df_transactions_bronze
    .filter(F.col("valor") > 0)
    .withColumn("timestamp", F.to_timestamp("timestamp"))
    .withColumn("data", F.to_date("timestamp"))
    .withColumn("ano_mes", F.date_format("timestamp", "yyyy-MM"))
    .join(
        df_merchants_silver.select("merchant_id", "nome_fantasia", "segmento", "uf"),
        on="merchant_id",
        how="left",
    )
    .dropDuplicates(["transaction_id"])
)

df_transactions_silver.write.mode("overwrite").saveAsTable(f"{CATALOG}.silver.transactions")
print(f"silver.transactions: {df_transactions_silver.count()} linhas")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Silver — `settlements` e `chargebacks`
# MAGIC
# MAGIC Essas duas são mais diretas: apenas tipagem de datas e remoção de duplicidade.
# MAGIC Mantemos como tabelas separadas (não achatamos no `transactions`) porque
# MAGIC representam granularidades diferentes — settlement é por período, chargeback é
# MAGIC por transação individual — e achatar perderia essa semântica pro agente.

# COMMAND ----------

df_settlements_silver = (
    spark.table(f"{CATALOG}.bronze.settlements")
    .withColumn("periodo_inicio", F.to_date("periodo_inicio"))
    .withColumn("periodo_fim", F.to_date("periodo_fim"))
    .withColumn("data_repasse", F.to_date("data_repasse"))
    .dropDuplicates(["settlement_id"])
)
df_settlements_silver.write.mode("overwrite").saveAsTable(f"{CATALOG}.silver.settlements")
print(f"silver.settlements: {df_settlements_silver.count()} linhas")

df_chargebacks_silver = (
    spark.table(f"{CATALOG}.bronze.chargebacks")
    .withColumn("data_abertura", F.to_date("data_abertura"))
    .dropDuplicates(["chargeback_id"])
)
df_chargebacks_silver.write.mode("overwrite").saveAsTable(f"{CATALOG}.silver.chargebacks")
print(f"silver.chargebacks: {df_chargebacks_silver.count()} linhas")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Silver — `policy_docs`
# MAGIC
# MAGIC Passagem quase direta (o conteúdo já foi escrito manualmente e limpo no notebook
# MAGIC `00`), só adicionamos a contagem de caracteres — útil mais adiante pra decidir
# MAGIC estratégia de chunking antes de indexar no Vector Search (docs curtos como estes
# MAGIC não precisam ser quebrados em pedaços menores).

# COMMAND ----------

df_policy_docs_silver = (
    spark.table(f"{CATALOG}.bronze.policy_docs")
    .withColumn("tamanho_caracteres", F.length("conteudo"))
)
df_policy_docs_silver.write.mode("overwrite").saveAsTable(f"{CATALOG}.silver.policy_docs")
print(f"silver.policy_docs: {df_policy_docs_silver.count()} linhas")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Gold — `merchant_360`
# MAGIC
# MAGIC Uma linha por lojista, com as métricas que mais aparecem nas perguntas reais de
# MAGIC suporte: volume transacionado, ticket médio, taxa de aprovação, taxa de chargeback
# MAGIC e último repasse. É essa tabela que o Analytics Agent vai enxergar primeiro — o
# MAGIC nome de cada coluna importa tanto quanto o valor, porque é a partir dele que o
# MAGIC Text2SQL vai mapear a pergunta em linguagem natural pra SQL.

# COMMAND ----------

df_tx = spark.table(f"{CATALOG}.silver.transactions")
df_cb = spark.table(f"{CATALOG}.silver.chargebacks")
df_st = spark.table(f"{CATALOG}.silver.settlements")

metricas_transacao = (
    df_tx.groupBy("merchant_id")
    .agg(
        F.count("*").alias("total_transacoes"),
        F.sum(F.when(F.col("status") == "aprovada", 1).otherwise(0)).alias("total_aprovadas"),
        F.sum(F.when(F.col("status") == "negada", 1).otherwise(0)).alias("total_negadas"),
        F.sum(F.when(F.col("status") == "estornada", 1).otherwise(0)).alias("total_estornadas"),
        F.round(F.sum(F.when(F.col("status") == "aprovada", F.col("valor")).otherwise(0)), 2)
            .alias("valor_total_aprovado"),
        F.round(F.avg(F.when(F.col("status") == "aprovada", F.col("valor"))), 2)
            .alias("ticket_medio"),
        F.max("data").alias("data_ultima_transacao"),
    )
)

metricas_chargeback = (
    df_cb.groupBy("merchant_id")
    .agg(
        F.count("*").alias("total_chargebacks"),
        F.sum(F.when(F.col("status") == "perdido pelo lojista", 1).otherwise(0))
            .alias("chargebacks_perdidos"),
    )
)

metricas_settlement = (
    df_st.groupBy("merchant_id")
    .agg(
        F.round(F.sum("valor_liquido"), 2).alias("valor_total_repassado"),
        F.max("data_repasse").alias("data_ultimo_repasse"),
    )
)

df_merchant_360 = (
    df_merchants_silver
    .join(metricas_transacao, on="merchant_id", how="left")
    .join(metricas_chargeback, on="merchant_id", how="left")
    .join(metricas_settlement, on="merchant_id", how="left")
    .fillna(0, subset=[
        "total_transacoes", "total_aprovadas", "total_negadas", "total_estornadas",
        "valor_total_aprovado", "total_chargebacks", "chargebacks_perdidos",
        "valor_total_repassado",
    ])
    .withColumn(
        "taxa_aprovacao_pct",
        F.round(F.when(F.col("total_transacoes") > 0,
                        F.col("total_aprovadas") / F.col("total_transacoes") * 100).otherwise(0), 2),
    )
    .withColumn(
        "taxa_chargeback_pct",
        F.round(F.when(F.col("total_aprovadas") > 0,
                        F.col("total_chargebacks") / F.col("total_aprovadas") * 100).otherwise(0), 2),
    )
    .withColumn(
        "nivel_risco_chargeback",
        F.when(F.col("taxa_chargeback_pct") >= 1.5, "alto")
         .when(F.col("taxa_chargeback_pct") >= 1.0, "monitoramento")
         .otherwise("normal"),
    )
)

df_merchant_360.write.mode("overwrite").saveAsTable(f"{CATALOG}.gold.merchant_360")
print(f"gold.merchant_360: {df_merchant_360.count()} linhas")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Gold — `merchant_monthly_summary`
# MAGIC
# MAGIC Mesma ideia, mas granular por mês — necessária pra perguntas como *"como foi meu
# MAGIC faturamento nos últimos 3 meses"*, que a `merchant_360` (visão totalizada) não
# MAGIC consegue responder sozinha.

# COMMAND ----------

df_merchant_monthly = (
    df_tx.filter(F.col("status") == "aprovada")
    .groupBy("merchant_id", "ano_mes")
    .agg(
        F.count("*").alias("qtd_transacoes_aprovadas"),
        F.round(F.sum("valor"), 2).alias("valor_transacionado"),
        F.round(F.avg("valor"), 2).alias("ticket_medio"),
    )
    .orderBy("merchant_id", "ano_mes")
)

df_merchant_monthly.write.mode("overwrite").saveAsTable(f"{CATALOG}.gold.merchant_monthly_summary")
print(f"gold.merchant_monthly_summary: {df_merchant_monthly.count()} linhas")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Conferência final

# COMMAND ----------

for schema, tabela in [
    ("silver", "merchants"), ("silver", "transactions"), ("silver", "settlements"),
    ("silver", "chargebacks"), ("silver", "policy_docs"),
    ("gold", "merchant_360"), ("gold", "merchant_monthly_summary"),
]:
    n = spark.table(f"{CATALOG}.{schema}.{tabela}").count()
    print(f"{CATALOG}.{schema}.{tabela}: {n} linhas")

display(spark.table(f"{CATALOG}.gold.merchant_360").limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Próximo passo
# MAGIC
# MAGIC Notebook `02_vector_search_setup.ipynb`: criar o índice de Vector Search sobre
# MAGIC `silver.policy_docs` (embeddings + sincronização com o endpoint `merchant_copilot_vs`
# MAGIC já criado), e testar uma consulta de retrieval isolada antes de conectar ao RAG Agent.