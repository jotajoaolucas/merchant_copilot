# Databricks notebook source
# MAGIC %md
# MAGIC # Merchant Copilot — 00. Geração de Dados Sintéticos
# MAGIC
# MAGIC ## Objetivo do projeto
# MAGIC
# MAGIC O **Merchant Copilot** é um assistente multi-agente para suporte a lojistas (merchants) de uma
# MAGIC adquirente de pagamentos **fictícia**. O objetivo é demonstrar uma arquitetura de
# MAGIC IA com Knowledge Base aplicada, de ponta a ponta, cobrindo:
# MAGIC
# MAGIC - **Multi-agent architecture** orquestrada com **LangGraph** (Router, RAG, Analytics/Text2SQL,
# MAGIC   Escalation Agent)
# MAGIC - **RAG e busca vetorial** sobre documentação de políticas (chargeback, MED, antecipação, prazos
# MAGIC   de repasse, KYC) usando **Databricks Vector Search**
# MAGIC - **Serviço de IA em tempo real** exposto via API (FastAPI), consumido por um cliente externo ao
# MAGIC   Databricks
# MAGIC - **MCP (Model Context Protocol)**: as capacidades de consulta a dados e busca de políticas são
# MAGIC   expostas como tools de um servidor MCP, desacoplando a lógica dos agentes do acesso a dados
# MAGIC - **Lakehouse / Mosaic AI / MLflow**: ingestão Medallion (bronze/silver/gold) em Delta Lake,
# MAGIC   Foundation Model APIs para o LLM, e MLflow Tracing + Evaluate para observabilidade e avaliação
# MAGIC   de qualidade dos agentes
# MAGIC
# MAGIC **Importante:** todos os dados usados neste projeto são **100% sintéticos**, gerados com Faker.
# MAGIC
# MAGIC 1. Não há qualquer relação com sistemas, dados ou clientes reais de nenhuma empresa.
# MAGIC
# MAGIC 2. Entende a intenção da pergunta (Router Agent decide: isso é dúvida de política, consulta de dado, ou precisa escalar?)
# MAGIC
# MAGIC 3. Busca conhecimento relevante quando a pergunta é sobre regras/prazos (RAG Agent consultando os policy_docs via busca vetorial)
# MAGIC
# MAGIC 4. Consulta dados reais do lojista quando a pergunta é sobre a operação dele (Analytics Agent traduzindo linguagem natural em SQL sobre transactions/settlements/chargebacks)
# MAGIC
# MAGIC Sabe quando não sabe e aciona um humano (Escalation Agent), em vez de inventar resposta
# MAGIC
# MAGIC ## Testes de viabilidade realizados antes de iniciar
# MAGIC
# MAGIC Antes de investir tempo na arquitetura completa, validamos as duas dependências mais arriscadas
# MAGIC do projeto na Databricks Free Edition:
# MAGIC
# MAGIC | Teste | O que valida | Resultado |
# MAGIC |---|---|---|
# MAGIC | Chamada ao Foundation Model API (`databricks-meta-llama-3-3-70b-instruct` via client OpenAI-compatible) | Se dá pra usar LLM hospedado no Databricks sem custo, dentro das quotas da Free Edition | ✅ Respondeu normalmente |
# MAGIC | Criação de endpoint Vector Search (`merchant_copilot_vs`, tipo `STANDARD`) | Se dá pra provisionar busca vetorial nativa do Databricks (limite de 1 endpoint/1 unidade na Free Edition) | ✅ Endpoint `ONLINE` |
# MAGIC
# MAGIC Durante os testes, dois avisos aparecerem e foram documentados (não são erros):
# MAGIC
# MAGIC 1. **MLflow Tracing** — a Databricks recomenda ativar `mlflow.openai.autolog()` para observabilidade
# MAGIC    automática de chamadas ao LLM (latência, custo, tokens). Vamos ativar isso no notebook `03`, na
# MAGIC    fase de avaliação dos agentes.
# MAGIC 2. **Deprecation do pacote `databricks-vectorsearch`** — renomeado para `databricks-ai-search`.
# MAGIC    Este e os próximos notebooks já usam o pacote novo para não carregar dependência obsoleta no
# MAGIC    repositório.
# MAGIC
# MAGIC Conclusão: o projeto é **totalmente viável na Databricks Free Edition, sem custo**, com o cuidado
# MAGIC de manter a API real-time e o servidor MCP rodando fora do Databricks (ambiente local ou free tier
# MAGIC externo), já que o Databricks Apps tem limite de 24h de uptime contínuo por execução.
# MAGIC
# MAGIC ## O que este notebook faz
# MAGIC
# MAGIC Gera e persiste em Delta Lake, no catálogo `merchant_copilot`, as 5 entidades que vão alimentar
# MAGIC o restante do pipeline:
# MAGIC
# MAGIC | Tabela | Papel no projeto |
# MAGIC |---|---|
# MAGIC | `merchants` | Cadastro dos lojistas — consultado pelo Analytics Agent |
# MAGIC | `transactions` | Transações de venda — consultado pelo Analytics Agent |
# MAGIC | `settlements` | Repasses/liquidação financeira — consultado pelo Analytics Agent |
# MAGIC | `chargebacks` | Contestações de transação — consultado pelo Analytics Agent |
# MAGIC | `policy_docs` | Base de conhecimento (políticas, prazos, regras) — indexada no Vector Search e consultada pelo RAG Agent |
# MAGIC
# MAGIC

# COMMAND ----------

# MAGIC %pip install -U Faker databricks-ai-search
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

import random
import uuid
from datetime import datetime, timedelta

import pandas as pd
from faker import Faker

fake = Faker("pt_BR")
Faker.seed(42)
random.seed(42)

CATALOG = "merchant_copilot"
SCHEMA = "bronze"

N_MERCHANTS = 200
N_TRANSACTIONS = 15000
N_CHARGEBACK_RATE = 0.03  # % das transações aprovadas que geram chargeback

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Setup do catálogo e schema no Unity Catalog

# COMMAND ----------

spark.sql(f"CREATE CATALOG IF NOT EXISTS {CATALOG}")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")
spark.sql(f"USE CATALOG {CATALOG}")
spark.sql(f"USE SCHEMA {SCHEMA}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. `merchants` — cadastro de lojistas

# COMMAND ----------

SEGMENTOS = [
    ("Varejo de vestuário", "5651"),
    ("Alimentação / Restaurante", "5812"),
    ("Farmácia", "5912"),
    ("Supermercado", "5411"),
    ("Serviços de beleza", "7230"),
    ("Materiais de construção", "5211"),
    ("Eletrônicos", "5732"),
    ("Petshop", "0742"),
    ("Papelaria", "5943"),
    ("Autopeças", "5533"),
]

PLANOS_TAXA = ["Básico", "Intermediário", "Premium", "Enterprise"]

merchants_rows = []
for i in range(N_MERCHANTS):
    segmento, mcc = random.choice(SEGMENTOS)
    data_credenciamento = fake.date_between(start_date="-4y", end_date="-30d")
    merchants_rows.append({
        "merchant_id": str(uuid.uuid4()),
        "nome_fantasia": fake.company(),
        "razao_social": fake.company() + " LTDA",
        "cnpj": fake.cnpj(),
        "segmento": segmento,
        "mcc": mcc,
        "cidade": fake.city(),
        "uf": fake.estado_sigla(),
        "data_credenciamento": data_credenciamento,
        "plano_taxas": random.choices(PLANOS_TAXA, weights=[0.4, 0.3, 0.2, 0.1])[0],
        "ativo": random.choices([True, False], weights=[0.92, 0.08])[0],
    })

df_merchants = pd.DataFrame(merchants_rows)
spark.createDataFrame(df_merchants).write.mode("overwrite").saveAsTable(f"{CATALOG}.{SCHEMA}.merchants")
print(f"merchants: {len(df_merchants)} linhas")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. `transactions` — transações de venda

# COMMAND ----------

BANDEIRAS = ["Visa", "Mastercard", "Elo", "Amex", "Hipercard"]
STATUS_TRANSACAO = ["aprovada", "negada", "estornada"]
FORMAS_PAGAMENTO = ["crédito", "débito", "pix"]

merchant_ids = df_merchants["merchant_id"].tolist()

transactions_rows = []
for i in range(N_TRANSACTIONS):
    merchant_id = random.choice(merchant_ids)
    status = random.choices(STATUS_TRANSACAO, weights=[0.88, 0.09, 0.03])[0]
    forma_pagamento = random.choices(FORMAS_PAGAMENTO, weights=[0.55, 0.30, 0.15])[0]
    parcelas = random.choice([1, 2, 3, 6, 12]) if forma_pagamento == "crédito" else 1
    timestamp = fake.date_time_between(start_date="-180d", end_date="now")

    transactions_rows.append({
        "transaction_id": str(uuid.uuid4()),
        "merchant_id": merchant_id,
        "valor": round(random.uniform(15, 3500), 2),
        "bandeira": random.choice(BANDEIRAS) if forma_pagamento != "pix" else None,
        "forma_pagamento": forma_pagamento,
        "parcelas": parcelas,
        "status": status,
        "timestamp": timestamp,
    })

df_transactions = pd.DataFrame(transactions_rows)
spark.createDataFrame(df_transactions).write.mode("overwrite").saveAsTable(f"{CATALOG}.{SCHEMA}.transactions")
print(f"transactions: {len(df_transactions)} linhas")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. `settlements` — repasses/liquidação financeira

# COMMAND ----------

settlements_rows = []
df_aprovadas = df_transactions[df_transactions["status"] == "aprovada"]

for merchant_id, grupo in df_aprovadas.groupby("merchant_id"):
    grupo = grupo.copy()
    grupo["periodo"] = grupo["timestamp"].dt.to_period("W")
    for periodo, sub in grupo.groupby("periodo"):
        valor_bruto = round(sub["valor"].sum(), 2)
        taxa_pct = random.uniform(0.018, 0.038)
        taxas_descontadas = round(valor_bruto * taxa_pct, 2)
        valor_liquido = round(valor_bruto - taxas_descontadas, 2)
        periodo_inicio = periodo.start_time.date()
        periodo_fim = periodo.end_time.date()
        data_repasse = periodo_fim + timedelta(days=random.choice([1, 2, 30]))  # 1-2 dias (débito/pix) ou D+30 (crédito)

        settlements_rows.append({
            "settlement_id": str(uuid.uuid4()),
            "merchant_id": merchant_id,
            "periodo_inicio": periodo_inicio,
            "periodo_fim": periodo_fim,
            "valor_bruto": valor_bruto,
            "taxas_descontadas": taxas_descontadas,
            "valor_liquido": valor_liquido,
            "data_repasse": data_repasse,
        })

df_settlements = pd.DataFrame(settlements_rows)
spark.createDataFrame(df_settlements).write.mode("overwrite").saveAsTable(f"{CATALOG}.{SCHEMA}.settlements")
print(f"settlements: {len(df_settlements)} linhas")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. `chargebacks` — contestações de transação

# COMMAND ----------

MOTIVOS_CHARGEBACK = [
    "Transação não reconhecida pelo portador",
    "Produto não recebido",
    "Produto divergente do anunciado",
    "Cancelamento não processado pelo lojista",
    "Cobrança em duplicidade",
    "Fraude - cartão clonado",
]
STATUS_CHARGEBACK = ["aberto", "em análise", "ganho pelo lojista", "perdido pelo lojista"]

df_elegiveis = df_aprovadas.sample(frac=N_CHARGEBACK_RATE, random_state=42)

chargebacks_rows = []
for _, row in df_elegiveis.iterrows():
    data_abertura = row["timestamp"] + timedelta(days=random.randint(1, 45))
    chargebacks_rows.append({
        "chargeback_id": str(uuid.uuid4()),
        "transaction_id": row["transaction_id"],
        "merchant_id": row["merchant_id"],
        "motivo": random.choice(MOTIVOS_CHARGEBACK),
        "status": random.choices(STATUS_CHARGEBACK, weights=[0.25, 0.25, 0.30, 0.20])[0],
        "data_abertura": data_abertura,
        "prazo_resposta_dias": 15,
    })

df_chargebacks = pd.DataFrame(chargebacks_rows)
spark.createDataFrame(df_chargebacks).write.mode("overwrite").saveAsTable(f"{CATALOG}.{SCHEMA}.chargebacks")
print(f"chargebacks: {len(df_chargebacks)} linhas")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. `policy_docs` — base de conhecimento para o RAG Agent
# MAGIC
# MAGIC Diferente das tabelas anteriores, estes documentos não são gerados aleatoriamente — são
# MAGIC escritos manualmente, simulando um manual de adquirência real (ainda assim, 100% fictício).
# MAGIC É este conteúdo que será indexado no Vector Search no notebook `02`.

# COMMAND ----------

policy_docs = [
    {
        "doc_id": "pol-001",
        "categoria": "chargeback",
        "titulo": "Prazo de resposta a chargebacks",
        "conteudo": (
            "O lojista tem até 15 dias corridos, a partir da data de abertura da contestação, "
            "para enviar a documentação comprobatória da venda (nota fiscal, comprovante de entrega "
            "ou assinatura do portador). Caso o prazo não seja cumprido, o chargeback é automaticamente "
            "considerado perdido pelo lojista e o valor é debitado do próximo repasse disponível."
        ),
    },
    {
        "doc_id": "pol-002",
        "categoria": "chargeback",
        "titulo": "Motivos de contestação mais comuns",
        "conteudo": (
            "Os motivos mais frequentes de chargeback são: transação não reconhecida pelo portador, "
            "produto não recebido, produto divergente do anunciado, cancelamento não processado pelo "
            "lojista, cobrança em duplicidade e suspeita de fraude por cartão clonado. Cada motivo exige "
            "um tipo diferente de documento comprobatório para contestação."
        ),
    },
    {
        "doc_id": "pol-003",
        "categoria": "antecipacao",
        "titulo": "Antecipação de recebíveis",
        "conteudo": (
            "Lojistas com plano Intermediário, Premium ou Enterprise podem solicitar antecipação de "
            "recebíveis de vendas parceladas no crédito. A taxa de antecipação varia entre 1,2% e 2,5% "
            "ao mês, dependendo do prazo remanescente até a liquidação original. A solicitação pode ser "
            "feita a qualquer momento e o crédito cai em até 1 dia útil."
        ),
    },
    {
        "doc_id": "pol-004",
        "categoria": "repasse",
        "titulo": "Prazos de repasse por forma de pagamento",
        "conteudo": (
            "Transações no débito e Pix são repassadas em até 1 dia útil após a aprovação. Transações "
            "no crédito à vista são repassadas em D+30. Transações parceladas seguem o cronograma de "
            "cada parcela, também com prazo de D+30 a partir da data de cada cobrança."
        ),
    },
    {
        "doc_id": "pol-005",
        "categoria": "taxas",
        "titulo": "Estrutura de taxas por plano",
        "conteudo": (
            "O plano Básico tem taxas entre 3,2% e 3,8% para crédito parcelado. O plano Intermediário "
            "reduz essa faixa para 2,5% a 3,2%. Os planos Premium e Enterprise têm taxas negociadas "
            "individualmente, geralmente entre 1,8% e 2,6%, conforme volume mensal transacionado."
        ),
    },
    {
        "doc_id": "pol-006",
        "categoria": "med",
        "titulo": "O que é MED (Mecanismo Especial de Devolução)",
        "conteudo": (
            "O MED é o mecanismo utilizado para contestações de transações Pix, equivalente ao "
            "chargeback do cartão. Pode ser aberto pelo portador em casos de fraude, coação ou erro "
            "operacional. O lojista é notificado e tem até 10 dias corridos para apresentar defesa, "
            "prazo mais curto que o de chargebacks de cartão."
        ),
    },
    {
        "doc_id": "pol-007",
        "categoria": "cadastro",
        "titulo": "Requisitos de credenciamento (KYC)",
        "conteudo": (
            "Para credenciamento, o lojista deve enviar CNPJ ativo, comprovante de endereço do "
            "estabelecimento, documento de identidade dos sócios e comprovante de conta bancária de "
            "mesma titularidade do CNPJ. Empresas com CNAE de alto risco passam por análise adicional "
            "de compliance antes da liberação."
        ),
    },
    {
        "doc_id": "pol-008",
        "categoria": "cadastro",
        "titulo": "Alteração de dados cadastrais",
        "conteudo": (
            "Alterações de razão social, endereço ou conta bancária de recebimento devem ser solicitadas "
            "pelo portal do lojista e passam por validação em até 3 dias úteis. Alteração de conta "
            "bancária exige envio de novo comprovante e pode gerar bloqueio temporário de repasses até "
            "a confirmação."
        ),
    },
    {
        "doc_id": "pol-009",
        "categoria": "bloqueio",
        "titulo": "Motivos de bloqueio de repasse",
        "conteudo": (
            "Repasses podem ser bloqueados temporariamente em casos de: taxa de chargeback acima de 1% "
            "do volume transacionado no mês, suspeita de fraude, pendência documental no cadastro ou "
            "determinação judicial. O bloqueio é comunicado ao lojista com o motivo específico e o prazo "
            "estimado para regularização."
        ),
    },
    {
        "doc_id": "pol-010",
        "categoria": "taxas",
        "titulo": "Taxa de débito e Pix",
        "conteudo": (
            "Transações no débito têm taxa fixa de 1,4% independentemente do plano. Transações via Pix "
            "têm taxa de 0,99%, sendo a forma de recebimento mais barata disponível para o lojista."
        ),
    },
    {
        "doc_id": "pol-011",
        "categoria": "chargeback",
        "titulo": "Reincidência de chargebacks e suspensão",
        "conteudo": (
            "Lojistas com taxa de chargeback superior a 1,5% do volume transacionado por 2 meses "
            "consecutivos entram em programa de monitoramento. Caso a taxa não seja reduzida no terceiro "
            "mês, o credenciamento pode ser suspenso preventivamente até revisão do caso pela equipe de "
            "risco."
        ),
    },
    {
        "doc_id": "pol-012",
        "categoria": "suporte",
        "titulo": "Canais de atendimento ao lojista",
        "conteudo": (
            "O lojista pode abrir chamados pelo portal, aplicativo ou central telefônica. Chamados "
            "relacionados a bloqueio de repasse ou suspeita de fraude têm prioridade alta e SLA de "
            "resposta em até 4 horas úteis. Demais chamados têm SLA de até 2 dias úteis."
        ),
    },
]

df_policy_docs = pd.DataFrame(policy_docs)
spark.createDataFrame(df_policy_docs).write.mode("overwrite").saveAsTable(f"{CATALOG}.{SCHEMA}.policy_docs")
print(f"policy_docs: {len(df_policy_docs)} linhas")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Conferência final

# COMMAND ----------

for tabela in ["merchants", "transactions", "settlements", "chargebacks", "policy_docs"]:
    n = spark.table(f"{CATALOG}.{SCHEMA}.{tabela}").count()
    print(f"{CATALOG}.{SCHEMA}.{tabela}: {n} linhas")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Próximo passo
# MAGIC
# MAGIC Notebook `01_bronze_silver_gold.ipynb`: aplicar as transformações de Silver (limpeza, tipagem,
# MAGIC enriquecimento com joins entre merchants/transactions) e Gold (métricas agregadas por lojista),
# MAGIC seguindo o mesmo padrão de arquitetura Medallion usado no projeto Olist.