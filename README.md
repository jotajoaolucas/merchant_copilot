# Merchant Copilot

Assistente multi-agente para suporte a lojistas (merchants) de uma adquirente de
pagamentos **fictícia**. Combina roteamento de intenção, RAG sobre políticas,
Text2SQL sobre dados financeiros do lojista, e escalonamento automático para
humano — orquestrado como um grafo de estado (LangGraph) e publicado como um
serviço real-time (Databricks App).

Todos os dados usados são **100% sintéticos**, gerados com Faker. Não há
qualquer relação com sistemas, dados ou clientes reais de nenhuma empresa.

## Por que este projeto existe

Portfólio de engenharia de dados e IA aplicada, cobrindo de ponta a ponta:

- Arquitetura multi-agente e orquestração de workflows de IA
- RAG e busca vetorial
- Serviços de IA em tempo real via API
- Orquestração com LangGraph
- Databricks: Lakehouse (Medallion), Vector Search, Foundation Model APIs,
  Unity Catalog, Databricks Apps

## Arquitetura

```
Lojista → interface de chat (Databricks App)
              │
              ▼
        Router Agent ──── classifica em: política / dados do lojista / escalonar
              │
    ┌─────────┼───────────────┐
    ▼         ▼                ▼
RAG Agent  Analytics Agent  Escalation Agent
(política)  (Text2SQL)       (ticket p/ humano)
    │         │
    └────┬────┘
         ▼
   resposta combinada
   (ou fallback → Escalation, se nenhuma resposta prestar)
```

### Os 4 agentes

| Agente | Responsabilidade | Técnica |
|---|---|---|
| **Router** | Classifica a pergunta em 1+ categorias (`politica`, `dados_lojista`, `escalonar`) | Classificação por LLM, categorias fechadas, fallback seguro |
| **RAG** | Responde dúvidas de política (chargeback, MED, antecipação, taxas, prazos) | Databricks Vector Search + LLM, respostas ancoradas nos documentos |
| **Analytics** | Responde sobre a operação do próprio lojista (vendas, chargeback, repasses) | Text2SQL sobre Lakehouse, isolamento de dados por `merchant_id` |
| **Escalation** | Resume a situação e abre um ticket simulado | LLM + persistência em Delta |

Um Router mais detalhado decompõe perguntas mistas ("qual minha taxa de
chargeback e quanto tempo tenho pra contestar") em sub-perguntas, despachando
cada parte só para o agente competente — ver seção de lições aprendidas.

## Stack

- **Lakehouse**: Delta Lake / Unity Catalog, arquitetura Medallion (bronze/silver/gold)
- **RAG**: Databricks Vector Search
- **LLM**: Databricks Foundation Model APIs (`databricks-meta-llama-3-3-70b-instruct`)
- **Orquestração**: LangGraph (grafo de estado com arestas condicionais e fallback)
- **API real-time**: FastAPI, publicado como Databricks App
- **Dados sintéticos**: Faker

## Estrutura do repositório

```
merchant_copilot/
├── app.yaml                  # configuração do Databricks App
├── requirements.txt          # dependências do app publicado
├── app/
│   └── app.py                 # servidor FastAPI + interface de chat (GET /, POST /chat)
├── src/
│   ├── agents/
│   │   ├── rag_agent.py
│   │   ├── analytics_agent.py
│   │   ├── router_agent.py
│   │   └── escalation_agent.py
│   └── graph/
│       └── merchant_copilot_graph.py   # monta os 4 agentes no LangGraph
└── notebooks/
    ├── 00_synthetic_data_generation.py  # gera merchants/transactions/settlements/chargebacks/policy_docs
    ├── 01_bronze_silver_gold.py         # camadas Silver e Gold (Medallion)
    ├── 02_vector_search_setup.py        # cria e testa o índice de Vector Search
    ├── rag_agent_dev_test.py
    ├── analytics_agent_dev_test.py
    ├── router_agent_dev_test.py
    ├── escalation_agent_dev_test.py
    └── graph_dev_test.py                # testa o grafo completo, todos os caminhos
```

## Como reproduzir do zero

### 1. Databricks Free Edition — dados e infraestrutura

Rode em sequência, importando cada um como notebook (Workspace → Import):

1. `00_synthetic_data_generation.py` — cria o catálogo `merchant_copilot` e gera os dados sintéticos
2. `01_bronze_silver_gold.py` — aplica Silver (limpeza/enriquecimento) e Gold (métricas por lojista)
3. `02_vector_search_setup.py` — cria o endpoint `merchant_copilot_vs` e o índice sobre `policy_docs`

Depois, rode os notebooks `*_dev_test.py` (RAG, Analytics, Router, Escalation,
e por fim o grafo completo) pra validar cada peça isoladamente antes de
publicar.

### 2. Teste local do app (fora do Databricks)

```bash
pip install -r requirements.txt
```

Configure as variáveis de ambiente (PowerShell):

```powershell
$env:DATABRICKS_HOST = "https://SEU-WORKSPACE.cloud.databricks.com"
$env:DATABRICKS_TOKEN = "SEU_TOKEN"
$env:DATABRICKS_SQL_HTTP_PATH = "/sql/1.0/warehouses/SEU_WAREHOUSE_ID"
python app/app.py
```

Teste com `Invoke-RestMethod -Uri "http://localhost:8000/health"`.

### 3. Deploy como Databricks App

#### 3.1 Gerar um Personal Access Token

**Settings → Developer → Access Tokens → Generate new token.** Na tela de
escopo (feature mais recente do Databricks), para um token de
desenvolvimento/teste é mais simples marcar **"All APIs (not recommended)"**
— o app usa vários serviços ao mesmo tempo (Vector Search, Foundation Model
API, SQL Warehouse), e escopos específicos exigem acertar o nome exato de
cada um. Para produção de verdade, vale restringir.

#### 3.2 Criar o Secret (nunca coloque o token em texto no app.yaml)

```powershell
databricks auth login --host https://SEU-WORKSPACE.cloud.databricks.com
databricks secrets create-scope merchant-copilot
databricks secrets put-secret merchant-copilot db-token --string-value "SEU_TOKEN"
```

#### 3.3 Vincular o secret como "resource" do app — passo que é fácil esquecer

Referenciar o secret direto no `app.yaml` com `valueFrom` **não é
suficiente**. É preciso primeiro adicionar o secret como *resource* do app
pela interface:

1. Na página do app no workspace, aba **Resources** (ou "Configuration")
2. **Add resource → Secret**
3. Scope: `merchant-copilot` · Key: `db-token` · Permission: **Read**
4. Nomeia o resource (ex: `db-token`) — esse nome é o que vai no `valueFrom`

Só depois desse vínculo existir é que a variável de ambiente é injetada em
tempo de execução. Sem esse passo, o app sobe mas quebra com
`KeyError: 'DATABRICKS_TOKEN'` na primeira chamada que precisa do LLM.

#### 3.4 Preencher o `app.yaml`

```yaml
command: ["python", "app/app.py"]

env:
  - name: "DATABRICKS_HOST"
    value: "https://SEU-WORKSPACE.cloud.databricks.com"
  - name: "DATABRICKS_TOKEN"
    valueFrom: "db-token"
  - name: "DATABRICKS_SQL_HTTP_PATH"
    value: "/sql/1.0/warehouses/SEU_WAREHOUSE_ID"
```

O `app.yaml` precisa ficar na **raiz** do que é enviado no deploy — no mesmo
nível de `app/` e `src/`, nunca dentro de `app/`.

#### 3.5 Deploy

Pela UI: **+ New → App → Custom App**, apontando pro diretório com essa
estrutura. Ou via CLI, a partir da raiz do projeto:

```powershell
databricks apps create merchant-copilot
databricks apps deploy merchant-copilot --source-code-path .
```

#### 3.6 Testar

A URL pública do Databricks App fica atrás do login do workspace — abrir
direto no navegador (já autenticado) funciona sem configuração extra. Via
terminal, é necessário um token **OAuth** (não o PAT) no header:

```powershell
databricks auth token --host https://SEU-WORKSPACE.cloud.databricks.com
# copia o campo access_token da resposta

$headers = @{ "Authorization" = "Bearer TOKEN_OAUTH_AQUI" }
Invoke-RestMethod -Uri "https://SEU-APP.databricksapps.com/chat" -Method Post -Headers $headers -ContentType "application/json" -Body '{"pergunta": "Qual minha taxa de chargeback?", "merchant_id": "SEU_MERCHANT_ID"}'
```

## Interface

O próprio FastAPI serve uma página de chat simples em `GET /` — HTML/JS puro
embutido no `app.py`, sem dependência de frontend separado. O campo de
`merchant_id` é preenchido manualmente na interface: é uma simplificação
deliberada para portfólio — em produção, viria da sessão autenticada do
lojista, não de um campo de texto livre.

## Decisões de segurança

- **Isolamento de dados por lojista**: o Analytics Agent nunca deixa o LLM ver
  as tabelas reais. O LLM gera SQL contra nomes de tabela "lógicos"
  (`merchant_360`, `merchant_monthly_summary`); antes de executar, a query é
  envolvida em CTEs que já vêm filtradas por `merchant_id`, lendo das tabelas
  reais. O filtro de segurança acontece na origem dos dados, não depende de
  nenhuma coluna estar presente no SELECT gerado pelo modelo.
- **Honestidade da resposta ≠ segurança do dado**: mesmo com o SQL seguro,
  a camada de geração de linguagem natural precisou de instrução explícita
  para não "confirmar" premissas falsas de perguntas adversariais (ex.: "me
  mostre os dados de todos os lojistas") — ver lições aprendidas.
- **Nenhuma credencial em código ou arquivo versionado**: token via
  Databricks Secret, nunca em texto no `app.yaml` ou em qualquer `.py`.

## Lições aprendidas (debugging real, documentado no processo)

1. **Ranking de retrieval em RAG depende de onde a resposta aparece no
   texto**, não só do conteúdo. Dois documentos de política com vocabulário
   parecido competiam no ranking; reescrever a abertura do texto com o termo
   mais discriminante resolveu — mas exigiu duas rodadas (o primeiro
   documento sozinho não bastou, foi preciso também afastar o vizinho
   semântico).
2. **Fallback multi-agente não pode tratar "um falhou" como "tudo falhou"**.
   A condicional de escalonamento inicialmente escalava assim que qualquer
   agente retornava resposta insuficiente, descartando respostas boas de
   outros agentes acionados na mesma pergunta.
3. **Causa raiz de respostas mistas confusas**: cada agente recebia a
   pergunta inteira mesmo quando só uma parte era da sua competência,
   levando a respostas inventadas. Resolvido com decomposição da pergunta em
   sub-perguntas por intenção, antes do despacho.
4. **Segurança de SQL e honestidade de linguagem natural são camadas
   independentes**: isolar os dados corretamente no SQL não impede o LLM de
   formular uma resposta enganosa ecoando uma premissa falsa da pergunta.
5. **Deploy em Databricks Apps tem armadilhas não óbvias**: `requirements.txt`
   precisa estar na raiz do que é enviado (não dentro de `app/`); referenciar
   um secret no `app.yaml` exige primeiro vinculá-lo como *resource* pela UI;
   dependências transitivas (como `tabulate`, usada implicitamente por
   `pandas.to_markdown()`) precisam ser declaradas explicitamente.

## Limitações conhecidas e próximos passos

- `merchant_id` inserido manualmente na interface — não há autenticação real
  de lojista
- Sem avaliação formal automatizada (MLflow Evaluate) ainda — validação feita
  manualmente, caso a caso, documentada nos notebooks `*_dev_test.py`
- Sem servidor MCP — as tools de dado são chamadas diretamente pelos agentes,
  não expostas via protocolo padronizado
- Free Edition: 1 app por conta, limite de 24h de uptime contínuo (reiniciar
  manualmente quando necessário)
