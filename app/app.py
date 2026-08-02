"""
Merchant Copilot — Databricks App (FastAPI)
==============================================

Servidor real-time que expõe o grafo LangGraph como uma API REST, hospedado
como Databricks App em vez de Model Serving endpoint — seguindo a recomendação
atual da Databricks de dar controle total do código do servidor para agentes
novos (Git, IDE local, deploy via CLI).

Diferente do caminho de Model Serving (que pedia empacotar como "modelo" MLflow
e publicar via `agents.deploy()`), aqui o servidor é 100% nosso: FastAPI comum,
rodando dentro do runtime do Databricks Apps.

## Autenticação dentro do Databricks App

Databricks Apps roda com identidade própria (Service Principal do app), então
`_running_inside_databricks()` (usada nos agentes) continua funcionando — a
variável de ambiente `DATABRICKS_RUNTIME_VERSION` não está presente no runtime
de Apps da mesma forma que em notebooks/clusters, então os agentes usam o
fallback de `DATABRICKS_HOST`/`DATABRICKS_TOKEN`, que o Databricks Apps injeta
automaticamente como variáveis de ambiente do processo quando você configura os
"resources" do app (Serving Endpoint e Vector Search) no `app.yaml`.

ATENÇÃO: confirme os nomes exatos das variáveis de ambiente injetadas no seu
workspace (podem aparecer como DATABRICKS_HOST/DATABRICKS_TOKEN ou nomes
específicos de resource binding) — ajuste em `src/agents/*.py` se necessário,
esse é o único ponto deste arquivo que depende de verificação manual no seu
ambiente antes do primeiro deploy.
"""

from __future__ import annotations

import os
import sys

# Garante que a raiz do projeto (onde fica a pasta `src/`) está no caminho de
# busca do Python, independente de como este arquivo é executado (python
# app/app.py, python -m app.app, ou o processo do Databricks Apps). Sem isso,
# `from src...` só funciona se o processo for iniciado exatamente na raiz do
# projeto com `python -m`.
_RAIZ_PROJETO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _RAIZ_PROJETO not in sys.path:
    sys.path.insert(0, _RAIZ_PROJETO)

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from src.graph.merchant_copilot_graph import build_graph

app = FastAPI(title="Merchant Copilot", version="1.0.0")

# Grafo compilado uma única vez, na subida do processo — não a cada requisição.
_grafo = build_graph()


CHAT_HTML = """
<!DOCTYPE html>
<html lang="pt-br">
<head>
<meta charset="UTF-8">
<title>Merchant Copilot</title>
<style>
  body { font-family: -apple-system, Segoe UI, Roboto, sans-serif; max-width: 720px; margin: 40px auto; padding: 0 16px; background: #f7f7f8; }
  h1 { font-size: 20px; }
  #merchant-id { width: 100%; padding: 8px; margin-bottom: 16px; box-sizing: border-box; }
  #chat { background: white; border-radius: 8px; padding: 16px; min-height: 300px; margin-bottom: 12px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }
  .msg { margin-bottom: 12px; padding: 10px 14px; border-radius: 8px; max-width: 85%; white-space: pre-wrap; }
  .user { background: #DCF0FF; margin-left: auto; text-align: right; }
  .bot { background: #F0F0F0; }
  #form { display: flex; gap: 8px; }
  #pergunta { flex: 1; padding: 10px; }
  button { padding: 10px 16px; cursor: pointer; }
  .ticket-tag { font-size: 12px; color: #b45309; margin-top: 4px; }
</style>
</head>
<body>
  <h1>Merchant Copilot — assistente do lojista</h1>
  <input id="merchant-id" placeholder="merchant_id (ex: cd796dd6-7f25-4811-a311-1c4d105ee2d9)">
  <div id="chat"></div>
  <form id="form">
    <input id="pergunta" placeholder="Pergunte sobre política ou seus dados..." autocomplete="off">
    <button type="submit">Enviar</button>
  </form>

<script>
const chat = document.getElementById('chat');
const form = document.getElementById('form');
const perguntaInput = document.getElementById('pergunta');
const merchantIdInput = document.getElementById('merchant-id');

function addMsg(text, cls) {
  const div = document.createElement('div');
  div.className = 'msg ' + cls;
  div.textContent = text;
  chat.appendChild(div);
  chat.scrollTop = chat.scrollHeight;
  return div;
}

form.addEventListener('submit', async (e) => {
  e.preventDefault();
  const pergunta = perguntaInput.value.trim();
  const merchantId = merchantIdInput.value.trim();
  if (!pergunta || !merchantId) return;

  addMsg(pergunta, 'user');
  perguntaInput.value = '';
  const loadingMsg = addMsg('Pensando...', 'bot');

  try {
    const resp = await fetch('/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ pergunta, merchant_id: merchantId })
    });
    const data = await resp.json();
    loadingMsg.textContent = data.resposta || 'Sem resposta.';
    if (data.ticket) {
      const tag = document.createElement('div');
      tag.className = 'ticket-tag';
      tag.textContent = `Ticket aberto: ${data.ticket.ticket_id} (${data.ticket.prioridade})`;
      loadingMsg.appendChild(tag);
    }
  } catch (err) {
    loadingMsg.textContent = 'Erro ao chamar o assistente: ' + err;
  }
});
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index():
    return CHAT_HTML


class PerguntaRequest(BaseModel):
    pergunta: str
    merchant_id: str


class PerguntaResponse(BaseModel):
    resposta: str
    intencoes: list[str]
    ticket: dict | None


@app.get("/health")
def health():
    """Endpoint simples de health check — útil pro Databricks Apps confirmar
    que o processo subiu corretamente."""
    return {"status": "ok"}


@app.post("/chat", response_model=PerguntaResponse)
def chat(request: PerguntaRequest):
    """Ponto de entrada principal: recebe a pergunta do lojista e o merchant_id
    da sessão autenticada, roda o grafo completo, devolve a resposta final.

    Mesma disciplina de segurança dos agentes: merchant_id vem sempre como
    campo estruturado da requisição, nunca extraído do texto da pergunta.
    """
    if not request.merchant_id:
        raise HTTPException(status_code=400, detail="merchant_id é obrigatório.")

    estado_inicial = {
        "pergunta": request.pergunta,
        "merchant_id": request.merchant_id,
        "intencoes": [],
        "resposta_rag": None,
        "resposta_analytics": None,
        "resposta_final": "",
        "ticket": None,
    }

    resultado = _grafo.invoke(estado_inicial)

    return PerguntaResponse(
        resposta=resultado["resposta_final"],
        intencoes=resultado["intencoes"],
        ticket=resultado["ticket"],
    )


if __name__ == "__main__":
    import uvicorn

    # Databricks Apps injeta a porta esperada via variável de ambiente. O nome
    # exato pode variar por workspace/versão — confirme no seu ambiente e ajuste
    # se necessário; 8000 é usado como fallback razoável para teste local.
    porta = int(os.environ.get("DATABRICKS_APP_PORT", os.environ.get("PORT", 8000)))
    uvicorn.run(app, host="0.0.0.0", port=porta)
