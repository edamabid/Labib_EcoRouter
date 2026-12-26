"""Faux moteurs pour tester LABIB sans LLM : imite l'API Ollama et une API compatible OpenAI.

Leurs refus et leurs réponses incomplètes sont copiés des vrais (Ollama 0.40, FreeToken 0.2, OpenAI).
Mots reconnus dans la question : FAILME (réponse vide), CUTME (réponse coupée), « first word » (premier mot lu).
"""
import asyncio
import json

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

app = FastAPI()

# Modèles du dataset joués par le faux fournisseur cloud, y compris ceux qu'OpenAI a arrêtés.
# Les tests et la démonstration ne dépendent ainsi ni de la date du jour ni du fournisseur.
CLOUD_MODELS = {
    "GPT-4.1 nano": {"model": "gpt-4.1-nano"},
    "GPT-4.1 mini": {"model": "gpt-4.1-mini"},
    "GPT-4.1": {"model": "gpt-4.1"},
    "GPT-4o mini": {"model": "gpt-4o-mini"},
    "GPT-5 nano (minimal)": {"model": "gpt-5-nano", "reasoning_effort": "minimal"},
    "GPT-5 nano (medium)": {"model": "gpt-5-nano", "reasoning_effort": "medium"},
    "GPT-5 mini (minimal)": {"model": "gpt-5-mini", "reasoning_effort": "minimal"},
    "GPT-5 mini (medium)": {"model": "gpt-5-mini", "reasoning_effort": "medium"},
    "GPT-5 (low)": {"model": "gpt-5", "reasoning_effort": "low"},
    "GPT-5 (high)": {"model": "gpt-5", "reasoning_effort": "high"},
    "o4-mini (high)": {"model": "o4-mini", "reasoning_effort": "high"},
    "o3": {"model": "o3"},
}


def _error(status: int, message) -> JSONResponse:
    return JSONResponse({"error": message}, status)


@app.get("/api/tags")
def tags():
    return {"models": [{"name": "llama3.1:8b"}, {"name": "thinking:8b"}]}


@app.post("/api/chat")
async def ollama_chat(req: Request):
    body = await req.json()
    prompt, options = body["messages"][0]["content"], body.get("options", {})
    size, window = len(prompt) // 2, options.get("num_ctx", 4096)   # deux caractères par token : un texte dense
    if size > window:
        if not body.get("truncate", True):
            return _error(400, f"request ({size} tokens) exceeds the available context size ({window} tokens), "
                               "try increasing it")
        prompt = prompt[-window:]                                   # le vrai Ollama coupe aussi sans prévenir
    answer = "```python\ndef f(): return 1\n```" if "def " in prompt else "Here is a short, correct answer to your request. It is complete and clear."
    end = {"done": True, "done_reason": "stop", "eval_count": 42, "eval_duration": 420_000_000, "load_duration": 4_000_000}
    if "first word" in prompt:
        answer = f"The first word of your text is {prompt.split()[0]}."
    if "CUTME" in prompt:
        answer, end["done_reason"] = "Here is the beginning of a very long answer that stops in the middle of", "length"
    if body["model"] == "thinking:8b" and body.get("think") is not False:
        answer, end["done_reason"] = "", "length"                   # la limite a servi à la réflexion cachée
    if "FAILME" in prompt:
        answer = ""
    if body.get("stream"):
        return StreamingResponse(_ollama_chunks(answer, end), media_type="application/x-ndjson")
    return {"message": {"content": answer}, **end}


async def _ollama_chunks(answer: str, end: dict):
    if answer:
        yield json.dumps({"message": {"content": answer}}) + "\n"
    yield json.dumps(end) + "\n"


@app.get("/v1/models")
def models():
    return {"data": [{"id": "fake"}]}


@app.post("/v1/chat/completions")
async def chat(req: Request):
    body = await req.json()
    key = req.headers.get("authorization", "Bearer test").removeprefix("Bearer ")
    if key != "test":
        return _error(401, {"message": f"Incorrect API key provided: {key}.", "code": "invalid_api_key"})
    if body["model"] == "retired":
        return _error(404, {"message": "The model `retired` has been deprecated.", "code": "model_not_found"})
    if body["model"] == "thinking" and body.get("chat_template_kwargs", {}).get("enable_thinking", True):
        return {"choices": [{"message": {"content": ""}, "finish_reason": "length"}], "usage": {"completion_tokens": 450}}
    answer = (f"[{body['model']} / effort={body.get('reasoning_effort')}] "
              "A detailed answer. Step one. Step two. Step three. ```code``` return x;")
    if body.get("stream"):
        return StreamingResponse(_openai_chunks(answer), media_type="text/event-stream")
    return {"choices": [{"message": {"content": answer}, "finish_reason": "stop"}], "usage": {"completion_tokens": 120}}


async def _openai_chunks(answer: str):
    midpoint = len(answer) // 2
    for part in (answer[:midpoint], answer[midpoint:]):
        yield "data: " + json.dumps({"choices": [{"delta": {"content": part}}]}) + "\n\n"
        await asyncio.sleep(0.01)
    yield 'data: {"choices":[],"usage":{"completion_tokens":120}}\n\n'
    yield "data: [DONE]\n\n"
