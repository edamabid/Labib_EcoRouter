"""Moteurs d'exécution : Ollama (local), FreeToken (local, API compatible OpenAI), cloud (API compatible OpenAI)."""
import json
import time
from contextlib import asynccontextmanager

import httpx

from app.config import settings

# Un moteur local répond en quelques millisecondes. S'il est arrêté, Windows met plus de 2 s à refuser la connexion.
PROBE_TIMEOUT = httpx.Timeout(4, connect=1)
# Tokens qu'Ollama garde en mémoire par défaut, question et réponse comprises, et maximum demandé pour un long texte.
DEFAULT_CONTEXT, MAX_CONTEXT = 4_096, 32_768
CLOUD_REFUSALS = {
    401: "clé API refusée (CLOUD_API_KEY dans .env)",
    404: "modèle introuvable ou retiré (CLOUD_MODEL_MAP dans .env)",
    429: "quota épuisé ou trop de requêtes",
}

_client: httpx.AsyncClient | None = None


class ProviderError(RuntimeError):
    pass


@asynccontextmanager
async def http_client():
    """Ouvre le client partagé par tous les appels, pour la durée de vie de l'API.

    Sous Windows, un client et une connexion par appel ajoutaient environ 0,4 s à chaque réponse,
    comptées dans la latence et dans l'énergie mesurée.
    """
    global _client
    async with httpx.AsyncClient(timeout=300, limits=httpx.Limits(keepalive_expiry=300)) as _client:
        yield


def _reason(error) -> str:
    """Raison donnée par un moteur : « error » est un texte, ou un objet qui contient « message »."""
    return str(error.get("message") if isinstance(error, dict) else error)


def _failure(error: Exception) -> str:
    return str(error) or type(error).__name__   # httpx laisse le texte vide pour un délai dépassé


def _refusal(response: httpx.Response) -> str:
    try:
        return _reason(response.json()["error"])
    except (ValueError, KeyError, TypeError):
        return f"erreur {response.status_code}"


async def _stream_completion(response: httpx.Response, started: float, *, openai: bool) -> dict:
    """Read Ollama NDJSON or OpenAI SSE, timed at the first answer token."""
    parts = []
    first = last = None
    tokens = None
    finish = None
    load_s = 0
    eval_duration_ns = None
    async for line in response.aiter_lines():
        if openai:
            if not line.startswith("data:"):
                continue
            line = line[5:].strip()
            if line == "[DONE]":
                break
        if not line:
            continue
        chunk = json.loads(line)
        if chunk.get("error"):
            raise ProviderError(f"Le moteur local a interrompu la réponse : {_reason(chunk['error'])}")
        if openai:
            choice = (chunk.get("choices") or [{}])[0]
            content = choice.get("delta", {}).get("content")
            finish = choice.get("finish_reason") or finish
            tokens = (chunk.get("usage") or {}).get("completion_tokens", tokens)
        else:
            content = chunk.get("message", {}).get("content")
            finish = chunk.get("done_reason", finish)
            tokens = chunk.get("eval_count", tokens)
            load_s = chunk.get("load_duration", 0) / 1e9
            eval_duration_ns = chunk.get("eval_duration", eval_duration_ns)
        if content:
            last = time.perf_counter()
            if first is None:
                first = last
            parts.append(content)
    throughput = None
    if tokens and eval_duration_ns:
        throughput = tokens / (eval_duration_ns / 1e9)
    elif tokens and tokens > 1 and first is not None and last > first:
        throughput = (tokens - 1) / (last - first)
    return {"text": "".join(parts), "latency_ms": (time.perf_counter() - started) * 1000,
            "completion_tokens": tokens, "truncated": finish == "length", "load_s": load_s,
            "ttft_s": first - started - load_s if first is not None else None, "tokens_per_s": throughput}


# ---------------------------------------------------------------- Ollama
async def ollama_available() -> bool:
    try:
        return (await _client.get(f"{settings.ollama_base_url.rstrip('/')}/api/tags", timeout=PROBE_TIMEOUT)).is_success
    except httpx.HTTPError:
        return False


async def list_ollama_models() -> list[str]:
    try:
        r = await _client.get(f"{settings.ollama_base_url.rstrip('/')}/api/tags", timeout=PROBE_TIMEOUT)
        r.raise_for_status()
        return [m.get("name", "") for m in r.json().get("models", []) if m.get("name")]
    except (httpx.HTTPError, ValueError):
        return []


async def _ollama_chat(payload: dict, started: float) -> dict:
    async with _client.stream("POST", f"{settings.ollama_base_url.rstrip('/')}/api/chat", json=payload) as r:
        if r.is_success and payload["stream"] and "ndjson" in r.headers.get("content-type", ""):
            return await _stream_completion(r, started, openai=False)
        await r.aread()
        r.raise_for_status()
        data = r.json()
    return {
        "text": data.get("message", {}).get("content", ""),
        "latency_ms": (time.perf_counter() - started) * 1000,
        "completion_tokens": data.get("eval_count"), "truncated": data.get("done_reason") == "length",
    }


async def run_ollama(prompt: str, model: str, max_tokens: int | None = None, *, stream: bool = False) -> dict:
    started = time.perf_counter()
    # « think » : un modèle à réflexion dépenserait la limite en tokens cachés, jusqu'à rendre une réponse vide.
    # « truncate » : par défaut, Ollama retire sans le dire le début d'un texte trop long. Mieux vaut un refus.
    options = {"num_predict": max_tokens} if max_tokens else {}
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": stream,
               "think": False, "truncate": False, "options": options}
    # Un token fait au moins 3 octets dans une langue courante. Le code et les tableaux de nombres sont plus denses.
    context = DEFAULT_CONTEXT
    while context < min(len(prompt.encode()) / 3 + (max_tokens or 0), MAX_CONTEXT):
        context *= 2
    while True:
        if context > DEFAULT_CONTEXT:
            options["num_ctx"] = context
        try:
            return await _ollama_chat(payload, started)
        except httpx.HTTPStatusError as exc:
            reason = _refusal(exc.response)
            if "context" not in reason or context >= MAX_CONTEXT:
                raise ProviderError(f"Ollama a refusé la requête : {reason}") from exc
            context *= 2
        except (httpx.HTTPError, ValueError) as exc:
            raise ProviderError(f"Ollama n'a pas donné de réponse valide : {_failure(exc)}") from exc


# ---------------------------------------------------------------- API compatible OpenAI (FreeToken et cloud)
async def openai_chat(base_url: str, api_key: str, model: str, prompt: str,
                      reasoning_effort: str | None = None, max_tokens: int | None = None, label: str = "Le cloud",
                      *, stream: bool = False, options: dict | None = None) -> dict:
    started = time.perf_counter()
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], **(options or {})}
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
    if max_tokens:
        body["max_completion_tokens"] = max_tokens
    if stream:
        body.update(stream=True, stream_options={"include_usage": True})
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        async with _client.stream("POST", f"{base_url.rstrip('/')}/chat/completions", headers=headers, json=body) as r:
            if stream and r.is_success and "text/event-stream" in r.headers.get("content-type", ""):
                return await _stream_completion(r, started, openai=True)
            await r.aread()
            r.raise_for_status()
            data = r.json()
            choice = data["choices"][0]
            text = choice["message"]["content"] or ""
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code
        # Un fournisseur cloud peut citer la clé API dans sa réponse : elle n'est jamais recopiée.
        reason = CLOUD_REFUSALS.get(code, f"erreur {code}") if api_key else _refusal(exc.response)
        raise ProviderError(f"{label} a refusé la requête à « {model} » : {reason}") from exc
    except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
        raise ProviderError(f"{label} n'a pas donné de réponse valide : {_failure(exc)}") from exc
    return {
        "text": text,
        "latency_ms": (time.perf_counter() - started) * 1000,
        "completion_tokens": (data.get("usage") or {}).get("completion_tokens"),
        "truncated": choice.get("finish_reason") == "length",
    }


async def freetoken_available() -> bool:
    if not settings.freetoken_base_url:
        return False
    try:
        return (await _client.get(f"{settings.freetoken_base_url.rstrip('/')}/models", timeout=PROBE_TIMEOUT)).is_success
    except httpx.HTTPError:
        return False


async def run_freetoken(prompt: str, max_tokens: int | None = None, *, stream: bool = False) -> dict:
    if not settings.freetoken_base_url or not settings.freetoken_model:
        raise ProviderError("FreeToken n'est pas configuré (FREETOKEN_BASE_URL et FREETOKEN_MODEL dans .env).")
    # Même raison que « think » pour Ollama : sans cette option, un modèle à réflexion peut rendre une réponse vide.
    return await openai_chat(settings.freetoken_base_url, "", settings.freetoken_model, prompt, max_tokens=max_tokens,
                             label="FreeToken", stream=stream, options={"chat_template_kwargs": {"enable_thinking": False}})


async def run_cloud(prompt: str, model: str, reasoning_effort: str | None = None, max_tokens: int | None = None) -> dict:
    if not settings.cloud_api_key:
        raise ProviderError("CLOUD_API_KEY n'est pas configurée dans le fichier .env.")
    return await openai_chat(settings.cloud_base_url, settings.cloud_api_key, model, prompt,
                             reasoning_effort=reasoning_effort, max_tokens=max_tokens)
