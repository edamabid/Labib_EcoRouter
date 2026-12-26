"""Bugs found in use: each test failed before its fix."""
import asyncio
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from app.config import settings
from app.services import router
from app.services.analysis import analyze_prompt
from app.services.artifacts import dump_pipeline, load_pipeline
from app.services.decision import decide, local_profile
from app.services.providers import ProviderError

API = "/api/v1"


# ---------------------------------------------------------------- Energy model artifact
@pytest.mark.parametrize("regressor", [
    XGBRegressor(n_estimators=4, max_depth=2, random_state=42),
    RandomForestRegressor(n_estimators=4, random_state=42),
])
def test_saved_pipeline_is_portable(tmp_path, regressor):
    x = pd.DataFrame({"a": np.arange(40.0), "b": np.arange(40.0) % 7})
    fitted = make_pipeline(StandardScaler().set_output(transform="pandas"), regressor).fit(x, x["a"] * 2 + x["b"])
    path = tmp_path / "model.joblib"
    dump_pipeline(fitted, path)
    loaded = load_pipeline(path)
    assert loaded.predict(x) == pytest.approx(fitted.predict(x))
    assert list(loaded.feature_names_in_) == ["a", "b"]


def test_published_energy_model_has_no_platform_specific_state():
    import joblib
    saved = joblib.load(settings.path(settings.estimate_model_dir) / "impact_model.joblib")
    assert saved["trees"] and b"rng_state" not in saved["trees"]
    assert not hasattr(saved["pipeline"].steps[-1][1], "_Booster")


# ---------------------------------------------------------------- CORS
@pytest.mark.parametrize(("origin", "allowed"), [
    ("http://127.0.0.1:5503", True),          # port of the project's own .vscode/settings.json
    ("http://localhost:8080", True),
    ("https://example.com", False),
    ("http://127.0.0.1.example.com", False),
    ("http://localhost.example.com:5503", False),
])
def test_cors_accepts_every_local_port_only(client, origin, allowed):
    response = client.get(f"{API}/health", headers={"Origin": origin})
    assert response.headers.get("Access-Control-Allow-Origin") == (origin if allowed else None)


# ---------------------------------------------------------------- Prompt analysis
@pytest.mark.parametrize(("prompt", "task", "level"), [
    ("What is the capital of France?", "general", "low"),                   # "api" in "capital"
    ("Quelle est la capitale de la France ?", "general", "low"),
    ("How can I improve my English?", "general", "low"),                    # "prove" in "improve"
    ("Que visiter en Provence au printemps ?", "general", "low"),
    ("Résume rapidement ce texte.", "summarization", "low"),                # "api" in "rapidement"
    ("Proofread my email before I send it.", "general", "low"),             # "proof" in "proofread"
    ("Comment fonctionne une pompe à chaleur ?", "general", "low"),         # "fonction" in "fonctionne"
    ("Explique la photosynthèse en deux phrases.", "general", "low"),       # "synthèse" in "photosynthèse"
    ("Write an API client in Python.", "coding", "medium"),
    ("Corrige les bugs de mes deux fonctions.", "coding", "low"),
])
def test_keywords_match_whole_words(prompt, task, level):
    result = analyze_prompt(prompt)
    assert (result["task_type"], result["complexity"]) == (task, level), result["signals"]


@pytest.mark.parametrize("prompt", [
    "I have a class tomorrow, wish me luck.", "Please select a gift for my mother.", "I will return home on Sunday.",
    "What is the function of the liver?", "How do import duties work?",
])
def test_plain_sentences_are_not_code(prompt):
    assert "contains code" not in analyze_prompt(prompt)["signals"]


@pytest.mark.parametrize("prompt", [
    "What does this do?\n```\nx = 1\n```", "Explain def area(r): return 3.14 * r * r", "Explain\n    return total",
    "Fix class Shape(Base): pass", "Why is SELECT name FROM users slow?", "Fix: const f = (x) => x + 1",
    "Fix function add(a, b) { return a + b; }", "import numpy as np\nprint(np.zeros(3))", "Fix from os import path",
    "Fix this:\r\nfoo();\r\nPlease.",                                       # Windows line endings
])
def test_code_is_detected(prompt):
    assert "contains code" in analyze_prompt(prompt)["signals"]


@pytest.mark.parametrize(("prompt", "maths"), [
    ("What is the probability of rolling two sixes?", True),
    ("Quelle est la probabilité d'obtenir deux six ?", True),
    ("Résous ces équations.", True),
    ("Quels sont les dix premiers nombres premiers ?", True),
    ("List all prime numbers below 50.", True),
    ("Compute 12 * 7.", True),
    ("Qui était le premier président de la Tunisie ?", False),
    ("Who is the prime minister of Canada?", False),
    ("Is the shop open 24/7?", False),
    ("Quel jour tombe le 25/12/2026 ?", False),
])
def test_maths_detection(prompt, maths):
    assert ("maths / formal reasoning" in analyze_prompt(prompt)["signals"]) is maths


@pytest.mark.parametrize(("prompt", "length"), [
    ("Summarize this article for me.", 300),                                # the article is the input, not the reply
    ("Résume ce rapport.", 300),
    ("Write a detailed summary of this article.", 1500),
    ("Write an article about bees.", 1500),
    ("Quel est le prix du pain par rapport à celui du riz ?", 300),
    ("Give me an in-depth view of bees.", 1500),
])
def test_expected_reply_length(prompt, length):
    assert analyze_prompt(prompt)["expected_tokens"] == length


# ---------------------------------------------------------------- Local models
def test_ollama_latest_tag_is_ignored(monkeypatch):
    async def installed():
        return ["qwen3:8b", "mistral-nemo:latest"]

    monkeypatch.setattr(settings, "local_engine", "ollama")
    monkeypatch.setattr(router, "list_ollama_models", installed)
    monkeypatch.setattr(settings, "ollama_default_model", "mistral-nemo")
    assert asyncio.run(router.local_status())["model"] == "mistral-nemo:latest"
    # Default model missing: prefer the installed model that the dataset knows.
    monkeypatch.setattr(settings, "ollama_default_model", "llama3.1:8b")
    assert asyncio.run(router.local_status())["model"] == "mistral-nemo:latest"
    assert asyncio.run(router.local_status("qwen3:8b"))["model"] == "qwen3:8b"
    profile = local_profile("mistral-nemo:latest", 1000)
    assert (profile["variant"], profile["proxy"]) == ("Mistral NeMo", "same_model_in_dataset")


def test_estimate_accepts_the_latest_tag(client):
    body = {"prompt": "Bonjour !", "model_variant": "mistral-nemo:latest"}
    result = client.post("/api/estimate", json=body).json()
    assert result["model_variant"] == "Mistral NeMo" and result["message"] is None


# ---------------------------------------------------------------- Escalation
def test_local_preference_never_sends_the_prompt_to_the_cloud(client, fake_providers):
    body = {"prompt": "Translate FAILME into French.", "execution_preference": "local"}
    data = client.post(f"{API}/route", json=body).json()
    assert not data["quality_guardian"]["passed"]
    assert data["routing"]["execution_mode"] == "local" and not data["routing"]["fallback_used"]
    assert ("POST", "/v1/chat/completions") not in fake_providers


def test_failed_escalation_keeps_the_first_answer(client, monkeypatch):
    async def offline(*_args, **_kwargs):
        raise ProviderError("Erreur Cloud (429).")

    monkeypatch.setattr(router, "run_cloud", offline)
    # The local test engine repeats this sentence, so the translation check fails.
    prompt = "Translate: Here is a short, correct answer to your request. It is complete and clear."
    response = client.post(f"{API}/route", json={"prompt": prompt, "quality_threshold": 1})
    assert response.status_code == 200
    data = response.json()
    assert data["answer"].startswith("Here is a short") and not data["quality_guardian"]["passed"]
    assert data["routing"]["execution_mode"] == "local" and not data["routing"]["fallback_used"]
    assert any("429" in reason for reason in data["decision"]["reasons"])
    assert len(client.get(f"{API}/analytics/history").json()) == 1


def test_reasoning_models_keep_room_for_hidden_tokens(client, monkeypatch):
    limits = {}

    async def record(_prompt, model, _effort=None, max_tokens=None):
        limits[model] = max_tokens
        return {"text": "One step. Two steps. Three steps. Done; ```x```", "latency_ms": 1, "completion_tokens": 9,
                "truncated": False}

    monkeypatch.setattr(router, "run_cloud", record)
    for variant, model in (("GPT-4.1 mini", "plain"), ("GPT-5 (high)", "thinking")):
        monkeypatch.setattr(settings, "cloud_model_map", json.dumps({variant: {"model": model}}))
        body = {"prompt": "Tell me about bees.", "execution_preference": "cloud", "reply_length": "1000"}
        assert client.post(f"{API}/route", json=body).status_code == 200
    assert limits["plain"] == 1500
    assert limits["thinking"] >= 25_000


# ---------------------------------------------------------------- API contract
def test_stream_reports_unexpected_errors(client, monkeypatch):
    async def crash(*_args):
        raise RuntimeError("SECRET internal detail")

    monkeypatch.setattr(router, "_execute", crash)
    response = client.post(f"{API}/route", json={"prompt": "Translate hello into French."},
                           headers={"Accept": "application/x-ndjson"})
    selected, error = [json.loads(line) for line in response.text.splitlines()]
    assert (selected["type"], error["type"]) == ("selected", "error")
    assert error["detail"] and "SECRET" not in error["detail"]


@pytest.mark.parametrize("prompt", ["", "   ", "\n\t "])
def test_route_rejects_blank_prompts(client, prompt):
    assert client.post(f"{API}/route", json={"prompt": prompt}).status_code == 422


def test_simulator_shares_are_readable(client):
    body = {"lightweight_pct": 57, "medium_pct": 34, "powerful_pct": 9}
    shares = client.post(f"{API}/simulator", json=body).json()["distribution_pct"]
    assert shares == {"light": 57, "medium": 34, "powerful": 9}


def test_guardian_threshold_follows_the_request(client):
    choice = decide(analyze_prompt("Translate hello into French."), "local", "eco",
                    {"engine": "ollama", "model": "llama3.1:8b", "ready": True}, True)
    assert choice["escalation"] is None
    body = {"prompt": "Translate hello into French.", "quality_threshold": 0.9}
    assert client.post(f"{API}/route", json=body).json()["quality_guardian"]["threshold"] == 0.9
