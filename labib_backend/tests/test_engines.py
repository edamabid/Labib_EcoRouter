"""Bugs found with the real Ollama, FreeToken and OpenAI: each test failed before its fix."""
import asyncio
import time
from datetime import date
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from app import config, main
from app.config import DEFAULT_CLOUD_MODEL_MAP, settings
from app.services import catalog, measure, providers, router
from app.services.quality import check_response

API = "/api/v1"


def route(client, prompt, **options):
    return client.post(f"{API}/route", json={"prompt": prompt, "execution_preference": "local", **options})


# ---------------------------------------------------------------- What reaches the model, and what comes back
LONG_TEXT = "HERON " + "7;88;12;" * 2_400 + " What is the first word of this text?"     # numbers: many tokens per byte


def test_a_long_text_is_read_from_its_first_word(client, fake_providers):
    assert route(client, LONG_TEXT).json()["answer"] == "The first word of your text is HERON."
    assert fake_providers.count(("POST", "/api/chat")) == 2     # the first window was still too small


def test_a_text_longer_than_the_largest_window_is_refused(client, monkeypatch):
    monkeypatch.setattr(providers, "MAX_CONTEXT", 8_192)
    response = route(client, LONG_TEXT)
    assert response.status_code == 503
    assert "exceeds the available context size (8192 tokens)" in response.json()["detail"]
    assert client.get(f"{API}/analytics/history").json() == []


def test_an_answer_cut_at_its_limit_is_reported(client):
    cut = route(client, "Tell me about bees. CUTME").json()
    assert cut["truncated"] and not cut["quality_guardian"]["checks"]["not_truncated"]
    complete = route(client, "Tell me about bees.").json()
    assert not complete["truncated"] and complete["quality_guardian"]["score"] == 1


def test_local_reasoning_models_do_not_spend_the_limit_on_hidden_tokens(client, monkeypatch):
    assert route(client, "Tell me about bees.", local_model="thinking:8b").json()["answer"]
    monkeypatch.setattr(settings, "local_engine", "freetoken")
    monkeypatch.setattr(settings, "freetoken_model", "thinking")
    assert route(client, "Tell me about bees.").json()["answer"]


def test_connections_to_the_engines_are_reused(database, fake_providers, monkeypatch):
    opened, open_client = [], httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda *args, **kwargs: opened.append(1) or open_client(*args, **kwargs))
    with TestClient(main.app) as client:
        for _ in range(3):
            assert route(client, "Tell me about bees.").json()["executed"]
    assert len(opened) == 1


@pytest.mark.parametrize(("task", "answer"), [("translation", "Bonjour !"), ("classification", "Positive")])
def test_one_word_can_be_a_complete_answer(task, answer):
    assert check_response("Translate or classify: hello", answer, task)["score"] == 1
    assert not check_response("Translate or classify: hello", " ", task)["checks"]["minimum_length"]
    assert not check_response("Tell me about bees.", "Bees.", "general")["checks"]["minimum_length"]


# ---------------------------------------------------------------- Family of a model that the dataset does not know
def test_the_family_does_not_depend_on_the_answer(client, monkeypatch):
    answer = {}

    async def measured_answer(*_args):
        tokens = answer["tokens"]
        output = {"text": "A complete answer about bees.", "latency_ms": 1, "completion_tokens": tokens,
                  "truncated": False, "load_s": answer["load_s"], "ttft_s": 0.3, "tokens_per_s": 60}
        return output, {"energy_wh": 100 * (0.3 + tokens / 60) / 3600}      # a card that draws 100 W

    monkeypatch.setattr(router, "_execute", measured_answer)
    found = set()
    for answer["tokens"], answer["load_s"] in ((20, 0), (300, 0.05), (4_000, 0)):
        routed = route(client, "Tell me about bees.", local_model="thinking:8b").json()["routing"]
        found.add(routed["cluster_classification"]["cluster_id"])
    assert len(found) == 1, found

    answer.update(tokens=20, load_s=4)              # the energy is mostly that of the loading
    loading = route(client, "Tell me about bees.", local_model="thinking:8b").json()
    assert "cluster_classification" not in loading["routing"]
    assert any("still loading" in reason for reason in loading["decision"]["reasons"])


# ---------------------------------------------------------------- Energy of the graphics card
@pytest.fixture
def card(monkeypatch):
    """A card that draws 5 W at rest and 75 W at work. It renews its one-second average every 0.5 s, at its own pace."""
    card = SimpleNamespace(gives_average=True, work=(0, 0), first_renewal=time.perf_counter() - 9.7)

    def field_values(_gpu, _fields):
        renewed = time.perf_counter() - (time.perf_counter() - card.first_renewal) % 0.5
        working = max(0, min(card.work[1], renewed) - max(card.work[0], renewed - 1))
        return [SimpleNamespace(nvmlReturn=0 if card.gives_average else 3, value=SimpleNamespace(uiVal=5_000 + 70_000 * working))]

    monkeypatch.setattr(measure, "pynvml", SimpleNamespace(
        NVMLError=RuntimeError, NVML_FI_DEV_POWER_AVERAGE=185, nvmlInit=lambda: None, nvmlDeviceGetCount=lambda: 1,
        nvmlDeviceGetHandleByIndex=lambda index: index, nvmlDeviceGetFieldValues=field_values))
    monkeypatch.setattr(settings, "measure_gpu_energy", True)
    measure._gpus.cache_clear()
    yield card
    measure._gpus.cache_clear()


async def measured_answer(card, seconds):
    async with measure.GpuEnergyMeter() as meter:
        card.work = (time.perf_counter(), time.perf_counter() + seconds)
        await asyncio.sleep(seconds)
    return meter.result()


@pytest.mark.parametrize("seconds", [0.3, 1.3])
def test_energy_of_a_lone_answer(card, seconds):
    result = asyncio.run(measured_answer(card, seconds))
    assert result["energy_wh"] * 3600 == pytest.approx(75 * seconds, rel=0.25)
    assert result["duration_s"] < seconds + 0.75        # the answer does not wait longer for its measurement


def test_older_cards_are_sampled(card, monkeypatch):
    card.gives_average = False
    monkeypatch.setattr(measure.shutil, "which", lambda path: path)
    monkeypatch.setattr(measure, "_instant_power_w", lambda: 50)
    result = asyncio.run(measured_answer(card, 0.3))
    assert result["duration_s"] >= 0.3 and result["method"] == "power samples (nvidia-smi)"
    assert result["energy_wh"] == pytest.approx(50 * result["duration_s"] / 3600)


# ---------------------------------------------------------------- Cloud
@pytest.mark.parametrize(("today", "served", "chosen"), [
    (date(2027, 1, 13), set(DEFAULT_CLOUD_MODEL_MAP), "GPT-4.1 mini"),
    (date(2027, 1, 14), {"GPT-5.1", "GPT-5.1 (high)"}, "GPT-5.1"),      # no hidden reasoning for a simple question
    (date(2027, 4, 1), set(), None),
])
def test_retired_openai_models_are_no_longer_proposed(client, monkeypatch, today, served, chosen):
    monkeypatch.setattr(settings, "cloud_model_map", "")
    monkeypatch.setattr(config, "date", SimpleNamespace(today=lambda: today))
    assert set(settings.cloud_map) == served
    assert all(catalog.complete_impact(catalog.get(variant, 1000)) for variant in served)
    data = route(client, "What is the capital of France?", execution_preference="cloud", dry_run=True).json()
    assert data["routing"].get("catalog_variant") == chosen
    reasons = " ".join(data["decision"]["reasons"])
    assert ("CLOUD_MODEL_MAP" in reasons) == (not served)
    assert ("fewer than 7 days" in reasons) == (chosen == "GPT-5.1")


@pytest.mark.parametrize(("key", "model", "advice"), [
    ("sk-private-key", "gpt-4.1-mini", "clé API refusée"), ("test", "retired", "modèle introuvable ou retiré"),
])
def test_cloud_refusals_say_what_to_change_without_quoting_the_key(client, monkeypatch, key, model, advice):
    monkeypatch.setattr(settings, "cloud_api_key", key)
    monkeypatch.setattr(settings, "cloud_model_map", f'{{"GPT-4.1 mini": {{"model": "{model}"}}}}')
    response = route(client, "Tell me about bees.", execution_preference="cloud")
    assert response.status_code == 503
    assert advice in response.json()["detail"] and model in response.json()["detail"]
    assert key not in response.text or key == "test"
