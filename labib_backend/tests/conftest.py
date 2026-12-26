import asyncio
import json
import os
import shutil
import socket
import threading
import time
from pathlib import Path

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient
from playwright.sync_api import sync_playwright
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app import main
from app.config import settings
from app.services import router
from tests.fake_engines import CLOUD_MODELS, app as fake_engines


@pytest.fixture
def database(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path / 'labib.db'}")
    sessions = sessionmaker(bind=engine)

    def get_db():
        with sessions() as session:
            yield session

    monkeypatch.setattr(main, "engine", engine)
    monkeypatch.setitem(main.app.dependency_overrides, main.get_db, get_db)
    yield engine, sessions
    engine.dispose()


@pytest.fixture
def fake_providers(monkeypatch):
    calls = []
    async_client = httpx.AsyncClient

    class EngineTransport(httpx.ASGITransport):
        async def handle_async_request(self, request):
            calls.append((request.method, request.url.path))
            return await super().handle_async_request(request)

    def engine_client(*args, **kwargs):
        return async_client(*args, **kwargs, transport=EngineTransport(app=fake_engines))

    monkeypatch.setattr(httpx, "AsyncClient", engine_client)
    monkeypatch.setattr(settings, "local_engine", "ollama")
    monkeypatch.setattr(settings, "ollama_base_url", "http://engines")
    monkeypatch.setattr(settings, "ollama_default_model", "llama3.1:8b")
    monkeypatch.setattr(settings, "freetoken_base_url", "http://engines/v1")
    monkeypatch.setattr(settings, "freetoken_reference_variant", "")
    monkeypatch.setattr(settings, "cloud_base_url", "http://engines/v1")
    monkeypatch.setattr(settings, "cloud_api_key", "test")
    monkeypatch.setattr(settings, "cloud_model_map", json.dumps(CLOUD_MODELS))
    monkeypatch.setattr(settings, "measure_gpu_energy", False)
    return calls


@pytest.fixture
def client(database, fake_providers):
    with TestClient(main.app) as client:
        yield client


@pytest.fixture
def live_api(database, fake_providers, monkeypatch):
    original_execute = router._execute

    async def delayed_execute(*args):
        await asyncio.sleep(1.0)
        return await original_execute(*args)

    monkeypatch.setattr(router, "_execute", delayed_execute)
    server = uvicorn.Server(uvicorn.Config(main.app, log_level="error", loop="asyncio"))
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 15
        while not server.started and thread.is_alive() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert server.started
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        listener.close()


def chromium_path():
    chrome = Path("/opt/google/chrome/chrome")
    return os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE") or shutil.which("chromium") or (
        str(chrome) if chrome.is_file() else None
    )


@pytest.fixture
def browser():
    with sync_playwright() as playwright:
        instance = playwright.chromium.launch(executable_path=chromium_path(), args=["--disable-dev-shm-usage"])
        yield instance
        instance.close()
