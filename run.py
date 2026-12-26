"""Lance LABIB dans un seul terminal : l'interface, l'API et, avec --demo, des fournisseurs de test.

Windows        : .venv\\Scripts\\python.exe run.py
macOS et Linux : .venv/bin/python run.py
"""
import argparse
import json
import os
import socket
import sys
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import uvicorn

ROOT = Path(__file__).resolve().parent
BACKEND = ROOT / "labib_backend"


class FrontendHandler(SimpleHTTPRequestHandler):
    def log_request(self, code="-", size="-"):
        """Laisse le terminal aux messages de l'API."""


class FrontendServer(ThreadingHTTPServer):
    # Sous Windows, cette option laisserait deux programmes partager le port sans le signaler.
    allow_reuse_address = os.name != "nt"


def serve_frontend(port: int):
    handler = partial(FrontendHandler, directory=str(ROOT / "frontend"))
    try:
        server = FrontendServer(("127.0.0.1", port), handler)
    except OSError:
        sys.exit(f"Le port {port} est déjà utilisé. Choisissez-en un autre avec --frontend-port.")
    threading.Thread(target=server.serve_forever, daemon=True).start()


def serve_fake_engines():
    """Démarre les fournisseurs de test sur un port libre et y relie l'API, avec une base séparée."""
    from tests.fake_engines import CLOUD_MODELS

    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    url = f"http://127.0.0.1:{listener.getsockname()[1]}"
    server = uvicorn.Server(uvicorn.Config("tests.fake_engines:app", log_level="warning"))
    threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True).start()
    os.environ.update(
        DATABASE_URL="sqlite:///./labib-demo.db", LOCAL_ENGINE="ollama", OLLAMA_DEFAULT_MODEL="llama3.1:8b",
        OLLAMA_BASE_URL=url, CLOUD_BASE_URL=f"{url}/v1", CLOUD_API_KEY="test", CLOUD_MODEL_MAP=json.dumps(CLOUD_MODELS),
        MEASURE_GPU_ENERGY="false",
    )


def main():
    parser = argparse.ArgumentParser(description="Lance l'interface et l'API de LABIB.")
    parser.add_argument("--demo", action="store_true", help="utilise des fournisseurs de test et une base séparée")
    parser.add_argument("--frontend-port", type=int, default=5500, help="port de l'interface (5500 par défaut)")
    parser.add_argument("--api-port", type=int, default=8000,
                        help="port de l'API (8000 par défaut), à reporter dans Settings → Backend URL")
    args = parser.parse_args()

    # La base SQLite et le rechargement automatique partent du dossier courant.
    os.chdir(BACKEND)
    sys.path.insert(0, str(BACKEND))
    serve_frontend(args.frontend_port)
    if args.demo:
        serve_fake_engines()
    print(f"Interface : http://127.0.0.1:{args.frontend_port}/app.html#router\n"
          f"API       : http://127.0.0.1:{args.api_port}/docs\nArrêt     : Ctrl+C", flush=True)
    uvicorn.run("app.main:app", port=args.api_port, reload=True)


if __name__ == "__main__":
    main()
