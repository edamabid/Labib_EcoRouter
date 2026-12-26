"""The run.py launcher and the Makefile, on every system."""
import os
import re
import signal
import socket
import subprocess
import sys
import time

import httpx
import pytest

from app.config import BASE_DIR

ROOT = BASE_DIR.parent
LAUNCHER = str(ROOT / "run.py")


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.fixture
def demo(tmp_path):
    """The launcher in demo mode, started from another folder."""
    database = BASE_DIR / "labib-demo.db"
    existed = database.exists()
    frontend, api = free_port(), free_port()
    group = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
    with (tmp_path / "output.txt").open("wb") as output:
        process = subprocess.Popen([sys.executable, LAUNCHER, "--demo", "--frontend-port", str(frontend), "--api-port", str(api)],
                                   cwd=tmp_path, stdout=output, stderr=subprocess.STDOUT, **group)
        try:
            yield process, f"http://127.0.0.1:{frontend}", f"http://127.0.0.1:{api}"
        finally:
            if process.poll() is None:
                process.kill()
            process.wait(10)
            if not existed:
                database.unlink(missing_ok=True)


def wait_until_ready(url, process):
    deadline = time.monotonic() + 40
    while time.monotonic() < deadline and process.poll() is None:
        try:
            return httpx.get(url, timeout=5)
        except httpx.TransportError:
            time.sleep(0.3)
    pytest.fail("The API did not start.")


def test_demo_starts_everything_and_stops_cleanly(demo):
    process, frontend, api = demo
    health = wait_until_ready(f"{api}/api/v1/health", process).json()
    assert health["ollama_available"] and health["cloud_configured"] and not health["gpu_measurement"]
    assert "LABIB" in httpx.get(f"{frontend}/app.html").text
    answer = httpx.post(f"{api}/api/v1/route", json={"prompt": "Translate hello into French."}, timeout=30).json()
    assert answer["executed"] and answer["answer"]

    process.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
    process.wait(15)
    for url in (f"{api}/api/v1/health", f"{frontend}/app.html"):
        with pytest.raises(httpx.TransportError):
            httpx.get(url, timeout=2)


def test_busy_frontend_port_is_reported():
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        port = other.getsockname()[1]
        result = subprocess.run([sys.executable, "-X", "utf8", LAUNCHER, "--frontend-port", str(port)],
                                capture_output=True, encoding="utf-8", timeout=60)
    assert result.returncode == 1
    assert str(port) in result.stderr and "--frontend-port" in result.stderr and "Traceback" not in result.stderr


def test_make_recipes_need_no_unix_shell():
    """Without Git Bash, Make runs the recipes itself: shell syntax would do nothing, and report success."""
    recipes = re.findall(r"^\t(.+)$", (ROOT / "Makefile").read_text(encoding="utf-8"), re.MULTILINE)
    assert len(recipes) == 4
    assert all(recipe.startswith('"$(PYTHON)" ') and not re.search(r"[;&|\\]|\$\$", recipe) for recipe in recipes)
