"""Tests du lanceur de démonstration (scripts/demo.py) : ports, dépendances, processus, --check.

Le dernier test lance vraiment la démonstration (API + Streamlit) en mode `--check` : c'est lui
qui garde la démonstration en état de marche quand l'agent, l'API ou l'interface changent.
"""

import http.server
import importlib.util
import json
import os
import socket
import subprocess
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "demo.py"


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("fri_demo_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # nécessaire aux dataclasses du script
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop(spec.name, None)


def listening_socket():
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen()
    return sock, sock.getsockname()[1]


@pytest.fixture
def local_server():
    """Un petit serveur HTTP : /ok -> 200, /echo (POST) renvoie le JSON reçu, le reste -> 404."""

    class Handler(http.server.BaseHTTPRequestHandler):
        def _send(self, code, body=b"", kind="text/plain"):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            self._send(200, b"ok") if self.path == "/ok" else self._send(404, b"absent")

        def do_POST(self):  # noqa: N802
            body = self.rfile.read(int(self.headers["Content-Length"]))
            self._send(200, body, "application/json")

        def log_message(self, *args):
            pass

    httpd = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture
def sleeper():
    """Un processus qui ne fait rien, comme un serveur qui tourne."""
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    yield process
    process.kill()
    process.wait()


# --- Ports ----------------------------------------------------------------------------------------


def test_a_port_someone_listens_on_is_not_free(script):
    sock, port = listening_socket()
    try:
        assert script.port_is_free(port) is False
    finally:
        sock.close()
    assert script.port_is_free(port) is True


def test_find_free_port_skips_busy_and_avoided_ports(script):
    """Les serveurs de l'utilisateur (API sur :8000, interface sur :8501) ne sont pas dérangés."""
    sock, busy = listening_socket()
    try:
        found = script.find_free_port(busy, avoid={busy + 1}, tries=500)
        assert found > busy + 1
        assert found not in (busy, busy + 1)
    finally:
        sock.close()


def test_find_free_port_gives_up_when_nothing_is_free(script, monkeypatch):
    monkeypatch.setattr(script, "port_is_free", lambda port: False)
    with pytest.raises(RuntimeError, match="Aucun port libre"):
        script.find_free_port(8000, tries=3)


# --- Vérifications avant de lancer ------------------------------------------------------------


def test_missing_packages_are_named_with_their_pip_name(script, monkeypatch):
    real = importlib.util.find_spec
    gone = {"dotenv", "langchain_core"}
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name: None if name in gone else real(name)
    )
    assert script.missing_packages() == ["langchain-core", "python-dotenv"]
    assert "pip install" in script.INSTALL_HINT and "streamlit" in script.INSTALL_HINT


def test_a_python_that_is_too_old_is_refused_with_advice(script):
    message = script.python_problem((3, 10, 0))
    assert "3.11" in message and "3.10.0" in message
    assert script.python_problem((3, 11, 0)) is None
    assert script.python_problem((3, 14, 0)) is None


def test_main_explains_what_is_missing_and_starts_nothing(script, monkeypatch, capsys):
    started = []
    monkeypatch.setattr(script, "missing_packages", lambda: ["streamlit", "pymupdf"])
    monkeypatch.setattr(script, "start", lambda *args, **kwargs: started.append(args))
    assert script.main(["--no-browser"]) == 1
    out = capsys.readouterr().out
    assert "Il manque : streamlit, pymupdf" in out and "pip install" in out
    assert started == []


def test_main_refuses_an_old_python_before_anything_else(script, monkeypatch, capsys):
    monkeypatch.setattr(script, "python_problem", lambda: "Python 3.11 ou plus récent")
    assert script.main([]) == 1
    assert "Python 3.11" in capsys.readouterr().out


def test_help_describes_the_options(script, capsys):
    with pytest.raises(SystemExit) as stop:
        script.main(["--help"])
    assert stop.value.code == 0
    out = capsys.readouterr().out
    assert all(option in out for option in ("--check", "--no-browser", "--api-port", "--delay"))


def test_default_ports_are_the_usual_ones(script):
    args = script.parse_args([])
    assert (args.api_port, args.web_port) == (8000, 8501)
    assert (args.no_browser, args.check, args.delay) == (False, False, None)


# --- Les deux processus -----------------------------------------------------------------------


def test_the_api_runs_the_demo_app_factory_on_the_chosen_port(script):
    command = script.api_command(8123)
    assert command[:3] == [sys.executable, "-m", "uvicorn"]
    assert "fri.api.demo:create_app" in command and "--factory" in command
    assert command[command.index("--port") + 1] == "8123"
    assert command[command.index("--host") + 1] == "127.0.0.1"  # jamais ouverte au réseau


def test_the_interface_runs_the_real_app_headless_on_the_chosen_port(script):
    command = script.web_command(8601)
    assert command[:5] == [sys.executable, "-m", "streamlit", "run", str(ROOT / "web" / "app.py")]
    assert command[command.index("--server.port") + 1] == "8601"
    assert command[command.index("--server.headless") + 1] == "true"
    assert command[command.index("--server.address") + 1] == "127.0.0.1"


def test_the_children_find_fri_without_installation_and_know_it_is_a_demo(
    script, monkeypatch, tmp_path
):
    monkeypatch.setenv("PYTHONPATH", "autre")
    env = script.child_env(8123, tmp_path, 0.5)
    assert env["PYTHONPATH"].split(os.pathsep) == [str(ROOT / "src"), "autre"]
    assert env["API_URL"] == "http://127.0.0.1:8123"
    assert env["FRI_DEMO"] == "1"
    assert (env["FRI_DEMO_DIR"], env["FRI_DEMO_DELAY"]) == (str(tmp_path / "data"), "0.5")
    monkeypatch.delenv("PYTHONPATH")
    assert script.child_env(8123, tmp_path, 0)["PYTHONPATH"] == str(ROOT / "src")


# --- Démarrage et arrêt ---------------------------------------------------------------------------


def test_fetch_reads_posts_and_reports_http_errors(script, local_server):
    assert script.fetch(f"{local_server}/ok") == (200, b"ok", "text/plain")
    code, body, _ = script.fetch(f"{local_server}/absent")
    assert (code, body) == (404, b"absent")
    code, body, kind = script.fetch(f"{local_server}/echo", {"question": "Q"})
    assert (code, kind) == (200, "application/json") and json.loads(body) == {"question": "Q"}


def test_wait_until_ready_returns_as_soon_as_the_probe_answers(
    script, local_server, sleeper, tmp_path
):
    server = script.Server("web", local_server, f"{local_server}/ok", sleeper, tmp_path / "web.log")
    script.wait_until_ready(server, timeout=20)


def test_wait_until_ready_gives_up_and_says_so(script, local_server, sleeper, tmp_path):
    log = tmp_path / "api.log"
    log.write_text("démarrage lent...\n", encoding="utf-8")
    server = script.Server("api", local_server, f"{local_server}/absent", sleeper, log)
    with pytest.raises(RuntimeError) as err:
        script.wait_until_ready(server, timeout=0.6)
    assert "api ne répond pas" in str(err.value) and "démarrage lent" in str(err.value)


def test_a_server_that_dies_at_startup_is_reported_with_the_end_of_its_log(script, tmp_path):
    log = tmp_path / "api.log"
    code = "print('ModuleNotFoundError: pymupdf'); raise SystemExit(3)"
    with log.open("wb") as handle:
        dead = subprocess.Popen(
            [sys.executable, "-c", code], stdout=handle, stderr=subprocess.STDOUT
        )
    server = script.Server("api", "http://127.0.0.1:1", "http://127.0.0.1:1/health", dead, log)
    with pytest.raises(RuntimeError) as err:
        script.wait_until_ready(server, timeout=30)
    assert "api s'est arrêté au démarrage" in str(err.value)
    assert "ModuleNotFoundError: pymupdf" in str(err.value)


def test_the_log_tail_keeps_only_the_last_lines(script, tmp_path, sleeper):
    log = tmp_path / "web.log"
    log.write_text("\n".join(f"ligne {n}" for n in range(100)), encoding="utf-8")
    server = script.Server("web", "", "", sleeper, log)
    assert server.tail(lines=3).splitlines() == ["ligne 97", "ligne 98", "ligne 99"]
    assert script.Server("web", "", "", sleeper, tmp_path / "absent.log").tail() == ""


def test_stop_ends_a_running_server_and_ignores_one_that_already_ended(script, sleeper, tmp_path):
    server = script.Server("api", "", "", sleeper, tmp_path / "api.log")
    script.stop(server)
    assert sleeper.poll() is not None
    script.stop(server)  # déjà arrêté : rien à faire, pas d'erreur


# --- Tout ensemble ----------------------------------------------------------------------


def test_the_check_mode_starts_the_whole_demo_and_every_check_passes(tmp_path):
    """La vraie démonstration : API (faux LLM, PDF générés), Streamlit, un clic par exemple.

    Lancé depuis un autre dossier que le dépôt : le script ne dépend que de son emplacement.
    """
    for module in ("streamlit", "uvicorn", "pymupdf", "langgraph", "fastapi"):
        pytest.importorskip(module)
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--check"],
        cwd=tmp_path,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "Tout fonctionne." in result.stdout
    names = (
        "/health",
        "question simple",
        "calcul",
        "comparaison",
        "rapport suivant",
        "par action",
        "type de document",
        "page du PDF",
        "Interface",
    )
    for name in names:
        assert any(
            line.strip().startswith("OK") and name in line for line in result.stdout.splitlines()
        ), output
