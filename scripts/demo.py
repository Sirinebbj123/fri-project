#!/usr/bin/env python3
"""Démonstration complète et hors ligne : l'API FastAPI et l'interface Streamlit.

    python scripts/demo.py                 # API sur :8000, interface sur :8501, ouvre le navigateur
    python scripts/demo.py --no-browser    # sans ouvrir le navigateur
    python scripts/demo.py --check         # vérifie que tout démarre et répond, puis s'arrête
    python scripts/demo.py --api-port 8010 --web-port 8600 --delay 0

Aucune clé API, aucun index, aucun réseau. C'est la vraie API (`fri.api.demo`) et la vraie
interface (`web/app.py`) : seuls le modèle de langage (simulé) et les rapports (PDF générés
pour 3M, AMD et Apple, dont un rapport trimestriel) sont fictifs. L'interface le dit dans sa
barre latérale (« Mode démo »).
Ctrl+C arrête tout.

Le script n'utilise que la bibliothèque standard : il lance l'API et l'interface avec le même
Python que lui, qui doit donc avoir les dépendances (Python 3.11 ou plus récent).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import os
import queue
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOST = "127.0.0.1"
DEFAULT_API_PORT = 8000
DEFAULT_WEB_PORT = 8501
STARTUP_TIMEOUT = 90.0  # secondes ; le premier démarrage de Streamlit peut être lent

# module Python -> paquet pip, pour les dépendances de la démo (pas besoin de chromadb ni des
# modèles d'embeddings : aucun index n'est construit)
REQUIRED = (
    ("fastapi", "fastapi"),
    ("uvicorn", "uvicorn"),
    ("streamlit", "streamlit"),
    ("pymupdf", "pymupdf"),
    ("langgraph", "langgraph"),
    ("langchain_core", "langchain-core"),
    ("pydantic", "pydantic"),
    ("dotenv", "python-dotenv"),
    ("requests", "requests"),
)
INSTALL_HINT = "pip install " + " ".join(package for _, package in REQUIRED)


# --------------------------------------------------------------------------- #
# Vérifications avant de lancer
# --------------------------------------------------------------------------- #


def python_problem(version: tuple[int, ...] | None = None) -> str | None:
    """Le message à afficher si ce Python est trop ancien (`version` : pour les tests)."""
    version = version or tuple(sys.version_info[:3])
    if version < (3, 11):
        found = ".".join(map(str, version))
        return (
            f"Python 3.11 ou plus récent est nécessaire (ici : {found}). Crée un environnement "
            "avec une version récente, par exemple : py -3.11 -m venv .venv"
        )
    return None


def missing_packages() -> list[str]:
    """Les paquets pip qui manquent à cet interpréteur pour lancer la démo."""
    return [package for module, package in REQUIRED if importlib.util.find_spec(module) is None]


def port_is_free(port: int) -> bool:
    """Libre = on peut s'y lier et personne n'y répond (les deux tests, pour Windows).

    Le test de liaison passe en premier : il est immédiat, y compris pour un port que Windows
    réserve (Hyper-V, Docker), alors que sonder un port libre coûte une fraction de seconde.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        try:
            probe.bind((HOST, port))
        except OSError:
            return False
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.3)
        return probe.connect_ex((HOST, port)) != 0  # 0 : un serveur répond déjà (écoute large)


def find_free_port(preferred: int, avoid: Iterable[int] = (), tries: int = 200) -> int:
    """Le premier port libre à partir de `preferred` (sans prendre ceux de `avoid`)."""
    skip = set(avoid)
    for port in range(preferred, preferred + tries):
        if port not in skip and port_is_free(port):
            return port
    raise RuntimeError(f"Aucun port libre entre {preferred} et {preferred + tries - 1}.")


# --------------------------------------------------------------------------- #
# Les deux processus
# --------------------------------------------------------------------------- #


def api_command(port: int) -> list[str]:
    return [
        sys.executable,
        "-m",
        "uvicorn",
        "fri.api.demo:create_app",
        "--factory",
        "--host",
        HOST,
        "--port",
        str(port),
        "--log-level",
        "warning",
    ]


def web_command(port: int) -> list[str]:
    return [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(ROOT / "web" / "app.py"),
        "--server.address",
        HOST,
        "--server.port",
        str(port),
        "--server.headless",
        "true",
        "--browser.gatherUsageStats",
        "false",
    ]


def child_env(api_port: int, workdir: Path, delay: float) -> dict[str, str]:
    """L'environnement des deux processus : `fri` trouvé sans `pip install -e .`, API visée,
    mode démo annoncé à l'interface."""
    env = dict(os.environ)
    src = str(ROOT / "src")
    env["PYTHONPATH"] = src + os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else src
    env.update(
        PYTHONIOENCODING="utf-8",
        PYTHONUNBUFFERED="1",
        API_URL=f"http://{HOST}:{api_port}",
        FRI_DEMO="1",
        FRI_DEMO_DIR=str(workdir / "data"),
        FRI_DEMO_DELAY=str(delay),
    )
    return env


@dataclass
class Server:
    name: str
    url: str
    probe: str  # l'adresse qui répond quand le serveur est prêt
    process: subprocess.Popen
    log_path: Path

    def tail(self, lines: int = 25) -> str:
        try:
            text = self.log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
        return "\n".join(text.strip().splitlines()[-lines:])


def start(name: str, url: str, probe: str, command: list[str], env: dict, workdir: Path) -> Server:
    log_path = workdir / f"{name}.log"
    options: dict = (
        {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
        if os.name == "nt"
        else {
            "start_new_session": True  # Ctrl+C dans ce terminal n'arrive pas aux serveurs
        }
    )
    with log_path.open("wb") as log:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=env,
            stdin=subprocess.DEVNULL,  # le clavier reste à ce script
            stdout=log,
            stderr=subprocess.STDOUT,
            **options,
        )
    return Server(name, url, probe, process, log_path)


def stop(server: Server) -> None:
    process = server.process
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def fetch(url: str, data: dict | None = None, timeout: float = 10.0) -> tuple[int, bytes, str]:
    """GET (ou POST JSON si `data`) -> (code HTTP, corps, type de contenu)."""
    body = json.dumps(data).encode() if data is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    request = urllib.request.Request(url, data=body, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read(), response.headers.get("Content-Type", "")
    except urllib.error.HTTPError as error:
        return error.code, error.read(), error.headers.get("Content-Type", "")


def wait_until_ready(server: Server, timeout: float = STARTUP_TIMEOUT) -> None:
    """Attend que le serveur réponde ; s'il s'arrête avant, l'erreur montre son journal."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if server.process.poll() is not None:
            raise RuntimeError(f"{server.name} s'est arrêté au démarrage :\n{server.tail()}")
        try:
            if fetch(server.probe, timeout=1.0)[0] == 200:
                return
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(0.3)
    raise RuntimeError(f"{server.name} ne répond pas après {timeout:.0f} s :\n{server.tail()}")


def read_commands(commands: queue.Queue[str]) -> None:
    """Met dans `commands` les lignes tapées dans le terminal (dans un fil : la lecture bloque)."""
    try:
        for line in sys.stdin:
            commands.put(line.strip().lower())
    except (OSError, ValueError):
        pass  # pas de terminal : la démonstration tourne sans commandes


# --------------------------------------------------------------------------- #
# --check : un petit parcours de bout en bout
# --------------------------------------------------------------------------- #


def run_checks(api: str, web: str) -> list[tuple[str, bool, str]]:
    """Les vérifications de `--check` : (nom, réussie ?, détail)."""
    results: list[tuple[str, bool, str]] = []

    def check(name: str, run) -> None:
        try:
            detail = run()
            results.append((name, True, detail or ""))
        except Exception as error:  # on veut tout rapporter, pas planter au premier échec
            results.append((name, False, f"{type(error).__name__}: {error}"))

    def ask(question: str, company: str, year: int | None, doc_type: str | None = None) -> dict:
        payload = {"question": question, "company": company, "year": year, "doc_type": doc_type}
        code, body, _ = fetch(f"{api}/ask", payload, timeout=60)
        assert code == 200, f"HTTP {code}"
        return json.loads(body)

    def health() -> str:
        data = json.loads(fetch(f"{api}/health")[1])
        assert data["index_loaded"], "index non chargé"
        return f"{data['documents']} documents, {data['chunks']} passages"

    def simple() -> str:
        data = ask("Quel est le chiffre d'affaires (total revenue) de 3M en 2018 ?", "3M", 2018)
        assert data["route"] == "simple" and data["citations"], data
        return f"page {data['citations'][0]['page']}"

    def calcul() -> str:
        data = ask(
            "Quelle est la marge opérationnelle (operating margin) de 3M en 2018 ?", "3M", 2018
        )
        assert data["route"] == "calcul" and "22,0" in data["answer"], data["answer"]
        return "22,0 %"

    def comparison() -> str:
        question = "Comment le chiffre d'affaires de 3M a-t-il évolué entre FY2017 et FY2018 ?"
        data = ask(question, "3M", None)
        assert data["route"] == "comparaison" and data["comparison"], data
        return f"FY2017 -> FY2018 : écart {data['comparison']['delta']:+.0f} M$"

    def next_report() -> str:
        question = "Comment le chiffre d'affaires de 3M a-t-il évolué entre 2016 et 2017 ?"
        first = (ask(question, "3M", None)["comparison"] or {}).get("year_a") or {}
        cite = first.get("citation") or {}
        assert (first.get("value"), cite.get("year")) == (30109, 2017), first
        return f"2016 lu dans le rapport {cite['year']}, page {cite['page']}"

    def per_share() -> str:
        question = (
            "Comment le bénéfice par action (diluted EPS) de 3M a-t-il évolué entre 2017 et 2018 ?"
        )
        second = (ask(question, "3M", None)["comparison"] or {}).get("year_b") or {}
        assert (second.get("value"), second.get("unit")) == (8.89, "USD per share"), second
        return "8,89 $ par action"

    def doc_type() -> str:
        question = "Quel est le chiffre d'affaires (total revenue) d'AMD en 2022 ?"
        annual = ask(question, "AMD", 2022, "10-K")["citations"]
        quarterly = ask(question, "AMD", 2022, "10-Q")["citations"]
        names = [cite["doc_name"] for cite in (*annual, *quarterly)]
        assert names == ["AMD_2022_10K", "AMD_2022Q2_10Q"], names
        return "10-K et 10-Q séparés"

    def page() -> str:
        url = f"{api}/page?doc_name=3M_2018_10K&page=42&highlight=32,765"
        code, body, kind = fetch(url)
        assert code == 200 and kind == "image/png" and body[:4] == b"\x89PNG", (code, kind)
        return f"PNG de {len(body) // 1024} Ko"

    def interface() -> str:
        code, body, _ = fetch(f"{web}/_stcore/health")
        assert code == 200 and body.strip() == b"ok", (code, body)
        # Le vrai parcours de l'interface, sans navigateur : un clic sur chaque exemple.
        logging.disable(logging.WARNING)  # Streamlit se plaint de tourner hors de son serveur
        sys.path.insert(0, str(ROOT / "web"))
        os.environ["API_URL"] = api
        from streamlit.testing.v1 import AppTest

        for route in ("simple", "calcul", "comparaison"):
            app = AppTest.from_file(str(ROOT / "web" / "app.py"), default_timeout=60).run()
            assert not app.exception, [e.value for e in app.exception]
            app.button(key=f"example_{route}").click().run()
            assert not app.exception, [e.value for e in app.exception]
            answer = app.session_state["messages"][-1].answer
            assert answer is not None and answer.route == route, (route, answer)
        return "les 3 exemples répondent"

    check("API : /health", health)
    check("API : question simple", simple)
    check("API : calcul (marge)", calcul)
    check("API : comparaison", comparison)
    check("API : année lue dans le rapport suivant", next_report)
    check("API : unité (par action)", per_share)
    check("API : filtre type de document", doc_type)
    check("API : page du PDF surlignée", page)
    check("Interface Streamlit", interface)
    return results


# --------------------------------------------------------------------------- #
# Programme principal
# --------------------------------------------------------------------------- #


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Démonstration hors ligne : API FastAPI + interface Streamlit.",
        epilog="Ctrl+C arrête tout.",
    )
    parser.add_argument("--api-port", type=int, default=DEFAULT_API_PORT, help="port de l'API")
    parser.add_argument(
        "--web-port", type=int, default=DEFAULT_WEB_PORT, help="port de l'interface"
    )
    parser.add_argument("--no-browser", action="store_true", help="n'ouvre pas le navigateur")
    parser.add_argument(
        "--check",
        action="store_true",
        help="vérifie que tout démarre et répond, puis s'arrête (code 0 si tout va bien)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=None,
        help="secondes de « réflexion » du faux modèle (défaut : 0,5 ; 0 avec --check)",
    )
    return parser.parse_args(argv)


def say(text: str = "") -> None:
    print(text, flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")  # une console qui n'aime pas l'UTF-8 ne plante pas
    args = parse_args(argv)

    if problem := python_problem():
        say(problem)
        return 1
    if missing := missing_packages():
        say(f"Il manque : {', '.join(missing)}.")
        say(f"Installe-les avec :  {INSTALL_HINT}")
        say("(ou tout le projet : pip install -r requirements.txt)")
        return 1

    delay = args.delay if args.delay is not None else (0.0 if args.check else 0.5)
    api_port = find_free_port(args.api_port)
    web_port = find_free_port(args.web_port, avoid={api_port})
    api_url, web_url = f"http://{HOST}:{api_port}", f"http://{HOST}:{web_port}"
    workdir = Path(tempfile.mkdtemp(prefix="fri-demo-"))
    env = child_env(api_port, workdir, delay)
    servers: list[Server] = []
    try:

        def launch_api() -> Server:
            command = api_command(api_port)
            return start("api", api_url, f"{api_url}/health", command, env, workdir)

        say("Démarrage de l'API (génération des rapports PDF de démonstration)...")
        api = launch_api()
        servers.append(api)
        say("Démarrage de l'interface Streamlit...")
        web = start(
            "web", web_url, f"{web_url}/_stcore/health", web_command(web_port), env, workdir
        )
        servers.append(web)
        for server in servers:
            wait_until_ready(server)

        if args.check:
            results = run_checks(api_url, web_url)
            for name, ok, detail in results:
                say(
                    f"  {'OK    ' if ok else 'ÉCHEC '} {name}" + (f"  ({detail})" if detail else "")
                )
            failed = [name for name, ok, _ in results if not ok]
            say("Tout fonctionne." if not failed else f"{len(failed)} vérification(s) en échec.")
            return 1 if failed else 0

        say()
        say("Démonstration prête (mode démo : modèle simulé, rapports PDF générés).")
        say()
        say(f"  Interface   {web_url}")
        say(f"  API         {api_url}      documentation : {api_url}/docs")
        say()
        say("Ctrl+C pour tout arrêter.")
        say("Pour montrer l'interface quand l'API tombe : tape « a » puis Entrée (arrête l'API),")
        say("puis « a » et Entrée de nouveau (la relance).")
        if not args.no_browser:
            webbrowser.open(web_url)

        commands: queue.Queue[str] = queue.Queue()
        threading.Thread(target=read_commands, args=(commands,), daemon=True).start()
        api_down_told = False
        while True:
            time.sleep(0.3)
            if web.process.poll() is not None:
                say(f"\nl'interface s'est arrêtée :\n{web.tail()}")
                return 1
            if api.process.poll() is not None and not api_down_told:
                api_down_told = True
                say("\nL'API s'est arrêtée : l'interface affiche son message d'erreur.")
                say("Tape « a » puis Entrée pour la relancer.")
            while not commands.empty():
                if commands.get() != "a":
                    continue
                if api.process.poll() is None:
                    stop(api)
                    api_down_told = True
                    say("API arrêtée. Tape « a » puis Entrée pour la relancer.")
                    continue
                say("Relance de l'API...")
                api = launch_api()
                servers[0] = api
                try:
                    wait_until_ready(api)
                except RuntimeError as error:
                    say(f"\n{error}")
                else:
                    api_down_told = False
                    say("API relancée.")
    except KeyboardInterrupt:
        say("\nArrêt de la démonstration...")
        return 0
    except RuntimeError as error:
        say(f"\n{error}")
        return 1
    finally:
        for server in reversed(servers):
            stop(server)
        shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
