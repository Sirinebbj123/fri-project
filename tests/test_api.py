"""Tests de l'API FastAPI, avec un faux LLM et le retriever de démo (ni index ni clé API)."""

import json
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")  # requis par le TestClient de Starlette
pytest.importorskip("langgraph")

from fastapi.testclient import TestClient  # noqa: E402
from langchain_core.language_models.fake_chat_models import FakeListChatModel  # noqa: E402

from fri import __version__, config  # noqa: E402
from fri.agent.graph import build_graph  # noqa: E402
from fri.agent.prompts import NO_RESULT_ANSWER  # noqa: E402
from fri.api import main  # noqa: E402
from fri.ingestion.indexer import INDEX_VERSION, MANIFEST  # noqa: E402
from fri.mcp_server import tools  # noqa: E402
from fri.mcp_server.demo import demo_retriever  # noqa: E402
from fri.schemas import Answer  # noqa: E402

QUESTION_3M = "Quel est le chiffre d'affaires de 3M en 2018 ?"


@pytest.fixture(autouse=True)
def demo_index():
    tools.set_retriever(demo_retriever())
    main.set_graph(None)
    yield
    tools.set_retriever(None)
    main.set_graph(None)


@pytest.fixture
def client():
    return TestClient(main.app)


class RecordingGraph:
    """Faux graphe : garde l'état reçu de l'API et répond sans LLM."""

    def __init__(self):
        self.states = []

    def invoke(self, state):
        self.states.append(state)
        return {"answer": Answer(question=state["question"], answer="ok")}


def use_llm(*replies: str) -> FakeListChatModel:
    """Installe l'agent de l'API avec un faux LLM (le vrai graphe, retriever de démo)."""
    llm = FakeListChatModel(responses=list(replies))
    main.set_graph(build_graph(llm=llm))
    return llm


def write_manifest(index_dir, **fields):
    manifest = {"version": INDEX_VERSION, "n_documents": 3, "n_chunks": 120, **fields}
    index_dir.mkdir(parents=True, exist_ok=True)
    (index_dir / MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")


def use_index_dir(monkeypatch, path):
    monkeypatch.setattr(config, "settings", config.Settings(index_dir=path))


# --- /health ----------------------------------------------------------------------------------


def test_health_reports_a_missing_index(client, tmp_path, monkeypatch):
    use_index_dir(monkeypatch, tmp_path / "absent")
    resp = client.get("/health")
    assert resp.status_code == 200  # l'API est vivante même sans index
    body = resp.json()
    assert (body["status"], body["index_loaded"]) == ("degraded", False)
    assert body["documents"] is None and body["chunks"] is None
    assert "python -m fri.ingestion.indexer" in body["detail"]
    assert str(tmp_path) not in body["detail"]  # pas de chemin local dans la réponse


def test_health_reports_the_index_counts(client, tmp_path, monkeypatch):
    write_manifest(tmp_path)
    use_index_dir(monkeypatch, tmp_path)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {
        "status": "ok",
        "version": __version__,
        "index_loaded": True,
        "documents": 3,
        "chunks": 120,
        "detail": None,
    }


def test_health_reports_an_incompatible_index(client, tmp_path, monkeypatch):
    write_manifest(tmp_path, version=INDEX_VERSION + 1)
    use_index_dir(monkeypatch, tmp_path)
    body = client.get("/health").json()
    assert (body["status"], body["index_loaded"]) == ("degraded", False)
    assert "autre version" in body["detail"]


# --- /ask : réponses --------------------------------------------------------------------------


def test_ask_returns_a_cited_answer(client):
    use_llm("Le chiffre d'affaires de 3M en 2018 est de 32 765 M$ [3M, 2018, p. 42].")
    resp = client.post("/ask", json={"question": QUESTION_3M, "company": "3M", "year": 2018})
    assert resp.status_code == 200
    body = resp.json()
    assert body["route"] == "simple"
    assert body["citations"] == [
        {"company": "3M", "year": 2018, "page": 42, "doc_name": "3M_2018_10K"}
    ]
    assert body["comparison"] is None  # seule la route « comparaison » en renvoie une
    assert Answer.model_validate(body).question == QUESTION_3M


def test_ask_returns_the_values_of_a_comparison(client):
    """L'interface affiche les deux valeurs et l'écart sans relire le texte de la réponse."""
    use_llm(
        '{"company": "3M", "metric": "total revenue"}',
        '{"value": 31657, "unit": "USD millions", "passage": 1}',
        '{"value": 32765, "unit": "USD millions", "passage": 1}',
    )
    resp = client.post("/ask", json={"question": "Compare 3M total revenue between 2017 and 2018"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["route"] == "comparaison"
    comparison = body["comparison"]
    assert (comparison["company"], comparison["metric"]) == ("3M", "total revenue")
    first, second = comparison["year_a"], comparison["year_b"]
    assert (first["year"], first["value"], first["unit"]) == (2017, 31657.0, "USD millions")
    assert (second["year"], second["value"]) == (2018, 32765.0)
    assert (first["citation"]["page"], second["citation"]["page"]) == (40, 42)
    assert comparison["delta"] == 1108.0
    assert comparison["pct_change"] == pytest.approx(3.5, abs=0.05)


def test_ask_filters_reach_the_retriever(client):
    seen = []

    class SpyLLM(FakeListChatModel):
        def invoke(self, messages, *args, **kwargs):
            seen.append(messages)
            return super().invoke(messages, *args, **kwargs)

    main.set_graph(build_graph(llm=SpyLLM(responses=["[AMD, 2022, p. 51]"])))
    payload = {"question": "What was the net revenue?", "company": "AMD", "year": 2022}
    assert client.post("/ask", json=payload).status_code == 200
    prompt = seen[0][-1].content
    assert "[AMD, 2022, p. 51]" in prompt
    assert "3M" not in prompt  # aucun passage d'une autre société


def test_ask_without_passage_does_not_call_the_llm(client):
    use_llm()  # aucune réponse prévue : planterait si le LLM était appelé
    resp = client.post("/ask", json={"question": "total revenue", "company": "Apple"})
    assert resp.status_code == 200
    assert resp.json()["answer"] == NO_RESULT_ANSWER
    assert resp.json()["citations"] == []


def test_ask_gives_the_agent_clean_input(client):
    graph = RecordingGraph()
    main.set_graph(graph)
    client.post("/ask", json={"question": "  total revenue 3M  ", "company": "   "})
    client.post("/ask", json={"question": "revenue", "company": " 3M ", "year": 2018})
    assert graph.states == [
        {"question": "total revenue 3M", "company": None, "year": None, "route": None},
        {"question": "revenue", "company": "3M", "year": 2018, "route": None},
    ]


@pytest.mark.parametrize(
    "payload",
    [
        {"question": "x" * 2000},
        {"question": "revenue", "year": 1990},
        {"question": "revenue", "year": 2100},
        {"question": "revenue", "company": "x" * 100},
    ],
)
def test_ask_accepts_values_at_the_limits(client, payload):
    main.set_graph(RecordingGraph())
    assert client.post("/ask", json=payload).status_code == 200


# --- /ask : entrées invalides (422) -----------------------------------------------------------


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"company": "3M"},
        {"question": ""},
        {"question": "   "},
        {"question": "x" * 2001},
        {"question": "revenue", "year": 1989},
        {"question": "revenue", "year": 2101},
        {"question": "revenue", "year": "dernière année"},
        {"question": "revenue", "company": "x" * 101},
    ],
)
def test_ask_rejects_invalid_input(client, monkeypatch, payload):
    built = []
    monkeypatch.setattr(main, "get_graph", lambda: built.append(1))
    resp = client.post("/ask", json=payload)
    assert resp.status_code == 422
    assert built == []  # la validation passe avant le chargement de l'index et du LLM


# --- /ask : index ou LLM indisponible (503) ---------------------------------------------------


def test_ask_without_index_explains_how_to_build_it(client, tmp_path, monkeypatch):
    tools.set_retriever(None)
    use_index_dir(monkeypatch, tmp_path / "absent")
    resp = client.post("/ask", json={"question": "total revenue 3M"})
    assert resp.status_code == 503
    assert resp.headers["content-type"].startswith("application/json")
    detail = resp.json()["detail"]
    assert "python -m fri.ingestion.indexer" in detail
    assert str(tmp_path) not in detail


def test_ask_with_an_incompatible_index_returns_503(client, tmp_path, monkeypatch):
    write_manifest(tmp_path, version=INDEX_VERSION + 1)
    tools.set_retriever(None)
    use_index_dir(monkeypatch, tmp_path)
    resp = client.post("/ask", json={"question": "total revenue 3M"})
    assert resp.status_code == 503
    assert "autre version" in resp.json()["detail"]


def test_ask_without_the_llm_package_returns_503(client, monkeypatch):
    def missing(*args, **kwargs):
        raise ImportError("Installe le paquet du fournisseur : pip install langchain-openai")

    monkeypatch.setattr("fri.agent.llm.get_chat_model", missing)
    resp = client.post("/ask", json={"question": "total revenue 3M"})
    assert resp.status_code == 503
    assert "pip install langchain-openai" in resp.json()["detail"]


def test_ask_without_an_api_key_returns_503(client, monkeypatch):
    def no_key(*args, **kwargs):
        # Comme les SDK, le message finit déjà par un point.
        raise RuntimeError("Missing credentials: set OPENAI_API_KEY.")

    monkeypatch.setattr("fri.agent.llm.get_chat_model", no_key)
    resp = client.post("/ask", json={"question": "total revenue 3M"})
    assert resp.status_code == 503
    detail = resp.json()["detail"]
    assert "OPENAI_API_KEY" in detail and ".env" in detail
    assert ".." not in detail  # pas de double point entre la cause et la consigne


def test_a_503_is_not_cached(client, monkeypatch):
    calls = []

    def flaky(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise ImportError("paquet manquant")
        return FakeListChatModel(responses=["32 765 M$ [3M, 2018, p. 42]"])

    monkeypatch.setattr("fri.agent.llm.get_chat_model", flaky)
    payload = {"question": "total revenue", "company": "3M", "year": 2018}
    assert client.post("/ask", json=payload).status_code == 503
    resp = client.post("/ask", json=payload)  # l'API repart seule, sans redémarrage
    assert resp.status_code == 200
    assert [c["page"] for c in resp.json()["citations"]] == [42]


# --- Graphe construit une seule fois ----------------------------------------------------------


def test_the_agent_is_built_once(client, monkeypatch):
    built, models = [], []
    real_build = main.build_graph

    def counting_build(*args, **kwargs):
        built.append(1)
        return real_build(*args, **kwargs)

    def make_model(*args, **kwargs):
        models.append(1)
        return FakeListChatModel(responses=["ok"])

    monkeypatch.setattr(main, "build_graph", counting_build)
    monkeypatch.setattr("fri.agent.llm.get_chat_model", make_model)
    for _ in range(3):
        resp = client.post("/ask", json={"question": "total revenue", "company": "3M"})
        assert resp.status_code == 200
    assert (len(built), len(models)) == (1, 1)


def test_concurrent_first_requests_build_the_agent_once(monkeypatch):
    built = []

    def slow_build(*args, **kwargs):
        built.append(1)
        time.sleep(0.05)  # laisse aux autres threads le temps d'arriver
        return object()

    monkeypatch.setattr(main, "build_graph", slow_build)
    monkeypatch.setattr("fri.agent.llm.get_chat_model", lambda *args, **kwargs: object())
    with ThreadPoolExecutor(max_workers=8) as pool:
        graphs = list(pool.map(lambda _: main.get_graph(), range(8)))
    assert len(built) == 1
    assert all(graph is graphs[0] for graph in graphs)


# --- Erreur inattendue (500) ------------------------------------------------------------------


def test_an_unexpected_error_returns_a_json_500(client):
    class BrokenLLM(FakeListChatModel):
        def invoke(self, messages, *args, **kwargs):
            raise RuntimeError("secret interne")

    main.set_graph(build_graph(llm=BrokenLLM(responses=["x"])))
    resp = client.post("/ask", json={"question": "total revenue", "company": "3M"})
    assert resp.status_code == 500
    assert resp.headers["content-type"].startswith("application/json")
    assert "secret interne" not in resp.text  # la cause reste dans les logs
    assert "logs" in resp.json()["detail"]
