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
from fri.api import doc_type_filter, main  # noqa: E402
from fri.ingestion.indexer import INDEX_VERSION, MANIFEST  # noqa: E402
from fri.mcp_server import tools  # noqa: E402
from fri.mcp_server.demo import demo_retriever  # noqa: E402
from fri.schemas import Answer, Chunk, ChunkMetadata, DocType, SearchResult  # noqa: E402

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


# --- /ask : filtre « type de document » --------------------------------------------------------


def _result(doc_name: str, doc_type: DocType, text: str) -> SearchResult:
    meta = ChunkMetadata(company="AMD", year=2022, doc_type=doc_type, doc_name=doc_name, page=4)
    return SearchResult(chunk=Chunk(id=doc_name, text=text, metadata=meta), score=1.0)


ANNUAL = _result("AMD_2022_10K", DocType.TEN_K, "Net revenue for 2022 was $23,601 million.")
QUARTERLY = _result("AMD_2022Q2_10Q", DocType.TEN_Q, "Net revenue for Q2 was $6,550 million.")


class NativeRetriever:
    """Comme `HybridRetriever` : `search` accepte `doc_type` et filtre lui-même."""

    def __init__(self):
        self.doc_types = []

    def search(self, query, company=None, year=None, k=8, doc_type=None):
        self.doc_types.append(doc_type)
        found = [ANNUAL, QUARTERLY]
        return [r for r in found if doc_type is None or r.chunk.metadata.doc_type == doc_type]


class PlainRetriever:
    """Comme le retriever de la démonstration : `search` ne connaît pas `doc_type`."""

    def __init__(self):
        self.ks = []

    def search(self, query, company=None, year=None, k=8):
        self.ks.append(k)
        return [ANNUAL, QUARTERLY]


def passages_given_to_the_llm(client, payload):
    seen = []

    class SpyLLM(FakeListChatModel):
        def invoke(self, messages, *args, **kwargs):
            seen.append(messages[-1].content)
            return super().invoke(messages, *args, **kwargs)

    main.set_graph(build_graph(llm=SpyLLM(responses=["ok"])))
    resp = client.post("/ask", json={"question": "What was the net revenue?", **payload})
    assert resp.status_code == 200, resp.text
    return seen[0]


def test_the_document_type_reaches_a_retriever_that_can_filter(client):
    retriever = NativeRetriever()
    tools.set_retriever(retriever)
    prompt = passages_given_to_the_llm(client, {"company": "AMD", "doc_type": "10-Q"})
    assert retriever.doc_types == [DocType.TEN_Q]
    assert "$6,550" in prompt and "$23,601" not in prompt


def test_the_document_type_is_applied_for_a_retriever_that_cannot_filter(client):
    retriever = PlainRetriever()
    tools.set_retriever(retriever)
    prompt = passages_given_to_the_llm(client, {"company": "AMD", "doc_type": "10-K"})
    assert "$23,601" in prompt and "$6,550" not in prompt
    assert retriever.ks[0] > config.settings.top_k  # plus de passages demandés, puis triés


def test_the_document_type_of_a_question_does_not_leak_into_the_next_one(client):
    retriever = NativeRetriever()
    tools.set_retriever(retriever)
    passages_given_to_the_llm(client, {"doc_type": "10-Q"})
    prompt = passages_given_to_the_llm(client, {})
    assert retriever.doc_types == [DocType.TEN_Q, None]
    assert "$6,550" in prompt and "$23,601" in prompt


def test_without_a_document_type_the_retriever_is_left_alone(client):
    retriever = NativeRetriever()
    tools.set_retriever(retriever)
    passages_given_to_the_llm(client, {"company": "AMD"})
    assert tools.get_retriever() is retriever


def test_the_retriever_is_wrapped_only_once(client):
    retriever = NativeRetriever()
    tools.set_retriever(retriever)
    for _ in range(3):
        passages_given_to_the_llm(client, {"doc_type": "10-K"})
    wrapped = tools.get_retriever()
    assert isinstance(wrapped, doc_type_filter.DocTypeRetriever) and wrapped.inner is retriever


def test_concurrent_questions_keep_their_own_document_type(client):
    """Chaque requête a son fil et son contexte : un type ne déborde pas sur une autre question."""
    seen = []

    class SlowRetriever:
        def search(self, query, company=None, year=None, k=8, doc_type=None):
            time.sleep(0.02)
            seen.append((query, doc_type))
            return []

    tools.set_retriever(SlowRetriever())
    use_llm()
    kinds = ["10-K", "10-Q", None] * 4

    def ask_one(item):
        number, kind = item
        return client.post("/ask", json={"question": f"question {number}", "doc_type": kind})

    with ThreadPoolExecutor(max_workers=6) as pool:
        replies = list(pool.map(ask_one, enumerate(kinds)))
    assert all(reply.status_code == 200 for reply in replies)
    expected = {(f"question {i}", DocType(kind) if kind else None) for i, kind in enumerate(kinds)}
    assert set(seen) == expected


@pytest.mark.parametrize(
    "written, expected",
    [("10-K", "10-K"), ("10K", "10-K"), ("10-q", "10-Q"), ("", None), ("  ", None), (None, None)],
)
def test_the_document_type_is_read_in_its_usual_spellings(client, written, expected):
    retriever = NativeRetriever()
    tools.set_retriever(retriever)
    passages_given_to_the_llm(client, {"doc_type": written})
    assert retriever.doc_types == [DocType(expected) if expected else None]


def test_an_unknown_document_type_is_refused(client):
    resp = client.post("/ask", json={"question": "revenue", "doc_type": "20-F"})
    assert resp.status_code == 422
    assert resp.json()["detail"][0]["loc"][-1] == "doc_type"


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
