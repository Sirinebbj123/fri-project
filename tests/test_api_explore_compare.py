"""`GET /search` (vue Explorer) et `POST /compare` (vue Comparer), sur la démonstration."""

import pytest

pytest.importorskip("pymupdf")
pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("langgraph")

from fastapi.testclient import TestClient  # noqa: E402

from fri import config  # noqa: E402
from fri.api import catalog, demo, main, pdf_pages  # noqa: E402
from fri.mcp_server import tools  # noqa: E402


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "settings", config.settings)
    catalog.clear_cache()
    pdf_pages.clear_cache()
    demo.install(tmp_path)
    yield TestClient(main.app)
    tools.set_retriever(None)
    main.set_graph(None)
    main.set_metric_extractor(None)
    catalog.clear_cache()
    pdf_pages.clear_cache()


# --- /search ---------------------------------------------------------------------------------


def test_search_returns_passages_with_their_page(client):
    reply = client.get("/search", params={"query": "net sales", "company": "3M", "k": 5})
    assert reply.status_code == 200, reply.text
    passages = reply.json()
    assert 1 <= len(passages) <= 5
    for p in passages:
        assert p["company"] == "3M"
        assert p["page"] >= 1 and p["doc_name"].startswith("3M_") and p["text"]


def test_search_applies_the_year_and_document_type_filters(client):
    reply = client.get("/search", params={"query": "revenue", "company": "AMD", "doc_type": "10Q"})
    assert reply.status_code == 200, reply.text
    assert reply.json() and {p["doc_type"] for p in reply.json()} == {"10-Q"}
    reply = client.get("/search", params={"query": "revenue", "year": 2018})
    assert {p["year"] for p in reply.json()} == {2018}


def test_search_rejects_an_empty_query_or_an_unknown_type(client):
    assert client.get("/search", params={"query": "   "}).status_code == 422
    assert client.get("/search", params={"query": "x", "doc_type": "zzz"}).status_code == 422
    assert client.get("/search", params={"query": "x", "k": 0}).status_code == 422


def test_search_without_index_says_how_to_build_it(client, tmp_path, monkeypatch):
    tools.set_retriever(None)
    monkeypatch.setattr(config, "settings", config.Settings(index_dir=tmp_path / "none"))
    reply = client.get("/search", params={"query": "revenue"})
    assert reply.status_code == 503
    assert "indexer" in reply.json()["detail"]


# --- /compare --------------------------------------------------------------------------------


def test_compare_gives_both_values_the_delta_and_the_pages(client):
    payload = {"company": "3M", "metric": "total revenue", "year_a": 2017, "year_b": 2018}
    reply = client.post("/compare", json=payload)
    assert reply.status_code == 200, reply.text
    data = reply.json()
    assert data["year_a"]["value"] == 31657 and data["year_b"]["value"] == 32765
    assert data["delta"] == 1108
    assert data["pct_change"] == pytest.approx(3.5, abs=0.05)
    assert data["year_b"]["citation"]["doc_name"].startswith("3M_")


def test_compare_refuses_the_same_year_twice(client):
    payload = {"company": "3M", "metric": "total revenue", "year_a": 2018, "year_b": 2018}
    assert client.post("/compare", json=payload).status_code == 422


def test_compare_says_when_the_value_is_not_found(client):
    payload = {"company": "3M", "metric": "total revenue", "year_a": 1995, "year_b": 1996}
    reply = client.post("/compare", json=payload)
    assert reply.status_code == 404
    assert "1995" in reply.json()["detail"]


def test_compare_without_language_model_is_a_clear_503(client, monkeypatch):
    main.set_metric_extractor(None)

    def no_llm():
        raise main._unavailable("Modèle de langage non configuré")

    monkeypatch.setattr(main, "_load_llm", no_llm)
    payload = {"company": "3M", "metric": "total revenue", "year_a": 2017, "year_b": 2018}
    reply = client.post("/compare", json=payload)
    assert reply.status_code == 503
    assert "Modèle de langage" in reply.json()["detail"]
