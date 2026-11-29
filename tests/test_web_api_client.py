"""Tests du client HTTP de l'interface web : réponses lues, chaque panne expliquée en français."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "web"))

import api_client  # noqa: E402
import requests  # noqa: E402
from api_client import ApiError  # noqa: E402

NO_JSON = object()

CITATION = {"company": "3M", "year": 2018, "page": 42, "doc_name": "3M_2018_10K"}
ANSWER = {
    "question": "Q ?",
    "answer": "32 765 [3M, 2018, p. 42]",
    "route": "simple",
    "citations": [CITATION],
    "comparison": None,
}


class FakeResponse:
    def __init__(self, status=200, data=NO_JSON, content=b"", content_type="application/json"):
        self.status_code = status
        self._data = data
        self.content = content
        self.headers = {"content-type": content_type}

    def json(self):
        if self._data is NO_JSON:
            raise ValueError("pas du JSON")
        return self._data


@pytest.fixture
def network(monkeypatch):
    """Remplace `requests.request` : `network.reply` (réponse ou exception), `network.calls`."""

    class Network:
        reply = FakeResponse(data={})
        calls: list = []

    state = Network()
    state.calls = []

    def fake_request(method, url, **kwargs):
        state.calls.append({"method": method, "url": url, **kwargs})
        if isinstance(state.reply, Exception):
            raise state.reply
        return state.reply

    monkeypatch.setattr(requests, "request", fake_request)
    monkeypatch.setenv("API_URL", "http://api.test:8000/")
    return state


# --- Réponses lues ----------------------------------------------------------------------------


def test_api_url_comes_from_the_environment(monkeypatch):
    monkeypatch.delenv("API_URL", raising=False)
    assert api_client.api_url() == "http://localhost:8000"
    monkeypatch.setenv("API_URL", "http://api:9000///")
    assert api_client.api_url() == "http://api:9000"


def test_ask_sends_the_question_and_filters(network):
    network.reply = FakeResponse(data=ANSWER)
    answer = api_client.ask("Q ?", company="3M", year=2018)
    [call] = network.calls
    assert (call["method"], call["url"]) == ("POST", "http://api.test:8000/ask")
    assert call["json"] == {"question": "Q ?", "company": "3M", "year": 2018, "doc_type": None}
    assert call["timeout"] == api_client.ASK_TIMEOUT
    assert answer.route == "simple" and answer.comparison is None
    assert answer.citations == (api_client.Citation("3M", 2018, 42, "3M_2018_10K"),)
    assert answer.citations[0].label == "[3M, 2018, p. 42]"


def test_ask_sends_the_document_type(network):
    network.reply = FakeResponse(data=ANSWER)
    api_client.ask("Q ?", company="AMD", doc_type="10-Q")
    assert network.calls[0]["json"]["doc_type"] == "10-Q"


def test_a_citation_returned_twice_is_kept_once(network):
    """Deux exercices lus sur la même page : l'agent cite deux fois la même page."""
    other = {**CITATION, "page": 58}
    network.reply = FakeResponse(data={**ANSWER, "citations": [CITATION, CITATION, other]})
    assert [c.page for c in api_client.ask("Q ?").citations] == [42, 58]


def test_ask_reads_the_comparison_values(network):
    value = {
        "company": "3M",
        "year": 2017,
        "metric": "revenue",
        "value": 31657.0,
        "unit": "USD millions",
    }
    network.reply = FakeResponse(
        data={
            **ANSWER,
            "route": "comparaison",
            "comparison": {
                "company": "3M",
                "metric": "revenue",
                "year_a": {**value, "citation": {**CITATION, "year": 2017, "page": 40}},
                "year_b": {**value, "year": 2018, "value": 32765.0, "citation": CITATION},
                "delta": 1108.0,
                "pct_change": None,
            },
        }
    )
    comparison = api_client.ask("Q ?").comparison
    assert (comparison.year_a.value, comparison.year_b.value) == (31657.0, 32765.0)
    assert (comparison.delta, comparison.pct_change) == (1108.0, None)
    assert comparison.year_a.citation.page == 40


def test_companies_and_health_are_read(network):
    doc = {"doc_name": "3M_2018_10K", "company": "3M", "year": 2018, "doc_type": "10-K"}
    network.reply = FakeResponse(data=[{"company": "3M", "documents": [doc]}])
    [company] = api_client.companies()
    assert company.company == "3M" and company.documents[0].doc_type == "10-K"
    assert company.documents[0].quarter is None  # une API plus ancienne ne l'envoie pas
    quarterly = {**doc, "doc_name": "3M_2022Q2_10Q", "doc_type": "10-Q", "quarter": 2}
    network.reply = FakeResponse(data=[{"company": "3M", "documents": [quarterly]}])
    assert api_client.companies()[0].documents[0].quarter == 2
    network.reply = FakeResponse(
        data={
            "status": "ok",
            "version": "0.0.1",
            "index_loaded": True,
            "documents": 3,
            "chunks": 120,
        }
    )
    health = api_client.health()
    assert (health.status, health.documents, health.chunks) == ("ok", 3, 120)


def test_page_image_sends_the_highlight_only_when_given(network):
    network.reply = FakeResponse(content=b"PNG", content_type="image/png")
    assert api_client.page_image("3M_2018_10K", 42, "32,765") == b"PNG"
    assert network.calls[-1]["params"] == {
        "doc_name": "3M_2018_10K",
        "page": 42,
        "highlight": ["32,765"],
    }
    for nothing in (None, "", [], ["", ""]):
        api_client.page_image("3M_2018_10K", 42, nothing)
        assert network.calls[-1]["params"] == {"doc_name": "3M_2018_10K", "page": 42}


def test_page_image_repeats_the_highlight_parameter_for_several_figures(network):
    network.reply = FakeResponse(content=b"PNG", content_type="image/png")
    api_client.page_image("3M_2018_10K", 42, ("7,207", "", "32,765"))
    assert network.calls[-1]["params"]["highlight"] == ["7,207", "32,765"]


def test_page_image_refuses_a_reply_that_is_not_an_image(network):
    network.reply = FakeResponse(content=b"<html>", content_type="text/html")
    with pytest.raises(ApiError) as err:
        api_client.page_image("3M_2018_10K", 1)
    assert err.value.kind == "bad_response"


# --- Pannes : l'API est injoignable -----------------------------------------------------------


@pytest.mark.parametrize(
    "failure",
    [requests.exceptions.ConnectionError("refus"), requests.exceptions.ConnectTimeout("lent")],
)
def test_an_api_that_is_down_says_how_to_start_it(network, failure):
    network.reply = failure
    with pytest.raises(ApiError) as err:
        api_client.companies()
    error = err.value
    assert error.kind == "unreachable" and error.is_setup_problem
    assert "http://api.test:8000" in error.message  # l'adresse essayée
    assert error.commands == ("uvicorn fri.api.main:app --reload",)
    assert "API_URL" in error.note


def test_a_slow_answer_is_a_timeout_not_a_crash(network):
    network.reply = requests.exceptions.ReadTimeout("trop long")
    with pytest.raises(ApiError) as err:
        api_client.ask("Q ?")
    assert err.value.kind == "timeout" and err.value.is_setup_problem
    assert "index" in err.value.note  # la première question charge l'index et les modèles


def test_any_other_network_error_is_contained(network):
    network.reply = requests.exceptions.InvalidURL("bad")
    with pytest.raises(ApiError) as err:
        api_client.health()
    assert err.value.kind == "unreachable"


# --- Pannes : l'API répond par une erreur -----------------------------------------------------


def error_reply(status, detail):
    return FakeResponse(status=status, data={"detail": detail})


def test_a_missing_index_lists_the_commands_to_build_it(network):
    network.reply = error_reply(503, "Index introuvable : construis-le avec `python -m ...`")
    with pytest.raises(ApiError) as err:
        api_client.ask("Q ?")
    error = err.value
    assert error.kind == "index" and error.is_setup_problem and error.status == 503
    assert error.commands == (
        "python data/download_financebench.py --companies 15",
        "python -m fri.ingestion.indexer",
    )
    assert "pas encore construit" in error.message
    assert "relancer l'API" in error.note
    assert error.detail is None  # rien à ajouter : les commandes disent tout


def test_an_unusable_index_shows_the_api_detail_and_only_the_indexer_command(network):
    network.reply = error_reply(
        503, "Index inutilisable : Index construit avec une autre version (2)"
    )
    with pytest.raises(ApiError) as err:
        api_client.ask("Q ?")
    assert err.value.kind == "index"
    assert err.value.commands == ("python -m fri.ingestion.indexer",)
    assert "autre version" in err.value.detail


def test_a_missing_llm_key_points_to_the_env_file(network):
    network.reply = error_reply(
        503, "Modèle de langage non configuré (LLM_PROVIDER=openai) : clé absente"
    )
    with pytest.raises(ApiError) as err:
        api_client.ask("Q ?")
    error = err.value
    assert error.kind == "llm" and error.is_setup_problem
    assert ".env" in error.note and "clé absente" in error.detail


def test_a_missing_pymupdf_says_what_to_install(network):
    network.reply = error_reply(503, "PyMuPDF n'est pas installé : pip install pymupdf")
    with pytest.raises(ApiError) as err:
        api_client.page_image("3M_2018_10K", 1)
    assert err.value.commands == ("pip install pymupdf",)


def test_another_503_keeps_the_message_of_the_api(network):
    network.reply = error_reply(503, "Maintenance en cours.")
    with pytest.raises(ApiError) as err:
        api_client.ask("Q ?")
    assert (err.value.kind, err.value.message) == ("unavailable", "Maintenance en cours.")


@pytest.mark.parametrize(
    "field, text",
    [
        ("question", "entre 1 et 2000"),
        ("year", "entre 1990 et 2100"),
        ("company", "trop long"),
        ("doc_type", "type de document"),
        ("page", "supérieur ou égal à 1"),
    ],
)
def test_validation_errors_become_a_sentence_in_french(network, field, text):
    network.reply = error_reply(422, [{"type": "x", "loc": ["body", field], "msg": "English text"}])
    with pytest.raises(ApiError) as err:
        api_client.ask("Q ?")
    assert err.value.kind == "invalid" and not err.value.is_setup_problem
    assert text in err.value.message and "English" not in err.value.message


def test_a_validation_error_on_an_unknown_field_still_gets_a_sentence(network):
    network.reply = error_reply(422, "n'importe quoi")
    with pytest.raises(ApiError) as err:
        api_client.ask("Q ?")
    assert "vérifiez" in err.value.message.lower()


def test_unknown_document_and_server_errors_keep_the_api_message(network):
    network.reply = error_reply(
        404, "Document inconnu : GET /companies liste les documents indexés."
    )
    with pytest.raises(ApiError) as err:
        api_client.page_image("X", 1)
    assert (err.value.kind, err.value.status) == ("not_found", 404)
    assert "Document inconnu" in err.value.message

    network.reply = error_reply(500, "Erreur interne pendant la génération de la réponse.")
    with pytest.raises(ApiError) as err:
        api_client.ask("Q ?")
    assert err.value.kind == "server" and not err.value.is_setup_problem


def test_an_error_page_that_is_not_json_still_gives_a_message(network):
    network.reply = FakeResponse(
        status=502, content_type="text/html"
    )  # un proxy qui répond en HTML
    with pytest.raises(ApiError) as err:
        api_client.ask("Q ?")
    assert err.value.kind == "server" and "502" in err.value.message


@pytest.mark.parametrize("body", [NO_JSON, {"autre": "chose"}, ["pas", "un", "objet"], None])
def test_a_reply_in_the_wrong_shape_is_a_clear_error(network, body):
    network.reply = FakeResponse(data=body)
    with pytest.raises(ApiError) as err:
        api_client.ask("Q ?")
    assert err.value.kind == "bad_response"
