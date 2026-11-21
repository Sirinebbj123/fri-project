"""Tests de l'interface Streamlit (AppTest) avec une fausse API : parcours, filtres, erreurs.

Aucune API, aucun index, aucun navigateur : `api_client` est remplacé par `FakeApi`.
"""

import struct
import sys
import zlib
from pathlib import Path

import pytest

pytest.importorskip("streamlit")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "web"))

import api_client  # noqa: E402
import streamlit as st  # noqa: E402
import ui  # noqa: E402
from api_client import (  # noqa: E402
    Answer,
    ApiError,
    Citation,
    Company,
    Comparison,
    Document,
    Health,
    MetricValue,
)
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(ROOT / "web" / "app.py")
NBSP = " "

COMPANIES = [
    Company(
        "3M",
        (Document("3M_2018_10K", "3M", 2018, "10-K"), Document("3M_2022_10K", "3M", 2022, "10-K")),
    ),
    Company("AMD", (Document("AMD_2022_10K", "AMD", 2022, "10-K"),)),
]
CITE_2017 = Citation("3M", 2017, 40, "3M_2017_10K")
CITE_2018 = Citation("3M", 2018, 42, "3M_2018_10K")
SIMPLE = Answer(
    "Q",
    "Le chiffre d'affaires de 3M en 2018 est de $32,765 millions [3M, 2018, p. 42].",
    "simple",
    (CITE_2018,),
)
TWO_SOURCES = Answer(
    "Q",
    "Revenus de 3M : $31,657 millions [3M, 2017, p. 40] puis $32,765 millions [3M, 2018, p. 42].",
    "calcul",
    (CITE_2017, CITE_2018),
)


def _metric(year, value, cite):
    return MetricValue("3M", year, "total revenue", value, "USD millions", cite)


COMPARISON = Answer(
    "Q",
    "total revenue de 3M : 31 657 USD millions en 2017 [3M, 2017, p. 40], contre 32 765 USD "
    "millions en 2018 [3M, 2018, p. 42]. Écart : +1 108 USD millions (+3,5 %).",
    "comparaison",
    (CITE_2017, CITE_2018),
    Comparison(
        "3M",
        "total revenue",
        _metric(2017, 31657.0, CITE_2017),
        _metric(2018, 32765.0, CITE_2018),
        1108.0,
        3.5,
    ),
)
INDEX_MISSING = ApiError(
    "index",
    "L'index des rapports n'est pas encore construit.",
    commands=api_client.BUILD_INDEX,
    note="Pas besoin de relancer l'API : elle charge l'index à la prochaine question.",
    status=503,
)
API_DOWN = ApiError(
    "unreachable",
    "Impossible de joindre l'API (`http://api.test`). Elle n'est probablement pas lancée.",
    commands=api_client.START_API,
    note="Si l'API tourne ailleurs, définissez la variable d'environnement API_URL.",
)


def tiny_png() -> bytes:
    """Un vrai PNG de 4 x 4 pixels : st.image le décode, contrairement à des octets au hasard."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return (
            struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
        )

    rows = b"".join(b"\x00" + b"\xff\xff\xff" * 4 for _ in range(4))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 4, 4, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


INTERRUPT = object()  # « un clic interrompt l'exécution pendant que l'agent travaille »


class FakeApi:
    """Ce que l'API répond ; chaque attribut peut être une valeur, une exception à lever ou
    INTERRUPT."""

    def __init__(self):
        self.companies = COMPANIES
        self.health = Health("ok", "0.0.1", True, 12, 10840)
        self.answer = SIMPLE
        self.page = tiny_png()
        self.asked: list[tuple] = []  # (question, société, année)
        self.pages: list[tuple] = []  # (doc_name, page, chiffre surligné)

    @staticmethod
    def _reply(value):
        if value is INTERRUPT:
            st.stop()  # lève StopException, comme Streamlit quand un widget relance le script
        if isinstance(value, Exception):
            raise value
        return value

    def install(self, monkeypatch):
        def ask(question, company=None, year=None):
            self.asked.append((question, company, year))
            return self._reply(self.answer)

        def page_image(doc_name, page, highlight=None):
            self.pages.append((doc_name, page, highlight))
            return self._reply(self.page)

        monkeypatch.setattr(api_client, "companies", lambda: self._reply(self.companies))
        monkeypatch.setattr(api_client, "health", lambda: self._reply(self.health))
        monkeypatch.setattr(api_client, "ask", ask)
        monkeypatch.setattr(api_client, "page_image", page_image)


@pytest.fixture
def api(monkeypatch):
    monkeypatch.setenv("API_URL", "http://api.test")
    st.cache_data.clear()
    st.cache_resource.clear()
    fake = FakeApi()
    fake.install(monkeypatch)
    yield fake
    st.cache_data.clear()
    st.cache_resource.clear()


def start() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def keys(at, prefix):
    return [b.key for b in at.button if (b.key or "").startswith(prefix)]


def ask_from_home(at, question="Quel est le CA ?"):
    at.text_input[0].set_value(question)
    next(b for b in at.button if b.label == "Demander").click()
    at.run()
    assert not at.exception, [e.value for e in at.exception]


# --- Accueil ----------------------------------------------------------------------------------


def test_home_page_shows_examples_filters_and_companies(api):
    at = start()
    assert keys(at, "example_") == ["example_simple", "example_calcul", "example_comparaison"]
    assert keys(at, "card_") == ["card_3m", "card_amd"]
    assert [s.label for s in at.selectbox] == ["Société", "Type de document", "Année"]
    assert at.selectbox(key="w_company").options == ["Toutes les sociétés", "3M", "AMD"]
    assert at.selectbox(key="w_year").options == ["Toutes les années", "2018", "2022"]
    # le premier exemple porte sur une société et une année de l'index
    assert "3M" in at.button(key="example_simple").label


def test_home_page_survives_an_api_that_is_down(api):
    api.companies = api.health = API_DOWN
    at = start()
    assert "Impossible de joindre l'API" in at.warning[0].value
    assert "uvicorn fri.api.main:app --reload" in at.code[0].value
    assert all(s.disabled for s in at.selectbox)  # rien à filtrer sans catalogue
    assert keys(at, "card_") == []
    assert len(keys(at, "example_")) == 3  # les exemples de secours restent proposés


def test_home_page_explains_how_to_build_a_missing_index(api):
    api.companies = INDEX_MISSING
    api.health = Health("degraded", "0.0.1", False, detail="Index introuvable")
    at = start()
    assert "pas encore construit" in at.warning[0].value
    commands = at.code[0].value
    assert "download_financebench.py" in commands and "fri.ingestion.indexer" in commands


def test_an_empty_question_is_refused_without_calling_the_api(api):
    at = start()
    ask_from_home(at, "   ")
    assert at.warning[0].value == "Saisissez une question."
    assert api.asked == []


# --- Du formulaire à la conversation ----------------------------------------------------------


def test_the_form_asks_the_question_with_the_chosen_filters(api):
    at = start()
    at.selectbox(key="w_company").select("3M").run()
    at.selectbox(key="w_year").select(2018).run()
    ask_from_home(at, "Quel est le CA ?")
    assert api.asked == [("Quel est le CA ?", "3M", 2018)]
    assert [m.role for m in at.session_state["messages"]] == ["user", "assistant"]
    assert len(at.chat_input) == 1  # on est sur la page Conversation


def test_an_example_asks_its_question_and_sets_its_filters(api):
    at = start()
    label = at.button(key="example_simple").label
    at.button(key="example_simple").click().run()
    assert not at.exception
    [(question, company, year)] = api.asked
    assert question == label  # le bouton pose exactement la question qu'il affiche
    assert (company, year) == ("3M", 2022)
    assert at.session_state["filters"] == {"company": "3M", "year": 2022, "doc_type": None}


def test_the_comparison_example_does_not_filter_on_a_year(api):
    at = start()
    at.button(key="example_comparaison").click().run()
    [(question, company, year)] = api.asked
    assert (company, year) == ("3M", None)
    assert "2018" in question and "2022" in question


def test_the_answer_shows_figures_and_a_button_per_citation(api):
    at = start()
    ask_from_home(at)
    html = next(m.value for m in at.markdown if "<mark" in m.value)
    assert '<mark class="fig">&#36;32,765</mark>' in html
    assert '<mark class="cite">[3M, 2018, p. 42]</mark>' in html
    assert [b.label for b in at.button if (b.key or "").startswith("cite_")] == [
        "[3M, 2018, p. 42]"
    ]
    # la page de la première citation s'affiche tout de suite, avec son chiffre surligné
    assert api.pages == [("3M_2018_10K", 42, "32,765")]


def test_clicking_a_citation_shows_its_own_page_and_figure(api):
    api.answer = TWO_SOURCES
    at = start()
    ask_from_home(at)
    assert api.pages == [("3M_2017_10K", 40, "31,657")]
    assert at.button(key="cite_1_0").proto.type == "primary"  # la citation ouverte est pleine
    at.button(key="cite_1_1").click().run()
    assert api.pages[-1] == ("3M_2018_10K", 42, "32,765")
    assert at.button(key="cite_1_1").proto.type == "primary"
    assert at.button(key="cite_1_0").proto.type == "secondary"


def test_a_comparison_shows_the_two_values_and_the_delta_as_metrics(api):
    api.answer = COMPARISON
    at = start()
    ask_from_home(at)
    first, second = at.metric
    assert (first.label, first.value) == ("2017", f"31{NBSP}657")
    assert (second.label, second.value) == ("2018", f"32{NBSP}765")
    assert second.delta == f"+1{NBSP}108 (+3,5{NBSP}%)"
    assert api.pages == [("3M_2017_10K", 40, "31,657")]


def test_a_comparison_highlights_the_exact_values_not_figures_guessed_from_the_text(api):
    """Le texte ne contient pas les montants (« +3,5 % » avant la citation) : on prend les valeurs
    exactes renvoyées par l'agent, pour surligner la bonne ligne de chaque page."""
    api.answer = Answer(
        "Q",
        "Le chiffre d'affaires a progressé de 3,5 % [3M, 2017, p. 40] [3M, 2018, p. 42].",
        "comparaison",
        (CITE_2017, CITE_2018),
        COMPARISON.comparison,
    )
    at = start()
    ask_from_home(at)
    assert api.pages == [("3M_2017_10K", 40, "31,657")]
    at.button(key="cite_1_1").click().run()
    assert api.pages[-1] == ("3M_2018_10K", 42, "32,765")


def test_a_follow_up_suggestion_is_asked_with_its_own_filters(api):
    at = start()
    ask_from_home(at)
    suggestion = at.button(key="followup_2_0")
    assert "évolué entre 2018 et 2022" in suggestion.label  # 3M a deux années : on les compare
    suggestion.click().run()
    assert api.asked[-1] == (suggestion.label, "3M", None)
    assert [m.role for m in at.session_state["messages"]] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]


def test_the_chat_input_asks_a_question_with_the_current_filters(api):
    at = start()
    at.button(key="example_simple").click().run()
    at.chat_input[0].set_value("Et le résultat net ?").run()
    assert api.asked[-1] == ("Et le résultat net ?", "3M", 2022)
    assert not at.exception


def test_new_question_clears_the_conversation_but_keeps_the_filters(api):
    at = start()
    at.button(key="example_simple").click().run()
    at.button(key="new_question").click().run()
    assert at.session_state["messages"] == []
    assert at.session_state["filters"] == {"company": "3M", "year": 2022, "doc_type": None}
    assert at.selectbox(key="w_company").value == "3M"  # le formulaire d'accueil les montre encore
    assert len(at.text_input) == 1


# --- Filtres ----------------------------------------------------------------------------------


def test_filters_depend_on_each_other_and_are_kept(api):
    at = start()
    at.selectbox(key="w_company").select("3M").run()
    assert at.selectbox(key="w_year").options == ["Toutes les années", "2018", "2022"]
    at.selectbox(key="w_year").select(2018).run()
    assert at.session_state["filters"]["year"] == 2018
    at.selectbox(key="w_company").select("AMD").run()  # AMD n'a que 2022 : l'année 2018 saute
    assert at.session_state["filters"] == {"company": "AMD", "year": None, "doc_type": None}
    assert at.selectbox(key="w_year").options == ["Toutes les années", "2022"]


def test_filters_that_no_longer_match_the_index_are_dropped_on_the_next_run(api):
    """Après une mise à jour de l'index, une société ou une année peut avoir disparu."""
    at = start()
    at.session_state["filters"] = {"company": "Disparue", "year": 1999, "doc_type": "10-Q"}
    at.run()
    assert not at.exception
    assert at.session_state["filters"] == {"company": None, "year": None, "doc_type": None}
    assert at.selectbox(key="w_company").value == ""


def test_a_company_card_sets_the_company_filter(api):
    at = start()
    at.button(key="card_amd").click().run()
    assert at.session_state["filters"]["company"] == "AMD"
    assert at.selectbox(key="w_company").value == "AMD"


# --- Erreurs : jamais de plantage -------------------------------------------------------------


def test_an_error_from_the_api_is_shown_and_the_question_can_be_retried(api):
    api.answer = INDEX_MISSING
    at = start()
    ask_from_home(at)
    assert "pas encore construit" in at.warning[0].value
    assert "fri.ingestion.indexer" in at.code[0].value
    assert at.session_state["messages"][-1].error is INDEX_MISSING

    api.answer = SIMPLE  # l'index est construit entre-temps
    at.button(key="retry_1").click().run()
    roles = [m.role for m in at.session_state["messages"]]
    assert roles == ["user", "assistant"]  # la question n'est pas répétée dans l'historique
    assert api.asked == [("Quel est le CA ?", None, None)] * 2
    assert at.session_state["messages"][-1].answer is SIMPLE


def test_a_question_interrupted_while_the_agent_works_is_resumed_not_lost(api):
    """Un clic (sur une ancienne citation, par exemple) relance le script pendant que l'agent
    travaille : la question en attente doit être reprise, sans doublon dans l'historique."""
    api.answer = INTERRUPT
    at = start()
    ask_from_home(at)
    assert [m.role for m in at.session_state["messages"]] == ["user"]  # pas encore de réponse
    assert at.session_state["pending"]["question"] == "Quel est le CA ?"

    api.answer = SIMPLE
    at.run()  # l'exécution suivante reprend la question
    assert not at.exception
    assert [m.role for m in at.session_state["messages"]] == ["user", "assistant"]
    assert at.session_state["pending"] is None
    assert len(api.asked) == 2


def test_an_unexpected_failure_of_the_agent_call_is_contained(api):
    api.answer = RuntimeError("secret interne")
    at = start()
    ask_from_home(at)
    error = at.session_state["messages"][-1].error
    assert error.kind == "server" and "secret interne" not in error.message
    assert "secret interne" not in " ".join(e.value for e in at.error)


def test_a_missing_page_leaves_the_conversation_readable(api):
    api.page = ApiError("not_found", "Le PDF de ce document n'est pas disponible.", status=404)
    at = start()
    ask_from_home(at)
    assert any("PDF" in e.value for e in at.error)
    assert len(at.chat_message) == 2  # la question et la réponse sont bien là


def test_a_corrupt_image_is_contained_and_the_conversation_still_shows(api):
    api.page = b"ceci n'est pas une image"
    at = start()
    ask_from_home(at)
    assert any("Impossible d'afficher la page du rapport" in w.value for w in at.warning)
    assert len(at.chat_message) == 2
    assert any("<mark" in m.value for m in at.markdown)


def test_a_page_that_blows_up_is_contained_by_the_app(api, monkeypatch):
    from views import accueil

    def broken():
        raise RuntimeError("secret interne")

    monkeypatch.setattr(accueil, "render", broken)
    at = start()  # start() vérifie qu'aucune exception ne remonte
    assert any("erreur inattendue" in e.value for e in at.error)
    assert all("secret interne" not in e.value for e in at.error)


def test_the_conversation_page_works_on_its_own_without_history(api):
    def script():
        import state
        import ui
        from views import conversation

        state.init()
        ui.inject_css()
        conversation.render()

    at = AppTest.from_function(script, default_timeout=30).run()
    assert not at.exception
    assert len(at.chat_input) == 1 and at.session_state["messages"] == []


# --- Barre latérale ---------------------------------------------------------------------------


def test_sidebar_status_flags_what_needs_attention():
    healthy = ui._status_html(Health("ok", "0.0.1", True, 12, 10840))
    assert "en ligne" in healthy and f"12 documents · 10{NBSP}840 passages" in healthy
    assert "<mark>" not in healthy
    no_index = ui._status_html(Health("degraded", "0.0.1", False))
    assert "<mark>non construit</mark>" in no_index
    assert "<mark>hors ligne</mark>" in ui._status_html(None)
