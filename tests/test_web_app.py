"""Tests de l'interface Streamlit (AppTest) avec une fausse API : parcours, filtres, erreurs.

Aucune API, aucun index, aucun navigateur : `api_client` est remplacé par `FakeApi`.
"""

import html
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
    Passage,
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


MARGIN = Answer(
    "Q",
    "Valeurs utilisées :\n- Résultat d'exploitation : 7 207 millions [3M, 2018, p. 42]\n"
    "- Chiffre d'affaires : 32 765 millions [3M, 2018, p. 42]\n\nCalcul : 7 207 / 32 765 = 22,0 %",
    "calcul",
    (CITE_2018,),
)
NO_SOURCE = Answer("Q", "Je n'ai trouvé aucun passage pertinent.", "simple", ())
HEALTHY = Health("ok", "0.0.1", True, 12, 10840)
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
PASSAGES = [
    Passage("3M_2018_10K", "3M", 2018, "10-K", 56, "Net sales 32,765 31,657 30,109", 0.032),
    Passage("3M_2018_10K", "3M", 2018, "10-K", 60, "Purchases of property " * 60, 0.021),
]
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
        self.doc_types: list = []  # le type de document demandé avec chaque question
        self.pages: list[tuple] = []  # (doc_name, page, chiffres surlignés)
        self.passages = PASSAGES
        self.searched: list[tuple] = []  # (requête, société, année, type, k)
        self.comparison = COMPARISON.comparison
        self.compared: list[tuple] = []  # (société, métrique, année a, année b)

    @staticmethod
    def _reply(value):
        if value is INTERRUPT:
            st.stop()  # lève StopException, comme Streamlit quand un widget relance le script
        if isinstance(value, Exception):
            raise value
        return value

    def install(self, monkeypatch):
        def ask(question, company=None, year=None, doc_type=None):
            self.asked.append((question, company, year))
            self.doc_types.append(doc_type)
            return self._reply(self.answer)

        def page_image(doc_name, page, highlight=None):
            self.pages.append((doc_name, page, highlight))
            return self._reply(self.page)

        monkeypatch.setattr(api_client, "companies", lambda: self._reply(self.companies))
        monkeypatch.setattr(api_client, "health", lambda: self._reply(self.health))
        monkeypatch.setattr(api_client, "ask", ask)
        monkeypatch.setattr(api_client, "page_image", page_image)

        def search(query, company=None, year=None, doc_type=None, k=10):
            self.searched.append((query, company, year, doc_type, k))
            return self._reply(self.passages)

        def compare(company, metric, year_a, year_b):
            self.compared.append((company, metric, year_a, year_b))
            return self._reply(self.comparison)

        monkeypatch.setattr(api_client, "search", search)
        monkeypatch.setattr(api_client, "compare", compare)


@pytest.fixture
def api(monkeypatch, tmp_path):
    monkeypatch.setenv("API_URL", "http://api.test")
    monkeypatch.setenv("FRI_HISTORY_FILE", str(tmp_path / "history.pkl"))  # jamais data/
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
    assert api.doc_types == [None]
    assert [m.role for m in at.session_state["messages"]] == ["user", "assistant"]
    assert len(at.chat_input) == 1  # on est sur la page Conversation


WITH_QUARTERLY = [
    Company(
        "AMD",
        (
            Document("AMD_2021_10K", "AMD", 2021, "10-K"),
            Document("AMD_2022_10K", "AMD", 2022, "10-K"),
            Document("AMD_2022Q2_10Q", "AMD", 2022, "10-Q", 2),
        ),
    )
]
QUARTERLY = Answer(
    "Q",
    "Le chiffre d'affaires d'AMD au 2e trimestre 2022 est de 6 550 millions [AMD, 2022, p. 4].",
    "simple",
    (Citation("AMD", 2022, 4, "AMD_2022Q2_10Q"),),
)


def test_the_document_type_filter_is_sent_with_the_question(api):
    """Le filtre « type de document » filtre vraiment : il part avec la question."""
    api.companies, api.answer = WITH_QUARTERLY, QUARTERLY
    at = start()
    at.selectbox(key="w_company").select("AMD").run()
    at.selectbox(key="w_doc_type").select("10-Q").run()
    assert at.selectbox(key="w_year").options == ["Toutes les années", "2022"]
    ask_from_home(at, "Quel est le chiffre d'affaires ?")
    assert api.asked == [("Quel est le chiffre d'affaires ?", "AMD", None)]
    assert api.doc_types == ["10-Q"]
    assert "AMD · 10-Q" in [c.value for c in at.caption]  # rappelé sous la question
    panel = " ".join(html.unescape(block) for block in html_blocks(at))
    assert "10-Q · T2" in panel  # la fiche du document dit le trimestre

    at.chat_input[0].set_value("Et le résultat net ?").run()
    assert api.doc_types == ["10-Q", "10-Q"]  # la question de suivi garde le filtre


def test_an_example_and_a_follow_up_search_every_type_of_document(api):
    api.companies = WITH_QUARTERLY
    at = start()
    at.selectbox(key="w_doc_type").select("10-Q").run()
    at.button(key="example_simple").click().run()
    assert api.doc_types == [None]
    assert at.session_state["filters"]["doc_type"] is None  # le filtre affiché suit
    at.button(key=keys(at, "followup_")[0]).click().run()
    assert api.doc_types == [None, None]


def test_retrying_keeps_the_document_type_of_the_question(api):
    api.companies, api.answer = WITH_QUARTERLY, INDEX_MISSING
    at = start()
    at.selectbox(key="w_doc_type").select("10-Q").run()
    ask_from_home(at)
    api.answer = QUARTERLY
    at.button(key="retry_1").click().run()
    assert api.doc_types == ["10-Q", "10-Q"]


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
    assert "FY2018" in question and "FY2022" in question  # années écrites comme FinanceBench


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
    assert api.pages == [("3M_2018_10K", 42, ["32,765"])]


def test_clicking_a_citation_shows_its_own_page_and_figure(api):
    api.answer = TWO_SOURCES
    at = start()
    ask_from_home(at)
    assert api.pages == [("3M_2017_10K", 40, ["31,657"])]
    assert at.button(key="cite_1_0").proto.type == "primary"  # la citation ouverte est pleine
    at.button(key="cite_1_1").click().run()
    assert api.pages[-1] == ("3M_2018_10K", 42, ["32,765"])
    assert at.button(key="cite_1_1").proto.type == "primary"
    assert at.button(key="cite_1_0").proto.type == "secondary"


def test_a_comparison_shows_the_two_values_and_the_delta_as_metrics(api):
    api.answer = COMPARISON
    at = start()
    ask_from_home(at)
    first, second = at.metric
    assert (first.label, first.value) == ("2017", f"31{NBSP}657{NBSP}M$")
    assert (second.label, second.value) == ("2018", f"32{NBSP}765{NBSP}M$")
    assert second.delta == f"+1{NBSP}108{NBSP}M$ (+3,5{NBSP}%)"
    assert "3M · total revenue · en millions de dollars" in [c.value for c in at.caption]
    assert api.pages == [("3M_2017_10K", 40, ["31,657"])]


def comparison_of(metric, unit, first, second, cite_a=CITE_2017, cite_b=CITE_2018):
    """Une comparaison 2017 -> 2018 comme celle de l'agent, dans l'unité donnée."""
    delta = second - first
    return Answer(
        "Q",
        f"{metric} de 3M : écart {delta}.",
        "comparaison",
        tuple(dict.fromkeys((cite_a, cite_b))),
        Comparison(
            "3M",
            metric,
            MetricValue("3M", 2017, metric, first, unit, cite_a),
            MetricValue("3M", 2018, metric, second, unit, cite_b),
            delta,
            delta / first * 100,
        ),
    )


def test_a_comparison_per_share_is_shown_in_dollars_not_in_millions(api):
    """Un bénéfice par action de 8,89 $ ne s'affiche pas « 9 M$ »."""
    api.answer = comparison_of("diluted EPS", "USD per share", 7.93, 8.89)
    at = start()
    ask_from_home(at)
    first, second = at.metric
    assert (first.value, second.value) == (f"7,93{NBSP}$", f"8,89{NBSP}$")
    assert second.delta == f"+0,96{NBSP}$ (+12,1{NBSP}%)"
    assert "3M · diluted EPS · en dollars par action" in [c.value for c in at.caption]
    assert api.pages == [("3M_2017_10K", 40, ["7.93"])]  # le chiffre du rapport, à surligner


def test_a_comparison_of_percentages_gives_the_gap_in_points(api):
    """Une marge qui passe de 21,4 % à 23,9 % gagne 2,5 points, pas « 11,7 % »."""
    api.answer = comparison_of("operating margin", "%", 21.4, 23.9)
    at = start()
    ask_from_home(at)
    first, second = at.metric
    assert (first.value, second.value) == (f"21,4{NBSP}%", f"23,9{NBSP}%")
    assert second.delta == f"+2,5{NBSP}pts"
    assert "3M · operating margin · en pourcentage" in [c.value for c in at.caption]


def test_an_unknown_unit_is_shown_as_the_agent_wrote_it(api):
    api.answer = comparison_of("stores", "stores", 100.0, 120.0)
    at = start()
    ask_from_home(at)
    assert [m.value for m in at.metric] == [f"100{NBSP}stores", f"120{NBSP}stores"]
    assert not at.exception


def test_two_years_read_on_the_same_page_give_one_citation_and_both_figures(api):
    """2017 lu dans le 10-K 2018 : une seule citation, les deux valeurs surlignées sur sa page."""
    api.answer = comparison_of("total revenue", "USD millions", 31657.0, 32765.0, CITE_2018)
    at = start()
    ask_from_home(at)
    assert [b.label for b in at.button if (b.key or "").startswith("cite_")] == [
        "[3M, 2018, p. 42]"
    ]
    assert [m.label for m in at.metric] == ["2017", "2018"]  # l'exercice, pas l'année du rapport
    assert api.pages == [("3M_2018_10K", 42, ["31,657", "32,765"])]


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
    assert api.pages == [("3M_2017_10K", 40, ["31,657"])]
    at.button(key="cite_1_1").click().run()
    assert api.pages[-1] == ("3M_2018_10K", 42, ["32,765"])


def html_blocks(at):
    """Le contenu des éléments `st.html` de la page (panneau du PDF, barre latérale...)."""
    return [html.unescape(element.proto.body) for element in at.get("html")]


def test_a_margin_highlights_both_of_its_figures_on_the_page(api):
    """Le résultat d'exploitation et le chiffre d'affaires sont sur la même page : les deux
    lignes sont surlignées, et le panneau les indique."""
    api.answer = MARGIN
    at = start()
    ask_from_home(at)
    assert api.pages == [("3M_2018_10K", 42, ["7,207", "32,765"])]
    assert at.session_state["selected"].figures == ("7,207", "32,765")
    assert any("7,207 · 32,765" in block for block in html_blocks(at))


def test_the_panel_says_when_an_answer_cites_no_page(api):
    api.answer = NO_SOURCE
    at = start()
    ask_from_home(at)
    blocks = " ".join(html_blocks(at))
    assert "Cette réponse ne cite aucune page du rapport." in blocks
    assert "Cliquez sur une citation" not in blocks
    assert api.pages == []


def test_the_empty_conversation_explains_where_the_page_will_show():
    def script():
        import state
        import ui

        state.init()
        ui.render_pdf_panel([])

    at = AppTest.from_function(script, default_timeout=30).run()
    assert any("s'affichera ici" in block for block in html_blocks(at))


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


def test_a_conversation_appears_in_the_history_as_soon_as_it_is_answered(api):
    at = start()
    at.button(key="example_simple").click().run()
    history = at.session_state["history"]
    assert len(history) == 1
    assert api.asked[-1][0].startswith(history[0].title.rstrip("…"))  # titre = 1re question
    assert at.button(key="conversation_1").disabled  # la conversation ouverte


def test_new_question_keeps_the_previous_conversation_in_the_history(api):
    at = start()
    at.button(key="example_simple").click().run()
    first = list(at.session_state["messages"])
    at.button(key="new_question").click().run()
    assert at.session_state["messages"] == []
    assert at.session_state["current_conversation"] is None
    assert not at.button(key="conversation_1").disabled
    at.button(key="conversation_1").click().run()
    assert at.session_state["messages"] == first
    assert at.session_state["current_conversation"] == 1
    assert not at.exception


def test_reopening_a_conversation_keeps_the_one_in_progress(api):
    at = start()
    at.button(key="example_simple").click().run()
    at.button(key="new_question").click().run()
    at.button(key="example_calcul").click().run()
    assert len(at.session_state["history"]) == 2
    at.button(key="conversation_1").click().run()
    at.button(key="conversation_2").click().run()
    assert api.asked[-1][0] == at.session_state["messages"][0].text
    assert len(at.session_state["history"]) == 2  # rouvrir ne duplique rien


def test_the_history_survives_a_page_reload(api):
    at = start()
    at.button(key="example_simple").click().run()
    first = list(at.session_state["messages"])
    reloaded = start()  # nouvelle session, comme après F5 ou un redémarrage
    assert reloaded.session_state["messages"] == []
    assert [c.title for c in reloaded.session_state["history"]] == [
        c.title for c in at.session_state["history"]
    ]
    reloaded.button(key="conversation_1").click().run()
    assert reloaded.session_state["messages"] == first
    assert not reloaded.exception


def test_a_conversation_can_be_deleted_and_stays_deleted_after_a_reload(api):
    at = start()
    at.button(key="example_simple").click().run()
    at.button(key="new_question").click().run()
    at.button(key="example_calcul").click().run()
    assert len(at.session_state["history"]) == 2
    at.button(key="delete_conversation_1").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert [c.id for c in at.session_state["history"]] == [2]
    assert at.session_state["current_conversation"] == 2  # l'ouverte n'est pas touchée
    assert keys(start(), "conversation_") == ["conversation_2"]  # le fichier est à jour


def test_deleting_the_open_conversation_empties_the_page(api):
    at = start()
    at.button(key="example_simple").click().run()
    at.button(key="delete_conversation_1").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["history"] == []
    assert at.session_state["messages"] == []
    assert at.session_state["current_conversation"] is None
    at.button(key="new_question").click().run()  # ne la fait pas revenir
    assert at.session_state["history"] == []


def test_a_damaged_history_file_is_ignored(api, tmp_path):
    (tmp_path / "history.pkl").write_bytes(b"pas un historique")
    at = start()
    assert at.session_state["history"] == []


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


def test_filters_survive_an_api_outage_and_still_apply_afterwards(api):
    """API arrêtée : les listes sont grisées mais montrent ce qui était choisi ; une fois l'API
    revenue, la question suivante part avec les mêmes filtres (pas une question sans filtre)."""
    chosen = {"company": "3M", "year": 2018, "doc_type": None}
    at = start()
    at.selectbox(key="w_company").select("3M").run()
    at.selectbox(key="w_year").select(2018).run()

    api.companies = api.health = API_DOWN
    st.cache_resource.clear()  # le catalogue est gardé quelques secondes
    at.run()
    assert not at.exception
    assert at.session_state["filters"] == chosen
    assert all(box.disabled for box in at.selectbox)
    assert (at.selectbox(key="w_company").value, at.selectbox(key="w_year").value) == ("3M", 2018)

    api.companies, api.health = COMPANIES, HEALTHY
    st.cache_resource.clear()
    at.run()
    assert at.session_state["filters"] == chosen
    assert not any(box.disabled for box in at.selectbox)
    ask_from_home(at, "Et le résultat net ?")
    assert api.asked[-1] == ("Et le résultat net ?", "3M", 2018)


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


def test_a_question_that_cannot_reach_the_api_updates_the_sidebar_and_filters_at_once(api):
    """Le message dit « Impossible de joindre l'API » : la barre latérale ne doit pas dire
    « API en ligne » (l'état de l'API est gardé quelques secondes en cache)."""
    at = start()
    assert "<mark>hors ligne</mark>" not in " ".join(html_blocks(at))
    api.answer = API_DOWN  # l'API tombe après l'affichage de la page
    ask_from_home(at)
    assert "<mark>hors ligne</mark>" in " ".join(html_blocks(at))
    assert all(box.disabled for box in at.selectbox)

    api.answer = SIMPLE  # elle revient : « Réessayer » rétablit tout, sans attendre
    at.button(key="retry_1").click().run()
    blocks = " ".join(html_blocks(at))
    assert "<mark>hors ligne</mark>" not in blocks and "en ligne" in blocks
    assert not any(box.disabled for box in at.selectbox)


def test_the_api_is_probed_again_once_the_failure_has_expired(api, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(ui, "_now", lambda: clock[0])
    at = start()
    api.answer = API_DOWN
    ask_from_home(at)
    assert "<mark>hors ligne</mark>" in " ".join(html_blocks(at))
    clock[0] += ui.FAILURE_TTL + 1  # l'API répond de nouveau (FakeApi) : on le voit à l'exécution
    at.run()
    assert "<mark>hors ligne</mark>" not in " ".join(html_blocks(at))
    assert not any(box.disabled for box in at.selectbox)


def test_an_error_that_is_not_about_reaching_the_api_does_not_mark_it_down(api):
    api.answer = INDEX_MISSING  # l'API répond : c'est l'index qui manque
    at = start()
    ask_from_home(at)
    assert "<mark>hors ligne</mark>" not in " ".join(html_blocks(at))
    assert "api_down" not in at.session_state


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


def test_the_sidebar_announces_the_demo_mode():
    assert "démo" not in ui._status_html(HEALTHY)
    assert "<mark>démo (LLM simulé)</mark>" in ui._status_html(HEALTHY, demo=True)
    assert "<mark>démo (LLM simulé)</mark>" in ui._status_html(None, demo=True)


@pytest.mark.parametrize(
    "value, expected", [("1", True), ("true", True), (" Oui ", True), ("0", False), ("", False)]
)
def test_demo_mode_comes_from_the_environment(monkeypatch, value, expected):
    monkeypatch.setenv("FRI_DEMO", value)
    assert ui.is_demo() is expected
    monkeypatch.delenv("FRI_DEMO")
    assert ui.is_demo() is False


def test_the_whole_app_shows_the_demo_mode_in_the_sidebar(api, monkeypatch):
    at = start()
    assert not any("démo (LLM simulé)" in block for block in html_blocks(at))
    monkeypatch.setenv("FRI_DEMO", "1")
    at = start()
    assert any("<mark>démo (LLM simulé)</mark>" in block for block in html_blocks(at))


# --- Comparer et Explorer ---------------------------------------------------------------------


def _view_app(name):
    """Une page seule (les pages de `st.navigation` sont des fonctions : AppTest ne sait pas y
    aller par `switch_page`)."""
    import importlib

    import state
    import ui

    ui.inject_css()
    state.init()
    importlib.import_module(f"views.{name}").render()


def open_page(_, name):
    at = AppTest.from_function(_view_app, args=(name,), default_timeout=30)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_compare_offers_the_fiscal_years_of_the_company(api):
    at = open_page(start(), "comparer")
    assert at.selectbox(key="compare_company").options == ["3M", "AMD"]
    # 10-K 2018 et 2022 : on lit aussi 2017 et 2021 (exercice précédent du rapport annuel)
    assert at.selectbox(key="compare_a_3M").options == ["2017", "2018", "2021", "2022"]


def test_compare_shows_both_values_and_the_page_of_the_second(api):
    at = open_page(start(), "comparer")
    at.selectbox(key="compare_a_3M").set_value(2017)
    at.selectbox(key="compare_b_3M").set_value(2018)
    next(b for b in at.button if b.label == "Comparer").click()
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert api.compared == [("3M", "total revenue", 2017, 2018)]
    assert [m.value for m in at.metric] == [f"31{NBSP}657{NBSP}M$", f"32{NBSP}765{NBSP}M$"]
    assert api.pages[-1] == ("3M_2018_10K", 42, ["32,765"])
    at.button(key="compare_cite_2017").click()
    at.run()
    assert api.pages[-1] == ("3M_2017_10K", 40, ["31,657"])


def test_compare_refuses_the_same_year_without_calling_the_api(api):
    at = open_page(start(), "comparer")
    at.selectbox(key="compare_a_3M").set_value(2018)
    at.selectbox(key="compare_b_3M").set_value(2018)
    next(b for b in at.button if b.label == "Comparer").click()
    at.run()
    assert api.compared == []
    assert "deux années différentes" in at.warning[0].value


def test_compare_shows_an_error_from_the_api(api):
    api.comparison = ApiError("not_found", "« total revenue » introuvable pour AMD 2021.")
    at = open_page(start(), "comparer")
    at.selectbox(key="compare_company").set_value("AMD")
    at.run()
    # AMD n'a qu'un 10-K 2022 : 2021 et 2022 sont comparables
    next(b for b in at.button if b.label == "Comparer").click()
    at.run()
    assert not at.exception
    assert any("introuvable" in e.value for e in at.error)


def test_explore_lists_the_passages_and_opens_a_page(api):
    at = open_page(start(), "explorer")
    at.text_input[0].set_value("net sales")
    next(b for b in at.button if b.label == "Chercher").click()
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert api.searched == [("net sales", None, None, None, 10)]
    assert keys(at, "explore_page_") == ["explore_page_0", "explore_page_1"]
    assert len(at.expander) == 1  # le passage long est replié
    at.button(key="explore_page_0").click()
    at.run()
    assert api.pages[-1] == ("3M_2018_10K", 56, [])


def test_explore_uses_the_filters(api):
    at = open_page(start(), "explorer")
    at.selectbox(key="w_company").set_value("3M")
    at.run()
    at.text_input[0].set_value("capex")
    next(b for b in at.button if b.label == "Chercher").click()
    at.run()
    assert api.searched[-1][:2] == ("capex", "3M")


def test_explore_says_when_nothing_is_found(api):
    api.passages = []
    at = open_page(start(), "explorer")
    at.text_input[0].set_value("zzz")
    next(b for b in at.button if b.label == "Chercher").click()
    at.run()
    assert "Aucun passage" in at.info[0].value
