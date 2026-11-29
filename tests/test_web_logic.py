"""Tests de la logique de l'interface web : chiffres, citations, filtres, suggestions.

Ces fonctions sont pures (pas de Streamlit) : `web/` n'est pas un paquet, on l'ajoute au chemin.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "web"))

from api_client import Answer, Citation, Company, Document  # noqa: E402
from formatting import (  # noqa: E402
    NBSP,
    company_key,
    figures_by_citation,
    format_amount,
    format_delta,
    format_number,
    highlight_figures,
    plain_markdown,
    to_pdf_figure,
    unit_label,
    value_to_pdf_figure,
)
from suggestions import (  # noqa: E402
    FALLBACK_EXAMPLES,
    build_examples,
    build_followups,
    company_names,
    doc_types_for,
    find_document,
    find_document_for,
    normalize_filters,
    years_for,
)

# --- Chiffres et citations surlignés ----------------------------------------------------------


def test_figures_and_citations_are_highlighted():
    html = highlight_figures("Le CA est de $32,765 millions [3M, 2018, p. 42] (+3,5 %).")
    assert '<mark class="fig">&#36;32,765</mark>' in html
    assert '<mark class="cite">[3M, 2018, p. 42]</mark>' in html
    assert '<mark class="fig">+3,5 %</mark>' in html


@pytest.mark.parametrize(
    "text",
    [
        "en 2018",  # une année n'est pas un chiffre
        "la société 3M",
        "le formulaire 10-K",
        "l'exercice FY2018",
        "étape 1) puis 2)",  # petits entiers de liste
    ],
)
def test_years_names_and_small_integers_are_not_highlighted(text):
    assert "<mark" not in highlight_figures(text)


def test_highlighting_escapes_html_from_the_llm():
    html = highlight_figures("<script>alert(1)</script> & 12 345")
    assert "<script>" not in html
    assert "&lt;script&gt;" in html and "&amp;" in html
    assert '<mark class="fig">12 345</mark>' in html


def test_dollar_signs_never_reach_the_markdown_renderer():
    """Streamlit lit « $...$ » comme une formule : les montants doivent rester du texte."""
    assert "$" not in highlight_figures("de $1,577 à $32,765 millions")
    assert plain_markdown("5$ et 6$") == "5\\$ et 6\\$"


# --- Quel chiffre surligner dans le PDF -------------------------------------------------------


def test_the_figure_before_a_citation_is_the_one_to_highlight():
    text = "Le chiffre d'affaires de 3M en 2018 est de 32 765 M$ [3M, 2018, p. 42]."
    assert figures_by_citation(text) == {("3m", 2018, 42): ("32,765",)}


def test_years_are_skipped_when_looking_for_the_figure():
    text = (
        "total revenue de 3M : 31 657 USD millions en 2017 [3M, 2017, p. 40], contre "
        "32 765 USD millions en 2018 [3M, 2018, p. 42]. Écart : +1 108 USD millions (+3,5 %)."
    )
    assert figures_by_citation(text) == {
        ("3m", 2017, 40): ("31,657",),
        ("3m", 2018, 42): ("32,765",),
    }


def test_a_citation_without_a_figure_gets_none_and_the_next_one_keeps_its_own():
    text = "Voir [3M, 2018, p. 10]. Les dépenses sont de $1,577 millions [3M, 2018, p. 58]."
    assert figures_by_citation(text) == {("3m", 2018, 58): ("1,577",)}


def test_a_page_cited_twice_keeps_each_of_its_figures_in_order():
    """Une marge cite le résultat d'exploitation puis le chiffre d'affaires, sur la même page :
    les deux lignes sont à surligner."""
    text = "A 100 [3M, 2018, p. 42] puis B 200 [3M, 2018, p. 42]. Calcul : 100 / 200 = 50 %."
    assert figures_by_citation(text) == {("3m", 2018, 42): ("100", "200")}


def test_the_same_figure_cited_twice_is_kept_once():
    text = "A 100 [3M, 2018, p. 42] puis encore 100 [3M, 2018, p. 42]."
    assert figures_by_citation(text) == {("3m", 2018, 42): ("100",)}


def test_only_the_last_figure_before_each_citation_counts():
    """« de 31 657 à 32 765 [p. 42] » : seul 32 765 est lu sur cette page."""
    text = "Passé de 31 657 à 32 765 millions [3M, 2018, p. 42]."
    assert figures_by_citation(text) == {("3m", 2018, 42): ("32,765",)}


def test_citation_companies_are_normalized_like_the_api_filters():
    assert figures_by_citation("12 345 [American Express, 2022, p. 5]") == {
        ("americanexpress", 2022, 5): ("12,345",)
    }
    assert company_key("American Express") == company_key("AMERICANEXPRESS")


@pytest.mark.parametrize(
    "name", ["3M Company", "Apple Inc.", "The AES Corporation", "American Express", "Company"]
)
def test_company_names_are_compared_like_the_api_does(name):
    """Formes juridiques ignorées (« 3M Company » = « 3M ») : la même règle que le retrieval."""
    pytest.importorskip("pydantic")
    from fri.ingestion.metadata import company_key as api_company_key

    assert company_key(name) == api_company_key(name)


@pytest.mark.parametrize(
    "token, expected",
    [
        ("32 765", "32,765"),  # français
        ("32 765", "32,765"),
        ("$32,765", "32,765"),  # américain
        ("32765", "32,765"),
        ("1,108.5", "1,108.5"),
        ("1 108,5", "1,108.5"),
        ("3,5 %", "3.5"),  # virgule décimale
        ("12.5", "12.5"),
        ("+1 108", "1,108"),
        ("-509", "509"),
        ("0,5", "0.5"),
        ("abc", None),
        ("1 23", None),
    ],
)
def test_figures_are_written_the_way_reports_write_them(token, expected):
    assert to_pdf_figure(token) == expected


@pytest.mark.parametrize(
    "value, expected",
    [
        (31657.0, "31,657"),
        (12.5, "12.5"),
        (-509.0, "509"),
        (1234567.0, "1,234,567"),
        (0.25, "0.25"),
    ],
)
def test_exact_values_are_written_like_reports(value, expected):
    assert value_to_pdf_figure(value) == expected


# --- Nombres à la française -------------------------------------------------------------------


def test_numbers_are_formatted_in_french():
    assert format_number(31657.0) == f"31{NBSP}657"
    assert format_number(12.5) == "12,5"
    assert format_number(1234567.0) == f"1{NBSP}234{NBSP}567"
    assert format_number(0.0) == "0"


def test_delta_shows_the_sign_and_the_percentage():
    assert format_delta(1108.0, 3.5) == f"+1{NBSP}108 (+3,5{NBSP}%)"
    assert format_delta(-509.0, -2.04) == f"-509 (-2{NBSP}%)"
    assert format_delta(1108.0, None) == f"+1{NBSP}108"  # pas de pourcentage si la base vaut 0


@pytest.mark.parametrize(
    "value, unit, expected",
    [
        (32765.0, "USD millions", f"32{NBSP}765{NBSP}M$"),
        (8.89, "USD per share", f"8,89{NBSP}$"),
        (0.3, "USD per share", f"0,30{NBSP}$"),  # deux décimales, comme un prix
        (21.4, "%", f"21,4{NBSP}%"),
        (1630.0, "millions of shares", f"1{NBSP}630{NBSP}M"),
        (1.5, "ratio", "1,5"),
        (120.0, "stores", f"120{NBSP}stores"),  # unité inconnue : telle quelle
        (32765.0, None, f"32{NBSP}765"),
    ],
)
def test_a_value_is_shown_with_its_unit(value, unit, expected):
    assert format_amount(value, unit) == expected


def test_units_are_named_in_french():
    assert unit_label("USD millions") == "en millions de dollars"
    assert unit_label("USD per share") == "en dollars par action"
    assert unit_label("%") == "en pourcentage"
    assert unit_label("stores") == "stores" and unit_label(None) == ""


def test_the_delta_follows_the_unit():
    assert format_delta(1108.0, 3.5, "USD millions") == f"+1{NBSP}108{NBSP}M$ (+3,5{NBSP}%)"
    assert format_delta(-0.96, -10.8, "USD per share") == f"-0,96{NBSP}$ (-10,8{NBSP}%)"
    # entre deux pourcentages : des points, et pas de « % de % »
    assert format_delta(2.5, 11.7, "%") == f"+2,5{NBSP}pts"
    assert format_delta(-1.0, -5.0, "%") == f"-1{NBSP}pt"


def test_a_per_share_value_is_looked_for_with_two_decimals():
    assert value_to_pdf_figure(0.3, "USD per share") == "0.30"  # le rapport écrit « 0.30 »
    assert value_to_pdf_figure(8.89, "USD per share") == "8.89"
    assert value_to_pdf_figure(21.4, "%") == "21.4"
    assert value_to_pdf_figure(31657.0, "USD millions") == "31,657"


# --- Filtres ----------------------------------------------------------------------------------


def doc(name, company, year, kind="10-K"):
    return Document(name, company, year, kind)


CATALOG = [
    Company(
        "3M",
        (
            doc("3M_2018_10K", "3M", 2018),
            doc("3M_2022_10K", "3M", 2022),
            doc("3M_2022Q2_10Q", "3M", 2022, "10-Q"),
        ),
    ),
    Company("amd", (doc("amd_2022_10K", "amd", 2022),)),
    Company(
        "PEPSICO",
        (doc("PEPSICO_2021_10K", "PEPSICO", 2021), doc("PEPSICO_2022_10K", "PEPSICO", 2022)),
    ),
]


def test_company_names_are_sorted_ignoring_case():
    assert company_names(CATALOG) == ["3M", "amd", "PEPSICO"]


def test_years_and_types_follow_the_chosen_company():
    assert years_for(CATALOG) == [2018, 2021, 2022]
    assert years_for(CATALOG, "3M") == [2018, 2022]
    assert years_for(CATALOG, "3M", "10-Q") == [2022]
    assert years_for(CATALOG, "American Express") == []
    assert doc_types_for(CATALOG) == ["10-K", "10-Q"]
    assert doc_types_for(CATALOG, "AMD") == ["10-K"]  # AMD = amd : même société


@pytest.mark.parametrize(
    "filters, expected",
    [
        ({"company": "3M", "year": 2018, "doc_type": "10-K"}, ("3M", 2018, "10-K")),  # tout valide
        ({"company": "Inconnue", "year": 2022, "doc_type": "10-K"}, (None, 2022, "10-K")),
        ({"company": "amd", "year": 2018, "doc_type": None}, ("amd", None, None)),  # année absente
        ({"company": "amd", "year": None, "doc_type": "10-Q"}, ("amd", None, None)),  # type absent
        ({"company": "3M", "year": 2018, "doc_type": "10-Q"}, ("3M", None, "10-Q")),  # 10-Q : 2022
        ({}, (None, None, None)),
    ],
)
def test_filters_that_match_no_document_are_dropped(filters, expected):
    result = normalize_filters(filters, CATALOG)
    assert (result["company"], result["year"], result["doc_type"]) == expected


def test_filters_are_kept_when_there_is_no_catalog():
    """API arrêtée : on ne peut rien vérifier, on ne perd pas les filtres."""
    filters = {"company": "3M", "year": 2018, "doc_type": None}
    assert normalize_filters(filters, []) == filters


def test_documents_are_found_by_name_or_by_company_and_year():
    assert find_document(CATALOG, "3M_2022_10K").year == 2022
    assert find_document(CATALOG, "NOPE") is None
    assert find_document_for(CATALOG, "3M", 2022).doc_type == "10-K"  # le 10-K avant le 10-Q
    assert find_document_for(CATALOG, "3m", 2018).doc_name == "3M_2018_10K"
    assert find_document_for(CATALOG, "3M", 1999) is None


# --- Exemples et suggestions ------------------------------------------------------------------


def test_examples_cover_the_three_routes_with_documents_that_exist():
    simple, calcul, comparaison = build_examples(CATALOG)
    assert [e.route for e in (simple, calcul, comparaison)] == ["simple", "calcul", "comparaison"]
    # 3M et PEPSICO ont deux années ; à égalité, l'ordre alphabétique donne 3M
    assert (simple.company, simple.year) == ("3M", 2022)
    assert "3M" in simple.question and "2022" in simple.question
    assert (comparaison.company, comparaison.year) == ("3M", None)  # deux années : pas de filtre
    assert "entre FY2018 et FY2022" in comparaison.question  # écrites comme FinanceBench


def test_no_comparison_example_when_no_company_has_two_years():
    only = [Company("AMD", (doc("AMD_2022_10K", "AMD", 2022),))]
    assert [e.route for e in build_examples(only)] == ["simple", "calcul"]


def test_examples_fall_back_to_fixed_questions_without_a_catalog():
    assert build_examples([]) == list(FALLBACK_EXAMPLES)
    assert [e.route for e in FALLBACK_EXAMPLES] == ["simple", "calcul", "comparaison"]


def answer_about(company, year):
    cite = Citation(company, year, 42, f"{company}_{year}_10K")
    return Answer("Q", f"R [{company}, {year}, p. 42]", "simple", (cite,))


def test_follow_ups_compare_years_when_the_company_has_several():
    followups = build_followups(answer_about("3M", 2018), CATALOG)
    assert len(followups) == 3
    first = followups[0]
    assert first.route == "comparaison" and (first.company, first.year) == ("3M", None)
    assert "2018" in first.question and "2022" in first.question
    assert all(s.company == "3M" for s in followups)


def test_follow_ups_after_a_comparison_are_about_the_most_recent_year():
    """Une comparaison 2018 -> 2022 cite les deux années : on poursuit sur 2022, pas sur 2018."""
    older, newer = Citation("3M", 2018, 40, "3M_2018_10K"), Citation("3M", 2022, 42, "3M_2022_10K")
    for cites in ((older, newer), (newer, older)):  # l'ordre des citations n'y change rien
        answer = Answer("Q", "R [3M, 2018, p. 40] [3M, 2022, p. 42]", "comparaison", cites)
        simple = [s for s in build_followups(answer, CATALOG, limit=5) if s.route != "comparaison"]
        assert simple and all(s.year == 2022 for s in simple)


def test_follow_ups_for_a_single_year_company_stay_on_that_year():
    followups = build_followups(answer_about("amd", 2022), CATALOG)
    assert [s.route for s in followups] == ["calcul", "simple", "simple"]
    assert all((s.company, s.year) == ("amd", 2022) for s in followups)


def test_follow_ups_never_repeat_a_question_already_asked():
    first = build_followups(answer_about("amd", 2022), CATALOG)
    asked = [first[0].question.upper()]  # même question, autre casse
    again = build_followups(answer_about("amd", 2022), CATALOG, asked)
    assert first[0].question not in [s.question for s in again]


def test_no_follow_up_without_a_cited_answer():
    assert build_followups(None, CATALOG) == []
    assert build_followups(Answer("Q", "Rien trouvé.", "simple", ()), CATALOG) == []


def test_every_suggestion_takes_the_route_it_claims():
    """Les exemples et suggestions annoncent une route : l'agent doit vraiment la choisir."""
    pytest.importorskip("langgraph")
    from fri.agent.graph import classify_question

    suggestions = [
        *build_examples(CATALOG),
        *FALLBACK_EXAMPLES,
        *build_followups(answer_about("3M", 2018), CATALOG),
        *build_followups(answer_about("amd", 2022), CATALOG),
    ]
    for suggestion in suggestions:
        assert classify_question(suggestion.question) == suggestion.route, suggestion.question


def test_the_agent_reads_the_fiscal_years_of_the_comparison_example():
    """« FY2018 » et « FY2022 » : le routeur doit y lire 2018 et 2022, dans cet ordre."""
    pytest.importorskip("langgraph")
    from fri.agent.graph import find_years

    comparaison = build_examples(CATALOG)[2]
    assert find_years(comparaison.question) == [2018, 2022]
    assert find_years(FALLBACK_EXAMPLES[2].question) == [2018, 2022]
    # le chiffre « 3 » de « 3M » et les années ne sont pas pris pour des montants à surligner
    assert "<mark" not in highlight_figures(comparaison.question)
