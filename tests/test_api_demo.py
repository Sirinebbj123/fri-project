"""Tests de la démonstration hors ligne (`fri.api.demo`) : rapports générés, passages, faux LLM.

Rien n'est simulé sauf le modèle de langage : ce sont le vrai graphe de l'agent, la vraie API et
de vrais PDF. On vérifie surtout que la démonstration reste cohérente de bout en bout : chaque
question que l'interface propose reçoit une réponse citée, sur la route annoncée, et le chiffre
cité est bien sur la page citée (donc surlignable).
"""

import json
import sys
from pathlib import Path

import pytest

pymupdf = pytest.importorskip("pymupdf")
pytest.importorskip("fastapi")
pytest.importorskip("httpx")  # requis par le TestClient de Starlette
pytest.importorskip("langgraph")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "web"))

import api_client  # noqa: E402
import formatting  # noqa: E402
import suggestions  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from fri import config  # noqa: E402
from fri.agent import prompts  # noqa: E402
from fri.agent.citations import format_context  # noqa: E402
from fri.agent.graph import classify_question  # noqa: E402
from fri.api import catalog, demo, main, pdf_pages  # noqa: E402
from fri.ingestion.indexer import MANIFEST, read_manifest  # noqa: E402
from fri.mcp_server import tools  # noqa: E402
from fri.schemas import SearchResult  # noqa: E402

PNG = b"\x89PNG"


@pytest.fixture
def client(tmp_path, monkeypatch):
    """La vraie API, branchée sur la démonstration (dossier temporaire, sans pause)."""
    monkeypatch.setattr(config, "settings", config.settings)  # remis en place à la fin du test
    catalog.clear_cache()
    pdf_pages.clear_cache()
    demo.install(tmp_path)
    yield TestClient(main.app)
    tools.set_retriever(None)
    main.set_graph(None)
    catalog.clear_cache()
    pdf_pages.clear_cache()


def ask(client, question, company=None, year=None, doc_type=None):
    payload = {"question": question, "company": company, "year": year, "doc_type": doc_type}
    reply = client.post("/ask", json=payload)
    assert reply.status_code == 200, reply.text
    return reply.json()


def page_png(client, cite, highlight=None):
    params = {"doc_name": cite["doc_name"], "page": cite["page"], "highlight": highlight}
    reply = client.get("/page", params=params)
    assert reply.status_code == 200, reply.text
    return reply.content


# --- Le faux modèle reste branché sur les prompts de l'agent -------------------------------------


def test_the_phrases_the_fake_model_looks_for_are_still_in_the_agent_prompts():
    """Si l'agent change ses prompts, ce test le dit : la démonstration ne se tairait pas."""
    assert demo.COMPARE_MARKER in prompts.COMPARE_PARAMS_PROMPT
    assert demo.METRIC_MARKER in prompts.METRIC_PROMPT
    assert demo.CALC_MARKER in prompts.CALC_INSTRUCTIONS
    others = prompts.ANSWER_PROMPT + prompts.SYSTEM_PROMPT + prompts.CALC_INSTRUCTIONS
    assert demo.COMPARE_MARKER not in others + prompts.METRIC_PROMPT
    assert demo.METRIC_MARKER not in others + prompts.COMPARE_PARAMS_PROMPT
    # l'exercice demandé à l'extracteur : le faux modèle y lit la colonne à prendre
    asked = prompts.METRIC_PROMPT.format(context="", metric="m", company="c", year=2017)
    assert demo._METRIC_YEAR.search(asked)["year"] == "2017"


# --- Les rapports générés -----------------------------------------------------------------------


def test_the_corpus_is_an_index_the_api_can_read(tmp_path):
    root = demo.write_corpus(tmp_path)
    manifest = read_manifest(root / "index")  # vérifie aussi la version de l'index
    assert manifest["documents"] == sorted(demo.DOC_NAMES)
    assert (manifest["n_documents"], manifest["n_chunks"]) == (7, len(demo.demo_chunks()))
    assert json.loads((root / "index" / MANIFEST).read_text(encoding="utf-8"))["demo"] is True
    for report in demo.REPORTS:
        with pymupdf.open(root / "pdfs" / f"{report.doc_name}.pdf") as doc:
            assert doc.page_count == report.pages
            assert max(s.page for s in report.statements) <= report.pages


def test_every_page_says_it_was_generated_for_the_demonstration(tmp_path):
    """Jamais un faux rapport pris pour un vrai : la mention est sur chaque page."""
    root = demo.write_corpus(tmp_path)
    with pymupdf.open(root / "pdfs" / "3M_2018_10K.pdf") as doc:
        assert all("démonstration" in page.get_text() for page in doc)


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    return demo.write_corpus(tmp_path_factory.mktemp("demo"))


@pytest.mark.parametrize("chunk", demo.demo_chunks(), ids=lambda chunk: chunk.id)
def test_the_figure_of_every_passage_is_printed_once_on_its_page(corpus, chunk):
    meta = chunk.metadata
    amount = demo._AMOUNT.search(chunk.text)["number"]
    with pymupdf.open(corpus / "pdfs" / f"{meta.doc_name}.pdf") as doc:
        words = [tuple(w[:5]) for w in doc[meta.page - 1].get_text("words")]
    assert len(pdf_pages.highlight_rects(words, amount)) == 1
    # les exercices précédents du passage sont les autres colonnes de la même ligne
    for earlier in demo._EARLIER.finditer(chunk.text):
        assert pdf_pages.highlight_rects(words, earlier["number"]), earlier["number"]


def test_the_passages_carry_the_quarter_and_the_earlier_years():
    chunks = {chunk.id: chunk for chunk in demo.demo_chunks()}
    annual = chunks["3M_2018_10K-p42-revenue"]
    assert annual.metadata.quarter is None and annual.metadata.doc_type == "10-K"
    assert "in 2018 was $32,765 million (2017: $31,657 million; 2016: $30,109 million)" in (
        annual.text
    )
    quarterly = chunks["AMD_2022Q2_10Q-p4-revenue"]
    assert (quarterly.metadata.quarter, quarterly.metadata.doc_type) == (2, "10-Q")
    assert "in the second quarter of 2022 was $6,550 million." in quarterly.text  # rien d'autre
    assert "$8.89 per share (2017: $7.93 per share" in chunks["3M_2018_10K-p42-eps"].text


def test_a_page_of_a_statement_is_laid_out_like_one(corpus):
    """Libellé à gauche, valeurs alignées à droite, les années en en-tête de colonnes."""
    with pymupdf.open(corpus / "pdfs" / "3M_2018_10K.pdf") as doc:
        words = doc[41].get_text("words")
    rows = {}
    for word in words:  # (x0, y0, x1, y1, texte, ...)
        rows.setdefault(round(word[1]), []).append((word[0], word[4]))
    line = next(r for r in rows.values() if r[0][1] == "Net" and r[1][1] == "sales")
    assert [text for _, text in sorted(line)][-3:] == ["$32,765", "$31,657", "$30,109"]


def test_rows_reads_a_hand_written_table():
    table = demo.rows("""
Net sales          | $1 | $2 | $3 | bold revenue
  Cost of sales    | 4  | 5  | 6  |
Cash flows         |    |    |    | bold
""")
    first, second, third = table
    assert (first.label, first.values, first.bold, first.indent, first.kind) == (
        "Net sales",
        ("$1", "$2", "$3"),
        True,
        0,
        "revenue",
    )
    assert (second.label, second.indent, second.bold, second.kind) == (
        "Cost of sales",
        1,
        False,
        None,
    )
    assert (third.values, third.bold) == ((), True)
    assert first.amount == "1" and demo.rows("x | $ 5,349 | | | ")[0].amount == "5,349"
    assert demo.rows("x | (1,577) | | | capex")[0].amount == "1,577"


def test_rows_refuses_an_unknown_flag():
    with pytest.raises(ValueError, match="Drapeau inconnu"):
        demo.rows("Net sales | 1 | 2 | 3 | bold revnue")


# --- Les routes de l'agent ----------------------------------------------------------------------


def test_the_api_reports_the_demo_index(client):
    health = client.get("/health").json()
    assert (health["status"], health["index_loaded"]) == ("ok", True)
    assert (health["documents"], health["chunks"]) == (7, len(demo.demo_chunks()))
    names = {
        c["company"]: [(d["year"], d["doc_type"], d["quarter"]) for d in c["documents"]]
        for c in client.get("/companies").json()
    }
    assert names == {
        "3M": [(2017, "10-K", None), (2018, "10-K", None)],
        "AMD": [(2021, "10-K", None), (2022, "10-K", None), (2022, "10-Q", 2)],
        "APPLE": [(2021, "10-K", None), (2022, "10-K", None)],
    }


def test_a_simple_question_is_answered_with_its_page(client):
    reply = ask(
        client, "Quel est le chiffre d'affaires (total revenue) de 3M en 2018 ?", "3M", 2018
    )
    assert reply["route"] == "simple"
    assert f"32{demo._NBSP}765 millions de dollars [3M, 2018, p. 42]" in reply["answer"]
    assert [(c["company"], c["year"], c["page"], c["doc_name"]) for c in reply["citations"]] == [
        ("3M", 2018, 42, "3M_2018_10K")
    ]


def test_a_margin_is_calculated_from_two_lines_of_the_same_page(client):
    question = "Quelle est la marge opérationnelle (operating margin) de 3M en 2018 ?"
    reply = ask(client, question, "3M", 2018)
    assert reply["route"] == "calcul"
    text = reply["answer"]
    assert f"7{demo._NBSP}207 / 32{demo._NBSP}765 = 22,0{demo._NBSP}%" in text
    assert text.count("[3M, 2018, p. 42]") == 2 and len(reply["citations"]) == 1  # une seule page
    figures = formatting.figures_by_citation(text)[("3m", 2018, 42)]
    assert figures == ("7,207", "32,765")  # les deux lignes à surligner sur la page


def test_a_comparison_gives_both_values_the_delta_and_the_pages(client):
    question = (
        "Comment le chiffre d'affaires (total revenue) de 3M a-t-il évolué entre 2017 et 2018 ?"
    )
    reply = ask(client, question, "3M")
    assert reply["route"] == "comparaison"
    comparison = reply["comparison"]
    assert (comparison["year_a"]["value"], comparison["year_b"]["value"]) == (31657, 32765)
    assert comparison["delta"] == 1108 and comparison["pct_change"] == pytest.approx(3.5, abs=0.05)
    assert [(c["year"], c["page"]) for c in reply["citations"]] == [(2017, 40), (2018, 42)]


# --- Ce que les corrections de l'agent et du retrieval changent ----------------------------------


@pytest.mark.parametrize("years", ["FY2017 et FY2018", "FY17 et FY18", "fiscal 2017 et FY 2018"])
def test_fiscal_years_are_read_as_years_by_the_router(client, years):
    """« FY2017 » : avant la correction du routeur, la question partait en « calcul »."""
    question = f"Comment le chiffre d'affaires (total revenue) de 3M a-t-il évolué entre {years} ?"
    reply = ask(client, question, "3M")
    assert reply["route"] == "comparaison" and reply["comparison"]["delta"] == 1108
    assert [(c["year"], c["page"]) for c in reply["citations"]] == [(2017, 40), (2018, 42)]


def test_a_company_written_with_its_legal_form_is_still_found(client):
    reply = ask(client, "Quel est le résultat net (net income) en 2018 ?", "3M Company", 2018)
    assert f"5{demo._NBSP}349 millions de dollars [3M, 2018, p. 42]" in reply["answer"]


def test_a_per_share_value_keeps_its_unit_and_its_decimals(client):
    question = (
        "Comment le bénéfice par action (diluted EPS) de 3M a-t-il évolué entre FY2017 et FY2018 ?"
    )
    reply = ask(client, question, "3M")
    comparison = reply["comparison"]
    first, second = comparison["year_a"], comparison["year_b"]
    assert (first["value"], first["unit"]) == (7.93, "USD per share")
    assert (second["value"], second["unit"]) == (8.89, "USD per share")
    assert comparison["delta"] == pytest.approx(0.96)
    assert "7,93 USD per share en 2017" in reply["answer"]  # pas « 8 USD millions »
    answer = api_client.Answer.from_json(reply)
    assert formatting.format_amount(second["value"], second["unit"]) == f"8,89{demo._NBSP}$"
    figure = formatting.value_to_pdf_figure(second["value"], second["unit"])
    assert figure == "8.89"
    cite = reply["citations"][1]
    assert page_png(client, cite, figure) != page_png(client, cite)  # surligné sur la page
    assert answer.comparison.year_b.unit == "USD per share"


def test_a_per_share_question_is_a_lookup_even_on_the_calcul_route(client):
    """« par action » est un mot de calcul pour le routeur : la valeur est quand même lue."""
    question = "Quel est le bénéfice par action (diluted EPS) d'Apple en 2022 ?"
    reply = ask(client, question, "APPLE", 2022)
    assert reply["route"] == "calcul"
    assert "est de 6,11 dollars par action [APPLE, 2022, p. 28]" in reply["answer"]


def test_a_year_without_report_is_read_in_the_next_report(client):
    """Pas de rapport 3M 2016 dans l'index : 2016 est lu dans le 10-K 2017, qui le donne aussi.

    La citation pointe le rapport réellement lu, et l'interface surligne les deux valeurs sur
    cette page.
    """
    question = (
        "Comment le chiffre d'affaires (total revenue) de 3M a-t-il évolué entre 2016 et 2017 ?"
    )
    reply = ask(client, question, "3M")
    assert reply["route"] == "comparaison"
    first, second = reply["comparison"]["year_a"], reply["comparison"]["year_b"]
    assert (first["year"], first["value"]) == (2016, 30109)  # l'exercice demandé...
    assert (first["citation"]["year"], first["citation"]["page"]) == (2017, 40)  # ...lu en 2017
    assert (second["year"], second["value"], second["citation"]["page"]) == (2017, 31657, 40)
    assert reply["comparison"]["delta"] == 1548

    answer = api_client.Answer.from_json(reply)
    assert [c.label for c in answer.citations] == ["[3M, 2017, p. 40]"]  # une seule, pas deux
    cite = reply["citations"][0]
    plain = page_png(client, cite)
    for value in (first, second):
        figure = formatting.value_to_pdf_figure(value["value"], value["unit"])
        assert page_png(client, cite, figure) != plain, figure


def test_a_year_missing_from_every_report_falls_back_to_a_cited_answer(client):
    question = "Comment le chiffre d'affaires de 3M a-t-il évolué entre 2012 et 2018 ?"
    reply = ask(client, question, "3M")
    assert reply["route"] == "comparaison" and reply["comparison"] is None
    assert reply["citations"]  # le RAG classique a pris le relais


# --- Le filtre « type de document » -------------------------------------------------------------

REVENUE_AMD = "Quel est le chiffre d'affaires (total revenue) d'AMD en 2022 ?"


def test_the_quarterly_report_answers_only_when_it_is_asked_for(client):
    annual = f"23{demo._NBSP}601 millions de dollars [AMD, 2022, p. 51]"
    quarterly = f"6{demo._NBSP}550 millions de dollars [AMD, 2022, p. 4]"

    everything = ask(client, REVENUE_AMD, "AMD", 2022)
    assert annual in everything["answer"]  # sans filtre : l'exercice, pas le trimestre
    only_annual = ask(client, REVENUE_AMD, "AMD", 2022, "10-K")
    assert annual in only_annual["answer"]
    assert [c["doc_name"] for c in only_annual["citations"]] == ["AMD_2022_10K"]

    only_quarterly = ask(client, REVENUE_AMD, "AMD", 2022, "10-Q")
    assert (
        quarterly in only_quarterly["answer"] and "au 2e trimestre 2022" in only_quarterly["answer"]
    )
    assert [c["doc_name"] for c in only_quarterly["citations"]] == ["AMD_2022Q2_10Q"]
    cite = only_quarterly["citations"][0]
    assert page_png(client, cite, "6,550") != page_png(client, cite)


def test_a_document_type_without_report_finds_nothing(client):
    reply = ask(client, "Quel est le chiffre d'affaires de 3M en 2018 ?", "3M", 2018, "10-Q")
    assert reply["answer"] == prompts.NO_RESULT_ANSWER and reply["citations"] == []


def test_a_comparison_reads_annual_reports_not_the_quarter(client):
    """`compare_years` préfère le 10-K quand l'année a aussi un 10-Q."""
    question = (
        "Comment le chiffre d'affaires (total revenue) d'AMD a-t-il évolué entre 2021 et 2022 ?"
    )
    reply = ask(client, question, "AMD")
    assert reply["comparison"]["year_b"]["value"] == 23601
    assert [c["doc_name"] for c in reply["citations"]] == ["AMD_2021_10K", "AMD_2022_10K"]


def test_a_margin_with_the_quarterly_filter_stays_inside_the_quarter(client):
    question = "Quelle est la marge opérationnelle (operating margin) d'AMD en 2022 ?"
    reply = ask(client, question, "AMD", 2022, "10-Q")
    assert f"526 / 6{demo._NBSP}550 = 8,0{demo._NBSP}%" in reply["answer"]
    assert "au 2e trimestre 2022" in reply["answer"]


@pytest.mark.parametrize(
    "question, company, year, expected",
    [
        (
            "Quelles sont les dépenses d'investissement (capital expenditure) de 3M en 2018 ?",
            "3M",
            2018,
            f"1{demo._NBSP}577 millions de dollars [3M, 2018, p. 58]",
        ),
        (
            "Quel est le résultat net (net income) de 3M en 2018 ?",
            "3M",
            2018,
            f"5{demo._NBSP}349 millions de dollars [3M, 2018, p. 42]",
        ),
        (
            "Quel est le résultat d'exploitation (operating income) d'AMD en 2022 ?",
            "AMD",
            2022,
            f"1{demo._NBSP}264 millions de dollars [AMD, 2022, p. 51]",
        ),
        (
            "Quelle est la marge nette (net margin) d'Apple en 2022 ?",
            "APPLE",
            2022,
            f"25,3{demo._NBSP}%",
        ),
        ("Quelle est la marge opérationnelle de AMD en 2022 ?", "AMD", 2022, f"5,4{demo._NBSP}%"),
        ("Quelle est la marge opérationnelle de APPLE en 2021 ?", None, None, f"29,8{demo._NBSP}%"),
        (
            "Quelle part (en %) du chiffre d'affaires les dépenses d'investissement de 3M "
            "représentent-elles en 2018 ?",
            "3M",
            2018,
            f"4,8{demo._NBSP}%",
        ),
        (
            "Quelle part du chiffre d'affaires, en taux, les dépenses d'investissement "
            "de 3M représentent-elles en 2018 ?",
            "3M",
            2018,
            f"4,8{demo._NBSP}%",
        ),
    ],
)
def test_other_questions_of_the_demo(client, question, company, year, expected):
    reply = ask(client, question, company, year)
    assert expected in reply["answer"] and reply["citations"], reply


@pytest.mark.parametrize(
    "company, metric, first, second, delta",
    [
        ("3M", "résultat net (net income)", 2017, 2018, 491),
        ("AMD", "chiffre d'affaires (total revenue)", 2021, 2022, 7167),
        ("APPLE", "résultat d'exploitation (operating income)", 2021, 2022, 10488),
        ("AMD", "dépenses d'investissement (capital expenditure)", 2021, 2022, 149),
    ],
)
def test_every_company_can_be_compared_between_its_two_years(
    client, company, metric, first, second, delta
):
    question = f"Comment le {metric} de {company} a-t-il évolué entre {first} et {second} ?"
    reply = ask(client, question, company)
    assert reply["route"] == "comparaison" and reply["comparison"]["delta"] == delta


def test_the_company_is_read_from_the_question_when_there_is_no_filter(client):
    reply = ask(client, "Comment le chiffre d'affaires d'Apple a-t-il évolué entre 2021 et 2022 ?")
    assert reply["route"] == "comparaison" and reply["comparison"]["company"] == "APPLE"


def test_what_the_demo_cannot_answer_is_said_plainly(client):
    unsupported = ask(client, "Quelle est la dette de 3M en 2018 ?", "3M", 2018)
    assert unsupported["answer"] == demo.UNSUPPORTED and unsupported["citations"] == []
    ratio = ask(client, "Quel est le ratio d'endettement de 3M en 2018 ?", "3M", 2018)
    assert ratio["route"] == "calcul" and ratio["answer"] == demo.UNSUPPORTED
    nothing = ask(client, "Quelle est la capitale de la France ?")
    assert nothing["answer"] == prompts.NO_RESULT_ANSWER and nothing["citations"] == []
    other_year = ask(client, "Quelle est la marge nette d'AMD en 2018 ?", "AMD", 2018)
    assert other_year["answer"] == prompts.NO_RESULT_ANSWER  # pas de rapport AMD 2018


def test_a_margin_never_mixes_two_reports(client):
    """Sans filtre, les passages de plusieurs sociétés et années arrivent ensemble : le
    résultat d'exploitation et le chiffre d'affaires viennent du même rapport."""
    question = "Quelle marge opérationnelle (operating income sur total revenue) ?"
    reply = ask(client, question)
    assert reply["route"] == "calcul"
    assert [(c["company"], c["year"]) for c in reply["citations"]] == [("3M", 2017)]
    assert f"24,3{demo._NBSP}%" in reply["answer"]  # 7 692 / 31 657, tous deux de 3M en 2017


# --- Ce que l'interface propose marche dans la démonstration --------------------------------------


def catalog_of(client):
    return [api_client.Company.from_json(c) for c in client.get("/companies").json()]


def proposed_questions(client):
    """Les exemples de l'accueil, puis les suggestions de suivi de chaque réponse."""
    companies = catalog_of(client)
    proposed = list(suggestions.build_examples(companies))
    for company in companies:
        for year in suggestions.years_for(companies, company.company):
            cite = api_client.Citation(company.company, year, 1, f"{company.company}_{year}_10K")
            answer = api_client.Answer("Q", "R", "simple", (cite,))
            proposed += suggestions.build_followups(answer, companies, limit=5)
    return proposed


def test_every_example_and_follow_up_gets_a_cited_answer_on_the_route_it_claims(client):
    proposed = proposed_questions(client)
    assert len(proposed) >= 20  # trois exemples et cinq suggestions par société et par année
    for item in proposed:
        assert classify_question(item.question) == item.route, item.question
        reply = ask(client, item.question, item.company, item.year)
        assert reply["route"] == item.route, item.question
        assert reply["citations"], f"réponse sans source : {item.question}\n{reply['answer']}"
        assert reply["answer"] not in (demo.UNSUPPORTED, demo.NOT_FOUND), item.question


def test_the_figure_cited_in_every_answer_is_printed_on_the_cited_page(client):
    """Le surlignage retrouve toujours le chiffre cité : la page change quand on le demande."""
    checked = 0
    for item in proposed_questions(client):
        reply = ask(client, item.question, item.company, item.year)
        answer = api_client.Answer.from_json(reply)
        by_citation = formatting.figures_by_citation(answer.answer)
        if answer.comparison:  # le même choix que l'interface : les valeurs exactes
            for value in (answer.comparison.year_a, answer.comparison.year_b):
                cite = value.citation
                key = (formatting.company_key(cite.company), cite.year, cite.page)
                by_citation[key] = (formatting.value_to_pdf_figure(value.value, value.unit),)
        for cite in reply["citations"]:
            key = (formatting.company_key(cite["company"]), cite["year"], cite["page"])
            figures = by_citation.get(key)
            assert figures, f"aucun chiffre avant la citation {key} : {answer.answer}"
            plain = page_png(client, cite)
            for figure in figures:  # chacun marque la page, seul
                marked = page_png(client, cite, figure)
                assert marked.startswith(PNG) and marked != plain, (item.question, figure)
            checked += 1
    assert checked >= 20


# --- L'évaluation (rôle 3) peut passer par /ask --------------------------------------------------


def test_the_evaluation_can_judge_answers_that_come_from_the_api(client):
    """`evaluation.generation_eval` prend n'importe quel agent `(question, société, année)` :
    ici, un agent qui appelle `POST /ask`. La route et les citations de l'API suffisent pour
    l'exactitude et les citations ; seule la fidélité demande les passages, que /ask ne renvoie
    pas."""
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    from evaluation.dataset import EvalItem
    from evaluation.generation_eval import evaluate_item
    from fri.schemas import Citation

    def agent(question, company, year):
        reply = ask(client, question, company, year)
        citations = [Citation(**cite) for cite in reply["citations"]]
        return reply["answer"], citations, reply["route"] or "", []

    judge = FakeListChatModel(responses=['{"correct": true, "faithful": true, "reason": "ok"}'])
    simple = EvalItem(
        id="capex",
        question="What is the FY2018 capital expenditure amount (in USD millions) for 3M?",
        answer="$1,577 million",
        company="3M",
        doc_name="3M_2018_10K",
        year=2018,
        evidence_pages=[58],
    )
    row = evaluate_item(simple, agent, judge, use_filters=True)
    assert (row["route"], row["correct"], row["cites_evidence"]) == ("simple", 1, 1)
    assert row["citation_precision"] == 1.0 and row["citations"] == "[3M, 2018, p. 58]"

    two_years = EvalItem(
        id="growth",
        question="What is the change in total revenue between FY2017 and FY2018 for 3M?",
        answer="$1,108 million",
        company="3M",
        doc_name="3M_2018_10K",
        year=2018,
        evidence_pages=[42],
    )
    row = evaluate_item(two_years, agent, judge, use_filters=True)
    assert row["route"] == "comparaison"  # « FY2017 » et « FY2018 » : deux années pour le routeur
    assert row["cites_evidence"] == 1 and "1 108" in row["predicted"]


# --- Le faux modèle, seul -----------------------------------------------------------------------


def passages(*kinds_and_docs):
    """Des SearchResult comme ceux de l'index de démonstration, pour fabriquer des prompts."""
    wanted = set(kinds_and_docs)
    return [
        SearchResult(chunk=chunk, score=1.0)
        for chunk in demo.demo_chunks()
        if (chunk.metadata.doc_name, chunk.id.rsplit("-", 1)[1]) in wanted
    ]


def test_the_fake_model_accepts_a_plain_string_and_chat_messages():
    model = demo.DemoChatModel()
    prompt = prompts.COMPARE_PARAMS_PROMPT.format(question="Évolution du résultat net de 3M ?")
    expected = {"company": "3M", "metric": "net income"}
    assert json.loads(model.invoke(prompt).content) == expected
    from langchain_core.messages import HumanMessage

    assert json.loads(model.invoke([HumanMessage(prompt)]).content) == expected


def test_the_fake_model_says_null_when_the_company_or_the_metric_is_unknown():
    model = demo.DemoChatModel()
    prompt = prompts.COMPARE_PARAMS_PROMPT.format(question="Et la dette de Microsoft ?")
    assert json.loads(model.invoke(prompt).content) == {"company": None, "metric": None}


def test_the_fake_model_finds_a_value_in_the_passages_or_says_null():
    model = demo.DemoChatModel()
    context = format_context(passages(("3M_2018_10K", "revenue"), ("3M_2018_10K", "net_income")))
    ask_for = prompts.METRIC_PROMPT.format

    found = model.invoke(ask_for(context=context, metric="net income", company="3M", year=2018))
    assert json.loads(found.content) == {"value": 5349.0, "unit": "USD millions", "passage": 2}
    missing = model.invoke(ask_for(context=context, metric="goodwill", company="3M", year=2018))
    assert json.loads(missing.content)["value"] is None


def test_the_fake_model_reads_the_column_of_the_year_it_is_asked():
    """Le 10-K 2018 donne aussi 2017 et 2016 ; un trimestre n'est jamais un exercice."""
    model = demo.DemoChatModel()
    ask_for = prompts.METRIC_PROMPT.format
    context = format_context(passages(("3M_2018_10K", "revenue"), ("3M_2018_10K", "eps")))

    def value(metric, year, context=context):
        reply = model.invoke(ask_for(context=context, metric=metric, company="3M", year=year))
        return json.loads(reply.content)

    assert value("total revenue", 2018)["value"] == 32765.0
    assert value("total revenue", 2017)["value"] == 31657.0
    assert value("total revenue", 2016)["value"] == 30109.0
    assert value("total revenue", 2015)["value"] is None  # pas dans ce rapport
    per_share = value("diluted earnings per share", 2017)
    assert per_share == {"value": 7.93, "unit": "USD per share", "passage": 2}
    quarter = format_context(passages(("AMD_2022Q2_10Q", "revenue")))
    assert value("total revenue", 2022, quarter)["value"] is None


def test_the_fake_model_pauses_like_a_real_one_when_asked(monkeypatch):
    pauses = []
    monkeypatch.setattr(demo.time, "sleep", pauses.append)
    demo.DemoChatModel().invoke("Question")
    demo.DemoChatModel(delay=0.25).invoke("Question")
    assert pauses == [0.25]  # pas de pause par défaut : les tests restent rapides


def test_french_numbers_and_elisions():
    assert demo._fr(32765) == f"32{demo._NBSP}765"
    assert demo._fr(22.0, 1) == "22,0"
    assert [demo._de(name) for name in ("3M", "AMD", "APPLE", "Apple")] == [
        "de 3M",
        "d'AMD",
        "d'Apple",
        "d'Apple",
    ]


# --- Mise en route ------------------------------------------------------------------------------


def test_create_app_takes_its_folder_and_its_pause_from_the_environment(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "settings", config.settings)
    monkeypatch.setenv(demo.ENV_DIR, str(tmp_path / "chosen"))
    monkeypatch.setenv(demo.ENV_DELAY, "0")
    try:
        assert demo.create_app() is main.app
        assert (tmp_path / "chosen" / "index" / MANIFEST).is_file()
        assert (tmp_path / "chosen" / "pdfs" / "3M_2018_10K.pdf").is_file()
    finally:
        tools.set_retriever(None)
        main.set_graph(None)
        catalog.clear_cache()


def test_installing_twice_is_harmless(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "settings", config.settings)
    try:
        demo.install(tmp_path)
        demo.install(tmp_path)
        assert len(list((tmp_path / "pdfs").glob("*.pdf"))) == 7
    finally:
        tools.set_retriever(None)
        main.set_graph(None)
