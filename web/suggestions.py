"""Filtres, exemples de questions et suggestions de suivi, calculés depuis le catalogue.

Fonctions pures, sans Streamlit : testables sans interface.

Les questions mêlent le français et le terme anglais du rapport entre parenthèses (« chiffre
d'affaires (total revenue) ») : les rapports FinanceBench sont en anglais et la recherche
retrouve mieux la bonne ligne du tableau avec le mot du rapport. L'exemple de comparaison écrit
ses années comme FinanceBench (« FY2017 ») : le routeur de l'agent les lit comme « 2017 ».
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from api_client import Answer, Company, Document
from formatting import company_key

DOC_TYPES_ORDER = ("10-K", "10-Q", "8-K", "earnings", "other")
Filters = dict[str, object]  # {"company": str | None, "year": int | None, "doc_type": str | None}


@dataclass(frozen=True)
class Suggestion:
    route: str  # simple | calcul | comparaison : la route que l'agent devrait prendre
    question: str
    company: str | None = None  # filtres à appliquer avec la question
    year: int | None = None


# Utilisés quand le catalogue n'est pas disponible (API arrêtée, index absent).
FALLBACK_EXAMPLES = (
    Suggestion(
        "simple", "Quel est le chiffre d'affaires (total revenue) de 3M en 2018 ?", "3M", 2018
    ),
    Suggestion(
        "calcul",
        "Quelle est la marge opérationnelle (operating margin) de 3M en 2018 ?",
        "3M",
        2018,
    ),
    Suggestion(
        "comparaison",
        "Comment le chiffre d'affaires (total revenue) de 3M a-t-il évolué entre FY2018 et "
        "FY2022 ?",
        "3M",
        None,
    ),
)


# --------------------------------------------------------------------------- #
# Filtres
# --------------------------------------------------------------------------- #


def _documents(
    companies: Sequence[Company],
    company: str | None = None,
    year: int | None = None,
    doc_type: str | None = None,
) -> list[Document]:
    key = company_key(company) if company else None
    return [
        doc
        for item in companies
        for doc in item.documents
        if (key is None or company_key(item.company) == key)
        and (year is None or doc.year == year)
        and (doc_type is None or doc.doc_type == doc_type)
    ]


def company_names(companies: Sequence[Company]) -> list[str]:
    return sorted({c.company for c in companies}, key=lambda name: (name.casefold(), name))


def years_for(
    companies: Sequence[Company], company: str | None = None, doc_type: str | None = None
) -> list[int]:
    """Années où il existe un document (de cette société et de ce type, si précisés)."""
    return sorted({d.year for d in _documents(companies, company=company, doc_type=doc_type)})


def doc_types_for(companies: Sequence[Company], company: str | None = None) -> list[str]:
    present = {d.doc_type for d in _documents(companies, company=company)}
    known = [t for t in DOC_TYPES_ORDER if t in present]
    return known + sorted(present - set(DOC_TYPES_ORDER))


def normalize_filters(filters: Filters, companies: Sequence[Company]) -> Filters:
    """Retire les filtres qui ne correspondent à aucun document (société > type > année).

    Sans catalogue (API arrêtée), les filtres sont gardés tels quels.
    """
    result: Filters = {
        "company": filters.get("company"),
        "year": filters.get("year"),
        "doc_type": filters.get("doc_type"),
    }
    if not companies:
        return result
    company, doc_type, year = result["company"], result["doc_type"], result["year"]
    if company is not None and company_key(str(company)) not in {
        company_key(c.company) for c in companies
    }:
        company = None
    if doc_type is not None and doc_type not in doc_types_for(companies, company):
        doc_type = None
    if year is not None and year not in years_for(companies, company, doc_type):
        year = None
    return {"company": company, "year": year, "doc_type": doc_type}


def find_document(companies: Sequence[Company], doc_name: str) -> Document | None:
    return next((d for d in _documents(companies) if d.doc_name == doc_name), None)


def find_document_for(companies: Sequence[Company], company: str, year: int) -> Document | None:
    """Le document d'une société et d'une année (le 10-K d'abord), si la citation n'a pas de nom."""
    docs = _documents(companies, company=company, year=year)
    docs.sort(
        key=lambda d: (
            DOC_TYPES_ORDER.index(d.doc_type) if d.doc_type in DOC_TYPES_ORDER else 99,
            d.doc_name,
        )
    )
    return docs[0] if docs else None


# --------------------------------------------------------------------------- #
# Exemples et suggestions
# --------------------------------------------------------------------------- #


def _simple(company: str, year: int) -> Suggestion:
    question = f"Quel est le chiffre d'affaires (total revenue) de {company} en {year} ?"
    return Suggestion("simple", question, company, year)


def _margin(company: str, year: int) -> Suggestion:
    question = f"Quelle est la marge opérationnelle (operating margin) de {company} en {year} ?"
    return Suggestion("calcul", question, company, year)


def _evolution(
    company: str, metric: str, first: int, second: int, fiscal: bool = False
) -> Suggestion:
    """`fiscal` : années écrites « FY2017 » (exercice fiscal), comme dans FinanceBench."""
    prefix = "FY" if fiscal else ""
    question = (
        f"Comment {metric} de {company} a-t-il évolué entre {prefix}{first} et {prefix}{second} ?"
    )
    return Suggestion("comparaison", question, company, None)  # deux années : pas de filtre d'année


def build_examples(companies: Sequence[Company]) -> list[Suggestion]:
    """Trois questions, une par route de l'agent (simple, calcul, comparaison), qui existent
    vraiment dans l'index : la société qui a le plus d'années, puis une société à deux années."""
    if not companies:
        return list(FALLBACK_EXAMPLES)
    candidates = [(c, years_for([c])) for c in companies]
    candidates = [(c, years) for c, years in candidates if years]
    candidates.sort(key=lambda item: (-len(item[1]), item[0].company.casefold()))
    if not candidates:
        return list(FALLBACK_EXAMPLES)
    best, years = candidates[0]
    examples = [_simple(best.company, years[-1]), _margin(best.company, years[-1])]
    for company, company_years in candidates:
        if len(company_years) >= 2:
            first, second = company_years[-2], company_years[-1]
            metric = "le chiffre d'affaires (total revenue)"
            examples.append(_evolution(company.company, metric, first, second, fiscal=True))
            break
    return examples


def build_followups(
    answer: Answer | None,
    companies: Sequence[Company],
    asked: Sequence[str] = (),
    limit: int = 3,
) -> list[Suggestion]:
    """Questions de suivi sur la société et l'année de la réponse, sans répéter une question.

    Une comparaison cite deux années : les suggestions portent sur la plus récente.
    """
    if answer is None or not answer.citations:
        return []
    latest = max(answer.citations, key=lambda cite: cite.year)
    company, year = latest.company, latest.year
    suggestions = [
        _margin(company, year),
        Suggestion(
            "simple",
            f"Quel est le résultat net (net income) de {company} en {year} ?",
            company,
            year,
        ),
        Suggestion(
            "simple",
            f"Quelles sont les dépenses d'investissement (capital expenditure) de {company} "
            f"en {year} ?",
            company,
            year,
        ),
    ]
    years = years_for(companies, company)
    if len(years) >= 2:
        other = next((y for y in reversed(years) if y != year), years[-1])
        first, second = sorted((other, year))
        metric = "le résultat net (net income)"
        suggestions.insert(0, _evolution(company, metric, first, second))
    done = {question.casefold().strip() for question in asked}
    return [s for s in suggestions if s.question.casefold() not in done][:limit]
