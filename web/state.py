"""État de la session Streamlit : filtres, historique, question en attente, citation choisie.

Les filtres vivent dans un dictionnaire ordinaire de `st.session_state`, pas dans les widgets :
Streamlit oublie l'état d'un widget quand on change de page, pas celui-ci. Les widgets sont
recalés sur ce dictionnaire à chaque exécution (voir `ui.render_filters`).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import streamlit as st
from api_client import Answer, ApiError
from formatting import company_key, figures_by_citation, value_to_pdf_figure

FILTERS = "filters"
MESSAGES = "messages"
PENDING = "pending"
SELECTED = "selected"
PAGES = "pages"

EMPTY_FILTERS = {"company": None, "year": None, "doc_type": None}


@dataclass
class ChatMessage:
    role: str  # "user" | "assistant"
    text: str = ""  # la question posée (utilisateur)
    company: str | None = None  # filtres appliqués à cette question (utilisateur)
    year: int | None = None
    doc_type: str | None = None
    answer: Answer | None = None  # la réponse de l'agent (assistant)...
    error: ApiError | None = None  # ...ou l'erreur rencontrée
    figures: dict[tuple[str, int, int], tuple[str, ...]] = field(
        default_factory=dict
    )  # par citation


@dataclass(frozen=True)
class Selection:
    """La citation dont la page est affichée à droite."""

    message: int  # index du message dans l'historique
    citation: int  # index de la citation dans la réponse
    doc_name: str | None
    company: str
    year: int
    page: int
    figures: tuple[str, ...]  # les chiffres à surligner sur la page


def init() -> None:
    st.session_state.setdefault(FILTERS, dict(EMPTY_FILTERS))
    st.session_state.setdefault(MESSAGES, [])
    st.session_state.setdefault(PENDING, None)
    st.session_state.setdefault(SELECTED, None)


def filters() -> dict:
    return st.session_state[FILTERS]


def set_filters(values: dict) -> None:
    st.session_state[FILTERS] = {key: values.get(key) for key in EMPTY_FILTERS}


def messages() -> list[ChatMessage]:
    return st.session_state[MESSAGES]


def selected() -> Selection | None:
    return st.session_state[SELECTED]


def queue_question(
    question: str,
    company: str | None,
    year: int | None,
    doc_type: str | None = None,
    retry: bool = False,
) -> None:
    """Met une question en attente : la page Conversation la pose à l'agent.

    `retry` : la question est déjà dans l'historique (« Réessayer »), on ne la répète pas.
    """
    st.session_state[PENDING] = {
        "question": question,
        "company": company,
        "year": year,
        "doc_type": doc_type,
        "retry": retry,
        "shown": False,  # la question de l'utilisateur est-elle déjà dans l'historique ?
    }


def pending() -> dict | None:
    """La question en attente de réponse. Elle reste là tant que la réponse (ou l'erreur) n'est
    pas rangée dans l'historique : si un clic interrompt l'exécution pendant que l'agent
    travaille, la question suivante la reprend au lieu de la perdre."""
    return st.session_state[PENDING]


def clear_pending() -> None:
    st.session_state[PENDING] = None


def add_question(
    question: str, company: str | None, year: int | None, doc_type: str | None = None
) -> None:
    messages().append(ChatMessage("user", question, company, year, doc_type))


def _figures(answer: Answer) -> dict[tuple[str, int, int], tuple[str, ...]]:
    """Chiffres à surligner par citation : ceux du texte, ou les valeurs exactes d'une
    comparaison. Deux exercices lus sur la même page (2017 dans le 10-K 2018) : les deux valeurs
    sont surlignées sur cette page."""
    figures = figures_by_citation(answer.answer)
    if answer.comparison:
        exact: dict[tuple[str, int, int], tuple[str, ...]] = {}
        for value in (answer.comparison.year_a, answer.comparison.year_b):
            cite = value.citation
            key = (company_key(cite.company), cite.year, cite.page)
            figure = value_to_pdf_figure(value.value, value.unit)
            if figure not in exact.get(key, ()):
                exact[key] = (*exact.get(key, ()), figure)
        figures.update(exact)
    return figures


def add_answer(answer: Answer) -> None:
    """Ajoute la réponse et affiche tout de suite la page de sa première citation."""
    messages().append(ChatMessage("assistant", answer=answer, figures=_figures(answer)))
    if answer.citations:
        select_citation(len(messages()) - 1, 0)


def add_error(error: ApiError) -> None:
    messages().append(ChatMessage("assistant", error=error))


def select_citation(message_index: int, citation_index: int) -> None:
    message = messages()[message_index]
    if message.answer is None:
        return
    cite = message.answer.citations[citation_index]
    figures = message.figures.get((company_key(cite.company), cite.year, cite.page), ())
    st.session_state[SELECTED] = Selection(
        message_index, citation_index, cite.doc_name, cite.company, cite.year, cite.page, figures
    )


def asked_questions() -> list[str]:
    return [m.text for m in messages() if m.role == "user"]


def last_question() -> ChatMessage | None:
    return next((m for m in reversed(messages()) if m.role == "user"), None)


def reset_conversation() -> None:
    """« Nouvelle question » : on efface l'historique, pas les filtres."""
    st.session_state[MESSAGES] = []
    st.session_state[PENDING] = None
    st.session_state[SELECTED] = None
