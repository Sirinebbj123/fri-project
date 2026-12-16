"""État de la session Streamlit : filtres, historique, question en attente, citation choisie.

Les filtres vivent dans un dictionnaire ordinaire de `st.session_state`, pas dans les widgets :
Streamlit oublie l'état d'un widget quand on change de page, pas celui-ci. Les widgets sont
recalés sur ce dictionnaire à chaque exécution (voir `ui.render_filters`).
"""

from __future__ import annotations

import logging
import os
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import streamlit as st
from api_client import Answer, ApiError
from formatting import company_key, figures_by_citation, value_to_pdf_figure

FILTERS = "filters"
MESSAGES = "messages"
PENDING = "pending"
SELECTED = "selected"
PAGES = "pages"
HISTORY = "history"
CURRENT = "current_conversation"

logger = logging.getLogger("fri.web")

# L'historique est enregistré ici pour survivre à l'actualisation de la page et au redémarrage.
# data/ est ignoré par Git : l'historique reste sur le PC de chacun.
HISTORY_ENV = "FRI_HISTORY_FILE"
DEFAULT_HISTORY_FILE = Path(__file__).resolve().parents[1] / "data" / "history.pkl"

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
    if HISTORY not in st.session_state:
        st.session_state[HISTORY] = _load_history()
    st.session_state.setdefault(CURRENT, None)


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
    save_conversation()


def add_error(error: ApiError) -> None:
    messages().append(ChatMessage("assistant", error=error))
    save_conversation()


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


@dataclass
class Conversation:
    """Une conversation passée, listée dans la barre latérale."""

    id: int
    title: str  # la première question posée
    messages: list[ChatMessage]


def history_file() -> Path:
    return Path(os.environ.get(HISTORY_ENV) or DEFAULT_HISTORY_FILE)


def _load_history() -> list[Conversation]:
    """Lit l'historique enregistré ; un fichier absent ou illisible donne un historique vide."""
    path = history_file()
    if not path.exists():
        return []
    try:
        with path.open("rb") as f:
            saved = pickle.load(f)
        return [c for c in saved if isinstance(c, Conversation)]
    except Exception:  # fichier abîmé ou écrit par une ancienne version de l'interface
        logger.warning("Historique illisible, ignoré : %s", path, exc_info=True)
        return []


def _write_history() -> None:
    """Enregistre l'historique. Les messages d'erreur ne sont pas gardés : ils ne servent
    qu'au moment où ils arrivent (« Réessayer »)."""
    path = history_file()
    kept = [
        Conversation(c.id, c.title, [m for m in c.messages if m.error is None])
        for c in st.session_state[HISTORY]
    ]
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            pickle.dump(kept, f)
        tmp.replace(path)  # jamais un fichier à moitié écrit
    except Exception:  # disque plein, droits... : l'historique reste au moins dans la session
        logger.warning("Impossible d'enregistrer l'historique : %s", path, exc_info=True)


def history() -> list[Conversation]:
    """Les conversations gardées, la plus récente en premier."""
    return list(reversed(st.session_state[HISTORY]))


def current_conversation() -> int | None:
    return st.session_state[CURRENT]


def _title(question: str, size: int = 40) -> str:
    question = " ".join(question.split())
    return question if len(question) <= size else question[: size - 1].rstrip() + "…"


def save_conversation() -> None:
    """Range la conversation en cours dans l'historique (ou la met à jour si elle y est déjà)."""
    questions = asked_questions()
    if not questions:
        return
    saved: list[Conversation] = st.session_state[HISTORY]
    current = current_conversation()
    for conversation in saved:
        if conversation.id == current:
            conversation.messages = list(messages())
            _write_history()
            return
    new_id = max((c.id for c in saved), default=0) + 1
    saved.append(Conversation(new_id, _title(questions[0]), list(messages())))
    st.session_state[CURRENT] = new_id
    _write_history()


def open_conversation(conversation_id: int) -> None:
    """Rouvre une conversation de l'historique ; celle en cours y est rangée d'abord."""
    save_conversation()
    for conversation in st.session_state[HISTORY]:
        if conversation.id == conversation_id:
            st.session_state[MESSAGES] = list(conversation.messages)
            st.session_state[PENDING] = None
            st.session_state[SELECTED] = None
            st.session_state[CURRENT] = conversation_id
            return


def delete_conversation(conversation_id: int) -> None:
    """Supprime une conversation de l'historique (et du fichier). Si c'est celle qui est
    ouverte, la page repart vide, sans la réenregistrer."""
    saved: list[Conversation] = st.session_state[HISTORY]
    st.session_state[HISTORY] = [c for c in saved if c.id != conversation_id]
    if current_conversation() == conversation_id:
        st.session_state[MESSAGES] = []
        st.session_state[PENDING] = None
        st.session_state[SELECTED] = None
        st.session_state[CURRENT] = None
    _write_history()


def reset_conversation() -> None:
    """« Nouvelle question » : la conversation va dans l'historique, les filtres restent."""
    save_conversation()
    st.session_state[MESSAGES] = []
    st.session_state[PENDING] = None
    st.session_state[SELECTED] = None
    st.session_state[CURRENT] = None
