"""Page Conversation : l'historique des réponses à gauche, la page du rapport cité à droite."""

from __future__ import annotations

import logging

import api_client
import state
import streamlit as st
import suggestions
import ui
from api_client import Answer, ApiError
from formatting import highlight_figures, plain_markdown

logger = logging.getLogger("fri.web")

EMPTY = (
    '<div class="placeholder">Aucune question pour le moment. Posez-en une ci-dessous, ou '
    "choisissez un exemple depuis l'accueil.</div>"
)


def _ask(pending: dict) -> Answer | ApiError:
    """La réponse de l'agent, ou l'erreur à montrer. Ne lève jamais d'erreur ordinaire."""
    try:
        return api_client.ask(
            pending["question"], pending["company"], pending["year"], pending.get("doc_type")
        )
    except ApiError as error:
        return error
    except Exception:  # l'interface ne doit jamais planter, quoi qu'il arrive
        logger.exception("Erreur inattendue pendant la question")
        return ApiError("server", "Une erreur inattendue est survenue pendant la question.")


def _answer(pending: dict) -> None:
    """Pose la question à l'agent ; la réponse (ou l'erreur) rejoint l'historique."""
    with st.chat_message("assistant"):
        with st.status("L'agent cherche les passages, puis rédige la réponse...") as status:
            outcome = _ask(pending)
            ui.note_api_result(outcome)
            state.clear_pending()  # seulement maintenant : une exécution interrompue la reprend
            if isinstance(outcome, ApiError):
                status.update(label="La question n'a pas abouti", state="error", expanded=False)
                state.add_error(outcome)
            else:
                status.update(label="Réponse prête", state="complete", expanded=False)
                state.add_answer(outcome)
    st.rerun()


def _retry(index: int) -> None:
    """Retire l'erreur et repose la dernière question, sans la répéter dans l'historique."""
    messages = state.messages()
    asked = messages[index - 1]
    del messages[index:]
    state.queue_question(asked.text, asked.company, asked.year, asked.doc_type, retry=True)


def _ask_follow_up(suggestion: suggestions.Suggestion, companies: list) -> None:
    state.set_filters(
        suggestions.normalize_filters(
            {"company": suggestion.company, "year": suggestion.year, "doc_type": None}, companies
        )
    )
    state.queue_question(suggestion.question, suggestion.company, suggestion.year)


def _render_message(index: int, message: state.ChatMessage, last: bool) -> None:
    if message.role == "user":
        with st.chat_message("user"):
            st.markdown(plain_markdown(message.text))
            applied = {
                "company": message.company,
                "year": message.year,
                "doc_type": message.doc_type,
            }
            if any(applied.values()):
                st.caption(ui.describe_filters(applied))
    elif message.error is not None:
        with st.chat_message("assistant"):
            ui.show_api_error(message.error)
            if last and index > 0:
                st.button("Réessayer", key=f"retry_{index}", on_click=_retry, args=(index,))
    elif message.answer is not None:
        with st.chat_message("assistant"):
            ui.route_badge(message.answer.route)
            st.markdown(highlight_figures(message.answer.answer), unsafe_allow_html=True)
            if message.answer.comparison:
                ui.render_comparison(message.answer.comparison)
            ui.render_citations(index, message.answer)


def _render_history(companies: list) -> None:
    messages = state.messages()
    if not messages:
        st.html(EMPTY)
        return
    for index, message in enumerate(messages):
        with ui.safe_zone("ce message"):
            _render_message(index, message, last=index == len(messages) - 1)

    last = messages[-1]
    if last.role == "assistant" and last.answer is not None:
        with ui.safe_zone("les suggestions"):
            followups = suggestions.build_followups(last.answer, companies, state.asked_questions())
            if followups:
                ui.eyebrow("Pour aller plus loin")
            for number, suggestion in enumerate(followups):
                clicked = st.button(
                    suggestion.question,
                    key=f"followup_{len(messages)}_{number}",
                    width="stretch",
                )
                if clicked:
                    _ask_follow_up(suggestion, companies)
                    st.rerun()


def render() -> None:
    companies, _ = ui.load_companies()
    pending = state.pending()
    if pending and not pending["shown"]:
        pending["shown"] = True
        if not pending["retry"]:
            state.add_question(
                pending["question"], pending["company"], pending["year"], pending.get("doc_type")
            )

    left, right = st.columns([5, 4], gap="large")
    with right:  # d'abord : la page du rapport reste affichée pendant que l'agent travaille
        ui.render_pdf_panel(companies)
    with left:
        with st.expander(f"Filtres : {ui.describe_filters(state.filters())}"):
            ui.render_filters(companies)
        _render_history(companies)
        if pending:
            _answer(pending)

    question = st.chat_input("Posez une question de suivi...", max_chars=2000)
    if question and question.strip():
        filters = state.filters()
        state.queue_question(
            question.strip(), filters["company"], filters["year"], filters["doc_type"]
        )
        st.rerun()
