"""Éléments d'interface partagés par les deux pages : style, badges, erreurs, filtres,
citations, comparaison et page du PDF.

Le thème (couleurs, polices) est dans `.streamlit/config.toml`. Le CSS ci-dessous ne fait que ce
que le thème ne sait pas faire : chiffres en police mono, surligneur ambre, pastilles.
"""

from __future__ import annotations

import html
import logging
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager

import api_client
import state
import streamlit as st
import suggestions
from api_client import Answer, ApiError, Company, Comparison, Document, Health
from formatting import (
    NBSP,
    company_key,
    format_amount,
    format_delta,
    format_number,
    unit_label,
)

logger = logging.getLogger("fri.web")

CSS = """
.block-container { padding-top: 2.5rem; max-width: 1280px; }

/* Les chiffres sont toujours en IBM Plex Mono. */
.mono, mark.fig, mark.cite, [data-testid="stMetricValue"], [data-testid="stMetricDelta"],
[class*="st-key-cite_"] button p, [class*="st-key-cite_"] button {
  font-family: "IBM Plex Mono", ui-monospace, monospace;
  font-variant-numeric: tabular-nums;
}
[data-testid="stMetricDelta"] { color: #F2B441; }

/* Le surligneur : un aplat ambre translucide derrière les chiffres et les citations. */
mark.fig, mark.cite {
  background: rgba(242, 180, 65, 0.22); color: #E8EAED;
  padding: 0.04em 0.28em; border-radius: 3px;
}
mark.cite { font-size: 0.88em; white-space: nowrap; }  /* une citation ne se coupe pas */

.hero h1 {
  font-size: clamp(2.3rem, 4.6vw, 3.8rem); line-height: 1.06; font-weight: 600;
  letter-spacing: -0.025em; margin: 0 0 1rem; padding: 0;
}
.hero h1 mark { background: rgba(242, 180, 65, 0.30); color: inherit; padding: 0 0.12em;
  border-radius: 3px; white-space: nowrap; }
.hero p { color: #9AA3AD; font-size: 1.05rem; max-width: 46rem; margin: 0 0 1.5rem; }

.eyebrow {
  font-family: "IBM Plex Mono", ui-monospace, monospace; font-size: 0.72rem;
  letter-spacing: 0.14em; text-transform: uppercase; color: #9AA3AD;
  border-top: 1px solid #2A313A; padding-top: 0.8rem; margin: 2.6rem 0 1rem;
}
.badge {
  display: inline-block; font-family: "IBM Plex Mono", ui-monospace, monospace;
  font-size: 0.68rem; letter-spacing: 0.1em; text-transform: uppercase; color: #9AA3AD;
  border: 1px solid #2A313A; border-radius: 3px; padding: 0.12rem 0.5rem; margin-bottom: 0.4rem;
}
.step-num { font-family: "IBM Plex Mono", ui-monospace, monospace; color: #F2B441;
  font-size: 0.8rem; letter-spacing: 0.1em; }
.step h4 { margin: 0.2rem 0 0.4rem; font-size: 1.05rem; font-weight: 600; }
.step p { color: #9AA3AD; font-size: 0.92rem; margin: 0; }
.card-name { font-weight: 600; font-size: 1.02rem; overflow-wrap: anywhere; }
.card-meta { color: #9AA3AD; font-size: 0.78rem; margin-top: 0.15rem; }
.placeholder { border: 1px dashed #2A313A; border-radius: 4px; padding: 3rem 1.5rem;
  color: #9AA3AD; text-align: center; }
dl.meta { display: grid; grid-template-columns: auto 1fr; gap: 0.3rem 1.2rem; margin: 0 0 0.9rem; }
dl.meta dt { color: #9AA3AD; font-size: 0.72rem; letter-spacing: 0.1em; text-transform: uppercase;
  align-self: center; }
dl.meta dd { margin: 0; font-family: "IBM Plex Mono", ui-monospace, monospace; }
.status-line { font-family: "IBM Plex Mono", ui-monospace, monospace; font-size: 0.74rem;
  color: #9AA3AD; line-height: 1.7; }
.status-line mark { background: rgba(242, 180, 65, 0.22); color: #E8EAED; padding: 0 0.3em;
  border-radius: 3px; }

/* Citations : des pastilles surlignées ; la citation ouverte est pleine. */
[class*="st-key-cite_"] button {
  border-color: rgba(242, 180, 65, 0.55); color: #F2B441; background: transparent;
  font-size: 0.82rem; min-height: 2rem; padding: 0.15rem 0.6rem;
}
[class*="st-key-cite_"] button:hover { background: rgba(242, 180, 65, 0.14); }
[class*="st-key-cite_"] button[kind="primary"] { background: #F2B441; color: #0F1216; }
[class*="st-key-cite_"] button[kind="primary"] p { color: #0F1216; }

/* Texte sombre sur les boutons ambre (blanc sur ambre se lit mal). */
[data-testid^="stBaseButton-primary"], [data-testid^="stBaseButton-primary"] p {
  color: #0F1216; font-weight: 500;
}

/* Questions proposées (exemples, suggestions) : alignées à gauche, le texte passe à la ligne. */
[class*="st-key-example_"] button, [class*="st-key-followup_"] button {
  height: auto; min-height: 3.4rem; align-items: flex-start; padding: 0.65rem 0.8rem;
}
[class*="st-key-example_"] button > div, [class*="st-key-followup_"] button > div { width: 100%; }
[class*="st-key-example_"] button *, [class*="st-key-followup_"] button * {
  justify-content: flex-start; text-align: left; white-space: normal; overflow: visible;
  text-overflow: clip; line-height: 1.4; text-wrap: pretty;  /* pas de « ? » seul sur une ligne */
}

/* Le panneau du PDF reste visible pendant qu'on lit la conversation (il défile seul s'il est
   plus haut que l'écran). */
[data-testid="stColumn"]:has(.st-key-pdf_panel) {
  position: sticky; top: 3.5rem; align-self: flex-start;
  max-height: calc(100vh - 4.5rem); overflow-y: auto;
}

/* Avatars du chat : neutres (le thème les colore en rose et en orange). */
[data-testid="stChatMessageAvatarUser"], [data-testid="stChatMessageAvatarAssistant"] {
  background-color: #232A33; color: #9AA3AD;
}
[data-testid="stChatMessageAvatarUser"] span, [data-testid="stChatMessageAvatarAssistant"] span {
  color: #9AA3AD;
}
[data-testid="stMetric"] { min-height: 8rem; }  /* la carte avec l'écart est plus haute */
"""

ROUTE_LABELS = {"simple": "Question simple", "calcul": "Calcul", "comparaison": "Comparaison"}
ALL_COMPANIES, ALL_YEARS, ALL_TYPES = "", 0, ""  # valeurs « pas de filtre » des listes
DEMO_ENV = "FRI_DEMO"


@contextmanager
def safe_zone(label: str) -> Iterator[None]:
    """Une erreur inattendue dans une zone n'empêche pas d'afficher le reste de la page.

    `st.rerun` et `st.switch_page` lèvent des `BaseException` : elles traversent ce garde-fou.
    """
    try:
        yield
    except Exception:
        logger.exception("Erreur d'affichage : %s", label)
        st.warning(f"Impossible d'afficher {label}.")


def inject_css() -> None:
    st.html(f"<style>{CSS}</style>")


def eyebrow(text: str) -> None:
    st.html(f'<div class="eyebrow">{html.escape(text)}</div>')


def route_badge(route: str | None) -> None:
    label = ROUTE_LABELS.get(route or "", "Réponse")
    st.html(f'<span class="badge">{html.escape(label)}</span>')


def show_api_error(error: ApiError) -> None:
    """Un message en français et la marche à suivre ; jamais une trace."""
    (st.warning if error.is_setup_problem else st.error)(error.message)
    if error.commands:
        st.code("\n".join(error.commands), language="bash")
    if error.note:
        st.caption(error.note)
    if error.detail:
        st.caption(f"Détail : {error.detail}")


# --------------------------------------------------------------------------- #
# Données de l'API, mises en cache quelques secondes
# --------------------------------------------------------------------------- #


# Un échec est gardé comme un succès (cache_resource ne sérialise rien) : une API arrêtée coûte
# plusieurs secondes par essai sous Windows, inutile de le refaire à chaque clic. `api_url` ne
# sert que de clé : le cache suit API_URL.
@st.cache_resource(ttl=10, show_spinner=False)
def _cached_companies(api_url: str) -> tuple[tuple[Company, ...], ApiError | None]:
    try:
        return tuple(api_client.companies()), None
    except ApiError as error:
        return (), error


def load_companies() -> tuple[list[Company], ApiError | None]:
    if (failure := _recent_failure()) is not None:
        return [], failure
    companies, error = _cached_companies(api_client.api_url())
    return list(companies), error


@st.cache_resource(ttl=10, show_spinner=False)
def _cached_health(api_url: str) -> Health | None:
    try:
        return api_client.health()
    except ApiError:
        return None  # la barre latérale affiche « hors ligne »


def load_health() -> Health | None:
    if _recent_failure() is not None:
        return None
    return _cached_health(api_client.api_url())


API_DOWN = "api_down"  # (instant, erreur) : la dernière question n'a pas pu joindre l'API
FAILURE_TTL = 10.0  # secondes, comme le cache de l'état de l'API


def _now() -> float:
    return time.monotonic()


def _recent_failure() -> ApiError | None:
    found = st.session_state.get(API_DOWN)
    if found is None:
        return None
    when, error = found
    if _now() - when < FAILURE_TTL:
        return error
    st.session_state.pop(API_DOWN, None)
    return None


def note_api_result(outcome: Answer | ApiError) -> None:
    """Une question vient d'aboutir ou d'échouer : la barre latérale et les filtres suivent
    tout de suite, sans attendre la fin du cache (« API en ligne » à côté d'un message
    « Impossible de joindre l'API » serait absurde)."""
    if isinstance(outcome, ApiError) and outcome.kind in {"unreachable", "timeout"}:
        st.session_state[API_DOWN] = (_now(), outcome)
    else:
        st.session_state.pop(API_DOWN, None)
        _cached_companies.clear()
        _cached_health.clear()


@st.cache_data(ttl=600, max_entries=64, show_spinner=False)
def _cached_page(api_url: str, doc_name: str, page: int, highlight: tuple[str, ...]) -> bytes:
    return api_client.page_image(doc_name, page, list(highlight))


def load_page(doc_name: str, page: int, highlight: tuple[str, ...]) -> bytes:
    return _cached_page(api_client.api_url(), doc_name, page, tuple(highlight))


# --------------------------------------------------------------------------- #
# Barre latérale
# --------------------------------------------------------------------------- #


def is_demo() -> bool:
    """`python scripts/demo.py` lance l'interface avec FRI_DEMO=1 : modèle simulé, PDF générés."""
    return os.environ.get(DEMO_ENV, "").strip().lower() in {"1", "true", "yes", "oui"}


def render_sidebar(pages: dict) -> None:
    with st.sidebar:
        if st.button("Nouvelle question", type="primary", width="stretch", key="new_question"):
            state.reset_conversation()
            st.switch_page(pages["accueil"])
        render_history(pages)
        st.html(_status_html(load_health(), demo=is_demo()))


def render_history(pages: dict) -> None:
    """Les conversations passées : un clic rouvre la conversation et ses réponses citées."""
    conversations = state.history()
    if not conversations:
        return
    st.caption("Historique")
    current = state.current_conversation()
    for conversation in conversations:
        title, delete = st.columns([6, 1], gap="small", vertical_alignment="center")
        if title.button(
            conversation.title,
            key=f"conversation_{conversation.id}",
            type="tertiary",
            width="stretch",
            disabled=conversation.id == current,
            help="Conversation ouverte" if conversation.id == current else None,
        ):
            state.open_conversation(conversation.id)
            st.switch_page(pages["conversation"])
        if delete.button(
            ":material/delete:",
            key=f"delete_conversation_{conversation.id}",
            type="tertiary",
            help="Supprimer cette conversation",
        ):
            was_open = conversation.id == current
            state.delete_conversation(conversation.id)
            if was_open:
                st.switch_page(pages["accueil"])
            st.rerun()


def _count(value: int | None) -> str:
    return format_number(value) if value is not None else "?"


def _status_html(health: Health | None, demo: bool = False) -> str:
    def line(label: str, value: str, attention: bool = False) -> str:
        value = html.escape(value)
        return (
            f"{label.ljust(6).replace(' ', NBSP)}{f'<mark>{value}</mark>' if attention else value}"
        )

    if health is None:
        lines = [line("API", "hors ligne", True)]
    else:
        lines = [line("API", "en ligne")]
        if health.index_loaded:
            counts = f"{_count(health.documents)} documents · {_count(health.chunks)} passages"
            lines.append(line("Index", counts))
        else:
            lines.append(line("Index", "non construit", True))
    if demo:  # jamais une démonstration prise pour le vrai système
        lines.append(line("Mode", "démo (LLM simulé)", True))
    return '<div class="status-line">' + "<br>".join(lines) + "</div>"


# --------------------------------------------------------------------------- #
# Filtres
# --------------------------------------------------------------------------- #


def describe_filters(filters: dict) -> str:
    parts = [str(filters[key]) for key in ("company", "year", "doc_type") if filters.get(key)]
    return " · ".join(parts) if parts else "aucun filtre"


def _on_filters_changed(companies: list[Company]) -> None:
    session = st.session_state
    chosen = {
        "company": session.get("w_company") or None,
        "year": session.get("w_year") or None,
        "doc_type": session.get("w_doc_type") or None,
    }
    state.set_filters(suggestions.normalize_filters(chosen, companies))


def _pick_company(name: str, companies: list[Company]) -> None:
    current = dict(state.filters(), company=name)
    state.set_filters(suggestions.normalize_filters(current, companies))


def render_filters(companies: list[Company]) -> None:
    """Société, type de document et année : trois listes liées, gardées dans `state.filters()`.

    Le dictionnaire de `state` fait foi : les widgets sont recalés dessus à chaque exécution,
    donc les filtres survivent au changement de page.
    """
    current = state.filters()
    if companies:
        current = suggestions.normalize_filters(current, companies)
    state.set_filters(current)  # sans catalogue (API arrêtée), les filtres choisis sont gardés
    session = st.session_state
    session["w_company"] = current["company"] or ALL_COMPANIES
    session["w_doc_type"] = current["doc_type"] or ALL_TYPES
    session["w_year"] = current["year"] or ALL_YEARS

    company = current["company"]
    names = [ALL_COMPANIES, *suggestions.company_names(companies)]
    types = [ALL_TYPES, *suggestions.doc_types_for(companies, company)]
    years = [ALL_YEARS, *suggestions.years_for(companies, company, current["doc_type"])]
    if not companies:  # listes grisées, mais elles montrent ce qui est choisi
        names, types, years = (
            [*options, value] if value else options
            for options, value in (
                (names, current["company"]),
                (types, current["doc_type"]),
                (years, current["year"]),
            )
        )
    callback = dict(on_change=_on_filters_changed, args=(companies,), disabled=not companies)
    left, middle, right = st.columns(3)
    left.selectbox(
        "Société",
        names,
        key="w_company",
        format_func=lambda v: v or "Toutes les sociétés",
        **callback,
    )
    middle.selectbox(
        "Type de document",
        types,
        key="w_doc_type",
        format_func=lambda v: v or "Tous les types",
        help="Limite la recherche aux rapports de ce type : 10-K (rapport annuel) ou 10-Q "
        "(rapport trimestriel).",
        **callback,
    )
    right.selectbox(
        "Année",
        years,
        key="w_year",
        format_func=lambda v: str(v) if v else "Toutes les années",
        **callback,
    )


def render_company_grid(companies: list[Company], columns: int = 4) -> None:
    ordered = sorted(companies, key=lambda c: (c.company.casefold(), c.company))
    for start in range(0, len(ordered), columns):
        row = st.columns(columns)
        for slot, item in zip(row, ordered[start : start + columns], strict=False):
            years = sorted({d.year for d in item.documents})
            count = len(item.documents)
            plural = "s" if count > 1 else ""
            with slot, st.container(border=True):
                st.html(
                    f'<div class="card-name">{html.escape(item.company)}</div>'
                    f'<div class="card-meta">{count} document{plural}</div>'
                    f'<div class="card-meta mono">{html.escape(" · ".join(map(str, years)))}</div>'
                )
                st.button(
                    "Filtrer",
                    key=f"card_{company_key(item.company)}",
                    on_click=_pick_company,
                    args=(item.company, companies),
                    width="stretch",
                )


# --------------------------------------------------------------------------- #
# Réponses
# --------------------------------------------------------------------------- #


def render_citations(message_index: int, answer: Answer) -> None:
    """Les sources de la réponse, en boutons `[Société, Année, p. X]` à leur largeur naturelle
    (jamais tronqués, quelle que soit la largeur de la colonne)."""
    if not answer.citations:
        return
    chosen = state.selected()
    with st.container(horizontal=True, gap="small"):
        for index, cite in enumerate(answer.citations):
            active = chosen is not None and (chosen.message, chosen.citation) == (
                message_index,
                index,
            )
            st.button(
                cite.label,
                key=f"cite_{message_index}_{index}",
                type="primary" if active else "secondary",
                on_click=state.select_citation,
                args=(message_index, index),
            )


def render_comparison(comparison: Comparison) -> None:
    """Les deux valeurs et l'écart, avec `st.metric`, dans l'unité de la métrique (millions de
    dollars, dollars par action, pourcentage...)."""
    first, second = comparison.year_a, comparison.year_b
    unit = second.unit
    st.caption(" · ".join(filter(None, (comparison.company, comparison.metric, unit_label(unit)))))
    left, right = st.columns(2)
    left.metric(str(first.year), format_amount(first.value, first.unit), border=True)
    right.metric(
        str(second.year),
        format_amount(second.value, unit),
        delta=format_delta(comparison.delta, comparison.pct_change, unit),
        delta_color="off",
        border=True,
    )


def _doc_type_label(document: Document | None) -> str:
    """« 10-K », ou « 10-Q · T2 » pour un rapport trimestriel dont on connaît le trimestre."""
    if document is None:
        return "inconnu"
    if document.quarter:
        return f"{document.doc_type} · T{document.quarter}"
    return document.doc_type


@st.dialog("Page du rapport", width="large")
def _show_enlarged(image: bytes, caption: str) -> None:
    st.caption(caption)
    st.image(image, width="stretch")


def _placeholder() -> str:
    """Ce que dit le panneau tant qu'aucune page n'est affichée."""
    messages = state.messages()
    last = messages[-1] if messages else None
    if last is not None and last.answer is not None and not last.answer.citations:
        return "Cette réponse ne cite aucune page du rapport."
    if last is not None and last.answer is not None:
        return "Cliquez sur une citation pour voir la page du rapport, avec le chiffre surligné."
    return "La page du rapport cité s'affichera ici, avec le chiffre surligné."


def render_pdf_panel(companies: list[Company]) -> None:
    """La page du rapport citée, avec son chiffre surligné, et les infos du document."""
    selection = state.selected()
    with st.container(key="pdf_panel"), safe_zone("la page du rapport"):
        if selection is None:
            st.html(f'<div class="placeholder">{html.escape(_placeholder())}</div>')
            return
        document = (
            suggestions.find_document(companies, selection.doc_name)
            if selection.doc_name
            else suggestions.find_document_for(companies, selection.company, selection.year)
        )
        doc_name = selection.doc_name or (document.doc_name if document else None)
        rows = {
            "Société": selection.company,
            "Année": str(selection.year),
            "Type": _doc_type_label(document),
            "Page": str(selection.page),
        }
        if selection.figures:
            rows["Surligné"] = " · ".join(selection.figures)
        items = "".join(
            f"<dt>{html.escape(label)}</dt><dd>{html.escape(value)}</dd>"
            for label, value in rows.items()
        )
        st.html(f'<dl class="meta">{items}</dl>')
        if doc_name is None:
            st.warning("Le document de cette citation n'est pas dans l'index.")
            return
        try:
            with st.spinner("Chargement de la page..."):
                image = load_page(doc_name, selection.page, selection.figures)
        except ApiError as error:
            show_api_error(error)
        else:
            st.image(image, width="stretch")
            caption = f"{selection.company} · {selection.year} · page {selection.page}"
            if st.button("Agrandir", key="enlarge_page"):
                _show_enlarged(image, caption)
