"""Page Explorer : les passages que trouve la recherche hybride, sans LLM.

Utile pour vérifier ce que l'agent « voit » : chaque passage porte sa société, son année, sa
page et son score, et un clic ouvre la page du rapport. Les rapports sont en anglais : les
termes anglais (« net sales », « capital expenditures ») donnent les meilleurs résultats.
"""

from __future__ import annotations

import html

import api_client
import state
import streamlit as st
import ui
from api_client import ApiError, Passage

RESULTS = "explore_results"  # (requête, passages ou erreur), gardés entre deux exécutions
SHOWN = "explore_shown"  # index du passage dont la page est affichée
PREVIEW_CHARS = 600


def _search(query: str, filters: dict, k: int) -> list[Passage] | ApiError:
    try:
        return api_client.search(
            query, filters["company"], filters["year"], filters["doc_type"], k=k
        )
    except ApiError as error:
        return error


def _render_page(passage: Passage) -> None:
    try:
        with st.spinner("Chargement de la page..."):
            image = ui.load_page(passage.doc_name, passage.page, ())
    except ApiError as error:
        ui.show_api_error(error)
    else:
        st.caption(f"{passage.doc_name} · page {passage.page}")
        st.image(image, width="stretch")


def _render_passage(index: int, passage: Passage) -> None:
    with st.container(border=True):
        head, button = st.columns([3, 1], vertical_alignment="center")
        head.html(
            f'<div class="card-name mono">{html.escape(passage.label)}</div>'
            f'<div class="card-meta">{html.escape(passage.doc_type)} · '
            f"score {passage.score:.3f}</div>"
        )
        if button.button("Page", key=f"explore_page_{index}", width="stretch"):
            st.session_state[SHOWN] = index
            st.rerun()
        text = passage.text
        if len(text) > PREVIEW_CHARS:
            st.text(text[:PREVIEW_CHARS] + "...")
            with st.expander("Passage complet"):
                st.text(text)
        else:
            st.text(text)


def render() -> None:
    ui.eyebrow("Explorer les rapports")
    st.markdown(
        "Recherche directe dans les passages indexés (BM25 + vecteurs, fusion RRF), sans LLM : "
        "c'est ce que l'agent lit avant de répondre. Les rapports sont en anglais, cherchez de "
        "préférence avec des termes anglais."
    )
    companies, error = ui.load_companies()
    if error:
        ui.show_api_error(error)

    with st.form("explore_form", border=False):
        field, count, button = st.columns([5, 1, 1], vertical_alignment="bottom")
        query = field.text_input(
            "Termes à chercher",
            max_chars=2000,
            placeholder="Ex. : capital expenditures purchases of property plant and equipment",
            label_visibility="collapsed",
        )
        k = count.number_input("Passages", min_value=1, max_value=30, value=10, step=1)
        submitted = button.form_submit_button("Chercher", type="primary", width="stretch")
    ui.render_filters(companies)

    if submitted:
        if query.strip():
            with st.spinner("Recherche..."):
                found = _search(query.strip(), state.filters(), int(k))
            st.session_state[RESULTS] = (query.strip(), found)
            st.session_state[SHOWN] = None
        else:
            st.warning("Saisissez des termes à chercher.")

    saved = st.session_state.get(RESULTS)
    if saved is None:
        return
    searched, found = saved
    if isinstance(found, ApiError):
        ui.show_api_error(found)
        return
    if not found:
        st.info("Aucun passage pour ces termes et ces filtres.")
        return

    plural = "s" if len(found) > 1 else ""
    st.caption(f"{len(found)} passage{plural} pour « {searched} »")
    passages, page = st.columns([3, 2], gap="large")
    with passages, ui.safe_zone("les passages"):
        for index, passage in enumerate(found):
            _render_passage(index, passage)
    with page, ui.safe_zone("la page du rapport"):
        shown = st.session_state.get(SHOWN)
        if shown is not None and 0 <= shown < len(found):
            _render_page(found[shown])
        else:
            st.html(
                '<div class="placeholder">Cliquez sur « Page » pour afficher la page '
                "du rapport.</div>"
            )
