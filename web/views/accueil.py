"""Page Accueil : la question, les filtres, des exemples, les sociétés indexées, le principe."""

from __future__ import annotations

import state
import streamlit as st
import suggestions
import ui

HERO = """
<div class="hero">
  <h1>Posez une question. Obtenez <mark>le chiffre</mark>, et sa page.</h1>
  <p>Un assistant sur les rapports annuels (10-K, 10-Q) du jeu de données FinanceBench.
  Chaque réponse cite sa source : société, année et page du rapport.</p>
</div>
"""

STEPS = (
    (
        "01",
        "Recherche hybride",
        "BM25 pour les termes exacts, vecteurs pour le sens, fusion RRF. La société, l'année et "
        "le type de document filtrent avant la recherche.",
    ),
    (
        "02",
        "Agent LangGraph",
        "Il route la question (simple, calcul ou comparaison), appelle les outils MCP puis "
        "rédige la réponse.",
    ),
    (
        "03",
        "Réponse citée",
        "Chaque chiffre renvoie à sa source [Société, Année, p. X]. Un clic ouvre la page du "
        "rapport, chiffre surligné.",
    ),
)


def _go_to_conversation(
    question: str, company: str | None, year: int | None, doc_type: str | None = None
) -> None:
    state.queue_question(question, company, year, doc_type)
    st.switch_page(st.session_state[state.PAGES]["conversation"])


def render() -> None:
    companies, error = ui.load_companies()
    st.html(HERO)
    if error:
        ui.show_api_error(error)

    with st.form("question_form", border=False):
        field, button = st.columns([6, 1], vertical_alignment="bottom")
        question = field.text_input(
            "Votre question",
            max_chars=2000,
            placeholder="Ex. : Quel est le chiffre d'affaires (total revenue) de 3M en 2018 ?",
            label_visibility="collapsed",
        )
        submitted = button.form_submit_button("Demander", type="primary", width="stretch")

    ui.render_filters(companies)

    # Après les filtres : le formulaire a lu `question`, les filtres sont à jour.
    if submitted:
        if question.strip():
            filters = state.filters()
            _go_to_conversation(
                question.strip(), filters["company"], filters["year"], filters["doc_type"]
            )
        else:
            st.warning("Saisissez une question.")

    ui.eyebrow("Essayer avec un exemple")
    with ui.safe_zone("les exemples"):
        examples = suggestions.build_examples(companies)
        for slot, example in zip(st.columns(3, gap="medium"), examples, strict=False):
            with slot:
                ui.route_badge(example.route)
                if st.button(example.question, key=f"example_{example.route}", width="stretch"):
                    chosen = suggestions.normalize_filters(
                        {"company": example.company, "year": example.year, "doc_type": None},
                        companies,
                    )
                    state.set_filters(chosen)
                    _go_to_conversation(example.question, example.company, example.year)

    ui.eyebrow("Sociétés indexées")
    if companies:
        with ui.safe_zone("la liste des sociétés"):
            ui.render_company_grid(companies)
    else:
        st.caption("Aucune société à afficher : l'index n'est pas disponible.")

    ui.eyebrow("Comment ça marche")
    for slot, (number, title, text) in zip(st.columns(3, gap="large"), STEPS, strict=True):
        slot.html(
            f'<div class="step"><div class="step-num">{number}</div><h4>{title}</h4>'
            f"<p>{text}</p></div>"
        )
