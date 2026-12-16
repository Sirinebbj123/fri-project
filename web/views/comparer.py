"""Page Comparer : une métrique d'une société sur deux exercices, sans écrire de question.

L'API (POST /compare) appelle l'outil `compare_years` : le LLM lit chaque valeur dans le rapport,
Python calcule l'écart. Chaque valeur renvoie à sa page, affichée avec le chiffre surligné.
"""

from __future__ import annotations

import api_client
import streamlit as st
import ui
from api_client import ApiError, Company, Comparison, MetricValue
from formatting import value_to_pdf_figure

RESULT = "compare_result"  # la dernière comparaison (ou erreur), gardée entre deux exécutions
SHOWN = "compare_shown"  # l'année dont la page est affichée

# Libellé affiché -> métrique envoyée à l'API (en anglais, comme dans les rapports).
METRICS = {
    "Chiffre d'affaires (total revenue)": "total revenue",
    "Résultat d'exploitation (operating income)": "operating income",
    "Résultat net (net income)": "net income",
    "Marge brute (gross profit)": "gross profit",
    "Dépenses d'investissement (capital expenditure)": "capital expenditure",
    "Flux de trésorerie d'exploitation (operating cash flow)": "operating cash flow",
    "Total de l'actif (total assets)": "total assets",
    "Stocks (inventory)": "inventory",
    "Dividendes versés (dividends paid)": "dividends paid",
}
OTHER = "Autre métrique..."


def fiscal_years(company: Company | None) -> list[int]:
    """Exercices lisibles pour la société : ceux de ses rapports, et l'exercice précédent
    pour un 10-K (le rapport annuel reprend l'année d'avant en comparaison)."""
    if company is None:
        return []
    years = {d.year for d in company.documents}
    years |= {d.year - 1 for d in company.documents if d.doc_type == "10-K"}
    return sorted(years)


def _compare(company: str, metric: str, year_a: int, year_b: int) -> Comparison | ApiError:
    try:
        return api_client.compare(company, metric, year_a, year_b)
    except ApiError as error:
        return error


def _render_source(value: MetricValue) -> None:
    cite = value.citation
    if cite.doc_name is None:
        st.warning("Le document de cette valeur n'est pas dans l'index.")
        return
    st.caption(f"{cite.label} · surligné : {value_to_pdf_figure(value.value, value.unit)}")
    try:
        with st.spinner("Chargement de la page..."):
            image = ui.load_page(
                cite.doc_name, cite.page, (value_to_pdf_figure(value.value, value.unit),)
            )
    except ApiError as error:
        ui.show_api_error(error)
    else:
        st.image(image, width="stretch")


def _render_result(result: Comparison | ApiError) -> None:
    if isinstance(result, ApiError):
        ui.show_api_error(result)
        return
    ui.render_comparison(result)
    values = {result.year_a.year: result.year_a, result.year_b.year: result.year_b}
    st.caption("Sources : cliquez pour voir la page du rapport.")
    with st.container(horizontal=True, gap="small"):
        for year, value in values.items():
            active = st.session_state.get(SHOWN) == year
            if st.button(
                value.citation.label,
                key=f"compare_cite_{year}",
                type="primary" if active else "secondary",
            ):
                st.session_state[SHOWN] = year
                st.rerun()
    shown = values.get(st.session_state.get(SHOWN))
    if shown is not None:
        _render_source(shown)


def render() -> None:
    ui.eyebrow("Comparer deux exercices")
    st.markdown(
        "Choisissez une société, une métrique et deux années : l'agent lit chaque valeur dans "
        "le rapport et calcule l'écart. Chaque chiffre renvoie à sa page."
    )
    companies, error = ui.load_companies()
    if error:
        ui.show_api_error(error)
        return
    if not companies:
        st.info("Aucune société indexée.")
        return

    by_name = {c.company: c for c in sorted(companies, key=lambda c: c.company.casefold())}
    left, middle = st.columns(2)
    name = left.selectbox("Société", list(by_name), key="compare_company")
    label = middle.selectbox("Métrique", [*METRICS, OTHER], key="compare_metric")
    metric = METRICS.get(label, "")
    if label == OTHER:
        metric = st.text_input(
            "Métrique (en anglais, comme dans les rapports)",
            max_chars=100,
            placeholder="Ex. : research and development expenses",
            key="compare_custom_metric",
        ).strip()

    years = fiscal_years(by_name.get(name))
    if len(years) < 2:
        st.info("Cette société n'a qu'un exercice dans l'index : rien à comparer.")
        return
    first, second, button = st.columns([2, 2, 1], vertical_alignment="bottom")
    year_a = first.selectbox("Année de référence", years, index=0, key=f"compare_a_{name}")
    year_b = second.selectbox(
        "Année comparée", years, index=len(years) - 1, key=f"compare_b_{name}"
    )
    if button.button("Comparer", type="primary", width="stretch"):
        if not metric:
            st.warning("Saisissez une métrique.")
        elif year_a == year_b:
            st.warning("Choisissez deux années différentes.")
        else:
            with st.spinner("L'agent lit les deux valeurs dans les rapports..."):
                st.session_state[RESULT] = _compare(name, metric, year_a, year_b)
            st.session_state[SHOWN] = year_b
            st.rerun()

    result = st.session_state.get(RESULT)
    if result is not None:
        st.divider()
        with ui.safe_zone("la comparaison"):
            _render_result(result)
