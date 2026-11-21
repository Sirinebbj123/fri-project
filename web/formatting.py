"""Mise en forme du texte des réponses : chiffres et citations surlignés, chiffre à chercher
dans le PDF, nombres à la française.

Fonctions pures, sans Streamlit : testables sans interface.
"""

from __future__ import annotations

import html
import re

NBSP = " "

# Même format que les citations de l'agent : [3M, 2018, p. 42]
_CITATION = r"\[(?P<company>[^,\]]+),\s*(?P<year>\d{4}),\s*p\.\s*(?P<page>\d+)\]"
# Un nombre : 32,765 | 32 765 | $32,765 | +1 108 | 3,5 % | 12.5. Pas dans « 3M », « 10-K »,
# « FY2018 » ni au milieu d'un autre nombre.
_NUMBER = (
    r"(?<![\w.,])(?P<number>[+\-]?\$?"
    r"(?:\d{1,3}(?:[  ,]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?)"
    r"(?:[  ]?%)?)(?!\w|-[A-Za-z]|[.,]\d)"
)
_TOKEN = re.compile(f"{_CITATION}|{_NUMBER}")
_YEAR = re.compile(r"(?:19|20)\d{2}")


def company_key(company: str) -> str:
    """Même normalisation que l'API : « American Express » = « AMERICANEXPRESS »."""
    return re.sub(r"[^0-9a-z]+", "", company.casefold())


def _is_figure(token: str) -> bool:
    """Un chiffre à surligner : ni une année, ni un petit entier (« 1. », « 2) »)."""
    if _YEAR.fullmatch(token):
        return False
    return len(re.sub(r"\D", "", token)) >= 2 or any(c in token for c in ".,%$")


def to_pdf_figure(token: str) -> str | None:
    """Écrit un nombre comme le rapport (américain) : « 32 765 » ou « $32,765 » -> « 32,765 »."""
    text = token.strip().lstrip("+-").lstrip("$").rstrip("%").replace(NBSP, " ").strip()
    if re.fullmatch(r"\d{1,3}( \d{3})+(,\d+)?", text):  # 32 765 | 1 108,5 (français)
        integer, _, decimals = text.replace(" ", "").partition(",")
    elif re.fullmatch(r"\d{1,3}(,\d{3})+(\.\d+)?", text):  # 32,765 | 1,108.5 (américain)
        integer, _, decimals = text.replace(",", "").partition(".")
    elif re.fullmatch(r"\d+([.,]\d+)?", text):  # 32765 | 3,5 | 3.5
        integer, _, decimals = text.replace(",", ".").partition(".")
    else:
        return None
    grouped = f"{int(integer):,}" if len(integer) >= 4 else integer
    return f"{grouped}.{decimals}" if decimals else grouped


def value_to_pdf_figure(value: float) -> str:
    """31657.0 -> « 31,657 » ; 12.5 -> « 12.5 »."""
    value = abs(value)
    if float(value).is_integer():
        return f"{value:,.0f}"
    return f"{value:,.2f}".rstrip("0").rstrip(".")


def format_number(value: float) -> str:
    """À la française : 31657.0 -> « 31 657 » ; 12.5 -> « 12,5 »."""
    text = f"{value:,.0f}" if float(value).is_integer() else f"{value:,.2f}".rstrip("0").rstrip(".")
    return text.replace(",", NBSP).replace(".", ",")


def format_delta(delta: float, pct_change: float | None) -> str:
    """« +1 108 (+3,5 %) » : écart absolu et relatif (signe ASCII, lu par st.metric)."""
    sign = "+" if delta >= 0 else "-"
    text = f"{sign}{format_number(abs(delta))}"
    if pct_change is not None:
        pct_sign = "+" if pct_change >= 0 else "-"
        text += f" ({pct_sign}{format_number(round(abs(pct_change), 1))}{NBSP}%)"
    return text


def _escape(text: str) -> str:
    # `$` s'écrit en entité : Streamlit lit « $...$ » comme une formule mathématique.
    return html.escape(text, quote=False).replace("$", "&#36;")


def plain_markdown(text: str) -> str:
    """Texte saisi par l'utilisateur -> Markdown inoffensif (`$` littéral, pas une formule)."""
    return text.replace("$", "\\$")


def highlight_figures(text: str) -> str:
    """Texte d'une réponse -> Markdown sûr, avec chiffres et citations surlignés (`<mark>`).

    Tout le reste est échappé : une réponse du LLM ne peut pas injecter de HTML.
    """
    parts: list[str] = []
    position = 0
    for match in _TOKEN.finditer(text):
        parts.append(_escape(text[position : match.start()]))
        token = _escape(match.group(0))
        if match.group("number") is None:
            parts.append(f'<mark class="cite">{token}</mark>')
        elif _is_figure(match.group("number")):
            parts.append(f'<mark class="fig">{token}</mark>')
        else:
            parts.append(token)
        position = match.end()
    parts.append(_escape(text[position:]))
    return "".join(parts)


def figures_by_citation(text: str) -> dict[tuple[str, int, int], tuple[str, ...]]:
    """Pour chaque citation `[Société, Année, p. X]`, le dernier chiffre écrit juste avant elle.

    Ce sont les chiffres à surligner sur la page du PDF. Une page citée plusieurs fois (une marge :
    résultat d'exploitation, puis chiffre d'affaires) garde chacun de ses chiffres, dans l'ordre.
    Clé : (société normalisée, année, page).
    """
    found: dict[tuple[str, int, int], list[str]] = {}
    last: str | None = None
    for match in _TOKEN.finditer(text):
        number = match.group("number")
        if number is not None:
            if _is_figure(number):
                last = to_pdf_figure(number) or last
            continue
        key = (company_key(match.group("company")), int(match.group("year")), int(match["page"]))
        figures = found.setdefault(key, [])
        if last and last not in figures:
            figures.append(last)
        last = None
    return {key: tuple(figures) for key, figures in found.items() if figures}
