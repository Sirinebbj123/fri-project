"""Démonstration hors ligne : la vraie API, un faux LLM et des rapports générés.

`python scripts/demo.py` lance l'API et l'interface ensemble. Ce module fournit la partie API ;
on peut aussi la lancer seule :

    uvicorn fri.api.demo:create_app --factory

Ce qui est simulé (aucune clé API, aucun index, aucun réseau) :

- des **rapports PDF générés** : les états financiers de 3M, AMD et Apple, deux rapports annuels
  (10-K) chacun, et un rapport trimestriel (10-Q) d'AMD. Les chiffres sont ceux des rapports,
  la mise en page est simplifiée, et chaque page porte la mention « page générée pour la
  démonstration » ;
- un `manifest.json`, comme celui de l'indexeur, pour `/companies`, `/page` et `/health` ;
- un retriever en mémoire dont les passages sont écrits à partir des mêmes lignes que les PDF :
  le chiffre d'un passage se trouve toujours sur la page citée. Un passage d'un rapport annuel
  donne aussi les exercices précédents de la ligne, comme le tableau : `compare_years` peut
  donc lire 2016 dans le rapport 2017 ;
- un **faux modèle de chat** (`DemoChatModel`) qui lit les passages du prompt et rédige la
  réponse avec des gabarits.

Le vrai graphe LangGraph tourne, avec ses vraies routes (simple, calcul, comparaison) et le vrai
outil `compare_years`. Seul le modèle de langage est simulé. Il ne comprend que ces rapports et
quelques métriques (chiffre d'affaires, résultat d'exploitation, résultat net, dépenses
d'investissement, bénéfice par action, trois ratios) : ce n'est pas un assistant.

Pour ajouter une société, il suffit d'ajouter un `Report` à `REPORTS` : les PDF, les passages et
le manifeste en sortent tout seuls.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from langchain_core.messages import AIMessage

from fri import config
from fri.agent.graph import build_graph, find_years
from fri.agent.metrics import PER_SHARE, USD_MILLIONS, LLMMetricExtractor
from fri.api import main, pdf_pages
from fri.ingestion.indexer import INDEX_VERSION, MANIFEST
from fri.ingestion.metadata import company_key, parse_doc_info
from fri.mcp_server import tools
from fri.mcp_server.demo import InMemoryRetriever
from fri.schemas import Chunk, ChunkMetadata

ENV_DIR = "FRI_DEMO_DIR"  # dossier où écrire les PDF et le manifeste (sinon un dossier temporaire)
ENV_DELAY = "FRI_DEMO_DELAY"  # secondes de « réflexion » du faux modèle, pour voir la progression
DEFAULT_DELAY = 0.5

FOOTER = "Page générée pour la démonstration (mise en page simplifiée, ce n'est pas le rapport)."


# --------------------------------------------------------------------------- #
# Les rapports : des états financiers, d'où sortent à la fois les PDF et les passages
# --------------------------------------------------------------------------- #

KINDS = ("revenue", "op_income", "net_income", "capex", "eps")


@dataclass(frozen=True)
class Row:
    """Une ligne d'un état financier. `kind` marque les lignes dont on tire un passage."""

    label: str
    values: tuple[str, ...] = ()
    bold: bool = False
    indent: int = 0
    kind: str | None = None  # l'un des KINDS

    @property
    def amount(self) -> str:
        """Le montant de la première colonne, comme sur la page : « $ 5,349 » -> « 5,349 »."""
        return _cell(self.values[0])


def rows(table: str) -> tuple[Row, ...]:
    """Lit un tableau écrit à la main : `libellé | valeur | valeur | valeur | drapeaux`.

    Les deux espaces au début du libellé font un niveau de retrait. Les drapeaux sont `bold`
    et/ou l'un des `KINDS` (la ligne dont on tire un passage).
    """
    parsed = []
    for line in table.strip("\n").splitlines():
        label, *cells, flags = line.split("|")
        words = flags.split()
        unknown = set(words) - {"bold", *KINDS}
        if unknown:
            raise ValueError(f"Drapeau inconnu {sorted(unknown)} dans « {line.strip()} »")
        parsed.append(
            Row(
                label=label.strip(),
                values=tuple(cell.strip() for cell in cells if cell.strip()),
                bold="bold" in words,
                indent=(len(label) - len(label.lstrip())) // 2,
                kind=next((w for w in words if w in KINDS), None),
            )
        )
    return tuple(parsed)


@dataclass(frozen=True)
class Statement:
    page: int
    title: str
    subtitle: str
    years: tuple[str, ...]  # en-têtes des colonnes : « 2018 », ou une date pour un trimestre
    rows: tuple[Row, ...]


@dataclass(frozen=True)
class Report:
    doc_name: str
    name: str  # le nom dans les phrases : « Apple » (le nom du PDF dit « APPLE »)
    header: str  # l'en-tête des pages d'états financiers
    pages: int
    statements: tuple[Statement, ...]


INCOME = "Consolidated Statement of Income"
OPERATIONS = "Consolidated Statements of Operations"
CASH = "Consolidated Statement of Cash Flows"
DECEMBER = "Years ended December 31 (Millions, except per share amounts)"
SEPTEMBER = "Years ended September (In millions, except per share amounts)"
QUARTER = "Three months ended (In millions, except per share amounts)"

REPORTS: tuple[Report, ...] = (
    Report(
        "3M_2017_10K",
        "3M",
        "3M Company and Subsidiaries",
        62,
        (
            Statement(
                40,
                INCOME,
                DECEMBER,
                ("2017", "2016", "2015"),
                rows("""
Net sales                      | $31,657 | $30,109 | $30,274 | bold revenue
  Cost of sales                | 16,055  | 15,118  | 15,383  |
Operating income               | 7,692   | 7,027   | 6,946   | bold op_income
Net income attributable to 3M  | $ 4,858 | $ 5,050 | $ 4,833 | bold net_income
Earnings per share - diluted   | $ 7.93  | $ 8.16  | $ 7.58  | eps
"""),
            ),
            Statement(
                56,
                CASH,
                DECEMBER,
                ("2017", "2016", "2015"),
                rows("""
Cash flows from investing activities |         |         |         | bold
  Purchases of property, plant and equipment (PP&E) | (1,373) | (1,420) | (1,461) | capex
"""),
            ),
        ),
    ),
    Report(
        "3M_2018_10K",
        "3M",
        "3M Company and Subsidiaries",
        60,
        (
            Statement(
                42,
                INCOME,
                DECEMBER,
                ("2018", "2017", "2016"),
                rows("""
Net sales                                           | $32,765 | $31,657 | $30,109 | bold revenue
Operating expenses                                  |         |         |         | bold
  Cost of sales                                     | 16,682  | 16,055  | 15,118  |
  Selling, general and administrative expenses      | 7,602   | 6,626   | 6,311   |
  Research, development and related expenses        | 1,821   | 1,870   | 1,764   |
  Gain on sale of businesses                        | (547)   | (586)   | (111)   |
Total operating expenses                            | 25,558  | 23,965  | 23,082  | bold
Operating income                                    | 7,207   | 7,692   | 7,027   | bold op_income
Net income attributable to 3M                       | $ 5,349 | $ 4,858 | $ 5,050 | bold net_income
Earnings per share - diluted                        | $ 8.89  | $ 7.93  | $ 8.16  | eps
"""),
            ),
            Statement(
                58,
                CASH,
                DECEMBER,
                ("2018", "2017", "2016"),
                rows("""
Net cash provided by operating activities           | 6,439   | 6,240   | 6,662   | bold
Cash flows from investing activities                |         |         |         | bold
  Purchases of property, plant and equipment (PP&E) | (1,577) | (1,373) | (1,420) | capex
  Proceeds from sale of PP&E and other assets       | 262     | 49      | 58      |
  Acquisitions, net of cash acquired                | 13      | (2,023) | (16)    |
"""),
            ),
        ),
    ),
    Report(
        "AMD_2021_10K",
        "AMD",
        "Advanced Micro Devices, Inc.",
        60,
        (
            Statement(
                50,
                OPERATIONS,
                DECEMBER,
                ("2021", "2020", "2019"),
                rows("""
Net revenue       | $16,434 | $9,763  | $6,731 | bold revenue
Operating income  | 3,648   | 1,369   | 631    | bold op_income
Net income        | $ 3,162 | $ 2,490 | $ 341  | bold net_income
Earnings per share - diluted | $ 2.57 | $ 2.06 | $ 0.30 | eps
"""),
            ),
            Statement(
                55,
                CASH,
                DECEMBER,
                ("2021", "2020", "2019"),
                rows("""
Purchases of property and equipment | (301) | (294) | (217) | capex
"""),
            ),
        ),
    ),
    Report(
        "AMD_2022_10K",
        "AMD",
        "Advanced Micro Devices, Inc.",
        62,
        (
            Statement(
                51,
                OPERATIONS,
                DECEMBER,
                ("2022", "2021", "2020"),
                rows("""
Net revenue       | $23,601 | $16,434 | $9,763  | bold revenue
Operating income  | 1,264   | 3,648   | 1,369   | bold op_income
Net income        | $ 1,320 | $ 3,162 | $ 2,490 | bold net_income
Earnings per share - diluted | $ 0.84 | $ 2.57 | $ 2.06 | eps
"""),
            ),
            Statement(
                56,
                CASH,
                DECEMBER,
                ("2022", "2021", "2020"),
                rows("""
Purchases of property and equipment | (450) | (301) | (294) | capex
"""),
            ),
        ),
    ),
    Report(  # un rapport trimestriel : c'est lui que le filtre « type de document » isole
        "AMD_2022Q2_10Q",
        "AMD",
        "Advanced Micro Devices, Inc.",
        44,
        (
            Statement(
                4,
                "Condensed Consolidated Statements of Operations",
                QUARTER,
                ("Jun 25, 2022", "Jun 26, 2021"),
                rows("""
Net revenue       | $6,550 | $3,850 | bold revenue
Operating income  | 526    | 831    | bold op_income
Net income        | $ 447  | $ 710  | bold net_income
Earnings per share - diluted | $ 0.27 | $ 0.58 | eps
"""),
            ),
        ),
    ),
    Report(
        "APPLE_2021_10K",
        "Apple",
        "Apple Inc.",
        80,
        (
            Statement(
                28,
                OPERATIONS,
                SEPTEMBER,
                ("2021", "2020", "2019"),
                rows("""
Total net sales   | $365,817 | $274,515 | $260,174 | bold revenue
Operating income  | 108,949  | 66,288   | 63,930   | bold op_income
Net income        | $ 94,680 | $ 57,411 | $ 55,256 | bold net_income
Earnings per share - diluted | $ 5.61 | $ 3.28 | $ 2.97 | eps
"""),
            ),
            Statement(
                32,
                CASH,
                SEPTEMBER,
                ("2021", "2020", "2019"),
                rows("""
Payments for acquisition of property, plant and equipment | (11,085) | (7,309) | (10,495) | capex
"""),
            ),
        ),
    ),
    Report(
        "APPLE_2022_10K",
        "Apple",
        "Apple Inc.",
        80,
        (
            Statement(
                28,
                OPERATIONS,
                SEPTEMBER,
                ("2022", "2021", "2020"),
                rows("""
Total net sales   | $394,328 | $365,817 | $274,515 | bold revenue
Operating income  | 119,437  | 108,949  | 66,288   | bold op_income
Net income        | $ 99,803 | $ 94,680 | $ 57,411 | bold net_income
Earnings per share - diluted | $ 6.11 | $ 5.61 | $ 3.28 | eps
"""),
            ),
            Statement(
                32,
                CASH,
                SEPTEMBER,
                ("2022", "2021", "2020"),
                rows("""
Payments for acquisition of property, plant and equipment | (10,708) | (11,085) | (7,309) | capex
"""),
            ),
        ),
    ),
)

DOC_NAMES = tuple(report.doc_name for report in REPORTS)


# --------------------------------------------------------------------------- #
# Les PDF
# --------------------------------------------------------------------------- #

_PAGE = (612, 792)  # Letter, en points
_COLUMNS = (372, 452, 532)  # bord droit des colonnes d'années
_GREY = (0.45, 0.45, 0.45)


def _draw_statement(pymupdf: Any, page: Any, report: Report, statement: Statement) -> None:
    def put(x: float, y: float, text: str, size: float = 9.5, bold: bool = False, color=None):
        page.insert_text(
            (x, y), text, fontsize=size, fontname="hebo" if bold else "helv", color=color
        )

    def put_right(x: float, y: float, text: str, bold: bool = False) -> None:
        width = pymupdf.get_text_length(text, fontname="hebo" if bold else "helv", fontsize=9.5)
        put(x - width, y, text, bold=bold)

    put(72, 80, report.header.upper(), size=10, bold=True)
    put(72, 96, statement.title, size=12, bold=True)
    put(72, 112, statement.subtitle, size=8.5)
    for x, year in zip(_COLUMNS, statement.years, strict=False):
        put_right(x, 132, year, bold=True)
    page.draw_line((72, 138), (540, 138), color=_GREY, width=0.5)
    y = 154
    for row in statement.rows:
        put(72 + 14 * row.indent, y, row.label, bold=row.bold)
        for x, value in zip(_COLUMNS, row.values, strict=False):
            put_right(x, y, value, bold=row.bold)
        y += 17


def write_pdf(path: Path, report: Report) -> None:
    """Un PDF de la taille d'un rapport, avec les états financiers sur leurs pages."""
    pymupdf = pdf_pages._import_pymupdf()
    statements = {statement.page: statement for statement in report.statements}
    doc = pymupdf.open()
    try:
        for number in range(1, report.pages + 1):
            page = doc.new_page(width=_PAGE[0], height=_PAGE[1])
            page.insert_text((72, 40), "Table of Contents", fontsize=8, color=_GREY)
            page.insert_text((300, 760), str(number), fontsize=9)
            page.insert_text((72, 776), FOOTER, fontsize=6.5, color=_GREY)
            if number in statements:
                _draw_statement(pymupdf, page, report, statements[number])
        doc.save(path)
    finally:
        doc.close()


# --------------------------------------------------------------------------- #
# Les passages (le « retriever » de la démo)
# --------------------------------------------------------------------------- #

_SENTENCES = {
    "revenue": "{label}: total revenue for {name} {period} was {amount}{previous}.",
    "op_income": "Operating income for {name} {period} was {amount}{previous}.",
    "net_income": "Net income attributable to {name} {period} was {amount}{previous}.",
    "capex": "Capital expenditures (purchases of property, plant and equipment) for {name} "
    "{period} were {amount}{previous}.",
    "eps": "Diluted earnings per share for {name} {period} were {amount}{previous}.",
}
_ORDINALS = {1: "first", 2: "second", 3: "third", 4: "fourth"}


def _cell(value: str) -> str:
    """Le montant d'une cellule, comme sur la page : « $ 5,349 » ou « (1,577) » -> « 5,349 »."""
    return value.replace("$", "").replace(" ", "").strip("()")


def _money(kind: str, number: str) -> str:
    """« $32,765 million », ou « $8.89 per share » pour un bénéfice par action."""
    return f"${number} per share" if kind == "eps" else f"${number} million"


def demo_chunks() -> list[Chunk]:
    """Un passage par ligne marquée des états financiers, avec la page où elle est imprimée.

    Le montant du passage est celui de la page : on peut donc toujours le surligner dessus.
    Un rapport annuel donne aussi les colonnes des exercices précédents, entre parenthèses
    (« (2017: $31,657 million; 2016: ...) ») : ces montants sont sur la même page.
    """
    chunks: list[Chunk] = []
    for report in REPORTS:
        info = parse_doc_info(report.doc_name)
        if info.quarter:
            period = f"in the {_ORDINALS[info.quarter]} quarter of {info.year}"
        else:
            period = f"in {info.year}"
        for statement in report.statements:
            meta = ChunkMetadata(
                company=info.company,
                year=info.year,
                quarter=info.quarter,
                doc_type=info.doc_type,
                doc_name=report.doc_name,
                page=statement.page,
            )
            for row in statement.rows:
                if row.kind is None:
                    continue
                earlier = [
                    f"{year}: {_money(row.kind, _cell(value))}"
                    for year, value in zip(statement.years[1:], row.values[1:], strict=False)
                    if not info.quarter
                ]
                text = _SENTENCES[row.kind].format(
                    label=row.label,
                    name=report.name,
                    period=period,
                    amount=_money(row.kind, row.amount),
                    previous=f" ({'; '.join(earlier)})" if earlier else "",
                )
                chunk_id = f"{report.doc_name}-p{statement.page}-{row.kind}"
                chunks.append(Chunk(id=chunk_id, text=text, metadata=meta))
    return chunks


def demo_retriever() -> InMemoryRetriever:
    return InMemoryRetriever(demo_chunks())


# --------------------------------------------------------------------------- #
# Le faux modèle de chat
# --------------------------------------------------------------------------- #

_NBSP = " "

# Une phrase de chacun des prompts de l'agent, pour reconnaître l'appel (testées dans
# tests/test_api_demo.py : si l'agent change ses prompts, le test le dit).
COMPARE_MARKER = "Donne la société et la métrique"  # COMPARE_PARAMS_PROMPT
METRIC_MARKER = "Trouve la valeur de"  # METRIC_PROMPT
CALC_MARKER = "La question demande un calcul"  # CALC_INSTRUCTIONS

_PASSAGE = re.compile(
    r"Passage \d+ (?P<cite>\[(?P<company>[^,\]]+), (?P<year>\d{4}), p\. (?P<page>\d+)\])\n"
    r"(?P<text>.*?)(?=\n\nPassage \d+ \[|\n\n(?:Question|Trouve)|\Z)",
    re.S,
)
_AMOUNT = re.compile(r"\$(?P<number>\d[\d,]*(?:\.\d+)?) (?P<unit>million|per share)")
_EARLIER = re.compile(r"(?P<year>\d{4}): \$(?P<number>\d[\d,]*(?:\.\d+)?)")  # « 2017: $31,657 »
_QUARTER = re.compile(r"in the (?P<rank>first|second|third|fourth) quarter of")
_QUARTERS_FR = {"first": "1er", "second": "2e", "third": "3e", "fourth": "4e"}
_ASKS_QUARTER = re.compile(r"trimestr|quarter|\bQ[1-4]\b", re.IGNORECASE)
_ASKED = re.compile(r"Question : (?P<question>.*?)\n\nRéponse \(en citant", re.S)
_COMPARE_ASKED = re.compile(r"Question : (?P<question>.*?)\n\nDonne la société", re.S)
_METRIC_ASKED = re.compile(r"«\s*(?P<metric>.+?)\s*»\s*pour")
_METRIC_YEAR = re.compile(r"sur l'exercice (?P<year>\d{4})")  # METRIC_PROMPT

UNSUPPORTED = (
    "Mode démonstration : ce modèle simulé ne sait répondre qu'aux questions sur le chiffre "
    "d'affaires, le résultat d'exploitation, le résultat net, les dépenses d'investissement, "
    "le bénéfice par action et les marges de 3M, AMD et Apple."
)
NOT_FOUND = "Je n'ai pas trouvé cette valeur dans les passages fournis."


@dataclass(frozen=True)
class Metric:
    key: str  # l'un des KINDS
    english: str  # le terme du rapport, donné à l'outil compare_years
    title: str  # « Chiffre d'affaires »
    phrase: str  # « le chiffre d'affaires »
    verb: str  # « est » | « sont »
    in_question: re.Pattern[str]  # comment la question la désigne
    in_passage: re.Pattern[str]  # comment les passages la désignent


def _pattern(regex: str) -> re.Pattern[str]:
    return re.compile(regex, re.IGNORECASE)


METRICS: dict[str, Metric] = {
    metric.key: metric
    for metric in (
        Metric(
            "revenue",
            "total revenue",
            "Chiffre d'affaires",
            "le chiffre d'affaires",
            "est",
            _pattern(r"chiffre d.affaires|revenue|net sales|ventes"),
            _pattern(r"total revenue"),
        ),
        Metric(
            "op_income",
            "operating income",
            "Résultat d'exploitation",
            "le résultat d'exploitation",
            "est",
            _pattern(r"résultat d.exploitation|operating income|operating profit"),
            _pattern(r"operating income"),
        ),
        Metric(
            "net_income",
            "net income",
            "Résultat net",
            "le résultat net",
            "est",
            _pattern(r"résultat net|net income|bénéfice net|net earnings"),
            _pattern(r"net income"),
        ),
        Metric(
            "capex",
            "capital expenditures",
            "Dépenses d'investissement",
            "les dépenses d'investissement",
            "sont",
            _pattern(r"dépenses d.investissement|capital expenditure|capex"),
            _pattern(r"capital expenditures"),
        ),
        Metric(
            "eps",
            "diluted earnings per share",
            "Bénéfice par action dilué",
            "le bénéfice par action dilué",
            "est",
            _pattern(r"bénéfice par action|\bbpa\b|earnings per share|\beps\b"),
            _pattern(r"earnings per share"),
        ),
    )
}


@dataclass(frozen=True)
class Ratio:
    pattern: re.Pattern[str]
    numerator: str
    denominator: str
    result: str  # {de} = « de 3M » ou « d'AMD » ; {period} = « en 2018 »


RATIOS = (
    Ratio(
        _pattern(r"marge op[ée]rationnelle|operating margin|marge d.exploitation"),
        "op_income",
        "revenue",
        "la marge opérationnelle {de} {period} est de {pct}.",
    ),
    Ratio(
        _pattern(r"marge nette|net (?:profit )?margin"),
        "net_income",
        "revenue",
        "la marge nette {de} {period} est de {pct}.",
    ),
    Ratio(
        # les dépenses d'investissement ET un mot de ratio, dans n'importe quel ordre
        _pattern(
            r"(?=.*(?:investissement|capex|capital expenditure))(?=.*(?:%|pourcent|\bpart\b|ratio))"
        ),
        "capex",
        "revenue",
        "les dépenses d'investissement {de} {period} représentent {pct} de son chiffre d'affaires.",
    ),
)

_NAMES = {company_key(report.name): report.name for report in REPORTS}  # « apple » -> « Apple »
_ALIASES = {"advanced micro devices": "AMD"}


@dataclass(frozen=True)
class Passage:
    cite: str
    company: str
    year: int
    page: int
    text: str

    @property
    def amount(self) -> float | None:
        """Le montant de l'exercice (ou du trimestre) du rapport : le premier du passage."""
        found = _AMOUNT.search(self.text)
        return float(found["number"].replace(",", "")) if found else None

    @property
    def per_share(self) -> bool:
        found = _AMOUNT.search(self.text)
        return bool(found) and found["unit"] == "per share"

    @property
    def quarterly(self) -> bool:
        return _QUARTER.search(self.text) is not None

    @property
    def period(self) -> str:
        """« en 2018 », ou « au 2e trimestre 2022 » pour un rapport trimestriel."""
        found = _QUARTER.search(self.text)
        if found:
            return f"au {_QUARTERS_FR[found['rank']]} trimestre {self.year}"
        return f"en {self.year}"

    def amount_for(self, year: int) -> float | None:
        """Le montant de l'exercice `year` : celui du rapport, ou une colonne précédente.

        Un trimestre n'est pas un exercice : un passage trimestriel ne donne rien.
        """
        if self.quarterly:
            return None
        if year == self.year:
            return self.amount
        for earlier in _EARLIER.finditer(self.text):
            if int(earlier["year"]) == year:
                return float(earlier["number"].replace(",", ""))
        return None

    def money(self, amount: float) -> str:
        """« 32 765 millions de dollars », ou « 8,89 dollars par action »."""
        if self.per_share:
            return f"{_fr(amount, 2)} dollars par action"
        return f"{_fr(amount)} millions de dollars"


def _prompt_text(messages: Any) -> str:
    items = [messages] if isinstance(messages, str) else list(messages)
    return "\n\n".join(str(getattr(item, "content", item)) for item in items)


def _passages(prompt: str) -> list[Passage]:
    return [
        Passage(m["cite"], m["company"], int(m["year"]), int(m["page"]), m["text"].strip())
        for m in _PASSAGE.finditer(prompt)
    ]


def _fr(value: float, decimals: int = 0) -> str:
    """32765.0 -> « 32 765 » ; 22.0 -> « 22,0 » (espace insécable, virgule)."""
    return f"{value:,.{decimals}f}".replace(",", _NBSP).replace(".", ",")


def _de(company: str) -> str:
    """« de 3M », « d'AMD », « d'Apple »."""
    name = _NAMES.get(company_key(company), company)
    return f"d'{name}" if name[:1].casefold() in "aeiouyh" else f"de {name}"


def _metric_in(text: str) -> Metric | None:
    return next((m for m in METRICS.values() if m.in_question.search(text)), None)


def _company_in(text: str) -> str | None:
    for name in (*_NAMES.values(), *_ALIASES):
        if re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text, re.IGNORECASE):
            return _ALIASES.get(name, name)
    return None


def _compare_params(prompt: str) -> str:
    found = _COMPARE_ASKED.search(prompt)
    question = found["question"] if found else prompt
    metric = _metric_in(question)
    params = {"company": _company_in(question), "metric": metric.english if metric else None}
    return json.dumps(params, ensure_ascii=False)


def _metric_value(prompt: str) -> str:
    """La valeur de la métrique pour l'exercice demandé, lue dans la colonne de cet exercice
    (le rapport 2017 donne aussi 2016), avec son unité."""
    asked, wanted = _METRIC_ASKED.search(prompt), _METRIC_YEAR.search(prompt)
    metric = _metric_in(asked["metric"]) if asked else None
    value, number, unit = None, 1, USD_MILLIONS
    for index, passage in enumerate(_passages(prompt), start=1):
        if not metric or not metric.in_passage.search(passage.text):
            continue
        amount = passage.amount_for(int(wanted["year"])) if wanted else passage.amount
        if amount is not None:
            value, number = amount, index
            unit = PER_SHARE if passage.per_share else USD_MILLIONS
            break
    return json.dumps({"value": value, "unit": unit, "passage": number})


def _relevant(passages: list[Passage], question: str) -> list[Passage]:
    """Les passages de la société et des années citées dans la question (s'il y en a).

    Les passages trimestriels sont écartés, sauf si la question parle d'un trimestre ou s'il
    n'y a qu'eux (filtre « 10-Q ») : un trimestre n'est pas l'exercice.
    """
    company, years = _company_in(question), find_years(question)
    if not _ASKS_QUARTER.search(question):
        passages = [p for p in passages if not p.quarterly] or passages
    if company:
        same = [p for p in passages if company_key(p.company) == company_key(company)]
        passages = same or passages
    if years:
        passages = [p for p in passages if p.year in years] or passages
    return passages


def _find(
    passages: list[Passage], key: str, like: Passage | None = None
) -> tuple[Passage, float] | None:
    """Le premier passage d'une métrique, avec son montant (de la même société et année que
    `like`, si donné)."""
    for passage in passages:
        amount = passage.amount
        if amount is None or not METRICS[key].in_passage.search(passage.text):
            continue
        if like is None or (passage.company, passage.year) == (like.company, like.year):
            return passage, amount
    return None


def _lookup(passages: list[Passage], question: str) -> str:
    metric = _metric_in(question)
    if metric is None:
        return UNSUPPORTED
    found = _find(passages, metric.key)
    if found is None:
        return NOT_FOUND
    passage, amount = found
    return (
        f"{metric.phrase.capitalize()} {_de(passage.company)} {passage.period} {metric.verb} "
        f"de {passage.money(amount)} {passage.cite}."
    )


def _calculation(passages: list[Passage], question: str) -> str:
    ratio = next((r for r in RATIOS if r.pattern.search(question)), None)
    if ratio is None:
        # « par action » est un mot de calcul pour le routeur, mais un bénéfice par action se lit.
        asked = _metric_in(question)
        return _lookup(passages, question) if asked and asked.key == "eps" else UNSUPPORTED
    top = _find(passages, ratio.numerator)
    bottom = _find(passages, ratio.denominator, like=top[0]) if top else None
    if top is None or bottom is None or not bottom[1]:
        return NOT_FOUND
    (top_passage, top_amount), (bottom_passage, bottom_amount) = top, bottom
    percent = f"{_fr(top_amount / bottom_amount * 100, 1)}{_NBSP}%"
    result = ratio.result.format(
        de=_de(top_passage.company), period=top_passage.period, pct=percent
    )
    numerator, denominator = METRICS[ratio.numerator], METRICS[ratio.denominator]
    return (
        "Valeurs utilisées :\n"
        f"- {numerator.title} : {_fr(top_amount)} millions de dollars {top_passage.cite}\n"
        f"- {denominator.title} : {_fr(bottom_amount)} millions de dollars {bottom_passage.cite}"
        f"\n\nCalcul : {_fr(top_amount)} / {_fr(bottom_amount)} = {percent}\n\n"
        f"Résultat : {result}"
    )


def _answer(prompt: str) -> str:
    asked = _ASKED.search(prompt)
    passages = _passages(prompt)
    if not asked or not passages:
        return UNSUPPORTED
    question = asked["question"].strip()
    passages = _relevant(passages, question)
    if CALC_MARKER in prompt:
        return _calculation(passages, question)
    return _lookup(passages, question)


class DemoChatModel:
    """Faux modèle de chat : lit les passages du prompt et répond avec des gabarits.

    Même interface que les modèles LangChain pour l'agent : `invoke(messages)` renvoie un
    message dont `.content` est le texte. `delay` (en secondes) simule le temps de réflexion
    d'un vrai modèle, pour qu'on voie l'indicateur de progression de l'interface.

    Il répond aux trois sortes d'appels de l'agent : les paramètres d'une comparaison
    (société, métrique), la valeur d'une métrique dans des passages, et la réponse rédigée.
    """

    def __init__(self, delay: float = 0.0) -> None:
        self.delay = delay

    def invoke(self, messages: Any, _config: Any = None, **_kwargs: Any) -> AIMessage:
        if self.delay > 0:
            time.sleep(self.delay)
        prompt = _prompt_text(messages)
        if COMPARE_MARKER in prompt:
            return AIMessage(content=_compare_params(prompt))
        if METRIC_MARKER in prompt:
            return AIMessage(content=_metric_value(prompt))
        return AIMessage(content=_answer(prompt))


# --------------------------------------------------------------------------- #
# Mise en place
# --------------------------------------------------------------------------- #


def write_corpus(root: str | Path) -> Path:
    """Écrit `root/pdfs/*.pdf` et `root/index/manifest.json` ; renvoie `root`."""
    root = Path(root)
    pdf_dir, index_dir = root / "pdfs", root / "index"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    index_dir.mkdir(parents=True, exist_ok=True)
    for report in REPORTS:
        write_pdf(pdf_dir / f"{report.doc_name}.pdf", report)
    manifest = {
        "version": INDEX_VERSION,
        "demo": True,
        "documents": sorted(DOC_NAMES),
        "n_documents": len(REPORTS),
        "n_chunks": len(demo_chunks()),
    }
    (index_dir / MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return root


def install(root: str | Path, delay: float = 0.0) -> Path:
    """Branche la démo sur l'API : dossier de données, retriever et agent (faux LLM).

    Change l'état global de l'API (réglages, retriever, agent) : pour revenir à la normale,
    `tools.set_retriever(None)` et `main.set_graph(None)`.
    """
    root = write_corpus(root)
    config.settings = config.Settings(data_dir=root, index_dir=root / "index")
    tools.set_retriever(demo_retriever())
    # Le modèle simulé ne sait pas traduire : les passages de démo suffisent sans réécriture.
    main.set_graph(build_graph(llm=DemoChatModel(delay), rewrite=False))
    main.set_metric_extractor(LLMMetricExtractor(DemoChatModel(delay)))  # vue Comparer
    return root


def create_app(root: str | Path | None = None, delay: float | None = None) -> FastAPI:
    """L'application FastAPI de la démo : `uvicorn fri.api.demo:create_app --factory`.

    Dossier : `root`, sinon `FRI_DEMO_DIR`, sinon un dossier temporaire. Pause du faux modèle :
    `delay`, sinon `FRI_DEMO_DELAY`, sinon une demi-seconde.
    """
    folder = root or os.environ.get(ENV_DIR) or tempfile.mkdtemp(prefix="fri-demo-")
    if delay is None:
        delay = float(os.environ.get(ENV_DELAY, DEFAULT_DELAY))
    install(folder, delay)
    return main.app
