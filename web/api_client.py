"""Client HTTP de l'API FastAPI : tout ce que l'interface sait de l'API.

Les fonctions renvoient des objets simples ou lèvent `ApiError`, dont le message est en français
et dit quoi faire (lancer l'API, construire l'index...). L'interface n'affiche donc jamais de
trace et ne plante pas quand l'API est arrêtée ou répond 503.

L'adresse de l'API vient de la variable d'environnement `API_URL` (défaut : localhost:8000).
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import requests

DEFAULT_API_URL = "http://localhost:8000"
# (connexion, lecture) : la première question charge l'index et les modèles, elle peut être
# longue ; mais une API qui ne répond pas du tout se voit en quelques secondes.
ASK_TIMEOUT = (5, 180)
FAST_TIMEOUT = (1.5, 15)  # (connexion, lecture) pour les routes qui ne font que lire un fichier

START_API = ("uvicorn fri.api.main:app --reload",)
BUILD_INDEX = (
    "python data/download_financebench.py --companies 15",
    "python -m fri.ingestion.indexer",
)


def api_url() -> str:
    return os.getenv("API_URL", DEFAULT_API_URL).rstrip("/")


# --------------------------------------------------------------------------- #
# Ce que renvoie l'API
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Citation:
    company: str
    year: int
    page: int
    doc_name: str | None = None

    @property
    def label(self) -> str:
        return f"[{self.company}, {self.year}, p. {self.page}]"

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Citation:
        return cls(data["company"], int(data["year"]), int(data["page"]), data.get("doc_name"))


@dataclass(frozen=True)
class MetricValue:
    company: str
    year: int
    metric: str
    value: float
    unit: str
    citation: Citation

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> MetricValue:
        return cls(
            data["company"],
            int(data["year"]),
            data["metric"],
            float(data["value"]),
            data.get("unit") or "USD millions",
            Citation.from_json(data["citation"]),
        )


@dataclass(frozen=True)
class Comparison:
    """Les deux valeurs d'une comparaison entre années, et leur écart (calculé par l'agent)."""

    company: str
    metric: str
    year_a: MetricValue  # année de référence
    year_b: MetricValue
    delta: float  # valeur(year_b) - valeur(year_a)
    pct_change: float | None

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Comparison:
        pct = data.get("pct_change")
        return cls(
            data["company"],
            data["metric"],
            MetricValue.from_json(data["year_a"]),
            MetricValue.from_json(data["year_b"]),
            float(data["delta"]),
            None if pct is None else float(pct),
        )


@dataclass(frozen=True)
class Answer:
    question: str
    answer: str
    route: str | None
    citations: tuple[Citation, ...]  # sans doublon
    comparison: Comparison | None = None

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Answer:
        comparison = data.get("comparison")
        # Une comparaison peut lire ses deux exercices sur la même page (le 10-K 2018 donne
        # aussi 2017) : l'agent renvoie alors deux fois la même citation, on en garde une.
        citations = dict.fromkeys(Citation.from_json(c) for c in data.get("citations") or [])
        return cls(
            data["question"],
            data["answer"],
            data.get("route"),
            tuple(citations),
            Comparison.from_json(comparison) if comparison else None,
        )


@dataclass(frozen=True)
class Document:
    doc_name: str
    company: str
    year: int
    doc_type: str  # 10-K, 10-Q, 8-K, earnings, other
    quarter: int | None = None  # trimestre d'un 10-Q

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Document:
        return cls(
            data["doc_name"],
            data["company"],
            int(data["year"]),
            data["doc_type"],
            data.get("quarter"),
        )


@dataclass(frozen=True)
class Passage:
    """Un passage trouvé par la recherche (GET /search)."""

    doc_name: str
    company: str
    year: int
    doc_type: str
    page: int
    text: str
    score: float

    @property
    def label(self) -> str:
        return f"[{self.company}, {self.year}, p. {self.page}]"

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Passage:
        return cls(
            data["doc_name"],
            data["company"],
            int(data["year"]),
            data["doc_type"],
            int(data["page"]),
            data["text"],
            float(data["score"]),
        )


@dataclass(frozen=True)
class Company:
    company: str
    documents: tuple[Document, ...]

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Company:
        return cls(data["company"], tuple(Document.from_json(d) for d in data["documents"]))


@dataclass(frozen=True)
class Health:
    status: str  # ok | degraded
    version: str
    index_loaded: bool
    documents: int | None = None
    chunks: int | None = None
    detail: str | None = None

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Health:
        return cls(
            data["status"],
            data["version"],
            bool(data["index_loaded"]),
            data.get("documents"),
            data.get("chunks"),
            data.get("detail"),
        )


# --------------------------------------------------------------------------- #
# Erreurs
# --------------------------------------------------------------------------- #


class ApiError(Exception):
    """L'API est injoignable ou a refusé la requête, avec de quoi l'expliquer à l'utilisateur.

    `kind` : unreachable | timeout | index | llm | unavailable | invalid | not_found | server |
    bad_response. `commands` : commandes à lancer pour régler le problème ; `note` : précision ;
    `detail` : le message technique de l'API (cause exacte), à montrer discrètement.
    """

    def __init__(
        self,
        kind: str,
        message: str,
        commands: tuple[str, ...] = (),
        note: str | None = None,
        status: int | None = None,
        detail: str | None = None,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.commands = commands
        self.note = note
        self.status = status
        self.detail = detail  # le message technique de l'API, quand il apprend quelque chose

    @property
    def is_setup_problem(self) -> bool:
        """Problème de mise en place (API arrêtée, index absent...), pas un bogue."""
        return self.kind in {"unreachable", "timeout", "index", "llm", "unavailable"}


_VALIDATION_MESSAGES = {
    "question": "La question doit contenir entre 1 et 2000 caractères.",
    "year": "L'année doit être comprise entre 1990 et 2100.",
    "company": "Le nom de la société est trop long (100 caractères au maximum).",
    "doc_type": "Le type de document est inconnu (10-K, 10-Q, 8-K, earnings ou other).",
    "page": "Le numéro de page doit être un entier supérieur ou égal à 1.",
    "highlight": "Le texte à surligner est trop long.",
    "doc_name": "Le nom du document est invalide.",
}


def _validation_message(detail: Any) -> str:
    """Un 422 de FastAPI (liste d'erreurs par champ) -> une phrase en français."""
    if isinstance(detail, list):
        for error in detail:
            loc = error.get("loc") if isinstance(error, dict) else None
            field = loc[-1] if isinstance(loc, list) and loc else None
            if field in _VALIDATION_MESSAGES:
                return _VALIDATION_MESSAGES[field]
    return "La requête a été refusée : vérifiez la question et les filtres."


def _detail_text(detail: Any) -> str:
    return detail.strip() if isinstance(detail, str) else ""


def _unavailable_error(text: str, status: int) -> ApiError:
    """Un 503 : l'API dit ce qui manque ; l'interface l'explique et donne les commandes."""
    lowered = text.lower()
    if "index" in lowered:
        missing = "introuvable" in lowered
        return ApiError(
            "index",
            "L'index des rapports n'est pas encore construit."
            if missing
            else "L'index des rapports n'est pas utilisable.",
            commands=BUILD_INDEX if missing else BUILD_INDEX[1:],
            note="Pas besoin de relancer l'API : elle charge l'index à la prochaine question.",
            status=status,
            detail=None if missing else text,
        )
    if "modèle de langage" in lowered:
        return ApiError(
            "llm",
            "Le modèle de langage n'est pas configuré.",
            note="Renseignez la clé API du fournisseur dans le fichier .env (modèle : "
            ".env.example), puis relancez l'API.",
            status=status,
            detail=text,
        )
    if "pymupdf" in lowered:
        return ApiError(
            "unavailable",
            "L'affichage des pages de rapport demande PyMuPDF.",
            commands=("pip install pymupdf",),
            status=status,
            detail=text,
        )
    fallback = "Le service est momentanément indisponible."
    return ApiError("unavailable", text or fallback, status=status)


def _error_from_response(response: requests.Response) -> ApiError:
    status = response.status_code
    try:
        detail = response.json().get("detail")
    except (ValueError, AttributeError):
        detail = None
    text = _detail_text(detail)
    if status == 503:
        return _unavailable_error(text, status)
    if status == 422:
        return ApiError("invalid", _validation_message(detail), status=status)
    if status == 404:
        return ApiError("not_found", text or "Élément introuvable.", status=status)
    return ApiError("server", text or f"L'API a répondu par une erreur ({status}).", status=status)


def _request(method: str, path: str, *, timeout: Any, **kwargs: Any) -> requests.Response:
    url = api_url()
    try:
        response = requests.request(method, url + path, timeout=timeout, **kwargs)
    except requests.exceptions.ConnectTimeout as exc:
        raise _unreachable(url) from exc
    except requests.exceptions.Timeout as exc:
        raise ApiError(
            "timeout",
            "L'API met trop de temps à répondre.",
            note="La première question charge l'index et les modèles : patientez un moment, "
            "puis réessayez.",
        ) from exc
    except requests.exceptions.ConnectionError as exc:
        raise _unreachable(url) from exc
    except requests.exceptions.RequestException as exc:  # URL invalide, redirection infinie...
        raise ApiError(
            "unreachable", f"La requête vers l'API a échoué ({type(exc).__name__}).", START_API
        ) from exc
    if response.status_code >= 400:
        raise _error_from_response(response)
    return response


def _unreachable(url: str) -> ApiError:
    return ApiError(
        "unreachable",
        f"Impossible de joindre l'API (`{url}`). Elle n'est probablement pas lancée.",
        commands=START_API,
        note="Si l'API tourne ailleurs, définissez la variable d'environnement API_URL.",
    )


def _parsed(response: requests.Response, build: Any) -> Any:
    try:
        return build(response.json())
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ApiError(
            "bad_response",
            "Réponse inattendue de l'API : l'interface et l'API ne sont peut-être pas à la "
            "même version.",
        ) from exc


# --------------------------------------------------------------------------- #
# Appels
# --------------------------------------------------------------------------- #


def ask(
    question: str,
    company: str | None = None,
    year: int | None = None,
    doc_type: str | None = None,
) -> Answer:
    """Pose une question à l'agent (POST /ask), filtrée par société, année et type de document."""
    payload = {"question": question, "company": company, "year": year, "doc_type": doc_type}
    response = _request("POST", "/ask", timeout=ASK_TIMEOUT, json=payload)
    return _parsed(response, Answer.from_json)


def companies() -> list[Company]:
    """Sociétés indexées et leurs documents (GET /companies)."""
    response = _request("GET", "/companies", timeout=FAST_TIMEOUT)
    return _parsed(response, lambda data: [Company.from_json(item) for item in data])


def health() -> Health:
    """État de l'API et de l'index (GET /health)."""
    return _parsed(_request("GET", "/health", timeout=FAST_TIMEOUT), Health.from_json)


def page_image(doc_name: str, page: int, highlight: str | Sequence[str] | None = None) -> bytes:
    """PNG d'une page de rapport, avec `highlight` surligné (GET /page).

    `highlight` : un texte, ou plusieurs (le paramètre est répété : `highlight=a&highlight=b`).
    """
    params: dict[str, Any] = {"doc_name": doc_name, "page": page}
    wanted = [highlight] if isinstance(highlight, str) else list(highlight or ())
    if wanted := [text for text in wanted if text]:
        params["highlight"] = wanted
    response = _request("GET", "/page", timeout=FAST_TIMEOUT, params=params)
    if not response.headers.get("content-type", "").startswith("image/"):
        raise ApiError("bad_response", "L'API n'a pas renvoyé une image pour cette page.")
    return response.content


def search(
    query: str,
    company: str | None = None,
    year: int | None = None,
    doc_type: str | None = None,
    k: int = 10,
) -> list[Passage]:
    """Les passages trouvés par la recherche hybride, sans LLM (GET /search)."""
    params: dict[str, Any] = {"query": query, "k": k}
    params.update(
        {
            key: value
            for key, value in (("company", company), ("year", year), ("doc_type", doc_type))
            if value
        }
    )
    response = _request("GET", "/search", timeout=ASK_TIMEOUT, params=params)
    return _parsed(response, lambda data: [Passage.from_json(item) for item in data])


def compare(company: str, metric: str, year_a: int, year_b: int) -> Comparison:
    """Une métrique sur deux exercices, et l'écart calculé par l'API (POST /compare)."""
    payload = {"company": company, "metric": metric, "year_a": year_a, "year_b": year_b}
    response = _request("POST", "/compare", timeout=ASK_TIMEOUT, json=payload)
    return _parsed(response, Comparison.from_json)
