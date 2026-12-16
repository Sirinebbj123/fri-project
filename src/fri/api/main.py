"""API FastAPI pour l'interface web.

* `POST /ask` : interroge l'agent LangGraph, réponse citée `[Société, Année, p. X]` ; filtres
  société, année et type de document ;
* `GET /health` : état de l'API et de l'index ;
* `GET /companies` : sociétés indexées et leurs documents ;
* `GET /page` : une page d'un rapport en PNG, avec un chiffre ou un texte surligné ;
* `GET /search` : les passages trouvés par la recherche hybride, sans LLM (vue Explorer) ;
* `POST /compare` : une métrique d'une société sur deux exercices, écart calculé en Python
  (vue Comparer).

Usage : uvicorn fri.api.main:app --reload

Le graphe de l'agent est construit une seule fois, à la première question : il charge alors
l'index (BM25 + ChromaDB) et le modèle de chat du .env. Si l'un des deux manque, l'API répond
503 avec la marche à suivre. Rien n'est mis en cache dans ce cas : la requête suivante réessaie,
donc inutile de relancer l'API après avoir construit l'index.
"""

from __future__ import annotations

import logging
import threading
from typing import Annotated, Any, Literal

from fastapi import FastAPI, HTTPException, Query, Response
from pydantic import BaseModel, Field, StringConstraints, field_validator

from fri import __version__, config
from fri.agent.graph import build_graph
from fri.api import doc_type_filter, pdf_pages
from fri.api.catalog import Catalog, CompanyInfo, load_catalog
from fri.ingestion.indexer import MANIFEST, read_manifest
from fri.mcp_server import tools
from fri.retrieval.filters import parse_doc_type
from fri.schemas import Answer, DocType, SearchResult, YearComparison

logger = logging.getLogger(__name__)

MAX_QUESTION_CHARS = 2000
MAX_COMPANY_CHARS = 100
MAX_HIGHLIGHT_CHARS = 200
MAX_HIGHLIGHTS = 10  # textes surlignés en même temps sur une page
MIN_YEAR, MAX_YEAR = 1990, 2100
MAX_METRIC_CHARS = 100
MAX_SEARCH_RESULTS = 30
PAGE_BROWSER_CACHE = "public, max-age=300"  # une page rendue ne change pas tant que le PDF reste

app = FastAPI(
    title="Financial Report Intelligence",
    version=__version__,
    description="Questions sur les rapports annuels (10-K, 10-Q), avec réponses citées "
    "[Société, Année, p. X].",
)

Question = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_QUESTION_CHARS)
]
Company = Annotated[str, StringConstraints(strip_whitespace=True, max_length=MAX_COMPANY_CHARS)]


class AskRequest(BaseModel):
    question: Question = Field(
        description=f"Question en langage naturel (1 à {MAX_QUESTION_CHARS} caractères)."
    )
    company: Company | None = Field(default=None, description="Filtre société, ex. « 3M ».")
    year: int | None = Field(
        default=None,
        ge=MIN_YEAR,
        le=MAX_YEAR,
        description=f"Filtre année du rapport ({MIN_YEAR}-{MAX_YEAR}), ex. 2018.",
    )
    doc_type: DocType | None = Field(
        default=None,
        description="Filtre type de document : « 10-K » (annuel), « 10-Q » (trimestriel)... "
        "« 10K » et « 10k » sont acceptés.",
    )

    @field_validator("company")
    @classmethod
    def _blank_company_means_no_filter(cls, value: str | None) -> str | None:
        return value or None

    @field_validator("doc_type", mode="before")
    @classmethod
    def _read_doc_type(cls, value: object) -> object:
        """« 10K », « 10-k » -> DocType.TEN_K ; vide = pas de filtre ; inconnu = 422."""
        if isinstance(value, str):
            return parse_doc_type(value) if value.strip() else None
        return value


class AskResponse(Answer):
    """`Answer` + les chiffres de la comparaison, que l'interface affiche sans lire le texte."""

    comparison: YearComparison | None = Field(
        default=None,
        description="Valeurs des deux années et écart (route « comparaison » seulement).",
    )


class Passage(BaseModel):
    """Un passage trouvé par la recherche, avec de quoi le citer et ouvrir sa page."""

    doc_name: str
    company: str
    year: int
    doc_type: DocType
    page: int
    text: str
    score: float

    @classmethod
    def from_result(cls, result: SearchResult) -> Passage:
        meta = result.chunk.metadata
        return cls(
            doc_name=meta.doc_name,
            company=meta.company,
            year=meta.year,
            doc_type=meta.doc_type,
            page=meta.page,
            text=result.chunk.text,
            score=result.score,
        )


Year = Annotated[int, Field(ge=MIN_YEAR, le=MAX_YEAR)]


class CompareRequest(BaseModel):
    company: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_COMPANY_CHARS)
    ] = Field(description="Société, ex. « 3M ».")
    metric: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_METRIC_CHARS)
    ] = Field(description="Métrique en anglais, comme dans les rapports, ex. « total revenue ».")
    year_a: Year = Field(description="Année de référence.")
    year_b: Year = Field(description="Année comparée : écart = valeur(year_b) - valeur(year_a).")


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"] = Field(
        description="« degraded » : l'API répond, mais /ask renverra 503 (index inutilisable)."
    )
    version: str
    index_loaded: bool = Field(description="manifest.json présent et lisible.")
    documents: int | None = Field(default=None, description="Rapports indexés (manifest.json).")
    chunks: int | None = Field(default=None, description="Passages indexés (manifest.json).")
    detail: str | None = Field(default=None, description="Pourquoi l'index n'est pas utilisable.")


class ErrorResponse(BaseModel):
    detail: str


_graph: Any | None = None
_graph_lock = threading.Lock()
_extractor: Any | None = None  # lit une valeur dans les passages (POST /compare)


def _unavailable(detail: str) -> HTTPException:
    return HTTPException(status_code=503, detail=detail)


def _index_problem(exc: Exception) -> str:
    """Pourquoi l'index n'est pas utilisable, sans chemin local ni trace."""
    if not (config.settings.index_dir / MANIFEST).is_file():
        return (
            "Index introuvable : construis-le avec `python -m fri.ingestion.indexer`, "
            "puis réessaie."
        )
    return f"Index inutilisable : {exc}"


def _check_index() -> None:
    """Charge le retriever (le vrai index, ou celui posé par `tools.set_retriever`)."""
    try:
        tools.get_retriever()
    except Exception as exc:  # manifeste absent ou d'une autre version, modèle introuvable...
        logger.warning("Index indisponible : %s", exc)
        raise _unavailable(_index_problem(exc)) from exc


def _load_llm() -> Any:
    """Crée le modèle de chat du .env, ou lève un 503 qui dit quoi installer ou renseigner."""
    from fri.agent.llm import get_chat_model  # importé ici : les tests peuvent le remplacer

    try:
        return get_chat_model()
    except ImportError as exc:  # paquet du fournisseur absent
        logger.warning("Paquet du fournisseur LLM manquant : %s", exc)
        raise _unavailable(f"Modèle de langage indisponible : {exc}") from exc
    except Exception as exc:  # clé API absente, LLM_PROVIDER inconnu...
        logger.warning("Modèle de langage non configuré : %s", exc)
        reason = str(exc).strip().rstrip(".")  # les SDK terminent déjà leur message par un point
        raise _unavailable(
            f"Modèle de langage non configuré (LLM_PROVIDER={config.settings.llm_provider}) : "
            f"{reason}. Vérifie le .env (clé API, LLM_MODEL)."
        ) from exc


def get_graph() -> Any:
    """Graphe LangGraph de l'agent, construit une seule fois (index et modèle chargés avec lui).

    Un 503 n'est jamais mis en cache : la requête suivante réessaie, donc l'API repart seule
    dès que l'index est construit ou la clé API renseignée.
    """
    global _graph
    if _graph is None:
        with _graph_lock:  # deux premières requêtes simultanées ne chargent pas l'index deux fois
            if _graph is None:
                _check_index()
                _graph = build_graph(llm=_load_llm())
                logger.info("Agent prêt : index et modèle de langage chargés.")
    return _graph


def set_graph(graph: Any | None) -> None:
    """Remplace le graphe (tests) ; None = le reconstruire à la prochaine question."""
    global _graph
    _graph = graph


def get_metric_extractor() -> Any:
    """L'extracteur de valeurs de `POST /compare` : le LLM du .env, ou un 503 explicite."""
    global _extractor
    if _extractor is None:
        from fri.agent.metrics import LLMMetricExtractor

        _extractor = LLMMetricExtractor(_load_llm())
    return _extractor


def set_metric_extractor(extractor: Any | None) -> None:
    """Remplace l'extracteur (tests, démo) ; None = le recréer avec le LLM du .env."""
    global _extractor
    _extractor = extractor


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """État de l'API et de l'index. Toujours 200 : « degraded » signale un index inutilisable."""
    try:
        manifest = read_manifest(config.settings.index_dir)
    except Exception as exc:  # absent, d'une autre version, JSON illisible...
        return HealthResponse(
            status="degraded", version=__version__, index_loaded=False, detail=_index_problem(exc)
        )
    return HealthResponse(
        status="ok",
        version=__version__,
        index_loaded=True,
        documents=manifest.get("n_documents"),
        chunks=manifest.get("n_chunks"),
    )


@app.post(
    "/ask",
    response_model=AskResponse,
    responses={
        503: {"model": ErrorResponse, "description": "Index ou modèle de langage indisponible."},
        500: {"model": ErrorResponse, "description": "Erreur interne de l'agent."},
    },
)
def ask(req: AskRequest) -> AskResponse:
    """Pose une question à l'agent ; la réponse cite ses sources `[Société, Année, p. X]`."""
    # get_graph() est appelé ici et non via Depends : FastAPI exécute les dépendances avant de
    # valider le corps, donc une requête invalide recevrait un 503 quand l'index manque.
    try:
        graph = get_graph()
        if req.doc_type is not None:
            doc_type_filter.install()
        with doc_type_filter.only(req.doc_type):
            state = graph.invoke(
                {"question": req.question, "company": req.company, "year": req.year, "route": None}
            )
        return AskResponse(**state["answer"].model_dump(), comparison=state.get("comparison"))
    except HTTPException:
        raise
    except Exception:
        logger.exception("L'agent a échoué")
        raise HTTPException(
            status_code=500,
            detail="Erreur interne pendant la génération de la réponse (voir les logs de l'API).",
        ) from None


def _catalog() -> Catalog:
    """Catalogue des documents indexés, ou un 503 qui explique comment construire l'index."""
    try:
        return load_catalog()
    except Exception as exc:  # manifeste absent, d'une autre version, JSON illisible...
        logger.warning("Catalogue indisponible : %s", exc)
        raise _unavailable(_index_problem(exc)) from exc


@app.get(
    "/companies",
    response_model=list[CompanyInfo],
    responses={503: {"model": ErrorResponse, "description": "Index introuvable ou inutilisable."}},
)
def companies() -> list[CompanyInfo]:
    """Sociétés indexées et leurs documents (société, année, type, nom du PDF), triés."""
    return list(_catalog().companies)


@app.get(
    "/page",
    response_class=Response,
    responses={
        200: {"content": {"image/png": {}}, "description": "Image PNG de la page."},
        404: {"model": ErrorResponse, "description": "Document, PDF ou page introuvable."},
        503: {"model": ErrorResponse, "description": "Index introuvable ou PyMuPDF absent."},
        500: {"model": ErrorResponse, "description": "PDF illisible."},
    },
)
def page_image(
    doc_name: Annotated[
        str, Query(min_length=1, max_length=200, description="Document indexé, ex. 3M_2018_10K.")
    ],
    page: Annotated[int, Query(ge=1, description="Numéro de page, 1 = première page.")],
    highlight: Annotated[
        list[Annotated[str, StringConstraints(max_length=MAX_HIGHLIGHT_CHARS)]] | None,
        Query(
            max_length=MAX_HIGHLIGHTS,
            description="Texte ou chiffre à surligner, ex. 32,765 : les lignes de la page qui le "
            "contiennent sont surlignées en ambre (casse ignorée). Répétable "
            "(`highlight=7,207&highlight=32,765`) : une marge se lit sur deux lignes.",
        ),
    ] = None,
) -> Response:
    """Une page d'un rapport indexé en PNG, avec les lignes qui contiennent `highlight` en ambre.

    Seuls les documents de `GET /companies` sont lisibles : `doc_name` n'est jamais utilisé
    comme chemin tel quel.
    """
    doc = _catalog().documents.get(doc_name)
    if doc is None:  # jamais de chemin construit à partir d'un nom absent de l'index
        raise HTTPException(
            status_code=404, detail="Document inconnu : GET /companies liste les documents indexés."
        )
    path = pdf_pages.pdf_path(doc.doc_name)
    if not path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Le PDF de ce document n'est pas disponible sur le serveur (dossier data/pdfs).",
        )
    try:
        png = pdf_pages.render_page_cached(path, page, highlight)
    except pdf_pages.PageNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ImportError as exc:  # PyMuPDF absent
        logger.warning("Rendu impossible : %s", exc)
        raise _unavailable(str(exc)) from exc
    except Exception:
        logger.exception("Impossible d'afficher la page")
        raise HTTPException(
            status_code=500,
            detail="Impossible d'afficher cette page (voir les logs de l'API).",
        ) from None
    headers = {"Cache-Control": PAGE_BROWSER_CACHE}
    return Response(content=png, media_type="image/png", headers=headers)


@app.get(
    "/search",
    response_model=list[Passage],
    responses={503: {"model": ErrorResponse, "description": "Index introuvable ou inutilisable."}},
)
def search(
    query: Annotated[
        str,
        Query(min_length=1, max_length=MAX_QUESTION_CHARS, description="Termes à chercher."),
    ],
    company: Annotated[str | None, Query(max_length=MAX_COMPANY_CHARS)] = None,
    year: Annotated[int | None, Query(ge=MIN_YEAR, le=MAX_YEAR)] = None,
    doc_type: Annotated[str | None, Query(description="10-K, 10-Q... (vide = tous).")] = None,
    k: Annotated[int, Query(ge=1, le=MAX_SEARCH_RESULTS)] = 10,
) -> list[Passage]:
    """Les passages les plus pertinents (BM25 + vecteurs, fusion RRF), sans appel au LLM."""
    if not query.strip():
        raise HTTPException(status_code=422, detail="Saisissez des termes à chercher.")
    try:
        wanted = parse_doc_type(doc_type) if doc_type and doc_type.strip() else None
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    _check_index()
    try:
        if wanted is not None:
            doc_type_filter.install()
        with doc_type_filter.only(wanted):
            results = tools.search_filings(
                query, company=(company or "").strip() or None, year=year, k=k
            )
    except Exception:
        logger.exception("La recherche a échoué")
        raise HTTPException(
            status_code=500, detail="Erreur interne pendant la recherche (voir les logs de l'API)."
        ) from None
    return [Passage.from_result(r) for r in results]


@app.post(
    "/compare",
    response_model=YearComparison,
    responses={
        404: {"model": ErrorResponse, "description": "Valeur introuvable dans les rapports."},
        422: {"model": ErrorResponse, "description": "Requête invalide (années identiques...)."},
        503: {"model": ErrorResponse, "description": "Index ou modèle de langage indisponible."},
    },
)
def compare(req: CompareRequest) -> YearComparison:
    """Compare une métrique sur deux exercices : le LLM lit les valeurs, Python fait l'écart."""
    if req.year_a == req.year_b:
        raise HTTPException(status_code=422, detail="Choisissez deux années différentes.")
    _check_index()
    extractor = get_metric_extractor()
    try:
        return tools.compare_years(
            req.company, req.metric, req.year_a, req.year_b, extractor=extractor
        )
    except tools.MetricNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception:
        logger.exception("La comparaison a échoué")
        raise HTTPException(
            status_code=500,
            detail="Erreur interne pendant la comparaison (voir les logs de l'API).",
        ) from None
