"""Filtre « type de document » de `POST /ask` (10-K, 10-Q...).

Le retriever sait filtrer par type (`HybridRetriever.search(..., doc_type=...)`), mais l'agent ne
transmet que la société et l'année à ses outils (`AgentState`, `search_filings`). Le type demandé
voyage donc dans une variable de contexte, le temps d'une question, et une enveloppe du retriever
la lit à chaque recherche : toutes les recherches de la question (RAG, `get_financial_metric`,
`compare_years`) sont filtrées, sans toucher à l'agent.

Si l'agent accepte un jour `doc_type` dans son état, ce module peut disparaître : il suffira de
le passer à `graph.invoke`.
"""

from __future__ import annotations

import inspect
import threading
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from fri.mcp_server import tools
from fri.schemas import DocType, SearchResult

# Un retriever qui ne sait pas filtrer par type (celui de la démonstration) : on lui demande
# plus de passages, puis on garde ceux du bon type.
OVERFETCH = 5

_wanted: ContextVar[DocType | None] = ContextVar("fri_doc_type", default=None)
_install_lock = threading.Lock()


@contextmanager
def only(doc_type: DocType | None) -> Generator[None, None, None]:
    """Les recherches faites dans ce bloc ne renvoient que des passages de ce type."""
    token = _wanted.set(doc_type)
    try:
        yield
    finally:
        _wanted.reset(token)


class DocTypeRetriever:
    """Même interface que le retriever qu'il enveloppe ; ajoute le type demandé par `only`."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self._native = "doc_type" in inspect.signature(inner.search).parameters

    def search(
        self, query: str, company: str | None = None, year: int | None = None, k: int = 8
    ) -> list[SearchResult]:
        doc_type = _wanted.get()
        if doc_type is None:
            return self.inner.search(query, company=company, year=year, k=k)
        if self._native:
            return self.inner.search(query, company=company, year=year, k=k, doc_type=doc_type)
        found = self.inner.search(query, company=company, year=year, k=k * OVERFETCH)
        return [r for r in found if r.chunk.metadata.doc_type == doc_type][:k]

    def __getattr__(self, name: str) -> Any:  # le reste (known_companies...) : tel quel
        return getattr(self.inner, name)


def install() -> None:
    """Enveloppe le retriever courant, une seule fois (sans effet s'il l'est déjà)."""
    with _install_lock:
        current = tools.get_retriever()
        if not isinstance(current, DocTypeRetriever):
            tools.set_retriever(DocTypeRetriever(current))
