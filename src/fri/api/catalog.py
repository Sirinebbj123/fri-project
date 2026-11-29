"""Catalogue des documents indexés : société, année, trimestre, type et nom du PDF (manifest.json).

Le manifeste n'est relu que lorsque le fichier change (date et taille) : une mise à jour de
l'index (`python -m fri.ingestion.indexer --update`) est prise en compte sans redémarrer l'API.
La liste des documents sert aussi à valider le `doc_name` de `GET /page` : seuls les documents
indexés peuvent être lus sur le disque.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, Field

from fri import config
from fri.ingestion.indexer import MANIFEST, read_manifest
from fri.ingestion.metadata import company_key, parse_doc_info
from fri.schemas import DocType

logger = logging.getLogger(__name__)


class DocumentInfo(BaseModel):
    doc_name: str = Field(description="Nom du PDF sans extension, ex. 3M_2018_10K.")
    company: str = Field(description="Société, telle qu'écrite dans le nom du PDF.")
    year: int
    quarter: int | None = Field(
        default=None, description="Trimestre d'un 10-Q (PEPSICO_2023Q1_10Q -> 1), sinon null."
    )
    doc_type: DocType = Field(description="10-K, 10-Q, 8-K, earnings ou other.")


class CompanyInfo(BaseModel):
    company: str
    documents: list[DocumentInfo] = Field(description="Documents de la société, par année.")


@dataclass(frozen=True)
class Catalog:
    companies: tuple[CompanyInfo, ...]  # triées par nom, sans tenir compte de la casse
    documents: dict[str, DocumentInfo]  # nom du PDF -> infos (à ne pas modifier)


def is_plain_filename(name: str) -> bool:
    """Vrai pour un simple nom de fichier : ni dossier, ni `..`, ni lecteur, ni octet nul.

    Les mêmes règles sur tous les systèmes : un nom accepté ici ne peut pas sortir du dossier
    des PDF une fois collé à son chemin.
    """
    return bool(name) and name not in {".", ".."} and not any(c in name for c in "/\\:\x00")


def _document_info(doc_name: object) -> DocumentInfo | None:
    if not isinstance(doc_name, str) or not is_plain_filename(doc_name):
        logger.warning("Document ignoré (nom de fichier non sûr) : %r", doc_name)
        return None
    try:
        info = parse_doc_info(doc_name)
    except ValueError:
        logger.warning("Document ignoré (nom inattendu) : %s", doc_name)
        return None
    return DocumentInfo(
        doc_name=doc_name,
        company=info.company,
        year=info.year,
        quarter=info.quarter,
        doc_type=info.doc_type,
    )


@lru_cache(maxsize=8)
def _build_catalog(index_dir: str, mtime_ns: int, size: int) -> Catalog:
    """Construit le catalogue ; `mtime_ns` et `size` ne servent qu'à renouveler le cache."""
    manifest = read_manifest(index_dir)
    documents: dict[str, DocumentInfo] = {}
    for doc_name in manifest.get("documents") or []:
        info = _document_info(doc_name)
        if info is not None:
            documents[info.doc_name] = info

    # Une société = un nom normalisé (`company_key`), comme pour les filtres de recherche.
    groups: dict[str, list[DocumentInfo]] = {}
    for info in documents.values():
        groups.setdefault(company_key(info.company), []).append(info)
    companies: list[CompanyInfo] = []
    for docs in groups.values():
        docs.sort(key=lambda d: (d.year, d.doc_type, d.quarter or 0, d.doc_name))
        companies.append(CompanyInfo(company=docs[0].company, documents=docs))
    companies.sort(key=lambda c: (c.company.casefold(), c.company))
    return Catalog(companies=tuple(companies), documents=documents)


def load_catalog() -> Catalog:
    """Catalogue des documents indexés.

    Lève `FileNotFoundError` s'il n'y a pas de manifest.json (index pas construit) et
    `RuntimeError` si l'index vient d'une autre version, comme `read_manifest`.
    """
    index_dir = config.settings.index_dir
    stat = (Path(index_dir) / MANIFEST).stat()
    return _build_catalog(str(index_dir), stat.st_mtime_ns, stat.st_size)


def clear_cache() -> None:
    """Oublie le catalogue en mémoire (tests)."""
    _build_catalog.cache_clear()
