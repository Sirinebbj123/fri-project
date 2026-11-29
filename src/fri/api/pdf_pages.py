"""Une page de rapport en PNG, avec les lignes qui contiennent un texte surlignées en ambre.

Les lignes sont celles de l'indexeur (`fri.ingestion.layout`) : une ligne de tableau reste
entière (libellé et chiffres) et deux colonnes de texte ne sont pas fusionnées. Le surlignage
est dessiné sur la page en mémoire : le PDF sur le disque n'est jamais modifié.
"""

from __future__ import annotations

import threading
import unicodedata
from collections.abc import Iterable, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

from fri import config
from fri.api.catalog import is_plain_filename
from fri.ingestion.layout import Row, WordBox, group_rows, order_blocks, row_text

AMBER = (0xF2 / 255, 0xB4 / 255, 0x41 / 255)  # #F2B441
HIGHLIGHT_OPACITY = 0.4  # translucide : le texte reste lisible sous le surlignage
HIGHLIGHT_PAD = (2.0, 1.0)  # marge autour d'une ligne, en points (horizontale, verticale)
RENDER_ZOOM = 2.0  # 144 dpi : les chiffres des tableaux restent lisibles
MAX_SIDE_PIXELS = 3000  # garde-fou : une page géante n'est pas rendue à pleine échelle
CACHE_SIZE = 64  # pages gardées en mémoire (environ 0,3 Mo chacune)

# PyMuPDF n'est pas thread-safe : les requêtes (threads de FastAPI) rendent une page à la fois.
_PYMUPDF_LOCK = threading.Lock()

Rect4 = tuple[float, float, float, float]


class PageNotFoundError(LookupError):
    """La page demandée n'existe pas dans ce PDF."""

    def __init__(self, page: int, page_count: int) -> None:
        plural = "s" if page_count > 1 else ""
        super().__init__(f"Page {page} introuvable : ce document a {page_count} page{plural}.")
        self.page = page
        self.page_count = page_count


def pdf_dir() -> Path:
    return config.settings.data_dir / "pdfs"


def pdf_path(doc_name: str) -> Path:
    """Chemin du PDF d'un document du catalogue (`data/pdfs/<doc_name>.pdf`)."""
    if not is_plain_filename(doc_name):
        raise ValueError("Nom de document invalide.")
    return pdf_dir() / f"{doc_name}.pdf"


# --------------------------------------------------------------------------- #
# Quelles lignes surligner ?
# --------------------------------------------------------------------------- #


def normalize(text: str) -> str:
    """Minuscules, espaces unifiés, formes compatibles (« ﬁ » -> « fi »), pour comparer."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _standalone(text: str, start: int, end: int) -> bool:
    """Vrai si `text[start:end]` n'est pas un morceau d'un mot ou d'un nombre plus long.

    « 32,765 » ne doit pas être trouvé dans « 132,765 », « 32,765,000 » ou « 32,765.4 ».
    """
    before = text[start - 1] if start > 0 else " "
    after = text[end] if end < len(text) else " "
    if text[start].isalnum() and (
        before.isalnum() or (before in ",." and start >= 2 and text[start - 2].isdigit())
    ):
        return False
    return not (
        text[end - 1].isalnum()
        and (after.isalnum() or (after in ",." and text[end + 1 : end + 2].isdigit()))
    )


def _rows_containing(block: Sequence[Row], needle: str) -> set[int]:
    """Positions des lignes d'un bloc de lecture qui contiennent `needle` (une phrase peut
    couvrir 2 lignes)."""
    texts = [normalize(row_text(row)) for row in block]
    joined = " ".join(texts)
    spans: list[tuple[int, int]] = []
    position = 0
    for text in texts:
        spans.append((position, position + len(text)))
        position += len(text) + 1

    hit: set[int] = set()
    start = joined.find(needle)
    while start != -1:
        end = start + len(needle)
        if _standalone(joined, start, end):
            hit.update(i for i, (a, b) in enumerate(spans) if a < end and b > start)
        start = joined.find(needle, start + 1)
    return hit


def needles(highlight: str | Sequence[str] | None) -> tuple[str, ...]:
    """Les textes à surligner, normalisés : sans doublon ni texte vide, dans un ordre fixe.

    Un chiffre ou plusieurs (« 7,207 » et « 32,765 » pour une marge) : l'ordre demandé n'a pas
    d'importance, ce qui permet de partager le cache.
    """
    if highlight is None:
        return ()
    items = [highlight] if isinstance(highlight, str) else list(highlight)
    return tuple(sorted({found for found in map(normalize, items) if found}))


def highlight_rects(words: Iterable[WordBox], text: str | Sequence[str] | None) -> list[Rect4]:
    """Rectangles `(x0, y0, x1, y1)` des lignes de la page qui contiennent `text`.

    `text` : un texte, ou plusieurs (une ligne qui en contient deux n'est comptée qu'une fois).
    La comparaison ignore la casse et les espaces en trop ; chaque texte doit être un mot ou une
    suite de mots entiers (« 32,765 » n'est pas cherché dans « 132,765 »).
    """
    wanted = needles(text)
    if not wanted:
        return []
    rows, ref_height = group_rows(words)
    rects: list[Rect4] = []
    for block in order_blocks(rows, ref_height):
        hit: set[int] = set()
        for needle in wanted:
            hit |= _rows_containing(block, needle)
        for index in sorted(hit):
            row = block[index]
            rects.append(
                (
                    min(w[0] for w in row),
                    min(w[1] for w in row),
                    max(w[2] for w in row),
                    max(w[3] for w in row),
                )
            )
    return rects


# --------------------------------------------------------------------------- #
# Rendu
# --------------------------------------------------------------------------- #


def _import_pymupdf() -> Any:
    try:
        import pymupdf  # PyMuPDF >= 1.24
    except ImportError:
        try:
            import fitz as pymupdf  # anciennes versions de PyMuPDF
        except ImportError as exc:
            raise ImportError("PyMuPDF n'est pas installé : pip install pymupdf") from exc
    return pymupdf


def render_page(
    path: Path, page_number: int, highlight: str | Sequence[str] | None = None
) -> bytes:
    """PNG de la page `page_number` (1 = première page) du PDF `path`.

    Les lignes qui contiennent `highlight` (un texte ou plusieurs) sont recouvertes d'un
    aplat ambre translucide.
    Lève `PageNotFoundError` si la page n'existe pas.
    """
    pymupdf = _import_pymupdf()
    with _PYMUPDF_LOCK, pymupdf.open(path) as doc:
        if not 1 <= page_number <= doc.page_count:
            raise PageNotFoundError(page_number, doc.page_count)
        page = doc[page_number - 1]
        # Les mots et le dessin partagent le même repère (page non pivotée, origine de la
        # CropBox) : les rectangles se dessinent tels quels, même sur une page pivotée.
        words = [tuple(w[:5]) for w in page.get_text("words")]
        rects = highlight_rects(words, highlight)
        if rects:
            pad_x, pad_y = HIGHLIGHT_PAD
            shape = page.new_shape()
            # Un seul tracé pour toutes les lignes : deux lignes voisines qui se touchent ne
            # sont pas surlignées deux fois (pas de bande plus foncée à la jonction).
            for x0, y0, x1, y1 in rects:
                shape.draw_rect(pymupdf.Rect(x0 - pad_x, y0 - pad_y, x1 + pad_x, y1 + pad_y))
            shape.finish(color=None, fill=AMBER, fill_opacity=HIGHLIGHT_OPACITY)
            shape.commit()
        longest = max(page.rect.width, page.rect.height) or 1.0
        zoom = min(RENDER_ZOOM, MAX_SIDE_PIXELS / longest)
        pixmap = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
        return pixmap.tobytes("png")


@lru_cache(maxsize=CACHE_SIZE)
def _render_cached(
    path: str, mtime_ns: int, size: int, page_number: int, wanted: tuple[str, ...]
) -> bytes:
    """`mtime_ns` et `size` font partie de la clé : un PDF remplacé n'est pas servi périmé."""
    return render_page(Path(path), page_number, wanted)


def render_page_cached(
    path: Path, page_number: int, highlight: str | Sequence[str] | None = None
) -> bytes:
    """Comme `render_page`, avec un cache LRU des pages déjà rendues."""
    stat = Path(path).stat()
    key = (str(path), stat.st_mtime_ns, stat.st_size, page_number, needles(highlight))
    return _render_cached(*key)


def clear_cache() -> None:
    """Oublie les pages en mémoire (tests)."""
    _render_cached.cache_clear()
