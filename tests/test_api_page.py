"""Tests de GET /page : PNG d'une page de PDF, lignes surlignées en ambre (PDF générés à la volée).

Les zones à contrôler sont calculées avec `Page.search_for` de PyMuPDF, indépendamment du code
testé, puis on compte les pixels de la couleur du surlignage dans l'image rendue.
"""

import json
import os
from concurrent.futures import ThreadPoolExecutor

import pytest

pymupdf = pytest.importorskip("pymupdf")  # sert aussi à générer les PDF de test
pytest.importorskip("fastapi")
pytest.importorskip("httpx")  # requis par le TestClient de Starlette
pytest.importorskip("langgraph")  # fri.api.main importe l'agent

from fastapi.testclient import TestClient  # noqa: E402

from fri import config  # noqa: E402
from fri.api import catalog, main, pdf_pages  # noqa: E402
from fri.ingestion.indexer import INDEX_VERSION, MANIFEST  # noqa: E402

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
ZOOM = pdf_pages.RENDER_ZOOM
# Couleur d'un fond blanc sous le surlignage : #F2B441 à HIGHLIGHT_OPACITY.
BAND = tuple(
    round(255 * (1 - pdf_pages.HIGHLIGHT_OPACITY) + 255 * c * pdf_pages.HIGHLIGHT_OPACITY)
    for c in pdf_pages.AMBER
)

NET_SALES = ("Net sales", "32,765", "31,657")
COST_OF_SALES = ("Cost of sales", "16,682", "16,055")
TOTAL_ASSETS = ("Total assets", "132,765", "10,000")
TITLE = ("Consolidated Statement of Income",)
LINE_1 = ("The company reported record",)
LINE_2 = ("revenue for fiscal 2018.",)
LINE_3 = ("Unrelated sentence about risk.",)


@pytest.fixture(autouse=True)
def fresh_caches():
    catalog.clear_cache()
    pdf_pages.clear_cache()
    yield
    catalog.clear_cache()
    pdf_pages.clear_cache()


def make_report(path, rotation=0, cropbox=None):
    """Rapport de 2 pages : un tableau de chiffres, puis un paragraphe sur deux lignes."""
    doc = pymupdf.open()
    page = doc.new_page(width=420, height=260)
    page.insert_text((30, 40), TITLE[0], fontsize=11)
    for i, (label, this_year, last_year) in enumerate([NET_SALES, COST_OF_SALES, TOTAL_ASSETS]):
        y = 80 + 18 * i
        page.insert_text((30, y), label, fontsize=10)
        page.insert_text((240, y), this_year, fontsize=10)
        page.insert_text((330, y), last_year, fontsize=10)
    if rotation:
        page.set_rotation(rotation)
    if cropbox:
        page.set_cropbox(pymupdf.Rect(*cropbox))
    page = doc.new_page(width=420, height=260)
    page.insert_text((30, 60), LINE_1[0], fontsize=10)
    page.insert_text((30, 74), LINE_2[0], fontsize=10)  # lignes voisines : bandes qui se touchent
    page.insert_text((30, 120), LINE_3[0], fontsize=10)
    doc.save(path)
    doc.close()
    return path


def row_rect(path, page_number, texts):
    """Zone (en points, sur la page affichée) de la ligne qui contient ces textes.

    Calculée par PyMuPDF seul. Le premier texte situe la ligne ; les suivants ne comptent que
    sur cette ligne (`search_for` cherche des sous-chaînes : « 32,765 » est aussi dans « 132,765 »).
    """
    with pymupdf.open(path) as doc:
        page = doc[page_number - 1]
        anchors = page.search_for(texts[0])
        assert len(anchors) == 1, f"le premier texte doit être unique sur la page : {texts[0]}"
        anchor = anchors[0]
        hits = [anchor]
        for text in texts[1:]:
            hits += [h for h in page.search_for(text) if h.y0 < anchor.y1 and h.y1 > anchor.y0]
        found = [pymupdf.Rect(hit) * page.rotation_matrix for hit in hits]
    return pymupdf.Rect(
        min(r.x0 for r in found),
        min(r.y0 for r in found),
        max(r.x1 for r in found),
        max(r.y1 for r in found),
    )


def pixels(png, rect):
    """Pixels (r, g, b) de `rect`, exprimé en points de page."""
    pix = pymupdf.Pixmap(png)
    x0, y0 = max(int(rect.x0 * ZOOM), 0), max(int(rect.y0 * ZOOM), 0)
    x1, y1 = min(int(rect.x1 * ZOOM), pix.width), min(int(rect.y1 * ZOOM), pix.height)
    samples, n = pix.samples, pix.n
    for y in range(y0, y1):
        base = y * pix.stride
        for x in range(x0, x1):
            yield tuple(samples[base + x * n : base + x * n + 3])


def is_band(pixel):
    return all(abs(a - b) <= 4 for a, b in zip(pixel, BAND, strict=True))


def is_ink(pixel):
    return sum(pixel) < 300


def band_fraction(png, rect):
    zone = list(pixels(png, rect))
    return sum(map(is_band, zone)) / len(zone)


def has_ink(png, rect):
    return any(map(is_ink, pixels(png, rect)))


@pytest.fixture
def report(tmp_path):
    return make_report(tmp_path / "REPORT_2018_10K.pdf")


# --- Rendu et surlignage ----------------------------------------------------------------------


def test_render_returns_a_png_of_the_page_size(report):
    png = pdf_pages.render_page(report, 1)
    assert png.startswith(PNG_SIGNATURE)
    pix = pymupdf.Pixmap(png)
    assert (pix.width, pix.height) == (420 * ZOOM, 260 * ZOOM)


def test_highlight_color_is_the_amber_of_the_theme():
    assert pdf_pages.AMBER == pytest.approx((0xF2 / 255, 0xB4 / 255, 0x41 / 255))  # #F2B441


def test_highlight_covers_the_whole_row_and_only_that_row(report):
    png = pdf_pages.render_page(report, 1, "32,765")
    assert band_fraction(png, row_rect(report, 1, NET_SALES)) > 0.6  # libellé et chiffres
    for other in (COST_OF_SALES, TOTAL_ASSETS, TITLE):
        assert band_fraction(png, row_rect(report, 1, other)) == 0


def test_highlight_is_translucent(report):
    """Un aplat opaque cacherait le texte : ici le chiffre reste lisible sous l'ambre."""
    zone = row_rect(report, 1, NET_SALES)
    plain = pdf_pages.render_page(report, 1)
    marked = pdf_pages.render_page(report, 1, "32,765")
    assert has_ink(plain, zone) and has_ink(marked, zone)
    assert not any(map(is_band, pixels(plain, zone)))
    assert any(map(is_band, pixels(marked, zone)))


def test_every_matching_row_is_highlighted(report):
    png = pdf_pages.render_page(report, 1, "sales")
    assert band_fraction(png, row_rect(report, 1, NET_SALES)) > 0.6
    assert band_fraction(png, row_rect(report, 1, COST_OF_SALES)) > 0.6
    assert band_fraction(png, row_rect(report, 1, TOTAL_ASSETS)) == 0


def test_text_that_is_not_on_the_page_leaves_it_untouched(report):
    plain = pdf_pages.render_page(report, 1)
    for text in (None, "", "   ", "absent de la page", "bénéfice net"):
        assert pdf_pages.render_page(report, 1, text) == plain


def test_several_texts_highlight_each_of_their_rows(report):
    """Une marge se lit sur deux lignes (résultat d'exploitation et chiffre d'affaires)."""
    png = pdf_pages.render_page(report, 1, ["32,765", "16,682"])
    assert band_fraction(png, row_rect(report, 1, NET_SALES)) > 0.6
    assert band_fraction(png, row_rect(report, 1, COST_OF_SALES)) > 0.6
    assert band_fraction(png, row_rect(report, 1, TOTAL_ASSETS)) == 0


def test_a_row_that_holds_two_of_the_texts_is_highlighted_once(report):
    """« net sales » et « 32,765 » sont sur la même ligne : une seule couche d'ambre."""
    both = pdf_pages.render_page(report, 1, ["net sales", "32,765"])
    assert both == pdf_pages.render_page(report, 1, "net sales")


def test_order_duplicates_and_missing_texts_do_not_change_the_image(report):
    expected = pdf_pages.render_page(report, 1, ["32,765", "16,682"])
    assert pdf_pages.render_page(report, 1, ["16,682", "", "32,765", " 32,765 "]) == expected
    one = pdf_pages.render_page(report, 1, "32,765")
    assert pdf_pages.render_page(report, 1, ["32,765", "absent de la page"]) == one
    assert pdf_pages.render_page(report, 1, []) == pdf_pages.render_page(report, 1)


def test_matching_ignores_case_and_extra_spaces(report):
    plain = pdf_pages.render_page(report, 1)
    marked = pdf_pages.render_page(report, 1, "net sales")
    assert marked != plain
    assert pdf_pages.render_page(report, 1, "  NET   Sales ") == marked


def test_a_number_is_not_found_inside_a_longer_one(report):
    """« 32,765 » n'est pas dans « 132,765 » (ni l'inverse) : on ne surligne pas l'autre ligne."""
    png = pdf_pages.render_page(report, 1, "132,765")
    assert band_fraction(png, row_rect(report, 1, TOTAL_ASSETS)) > 0.6
    assert band_fraction(png, row_rect(report, 1, NET_SALES)) == 0
    plain = pdf_pages.render_page(report, 1)
    for part in ("765", "32,76", "2,765"):  # morceaux de nombres : rien à surligner
        assert pdf_pages.render_page(report, 1, part) == plain


def test_a_phrase_can_span_two_lines(report):
    png = pdf_pages.render_page(report, 2, "record revenue")
    assert band_fraction(png, row_rect(report, 2, LINE_1)) > 0.6
    assert band_fraction(png, row_rect(report, 2, LINE_2)) > 0.6
    assert band_fraction(png, row_rect(report, 2, LINE_3)) == 0


def test_touching_lines_are_not_highlighted_twice(report):
    """Les bandes de deux lignes voisines se chevauchent : une seule couche d'ambre, pas deux."""
    png = pdf_pages.render_page(report, 2, "record revenue")
    first, second = row_rect(report, 2, LINE_1), row_rect(report, 2, LINE_2)
    pad = pdf_pages.HIGHLIGHT_PAD[1]
    low, high = second.y0 - pad, first.y1 + pad  # zone couverte par les deux bandes
    assert high > low, "le PDF de test n'a plus de bandes qui se chevauchent"
    middle = (low + high) / 2
    overlap = pymupdf.Rect(first.x0 + 2, middle - 0.3, first.x0 + 80, middle + 0.3)
    assert all(map(is_band, pixels(png, overlap)))


@pytest.mark.parametrize("rotation", [90, 180, 270])
def test_highlight_stays_on_its_row_on_a_rotated_page(tmp_path, rotation):
    path = make_report(tmp_path / "ROTATED_2018_10K.pdf", rotation=rotation)
    plain = pdf_pages.render_page(path, 1)
    png = pdf_pages.render_page(path, 1, "Net sales")
    net, cost = row_rect(path, 1, NET_SALES), row_rect(path, 1, COST_OF_SALES)
    assert has_ink(plain, net)  # la zone attendue est bien celle du texte
    assert band_fraction(png, net) > 0.6
    assert band_fraction(png, cost) == 0


def test_highlight_stays_on_its_row_on_a_cropped_page(tmp_path):
    path = make_report(tmp_path / "CROPPED_2018_10K.pdf", cropbox=(20, 30, 400, 130))
    png = pdf_pages.render_page(path, 1, "Net sales")
    net, cost = row_rect(path, 1, NET_SALES), row_rect(path, 1, COST_OF_SALES)
    assert has_ink(pdf_pages.render_page(path, 1), net)
    assert band_fraction(png, net) > 0.6
    assert band_fraction(png, cost) == 0


def test_a_giant_page_is_scaled_down(tmp_path):
    doc = pymupdf.open()
    doc.new_page(width=6000, height=400).insert_text((30, 100), "Net sales", fontsize=40)
    doc.save(tmp_path / "GIANT_2018_10K.pdf")
    doc.close()
    pix = pymupdf.Pixmap(pdf_pages.render_page(tmp_path / "GIANT_2018_10K.pdf", 1))
    assert max(pix.width, pix.height) <= pdf_pages.MAX_SIDE_PIXELS


@pytest.mark.parametrize("page", [0, -1, 3, 99])
def test_a_page_that_does_not_exist_raises(report, page):
    with pytest.raises(pdf_pages.PageNotFoundError) as err:
        pdf_pages.render_page(report, page)
    assert err.value.page_count == 2


def test_rendering_never_modifies_the_pdf(report):
    before = report.read_bytes()
    pdf_pages.render_page(report, 1, "Net sales")
    assert report.read_bytes() == before


def test_concurrent_renders_all_succeed(report):
    jobs = [(1 + i % 2, ("net sales", "sales", "record")[i % 3]) for i in range(24)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda job: pdf_pages.render_page(report, *job), jobs))
    assert all(png.startswith(PNG_SIGNATURE) for png in results)


def test_pdf_path_refuses_names_that_are_not_plain_files(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "settings", config.Settings(data_dir=tmp_path))
    assert pdf_pages.pdf_path("3M_2018_10K") == tmp_path / "pdfs" / "3M_2018_10K.pdf"
    for bad in ("../secret", "a/b", "a\\b", "..", ""):
        with pytest.raises(ValueError):
            pdf_pages.pdf_path(bad)


# --- Cache ------------------------------------------------------------------------------------


@pytest.fixture
def render_calls(monkeypatch):
    calls = []
    real = pdf_pages.render_page

    def counting(*args, **kwargs):
        calls.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(pdf_pages, "render_page", counting)
    return calls


def test_rendered_pages_are_cached(report, render_calls):
    first = pdf_pages.render_page_cached(report, 1, "32,765")
    assert pdf_pages.render_page_cached(report, 1, "  32,765 ") == first  # même texte
    assert len(render_calls) == 1
    pdf_pages.render_page_cached(report, 2, "32,765")  # autre page
    pdf_pages.render_page_cached(report, 1, "31,657")  # autre texte
    assert len(render_calls) == 3
    pdf_pages.clear_cache()
    pdf_pages.render_page_cached(report, 1, "32,765")
    assert len(render_calls) == 4


def test_the_cache_does_not_depend_on_the_order_of_the_texts(report, render_calls):
    first = pdf_pages.render_page_cached(report, 1, ["32,765", "16,682"])
    assert pdf_pages.render_page_cached(report, 1, ("16,682", "  32,765")) == first
    assert len(render_calls) == 1


def test_a_replaced_pdf_is_rendered_again(tmp_path):
    """L'indexeur remplace un rapport sous le même nom : on ne sert pas l'ancienne image."""
    path = make_report(tmp_path / "A_2018_10K.pdf")
    before = pdf_pages.render_page_cached(path, 1)
    other = pymupdf.open()
    other.new_page(width=420, height=260).insert_text((30, 80), "Autre contenu", fontsize=10)
    other.save(tmp_path / "next.pdf")
    other.close()
    os.replace(tmp_path / "next.pdf", path)
    assert pdf_pages.render_page_cached(path, 1) != before


# --- Route GET /page --------------------------------------------------------------------------


def write_manifest(index_dir, documents, **fields):
    manifest = {"version": INDEX_VERSION, "documents": documents, **fields}
    index_dir.mkdir(parents=True, exist_ok=True)
    (index_dir / MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")


@pytest.fixture
def site(tmp_path, monkeypatch):
    """Faux déploiement : index (manifest.json) et PDF sous data/."""
    data = tmp_path / "data"
    (data / "pdfs").mkdir(parents=True)
    make_report(data / "pdfs" / "3M_2018_10K.pdf")
    make_report(data / "secret_2018_10K.pdf")  # hors du dossier des PDF
    write_manifest(data / "index", ["3M_2018_10K", "AMD_2022_10K"])  # AMD : PDF absent du disque
    settings = config.Settings(data_dir=data, index_dir=data / "index")
    monkeypatch.setattr(config, "settings", settings)
    return data


@pytest.fixture
def client():
    return TestClient(main.app)


def get_page(client, doc_name="3M_2018_10K", page=1, **params):
    return client.get("/page", params={"doc_name": doc_name, "page": page, **params})


def test_page_returns_a_png(client, site):
    resp = get_page(client)
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "image/png"
    assert "max-age" in resp.headers["cache-control"]
    assert resp.content.startswith(PNG_SIGNATURE)


def test_page_highlights_the_requested_text(client, site):
    pdf = site / "pdfs" / "3M_2018_10K.pdf"
    zone = row_rect(pdf, 1, NET_SALES)
    plain = get_page(client).content
    marked = get_page(client, highlight="32,765").content
    assert band_fraction(plain, zone) == 0
    assert band_fraction(marked, zone) > 0.6


def test_page_highlights_every_text_when_the_parameter_is_repeated(client, site):
    pdf = site / "pdfs" / "3M_2018_10K.pdf"
    marked = get_page(client, highlight=["32,765", "16,682"]).content
    assert band_fraction(marked, row_rect(pdf, 1, NET_SALES)) > 0.6
    assert band_fraction(marked, row_rect(pdf, 1, COST_OF_SALES)) > 0.6
    assert band_fraction(marked, row_rect(pdf, 1, TOTAL_ASSETS)) == 0


def test_page_accepts_a_limited_number_of_texts(client, site):
    allowed = [str(n) for n in range(main.MAX_HIGHLIGHTS)]
    assert get_page(client, highlight=allowed).status_code == 200
    assert get_page(client, highlight=[*allowed, "11"]).status_code == 422
    assert get_page(client, highlight=["x" * 200]).status_code == 200
    assert get_page(client, highlight=["32,765", "x" * 201]).status_code == 422


def test_page_serves_the_requested_page(client, site):
    pdf = site / "pdfs" / "3M_2018_10K.pdf"
    marked = get_page(client, page=2, highlight="record revenue").content
    assert band_fraction(marked, row_rect(pdf, 2, LINE_1)) > 0.6


@pytest.mark.parametrize(
    "doc_name",
    [
        "UNKNOWN_2020_10K",
        "../secret_2018_10K",  # le fichier existe, hors de data/pdfs
        "..\\secret_2018_10K",
        "../../secret_2018_10K",
        "/etc/passwd",
        "C:\\Windows\\win.ini",
        "3M_2018_10K.pdf",  # avec l'extension
        "3m_2018_10k",  # autre casse
        "3M_2018_10K/../../secret_2018_10K",
        "3M_2018_10K\x00",
    ],
)
def test_page_refuses_documents_that_are_not_indexed(client, site, monkeypatch, doc_name):
    opened = []
    monkeypatch.setattr(pdf_pages, "render_page_cached", lambda *args: opened.append(args))
    resp = get_page(client, doc_name)
    assert resp.status_code == 404
    assert resp.headers["content-type"].startswith("application/json")
    assert opened == []  # aucun fichier n'est ouvert pour un nom hors de l'index


def test_page_ignores_manifest_entries_that_escape_the_pdf_folder(client, site):
    write_manifest(site / "index", ["3M_2018_10K", "../secret_2018_10K"])
    assert get_page(client, "../secret_2018_10K").status_code == 404
    assert get_page(client).status_code == 200  # les autres documents restent lisibles


def test_page_that_does_not_exist_is_404(client, site):
    resp = get_page(client, page=3)
    assert resp.status_code == 404
    assert "2 pages" in resp.json()["detail"]


def test_pdf_missing_on_disk_is_404(client, site):
    resp = get_page(client, "AMD_2022_10K")  # dans l'index, mais pas dans data/pdfs
    assert resp.status_code == 404
    assert "pas disponible" in resp.json()["detail"]


@pytest.mark.parametrize(
    "params",
    [
        {"page": 1},  # doc_name manquant
        {"doc_name": "3M_2018_10K"},  # page manquante
        {"doc_name": "", "page": 1},
        {"doc_name": "3M_2018_10K", "page": 0},
        {"doc_name": "3M_2018_10K", "page": -3},
        {"doc_name": "3M_2018_10K", "page": "deux"},
        {"doc_name": "3M_2018_10K", "page": 1.5},
        {"doc_name": "3M_2018_10K", "page": 1, "highlight": "x" * 201},
        {"doc_name": "x" * 201, "page": 1},
    ],
)
def test_page_rejects_invalid_parameters(client, site, params):
    assert client.get("/page", params=params).status_code == 422


def test_page_without_index_explains_how_to_build_it(client, tmp_path, monkeypatch):
    monkeypatch.setattr(
        config,
        "settings",
        config.Settings(data_dir=tmp_path / "absent", index_dir=tmp_path / "absent" / "index"),
    )
    resp = get_page(client)
    assert resp.status_code == 503
    assert "python -m fri.ingestion.indexer" in resp.json()["detail"]


def test_page_without_pymupdf_returns_503(client, site, monkeypatch):
    def missing():
        raise ImportError("PyMuPDF n'est pas installé : pip install pymupdf")

    monkeypatch.setattr(pdf_pages, "_import_pymupdf", missing)
    resp = get_page(client)
    assert resp.status_code == 503
    assert "pip install pymupdf" in resp.json()["detail"]


def test_unreadable_pdf_returns_a_json_500(client, site):
    (site / "pdfs" / "BAD_2020_10K.pdf").write_bytes(b"ceci n'est pas un PDF")
    write_manifest(site / "index", ["3M_2018_10K", "BAD_2020_10K"])
    resp = get_page(client, "BAD_2020_10K")
    assert resp.status_code == 500
    assert resp.headers["content-type"].startswith("application/json")
    assert "logs" in resp.json()["detail"]
    assert "Traceback" not in resp.text


def test_page_is_rendered_once_for_identical_requests(client, site, render_calls):
    for _ in range(3):
        assert get_page(client, highlight="32,765").status_code == 200
    assert len(render_calls) == 1
