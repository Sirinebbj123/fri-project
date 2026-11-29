"""Tests de GET /companies : le catalogue est lu dans manifest.json (ni PDF ni vrai index)."""

import json
import os

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")  # requis par le TestClient de Starlette
pytest.importorskip("langgraph")  # fri.api.main importe l'agent

from fastapi.testclient import TestClient  # noqa: E402

from fri import config  # noqa: E402
from fri.api import catalog, main  # noqa: E402
from fri.ingestion.indexer import INDEX_VERSION, MANIFEST  # noqa: E402


@pytest.fixture(autouse=True)
def fresh_catalog():
    catalog.clear_cache()
    yield
    catalog.clear_cache()


@pytest.fixture
def client():
    return TestClient(main.app)


def write_manifest(index_dir, documents=None, **fields):
    manifest = {"version": INDEX_VERSION, "n_chunks": 10, **fields}
    if documents is not None:
        manifest["documents"] = documents
        manifest["n_documents"] = len(documents)
    index_dir.mkdir(parents=True, exist_ok=True)
    path = index_dir / MANIFEST
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def use_index_dir(monkeypatch, path):
    monkeypatch.setattr(config, "settings", config.Settings(index_dir=path))


def test_companies_are_grouped_and_sorted(client, tmp_path, monkeypatch):
    write_manifest(
        tmp_path,
        [
            "PEPSICO_2022_10K",
            "3M_2022_10K",
            "AMD_2022_10K",
            "3M_2022Q2_10Q",
            "JOHNSON_JOHNSON_2022_10K",
            "3M_2018_10K",
        ],
    )
    use_index_dir(monkeypatch, tmp_path)
    resp = client.get("/companies")
    assert resp.status_code == 200
    body = resp.json()
    assert [c["company"] for c in body] == ["3M", "AMD", "JOHNSON_JOHNSON", "PEPSICO"]
    # par année, puis par type (10-K avant 10-Q)
    assert [d["doc_name"] for d in body[0]["documents"]] == [
        "3M_2018_10K",
        "3M_2022_10K",
        "3M_2022Q2_10Q",
    ]


def test_each_document_has_company_year_type_and_name(client, tmp_path, monkeypatch):
    write_manifest(tmp_path, ["AMD_2022_10K", "3M_2022Q2_10Q"])
    use_index_dir(monkeypatch, tmp_path)
    assert client.get("/companies").json() == [
        {
            "company": "3M",
            "documents": [
                {
                    "doc_name": "3M_2022Q2_10Q",
                    "company": "3M",
                    "year": 2022,
                    "quarter": 2,
                    "doc_type": "10-Q",
                }
            ],
        },
        {
            "company": "AMD",
            "documents": [
                {
                    "doc_name": "AMD_2022_10K",
                    "company": "AMD",
                    "year": 2022,
                    "quarter": None,
                    "doc_type": "10-K",
                }
            ],
        },
    ]


def test_company_order_ignores_case(client, tmp_path, monkeypatch):
    write_manifest(tmp_path, ["zebra_2020_10K", "Apple_2020_10K", "AMD_2020_10K"])
    use_index_dir(monkeypatch, tmp_path)
    assert [c["company"] for c in client.get("/companies").json()] == ["AMD", "Apple", "zebra"]


def test_spellings_of_the_same_company_are_merged(client, tmp_path, monkeypatch):
    """Comme pour les filtres de recherche : `company_key` ignore casse et ponctuation."""
    write_manifest(tmp_path, ["AMERICANEXPRESS_2022_10K", "AmericanExpress_2021_10K"])
    use_index_dir(monkeypatch, tmp_path)
    [company] = client.get("/companies").json()
    assert [d["year"] for d in company["documents"]] == [2021, 2022]


@pytest.mark.parametrize(
    "name",
    [
        "notes",  # pas de société_année_type
        "../evil_2018_10K",  # sortirait du dossier des PDF
        "sub/dir_2018_10K",
        "sub\\dir_2018_10K",
        "C:evil_2018_10K",
        "..",
        "",
    ],
)
def test_unparseable_and_unsafe_names_are_skipped(client, tmp_path, monkeypatch, name):
    write_manifest(tmp_path, [name, "3M_2018_10K"])
    use_index_dir(monkeypatch, tmp_path)
    resp = client.get("/companies")
    assert resp.status_code == 200
    assert [d["doc_name"] for c in resp.json() for d in c["documents"]] == ["3M_2018_10K"]


@pytest.mark.parametrize("documents", [[], None])  # None : manifeste sans la clé « documents »
def test_empty_index_gives_an_empty_list(client, tmp_path, monkeypatch, documents):
    write_manifest(tmp_path, documents)
    use_index_dir(monkeypatch, tmp_path)
    resp = client.get("/companies")
    assert resp.status_code == 200
    assert resp.json() == []


def test_companies_are_cached_until_the_manifest_changes(client, tmp_path, monkeypatch):
    reads = []
    real_read = catalog.read_manifest

    def counting_read(index_dir):
        reads.append(1)
        return real_read(index_dir)

    monkeypatch.setattr(catalog, "read_manifest", counting_read)
    path = write_manifest(tmp_path, ["3M_2018_10K"])
    use_index_dir(monkeypatch, tmp_path)

    assert [c["company"] for c in client.get("/companies").json()] == ["3M"]
    client.get("/companies")
    client.get("/companies")
    assert len(reads) == 1  # relu une seule fois

    # L'indexeur ajoute un rapport : pas besoin de redémarrer l'API.
    write_manifest(tmp_path, ["3M_2018_10K", "AMD_2022_10K"])
    later = path.stat().st_mtime_ns + 10_000_000_000
    os.utime(path, ns=(later, later))  # même si le système de fichiers date mal les écritures
    assert [c["company"] for c in client.get("/companies").json()] == ["3M", "AMD"]
    assert len(reads) == 2


def test_companies_without_index_explains_how_to_build_it(client, tmp_path, monkeypatch):
    use_index_dir(monkeypatch, tmp_path / "absent")
    resp = client.get("/companies")
    assert resp.status_code == 503
    assert resp.headers["content-type"].startswith("application/json")
    detail = resp.json()["detail"]
    assert "python -m fri.ingestion.indexer" in detail
    assert str(tmp_path) not in detail  # pas de chemin local dans la réponse


def test_companies_with_an_incompatible_index_returns_503(client, tmp_path, monkeypatch):
    write_manifest(tmp_path, ["3M_2018_10K"], version=INDEX_VERSION + 1)
    use_index_dir(monkeypatch, tmp_path)
    resp = client.get("/companies")
    assert resp.status_code == 503
    assert "autre version" in resp.json()["detail"]


def test_is_plain_filename():
    assert catalog.is_plain_filename("3M_2018_10K")
    assert catalog.is_plain_filename("JOHNSON&JOHNSON_2022_10K")
    for bad in ["", ".", "..", "a/b", "a\\b", "C:x", "a:stream", "a\x00b"]:
        assert not catalog.is_plain_filename(bad), bad
