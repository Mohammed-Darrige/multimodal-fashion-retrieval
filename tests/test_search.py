"""Synthetic vectors and real FAISS; no model or data downloads."""

import json

import faiss
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api.app import create_app
from retrieval.engine import MAX_UPLOAD_BYTES, Engine


@pytest.fixture
def catalog(tmp_path):
    folder = tmp_path / "gallery_webp"
    folder.mkdir()
    index = faiss.IndexFlatIP(2)
    index.add(np.eye(2, dtype="float32"))
    faiss.write_index(index, str(tmp_path / "faiss_fashionsiglip_flat.index"))
    records = []
    for i, colour in enumerate(["red", "blue"]):
        Image.new("RGB", (8, 8), colour).save(folder / f"{i}.webp")
        records.append(
            dict(
                id=i,
                articleType="cap",
                gender="unisex",
                baseColour=colour,
                productDisplayName=f"{colour} cap",
            )
        )
    (tmp_path / "gallery_metadata.json").write_text(json.dumps(records))
    limits = {key: dict(tau_hard=0.2, tau_soft=0.4) for key in ("image", "text")}
    (tmp_path / "ood_calibration.json").write_text(json.dumps(limits))
    return tmp_path


@pytest.fixture
def client(catalog):
    return TestClient(create_app(catalog))


def test_no_data(tmp_path):
    client = TestClient(create_app(tmp_path))
    assert not client.get("/api/health").json()["ready"]
    assert (
        client.post("/api/search/text", json={"query": "blue cap"}).status_code == 503
    )


def test_shell(client):
    for url in ["/", "/assets/search.js", "/illustrations/blue-shoe.png", "/docs"]:
        assert client.get(url).status_code == 200
    assert client.get("/api/health").json() == dict(
        ready=True, gallery_size=2, model_loaded=False
    )


def test_real_index_and_route(client, monkeypatch):
    engine = client.app.state.engine

    def fake_text(query, k, colour):
        return engine._search(np.array([[0.0, 1.0]]), engine._validate_k(k), "text", 0)

    monkeypatch.setattr(engine, "text", fake_text)
    data = client.post("/api/search/text", json={"query": "blue cap"}).json()
    assert [item["id"] for item in data["results"]] == ["1", "0"]
    assert data["top1_cosine"] == 1
    assert data["ood_status"] == "ok"
    assert "confidence_pct" not in data["results"][0]
    assert client.get(data["results"][0]["image_url"]).status_code == 200


@pytest.mark.parametrize(
    ("score", "expected"), [(0.19, "hard_warning"), (0.2, "soft_warning"), (0.4, "ok")]
)
def test_thresholds(client, score, expected):
    assert client.app.state.engine._ood(score, "image")[0] == expected


@pytest.mark.parametrize(
    "payload",
    [
        {"query": ""},
        {"query": " " * 3},
        {"query": "a" * 101},
        {"query": "a", "top_k": 0},
        {"query": "a", "top_k": 21},
    ],
)
def test_bad_text(client, payload):
    assert client.post("/api/search/text", json=payload).status_code in (400, 422)
    assert not client.app.state.engine.model_loaded


@pytest.mark.parametrize(
    ("raw", "code"),
    [
        (b"bad", 400),
        (b"\x89PNG\r\n\x1a\n", 400),
        (b"", 400),
        (b"x" * (MAX_UPLOAD_BYTES + 1), 413),
    ],
)
def test_bad_image(client, raw, code):
    assert (
        client.post("/api/search/image", files={"file": ("x.png", raw)}).status_code
        == code
    )
    assert not client.app.state.engine.model_loaded


def test_rank_limit(client):
    assert (
        client.post(
            "/api/search/image", files={"file": ("q.png", b"a")}, data={"top_k": 21}
        ).status_code
        == 422
    )


def test_unindexed_thumbnail_is_private(catalog, client):
    (catalog / "gallery_webp/99.webp").write_bytes(b"held out")
    assert client.get("/static/gallery/99.webp").status_code == 404


def test_missing_row(catalog):
    (catalog / "gallery_metadata.json").write_text("[]")
    with pytest.raises(ValueError, match="metadata"):
        Engine(catalog)


def test_rate_limit(client):
    for _ in range(30):
        assert client.post("/api/search/text", json={"query": " "}).status_code == 400
    assert client.post("/api/search/text", json={"query": " "}).status_code == 429
    assert client.get("/api/health").status_code == 200
