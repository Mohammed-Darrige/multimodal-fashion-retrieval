"""Isolate embedding composition, colour selection and warning semantics."""

import json

import faiss
import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.app import create_app


@pytest.fixture
def service(tmp_path, monkeypatch):
    (tmp_path / "gallery_webp").mkdir()
    # The nearest blue item is a shoe, not a cap. It should not replace a cap.
    rows = [("red", "cap"), ("blue", "shoe"), ("blue", "cap"), ("green", "shoe")]
    meta = [
        dict(
            id=i,
            articleType=kind,
            baseColour=colour,
            gender="Unisex",
            productDisplayName=f"{colour} {kind}",
        )
        for i, (colour, kind) in enumerate(rows)
    ]
    (tmp_path / "gallery_metadata.json").write_text(json.dumps(meta))
    thresholds = {
        mode: dict(tau_hard=0.75, tau_soft=0.85) for mode in ["text", "image"]
    }
    (tmp_path / "ood_calibration.json").write_text(json.dumps(thresholds))
    index = faiss.IndexFlatIP(2)
    index.add(np.array([[1, 0], [0.6, 0.8], [0, 1], [-1, 0]], dtype="float32"))
    faiss.write_index(index, str(tmp_path / "faiss_fashionsiglip_flat.index"))
    app = create_app(tmp_path)
    monkeypatch.setattr(
        app.state.engine, "_encode_image", lambda raw: np.array([[1.0, 0.0]])
    )
    monkeypatch.setattr(
        app.state.engine, "_encode_text", lambda text: np.array([[0.0, 1.0]])
    )
    return TestClient(app)


def photo(service, **params):
    return service.post(
        "/api/search/image", files={"file": ("photo.png", b"fixture")}, data=params
    )


def test_composition_uses_both_vectors(service):
    original = photo(service).json()
    combined = photo(service, query="striped").json()
    text = service.post("/api/search/text", json={"query": "striped"}).json()
    assert combined["modality"] == "combined"
    assert [x["results"][0]["id"] for x in (original, combined, text)] == [
        "0",
        "1",
        "2",
    ]
    assert combined["reference_cosine"] == original["top1_cosine"]
    assert combined["top1_cosine"] != combined["reference_cosine"]


@pytest.mark.parametrize(
    "params",
    [{"colour": "Blue"}, {"query": "blue"}, {"query": "striped", "colour": "blue"}],
)
def test_filter_before_top_k(service, params):
    result = photo(service, top_k=1, **params).json()
    assert result["available_colours"] == ["blue", "red"]
    assert result["colour"] == "blue"
    assert result["results"][0]["title"] == "blue cap"
    assert result["results"][0]["rank"] == 1


def test_refinement_skips_exact_source_and_promotes_requested_colour(service):
    data = photo(service, query="blue cap").json()
    assert data["results"][0]["title"] == "blue cap"
    assert "0" not in {item["id"] for item in data["results"]}
    assert data["preferred_colour"] == "blue"
    assert photo(service, query="not blue").json()["preferred_colour"] == ""


def test_no_silent_fallback(service):
    result = photo(service, colour="green").json()
    assert result["results"] == [] and result["top1_cosine"] is None
    assert photo(service, colour="bogus").status_code == 400
    assert photo(service, query="x" * 101).status_code == 422


def test_ood_uses_original_image(service, monkeypatch):
    monkeypatch.setattr(
        service.app.state.engine, "_encode_image", lambda raw: np.array([[0.0, -1.0]])
    )
    result = photo(service, query="striped").json()
    assert result["top1_cosine"] == 1.0
    assert result["ood_status"] == "hard_warning"


def test_text_colour_filter(service):
    result = service.post(
        "/api/search/text", json={"query": "cap", "colour": "red"}
    ).json()
    assert [item["title"] for item in result["results"]] == ["red cap"]
