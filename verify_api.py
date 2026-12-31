"""Optional smoke test with actual weights and a local gallery."""

from fastapi.testclient import TestClient

from api.app import app, catalog_path


def main():
    with TestClient(app) as client:
        state = client.get("/api/health").json()
        assert state["ready"], "Build a catalog first"
        print("Gallery:", state["gallery_size"])
        assert client.get("/").status_code == 200
        text = client.post(
            "/api/search/text", json={"query": "blue sneakers", "top_k": 5}
        )
        text.raise_for_status()
        assert len(text.json()["results"]) == 5
        print("Text:", text.json()["results"][0]["title"])
        if state["gallery_size"] == 10000:
            ood = client.post(
                "/api/search/text", json={"query": "python sorting algorithm"}
            )
            assert ood.json()["ood_status"] == "hard_warning", ood.text[:150]
            print("Unrelated query flagged")
        # The archive also contains held-out validation and test photos.
        item_id = text.json()["results"][0]["id"]
        photo = catalog_path() / "gallery_webp" / f"{item_id}.webp"
        result = client.post(
            "/api/search/image", files={"file": (photo.name, photo.read_bytes())}
        )
        result.raise_for_status()
        first = result.json()["results"][0]
        assert first["id"] == photo.stem, first
        assert client.get(first["image_url"]).status_code == 200
        print("Image self-match:", first["id"], first["cosine"])


if __name__ == "__main__":
    main()
