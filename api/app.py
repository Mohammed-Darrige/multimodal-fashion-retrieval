"""Local, single-worker search service. Keep inference off the ASGI loop."""

import os
from collections import OrderedDict, deque
from pathlib import Path
from threading import BoundedSemaphore
from time import monotonic

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from retrieval.engine import MAX_K, MAX_TEXT_LEN, MAX_UPLOAD_BYTES, Engine

ROOT = Path(__file__).resolve().parents[1]


class TextQuery(BaseModel):
    query: str = Field(min_length=1, max_length=MAX_TEXT_LEN)
    top_k: int = Field(10, ge=1, le=MAX_K)
    colour: str = Field("", max_length=32)


def catalog_path() -> Path:
    if configured := os.getenv("ARTIFACTS_DIR"):
        return Path(configured)
    research = ROOT / "artifacts"
    return (
        research
        if (research / "gallery_metadata.json").is_file()
        else ROOT / "demo_data"
    )


def create_app(folder: Path) -> FastAPI:
    app = FastAPI(title="Swatch · Fashion retrieval", version="0.2.0")
    gallery = folder / "gallery_webp"
    engine = Engine(folder) if gallery.is_dir() else None
    app.state.engine = engine
    slot = BoundedSemaphore(1)
    buckets = OrderedDict()

    app.mount("/assets", StaticFiles(directory=ROOT / "web"))
    app.mount("/illustrations", StaticFiles(directory=ROOT / "examples/catalog"))

    @app.get("/static/gallery/{item_id}.webp", include_in_schema=False)
    async def thumbnail(item_id: str):
        path = gallery / f"{item_id}.webp"
        if not engine or item_id not in engine.ids or not path.is_file():
            raise HTTPException(404, "Unknown gallery item.")
        return FileResponse(path)

    @app.get("/", include_in_schema=False)
    async def index():
        return FileResponse(ROOT / "web/index.html")

    @app.get("/api/health")
    async def health():
        return {
            "ready": engine is not None,
            "gallery_size": engine.size if engine else 0,
            "model_loaded": bool(engine and engine.model_loaded),
        }

    async def available(request: Request):
        if not engine:
            raise HTTPException(
                503, "No catalog. Run scripts/build_demo.py and restart."
            )
        ip = request.client.host if request.client else "local"
        now = monotonic()
        recent = buckets.setdefault(ip, deque())
        buckets.move_to_end(ip)
        if len(buckets) > 2048:
            buckets.popitem(last=False)
        while recent and recent[0] <= now - 60:
            recent.popleft()
        if len(recent) >= 30:
            raise HTTPException(
                429, "Search rate exceeded.", headers={"Retry-After": "60"}
            )
        recent.append(now)
        return engine

    def run(operation, *args):
        # Acquire and release in the same worker, even on client disconnect.
        if not slot.acquire(timeout=3):
            raise HTTPException(503, "Search is busy. Try again.")
        try:
            return operation(*args)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        finally:
            slot.release()

    @app.post("/api/search/text")
    def text(payload: TextQuery, service: Engine = Depends(available)):
        return run(service.text, payload.query, payload.top_k, payload.colour)

    @app.post("/api/search/image")
    def image(
        file: UploadFile = File(),
        top_k: int = Form(10, ge=1, le=MAX_K),
        query: str = Form("", max_length=MAX_TEXT_LEN),
        colour: str = Form("", max_length=32),
        service: Engine = Depends(available),
    ):
        raw = file.file.read(MAX_UPLOAD_BYTES + 1)
        if len(raw) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "Maximum image size is 5 MiB.")
        return run(service.image, raw, top_k, query, colour)

    return app


app = create_app(catalog_path())
