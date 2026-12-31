"""Modal.com serverless deployment for the FashionSigLIP retrieval backend.

Uses CPU (2 cores, 4 GiB RAM) with baked FashionSigLIP weights, the 12k WebP
catalog + FAISS index, and Modal Memory Snapshot so cold starts restore in
~2-5s without GPU cost.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import modal

app = modal.App("portfolio-fashion-search")

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"


def download_weights() -> None:
    import open_clip

    open_clip.create_model_and_transforms("hf-hub:Marqo/marqo-fashionSigLIP")
    open_clip.get_tokenizer("hf-hub:Marqo/marqo-fashionSigLIP")


image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgomp1", "ca-certificates")
    .pip_install(
        "torch>=2.6,<3",
        "torchvision>=0.21,<1",
        index_url="https://download.pytorch.org/whl/cpu",
    )
    .pip_install(
        "faiss-cpu>=1.10,<2",
        "fastapi>=0.115,<1",
        "numpy>=2,<2.3",
        "open-clip-torch>=3,<5",
        "pillow>=11",
        "python-multipart>=0.0.20",
        "transformers>=4.50,<6",
    )
    .env(
        {
            "PYTHONUNBUFFERED": "1",
            "OMP_NUM_THREADS": "2",
            "HF_HOME": "/opt/models/huggingface",
            "ARTIFACTS_DIR": "/opt/catalog",
        }
    )
    .run_function(download_weights)
    .add_local_file(
        str(ARTIFACTS / "faiss_fashionsiglip_flat.index"),
        remote_path="/opt/catalog/faiss_fashionsiglip_flat.index",
        copy=True,
    )
    .add_local_file(
        str(ARTIFACTS / "gallery_metadata.json"),
        remote_path="/opt/catalog/gallery_metadata.json",
        copy=True,
    )
    .add_local_file(
        str(ARTIFACTS / "ood_calibration.json"),
        remote_path="/opt/catalog/ood_calibration.json",
        copy=True,
    )
    .add_local_file(
        str(ARTIFACTS / "gallery_webp_384.tar"),
        remote_path="/opt/catalog/gallery_webp_384.tar",
        copy=True,
    )
    .run_commands(
        "mkdir -p /opt/catalog/gallery_webp "
        "&& tar -xf /opt/catalog/gallery_webp_384.tar -C /opt/catalog/gallery_webp "
        "&& rm -f /opt/catalog/gallery_webp_384.tar"
    )
    .add_local_dir(str(ROOT / "api"), remote_path="/app/api")
    .add_local_dir(str(ROOT / "retrieval"), remote_path="/app/retrieval")
    .add_local_dir(str(ROOT / "web"), remote_path="/app/web")
    .add_local_dir(str(ROOT / "examples" / "catalog"), remote_path="/app/examples/catalog")
)


@app.cls(
    image=image,
    cpu=2.0,
    memory=4096,
    scaledown_window=180,
    enable_memory_snapshot=True,
)
class FashionSearchService:
    @modal.enter(snap=True)
    def load_engine(self) -> None:
        if "/app" not in sys.path:
            sys.path.insert(0, "/app")
        os.environ["ARTIFACTS_DIR"] = "/opt/catalog"

        from api.app import create_app

        self.web_app = create_app(Path("/opt/catalog"))
        engine = self.web_app.state.engine
        if engine is not None:
            # Warm PyTorch + FashionSigLIP before memory snapshot is captured.
            engine._encode_text("red striped tee")

    @modal.asgi_app()
    def serve(self):
        return self.web_app
