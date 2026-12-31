"""CPU FashionSigLIP retrieval for production and illustration galleries."""

from __future__ import annotations

import io
import json
import math
import threading
from pathlib import Path
from time import perf_counter

import faiss
import numpy as np
from PIL import Image, ImageOps

MODEL = "hf-hub:Marqo/marqo-fashionSigLIP"
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
MAX_TEXT_LEN = 100
MAX_K = 20
IMAGE_FORMATS = ("JPEG", "PNG", "WEBP")
REQUIRED_FIELDS = ("id", "articleType", "baseColour", "gender", "productDisplayName")


class Engine:
    """Pass the artifact directory (artifacts/ or demo_data/) as root."""

    def __init__(self, root: Path):
        root = Path(root)
        self._records = json.loads(
            (root / "gallery_metadata.json").read_text(encoding="utf-8")
        )
        calibration = json.loads(
            (root / "ood_calibration.json").read_text(encoding="utf-8")
        )
        self._index = faiss.read_index(str(root / "faiss_fashionsiglip_flat.index"))
        self.size = int(self._index.ntotal)

        if (
            not self.size
            or not isinstance(self._records, list)
            or len(self._records) != self.size
        ):
            raise ValueError("Gallery metadata must match a nonempty FAISS index.")
        if self._index.metric_type != faiss.METRIC_INNER_PRODUCT:
            raise ValueError("Expected an inner-product FAISS index.")
        for i, record in enumerate(self._records):
            if not isinstance(record, dict) or any(
                key not in record for key in REQUIRED_FIELDS
            ):
                raise ValueError(f"Invalid gallery metadata at row {i}.")

        ids = {str(record["id"]) for record in self._records}
        if len(ids) != self.size or not all(i.isdecimal() for i in ids):
            raise ValueError("Expected unique numeric gallery IDs.")
        self.ids = frozenset(ids)
        self._thresholds = {}
        for modality in ("text", "image"):
            try:
                cfg = calibration[modality]
                hard, soft = float(cfg["tau_hard"]), float(cfg["tau_soft"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Invalid {modality} calibration.") from exc
            if not (math.isfinite(hard) and math.isfinite(soft) and hard <= soft):
                raise ValueError(f"Invalid {modality} thresholds.")
            self._thresholds[modality] = (hard, soft)

        self._lock = threading.Lock()
        self._bundle = None

    @property
    def model_loaded(self) -> bool:
        return self._bundle is not None

    def _load(self):
        if self._bundle is None:
            with self._lock:
                if self._bundle is None:
                    import open_clip
                    import torch

                    model, _, preprocess = open_clip.create_model_and_transforms(MODEL)
                    model.to("cpu").eval()
                    tokenizer = open_clip.get_tokenizer(MODEL)
                    self._bundle = (torch, model, preprocess, tokenizer)
        return self._bundle

    def _validate_k(self, k: int) -> int:
        if type(k) is not int or not 1 <= k <= MAX_K:
            raise ValueError(f"top_k must be an integer between 1 and {MAX_K}.")
        return min(k, self.size)

    @staticmethod
    def _decode(raw: bytes) -> Image.Image:
        if not isinstance(raw, bytes) or not raw:
            raise ValueError("Boş veya geçersiz dosya yüklendi.")
        if len(raw) > MAX_UPLOAD_BYTES:
            raise ValueError("Dosya boyutu 5 MB sınırını aşıyor.")

        valid_magic = raw.startswith((b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n")) or (
            raw.startswith(b"RIFF") and raw[8:12] == b"WEBP"
        )
        if not valid_magic:
            raise ValueError("Desteklenmeyen veya geçersiz görsel dosyası.")

        try:
            with Image.open(io.BytesIO(raw), formats=IMAGE_FORMATS) as im:
                if im.width * im.height > MAX_IMAGE_PIXELS:
                    raise Image.DecompressionBombError("Pixel limit exceeded.")
                return ImageOps.exif_transpose(im).convert("RGB")
        except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
            raise ValueError("Görsel 25 megapiksel sınırını aşıyor.") from exc
        except (OSError, SyntaxError, ValueError, EOFError, OverflowError) as exc:
            raise ValueError("Görsel çözümlenemedi.") from exc

    def text(self, query: str, k: int = 10) -> dict:
        k = self._validate_k(k)
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Boş sorgu gönderilemez.")
        if len(query) > MAX_TEXT_LEN:
            raise ValueError("Sorgu 100 karakter sınırını aşıyor.")

        query = query.strip()
        torch, model, _, tokenizer = self._load()
        start = perf_counter()
        with torch.inference_mode():
            emb = model.encode_text(tokenizer([query]))
            vec = torch.nn.functional.normalize(emb.float(), dim=-1).cpu().numpy()
        encode_ms = (perf_counter() - start) * 1000
        return {"query": query, **self._search(vec, k, "text", encode_ms)}

    def image(self, raw: bytes, k: int = 10) -> dict:
        k = self._validate_k(k)
        start = perf_counter()
        with self._decode(raw) as im:
            decode_ms = (perf_counter() - start) * 1000
            torch, model, preprocess, _ = self._load()
            start = perf_counter()
            with torch.inference_mode():
                tensor = preprocess(im).unsqueeze(0)
                emb = model.encode_image(tensor)
                vec = torch.nn.functional.normalize(emb.float(), dim=-1).cpu().numpy()
        encode_ms = decode_ms + (perf_counter() - start) * 1000
        return self._search(vec, k, "image", encode_ms)

    def _ood(self, score: float, modality: str) -> tuple[str, str]:
        hard, soft = self._thresholds[modality]
        if score < hard:
            return (
                "hard_warning",
                "No close match in the catalog. Showing nearest items.",
            )
        if score < soft:
            return (
                "soft_warning",
                "Weak similarity. Try a clearer query.",
            )
        return "ok", ""

    def _search(self, vec: np.ndarray, k: int, modality: str, encode_ms: float) -> dict:
        vec = np.ascontiguousarray(vec, dtype=np.float32)
        if vec.shape != (1, self._index.d) or not np.isfinite(vec).all():
            raise RuntimeError("Invalid query embedding or incompatible FAISS index.")
        if not np.any(vec):
            raise RuntimeError("Model returned a zero embedding.")

        start = perf_counter()
        scores, indices = self._index.search(vec, k)
        faiss_ms = (perf_counter() - start) * 1000

        if not np.isfinite(scores).all() or np.any(
            (indices < 0) | (indices >= self.size)
        ):
            raise RuntimeError("FAISS returned invalid scores or gallery indices.")

        results = []
        for rank, (idx, score) in enumerate(zip(indices[0], scores[0], strict=True), 1):
            record = self._records[int(idx)]
            results.append(
                {
                    "rank": rank,
                    "id": str(record["id"]),
                    "articleType": str(record["articleType"]),
                    "baseColour": str(record["baseColour"]),
                    "gender": str(record["gender"]),
                    "title": str(record["productDisplayName"]),
                    "cosine": round(float(score), 4),
                    "image_url": f"/static/gallery/{record['id']}.webp",
                }
            )

        top1 = float(scores[0, 0])
        status, message = self._ood(top1, modality)
        return {
            "modality": modality,
            "ood_status": status,
            "ood_message": message,
            "top1_cosine": round(top1, 4),
            "latency_ms": {
                "encode": round(encode_ms, 1),
                "faiss": round(faiss_ms, 2),
                "total": round(encode_ms + faiss_ms, 1),
            },
            "results": results,
        }
