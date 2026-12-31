"""Build an isolated illustration index, never overwriting a research gallery."""

import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import faiss
import open_clip
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MODEL = "hf-hub:Marqo/marqo-fashionSigLIP"
NAMES = {
    "tee": "striped T-shirt",
    "bag": "backpack",
    "shoe": "sneaker",
    "glasses": "sunglasses",
    "purse": "handbag",
}


@torch.inference_mode()
def build(destination: Path) -> None:
    model, _, preprocess = open_clip.create_model_and_transforms(MODEL)
    model.eval()
    open_clip.get_tokenizer(MODEL)  # Prime the cache for text queries as well.
    gallery = destination / "gallery_webp"
    gallery.mkdir()
    records, tensors = [], []
    for number, path in enumerate(sorted((ROOT / "examples/catalog").glob("*.png")), 1):
        colour, kind = path.stem.split("-")
        title = f"{colour.title()} {NAMES[kind]}"
        records.append(
            {
                "id": str(number),
                "productDisplayName": title,
                "baseColour": colour.title(),
                "articleType": NAMES[kind],
                "gender": "Unisex",
            }
        )
        with Image.open(path) as image:
            image.save(gallery / f"{number}.webp", lossless=True)
            tensors.append(preprocess(image.convert("RGB")))
    if len(records) != 25:
        raise ValueError("Expected the 25 bundled illustrations")
    index = None
    for batch in torch.stack(tensors).split(4):
        vectors = torch.nn.functional.normalize(
            model.encode_image(batch).float()
        ).numpy()
        if index is None:
            index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
    faiss.write_index(index, str(destination / "faiss_fashionsiglip_flat.index"))
    (destination / "gallery_metadata.json").write_text(
        json.dumps(records), encoding="utf-8"
    )
    # Production thresholds were fitted to photos, not these drawings.
    calibration = {
        key: {"tau_hard": -2.0, "tau_soft": -2.0} for key in ("image", "text")
    }
    (destination / "ood_calibration.json").write_text(
        json.dumps(calibration), encoding="utf-8"
    )


if __name__ == "__main__":
    target = ROOT / "demo_data"
    if target.exists():
        raise SystemExit("demo_data already exists; move it aside to rebuild.")
    with TemporaryDirectory(dir=ROOT) as tmp:
        folder = Path(tmp) / "demo_data"
        folder.mkdir()
        build(folder)
        shutil.move(folder, target)
    print(f"Illustration index ready: {target}")
