"""Small paired usability probe, not an independent retrieval benchmark.

Run with the research API and the original gallery_webp export present.
The comparison sheet stays in the ignored local artifacts folder.
"""

import argparse
import time
from pathlib import Path

import httpx
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1] / "artifacts"
# Each example comes from the original notebook's 12 demo queries, not the index.
# The requested colour differs from the reference product's catalog label.
CASES = [
    ("11381", "Tops", "blue top"),
    ("11500", "Heels", "red heels"),
    ("46606", "Casual Shoes", "black casual shoes"),
    ("14698", "Trousers", "black trousers"),
    ("58001", "Dresses", "red dress"),
    ("51215", "Flip Flops", "pink flip flops"),
    ("45016", "Watches", "silver watch"),
    ("15318", "Sweatshirts", "black sweatshirt"),
    ("42905", "Belts", "brown belt"),
    ("36248", "Tshirts", "white t-shirt"),
    ("49926", "Sarees", "blue saree"),
    ("10151", "Formal Shoes", "brown formal shoes"),
]


def check(url, baseline):
    gallery = ROOT / "gallery_webp"
    sheet = Image.new("RGB", (790, 40 + len(CASES) * 104), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 10), "Request", fill="black")
    for n, label in enumerate(
        ["Reference", "Photo only", "Text only", "Photo + text", "Colour filter"]
    ):
        draw.text((158 + n * 126, 10), label, fill="black")
    counts = [0] * 4
    categories = [0] * 4
    ids = set()
    with httpx.Client(timeout=120) as client:
        for i, (ref, kind, query) in enumerate(CASES):
            assert client.get(url + f"/static/gallery/{ref}.webp").status_code == 404
            colour = query.split()[0].title()
            y = 34 + i * 104
            draw.text((8, y + 44), query, fill="black")
            raw = (gallery / f"{ref}.webp").read_bytes()
            sources = [ref]
            answers = []
            for j, params in enumerate(
                [{}, None, {"query": query}, {"query": query, "colour": colour}]
            ):
                for attempt in range(2):
                    if params is None:
                        response = client.post(
                            baseline + "/api/search/text", json={"query": query}
                        )
                    else:
                        response = client.post(
                            (baseline if not j else url) + "/api/search/image",
                            files={"file": ("q.webp", raw)},
                            data=params,
                        )
                    if response.status_code != 429 or attempt:
                        break
                    print("Respecting the local search rate limit…", flush=True)
                    time.sleep(int(response.headers.get("Retry-After", "60")) + 1)
                response.raise_for_status()
                data = response.json()
                if j >= 2 and data["modality"] != "combined":
                    raise RuntimeError("Use a server that supports composed queries")
                if not data["results"]:
                    sources.append(None)
                    answers.append("no result")
                    continue
                top = data["results"][0]
                ids.add(top["id"])
                sources.append(top["id"])
                answers.append(f"{top['baseColour']} {top['articleType']}")
                categories[j] += int(top["articleType"] == kind)
                counts[j] += int(
                    top["articleType"] == kind and top["baseColour"] == colour
                )
            print(query, " | ".join(answers))
            for col, source in enumerate(sources):
                if source:
                    with Image.open(gallery / f"{source}.webp") as image:
                        sheet.paste(
                            ImageOps.contain(image, (108, 98)), (152 + col * 126, y)
                        )
    assert ids.isdisjoint({row[0] for row in CASES})
    sheet.save(ROOT / "refinement-check.jpg", quality=90)
    print(
        f"Top-1 across {len(CASES)} tasks: photo / text / composed / composed + colour"
    )
    print("Product type:", categories)
    print("Product type AND requested colour:", counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--baseline", help="Optional URL for a separate single-input server"
    )
    args = parser.parse_args()
    check(args.url, args.baseline or args.url)
