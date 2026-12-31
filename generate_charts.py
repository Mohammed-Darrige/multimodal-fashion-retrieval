"""Render the README benchmark directly from saved scores, without training."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def render() -> str:
    report = json.loads((ROOT / "benchmarks/benchmark_summary.json").read_text())
    rows = [
        ("resnet18", "ResNet-18"),
        ("dinov2_vits14", "DINOv2 ViT-S/14"),
        ("siglip2", "SigLIP 2"),
        ("fashionsiglip", "FashionSigLIP"),
    ]
    chart = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 350" role="img" aria-labelledby="title">',
        '<title id="title">Image retrieval by model. Higher scores are better.</title>',
        '<rect width="1080" height="350" fill="#faf8f0"/>',
        '<g fill="#22251d" font-family="Arial, sans-serif" font-size="19">',
        '<text x="40" y="46" font-family="Georgia,serif" font-size="30">Image retrieval</text>',
        '<text x="1040" y="44" text-anchor="end">1,000 test queries · 10,000 gallery items</text>',
        '<path stroke="#b1ae9f" d="M40 66H1040"/>',
    ]
    for x, metric, label in [
        (265, "graded_NDCG@10", "Graded nDCG@10"),
        (680, "fine_mAP@10", "Fine mAP@10"),
    ]:
        chart.append(f'<text x="{x}" y="108" font-weight="bold">{label}</text>')
        for i, (key, name) in enumerate(rows):
            y = 150 + i * 50
            value = report["image_to_image_test"][key][metric]
            colour = "#bb3420" if key == "fashionsiglip" else "#315a4b"
            if x == 265:
                chart.append(f'<text x="40" y="{y + 6}">{name}</text>')
            chart.extend(
                [
                    f'<rect x="{x}" y="{y - 9}" width="270" height="18" fill="#e7e4d8"/>',
                    f'<rect x="{x}" y="{y - 9}" width="{270 * value:.2f}" height="18" fill="{colour}"/>',
                    f'<text x="{x + 285}" y="{y + 6}">{value:.4f}</text>',
                ]
            )
    return "\n".join([*chart, "</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "docs/assets/benchmark.svg").write_text(render(), encoding="utf-8")
