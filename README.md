# Swatch · Multimodal Fashion Retrieval

[![CI](https://github.com/Mohammed-Darrige/multimodal-fashion-retrieval/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Mohammed-Darrige/multimodal-fashion-retrieval/actions/workflows/ci.yml) · [Türkçe](README.tr.md) · [Run locally](#run-locally) · [Benchmarks](#which-model-won) · [Experiment notebook](notebooks/cbir_prod_colab_t4.ipynb)

Search by **photo, English text, or both**. Try *Blue sneakers*, open a result, choose *Find similar*, then type *red sneakers*. Use the colour menu to require an exact catalog colour or remove the thumbnail to return to text search.

![Swatch search screen with five illustrated example queries](docs/assets/search.png)

**Two catalogs, one engine.** The repository ships 25 original illustrations so you can run real inference without a Kaggle account. The research results below come from a separate **10,000-photo gallery**. No retailer images, trained weights or precomputed indexes are bundled.

## Run locally

Install [uv](https://docs.astral.sh/uv/), then run from the repository root. Python 3.12 and CPU dependencies are selected by the lockfile.

```sh
git clone https://github.com/Mohammed-Darrige/multimodal-fashion-retrieval.git
cd multimodal-fashion-retrieval
uv sync --locked
uv run python scripts/build_demo.py
uv run uvicorn api.app:app --port 8000
```

Open **[localhost:8000](http://localhost:8000)**. Select *Blue sneakers*, then open the first result and search by its image. The first build downloads [FashionSigLIP](https://huggingface.co/Marqo/marqo-fashionSigLIP) and its tokenizer. Building the index encodes the drawings once; it does not train a model. On subsequent starts, run only the last command. English and Turkish UI labels are available; retrieval was evaluated in English.

<details>
<summary>See the result of “blue sneakers” on the illustration catalog</summary>

![Ranked illustration results, led by a blue sneaker](docs/assets/results.png)

</details>

### Docker

```sh
docker build -t swatch-search .
docker run --rm -p 127.0.0.1:8000:8000 -v swatch-cache:/home/search/.cache/huggingface swatch-search
```

The non-root container builds the small index on first startup in each new container. The volume keeps the model cache. For the research catalog, [mount a trusted export](docs/reproduction.md). A GPU, external database and paid API are not required.

## Which model won?

**FashionSigLIP** improved graded nDCG@10 from **0.4549 to 0.5630** over ResNet-18 (+23.8% relative). It was not best on every metric. SigLIP 2 slightly led on category-only mAP@10 (0.8147 vs 0.8085). Giving credit for matching finer attributes changed the decision.

![Graded nDCG and fine mAP at ten across the four image encoders](docs/assets/benchmark.svg)

| Image query · test set | Graded nDCG@10 | Fine mAP@10 | Category hit@5 |
|---|---:|---:|---:|
| ResNet-18 | 0.4549 | 0.1365 | 0.943 |
| DINOv2 ViT-S/14 | 0.4850 | 0.1384 | 0.963 |
| SigLIP 2 | 0.5497 | 0.1989 | 0.970 |
| **FashionSigLIP** | **0.5630** | **0.2201** | **0.981** |

| English text query · 343 attribute templates | mAP@10 | MRR@10 | Hit@5 |
|---|---:|---:|---:|
| SigLIP 2 | 0.3885 | 0.6639 | **0.8513** |
| **FashionSigLIP** | **0.4277** | **0.7080** | 0.8484 |

These are metadata-based relevance scores, **not** shopper ratings. Of 1,000 test images, 978 had a fine match in the gallery and contributed to fine mAP. The text prompts are generated from catalog attributes, not real search logs. [Metric definitions, data splits and limitations →](docs/reproduction.md)

### What stayed out of the serving path

| Decision | Evidence from the recorded run |
|---|---|
| One encoder rather than two | The hybrid sweep assigned FashionSigLIP weight 1.0 and gave no validation nDCG gain. |
| Exact FAISS rather than quantized search | At 10k items, FP32 vectors took 30.72 MB. Exact search had a 1.957 ms median **excluding encoding and HTTP**. SQ8 used 7.68 MB but changed some top-10 lists. |
| PyTorch CPU rather than ONNX INT8 | INT8 reduced encoder p95 from 570.5 to 496.6 ms, but mean cosine agreement was 0.9805, below the preset 0.999 threshold. This is a fidelity check, not proof of worse ranking. |
| Warnings rather than “match percentages” | Cosine is not a probability. Text and image thresholds differ. The small demo disables the photo-derived thresholds. |

[Ranking and index measurements](benchmarks/benchmark_summary.json) · [CPU profiles](benchmarks/pareto_benchmark.json) · [Thresholds](benchmarks/ood_calibration.json)

## How a query travels

```mermaid
flowchart LR
    subgraph Offline
        A[Catalog images] --> B[Image encoder]
        B --> C[Normalized gallery vectors]
        C --> D[(FAISS FlatIP)]
    end
    subgraph Online
        E[English text] --> F[Text encoder]
        G[Uploaded photo] --> H[Image encoder]
        F --> I[L2 normalization]
        H --> I
        I -->|Both inputs| P[Weighted fusion and renormalization]
        P --> D
    end
    I --> D
    D --> J[Ranked IDs and scores]
    J --> K[Metadata lookup]
    J --> L[Modality-specific warning]
    K --> M[FastAPI response]
    L --> M
```

**Refining results.** For photo + text we normalize the sum of the image vector and twice the text vector. A leading English colour (e.g. *red sneakers*) promotes same-type matches within a small shortlist. A colour by itself after a photo, or the colour menu, instead filters by catalog colour and the nearest original product type **before** taking the first k. Incorrect initial types or metadata can exclude good alternatives. A strong out-of-catalog warning hides suggestions until requested. The warning uses the original query, not the uncalibrated combined score.

The tables above describe single-input searches, not this heuristic. [See the separate refinement check](docs/reproduction.md#photo-refinement-check).

The [engine](retrieval/engine.py) is independent of HTTP. The [service](api/app.py) loads weights lazily, bounds CPU work to one inference at a time per process, and serves only indexed product images. The [interface](web/) uses native HTML, CSS and JavaScript.

## API and verification

[Interactive API docs](http://localhost:8000/docs) are available while the service is running. `GET /api/health` reports index readiness, gallery size and whether the model has loaded.

```sh
curl http://localhost:8000/api/search/text -H 'Content-Type: application/json' -d '{"query":"blue sneakers","top_k":3}'
curl http://localhost:8000/api/search/image -F file=@examples/catalog/red-tee.png -F top_k=3
curl http://localhost:8000/api/search/image -F file=@examples/catalog/blue-shoe.png -F 'query=red sneakers' -F colour=Red
```

`top_k` accepts 1–20. Text is limited to 100 characters. Uploads accept JPEG, PNG and WebP up to 5 MiB and 25 MP. This is a local demo, not an authenticated public endpoint. Use a reverse proxy with request limits before exposing it to a network.

```sh
uv run pytest -q                 # synthetic fixtures; no weights or Kaggle required
uv run python verify_api.py      # actual model and selected gallery
uv run python generate_charts.py # regenerate the README figure from JSON
```

See [contributing](CONTRIBUTING.md), [security](SECURITY.md) and [changes](CHANGELOG.md). The [MIT license](LICENSE) covers original project code and illustrations, not third-party models or datasets. Review their terms independently.
