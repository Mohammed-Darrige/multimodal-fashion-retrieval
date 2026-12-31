# Reproducing the retrieval study

## Two paths

**Use the app:** follow the [quick start](../README.md#run-locally). The 25 drawings are five shapes in five colors. The demo builder writes a separate index in `demo_data/` and refuses to replace an existing directory. It sets both warning thresholds below the cosine range. It does not measure accuracy.

**Inspect the experiment:** the [original Colab notebook](../notebooks/cbir_prod_colab_t4.ipynb) contains the full pipeline, including historical presentation exports no longer consumed by the app. The [saved JSON](../benchmarks/) is sufficient to redraw the README figure with `uv run python generate_charts.py`. The notebook generator is optional: `uv run --group research python build_colab_notebook.py` rewrites the notebook.

## Export and serve the photo gallery

1. Review [Fashion Product Images](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-dataset) and [Marqo FashionSigLIP](https://huggingface.co/Marqo/marqo-fashionSigLIP) terms. Use a dataset you are permitted to access. No redistribution license for Myntra photos is implied.
2. To regenerate the research export, use a fresh Colab T4 session, an empty Drive output directory, and Colab Secrets for Kaggle authentication. Run the notebook in order. Do not commit credentials, Drive contents or outputs containing retailer images. Existing checkpoints may be stale; never mix runs. This is **not** required for the demo.
3. From `MyDrive/cbir_prod_outputs`, copy the three files shown below to `artifacts/`. Extract the contents of your own `gallery_webp_384.tar` into `artifacts/gallery_webp/`. Only load trusted archives and FAISS indexes.

```text
artifacts/
├── faiss_fashionsiglip_flat.index
├── gallery_metadata.json
├── ood_calibration.json
└── gallery_webp/
    └── <numeric-id>.webp
```

4. Run `uv run python verify_api.py` and restart the server. Selection order is `ARTIFACTS_DIR` → `artifacts/` if it has metadata → `demo_data/`. Choose the demo explicitly in PowerShell with `$env:ARTIFACTS_DIR='demo_data'` or in Bash with `export ARTIFACTS_DIR=demo_data`. For Docker on Linux:

```sh
docker run --rm -p 127.0.0.1:8000:8000 -v "$PWD/artifacts:/app/artifacts:ro" -v swatch-cache:/home/search/.cache/huggingface swatch-search
```

The index must align with the metadata **row order**. A size check cannot detect reordered rows. The export archive also includes held-out images. Only indexed IDs are served. A known gallery photo should retrieve itself; that smoke test is not a retrieval quality metric.

## Evaluation contract

| Component | Recorded protocol |
|---|---|
| Data | 28 article types, 10,000 gallery / 1,000 validation / 1,000 test. Group-aware split; see the notebook for title and perceptual-hash grouping. |
| Coarse relevance | Same article type. Hit@k means at least one matching result, not the fraction of all relevant items retrieved. The historical JSON calls this Recall@k. |
| Fine relevance | Same article type, base color and catalog gender label. Average precision divides by min(10, relevant gallery count). Queries with no such item are omitted: test coverage 97.8%. |
| Graded relevance | Grade 0: different type. Grade 1: type only. Grade 2: type and one more attribute. Grade 3: all three. Gain is 2^grade − 1 with logarithmic rank discount and ideal-list normalization. |
| Text | 343 unique supported combinations of color, gender and article type from test metadata. English templates only. Ranks beyond ten get zero reciprocal credit. |
| CPU | The notebook collects 50 validation images for comparison; PyTorch timing uses 5 warm-up and 25 timed single-image calls. No concurrency, HTTP or cold-start guarantee. |
| Warnings | Separate image/text cutoffs on maximum similarity. Image negatives: CIFAR-10, 500 validation and 500 test. Text negatives: 50 validation and 50 test hand-written unrelated phrases. Text calibration splits the same template pool used for retrieval evaluation, not an independent user study. |

## Photo refinement check

With the original research archive (including held-out photos) and a running server, run `uv run python scripts/check_refinements.py`. The script waits for the local rate limit when necessary. It writes a local-only contact sheet to `artifacts/refinement-check.jpg`. Use `--baseline URL` to run the single-input controls on an older server.

We took the notebook's 12 demo photos outside the index, manually chose a different colour for each, and compared the first result against the requested colour and original article type. The comparison used the v0.1 single-input API and the v0.2 refinement API on the same 10,000 records.

| Top-1 agreement | Photo alone | Text alone | Photo + text | Photo + text + explicit filter |
|---|---:|---:|---:|---:|
| Article type | 12/12 | 10/12 | 12/12 | 12/12 |
| Article type and requested colour | 0/12 | 9/12 | 12/12 | 12/12 |

The photo alone cannot know the new colour. Text alone is the more meaningful control. The combined mode includes a colour preference based on metadata, so the difference cannot be attributed to embedding fusion alone. The explicit filter added no top-1 wins here. On visual review the silver watch matched both labels but replaced a digital face with an analog one. These 12 hand-picked tasks do not measure general accuracy or style preservation.

### Limits

Catalog labels are proxies, not human judgments of style or identity. Gender is a dataset field, not a predicted personal attribute. A same-color product of the wrong style can score well. The easy out-of-domain negatives cannot establish reliable rejection of near misses. Exact scores can change with model revisions, Colab dependencies, data availability and hardware. The application lockfile does not freeze the historical Colab runtime or upstream weights. No new training or evaluation on the illustration set is claimed.
