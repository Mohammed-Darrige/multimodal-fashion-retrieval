# Contributing

Open an issue describing the user-visible problem and an acceptance check. Branch from `main` (e.g. `fix/gallery-order`), make focused Conventional Commits, and open a pull request. Include the relevant issue, tests and any before/after screenshots from the illustration gallery. Do not attach private photos or credentials.

```sh
uv sync --locked
uv run ruff check api retrieval tests scripts verify_api.py
uv run ruff format --check api retrieval tests scripts verify_api.py
uv run pytest -q
```

Tests use synthetic vectors and temporary catalogs. For changes to encoders or UI, run the real-model smoke check in the README. For measurements, record the gallery, split, device, query count and whether time includes encoding. Never replace historical results with numbers from another protocol.

After CI passes, merge the reviewed change. Maintainers can tag a tested main commit as `vMAJOR.MINOR.PATCH` to trigger the container smoke test and GHCR publication. Git tags are not live web deployments.
