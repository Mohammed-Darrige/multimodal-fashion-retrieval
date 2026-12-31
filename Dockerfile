FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.11.3 /uv /usr/local/bin/uv
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 \
    PATH="/app/.venv/bin:$PATH" HF_HOME=/home/search/.cache/huggingface
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/* && useradd --create-home --uid 10001 search
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-cache --no-python-downloads
COPY api/ api/
COPY retrieval/ retrieval/
COPY web/ web/
COPY scripts/build_demo.py scripts/
COPY examples/catalog/ examples/catalog/
RUN chown search:search /app && mkdir -p "$HF_HOME" && chown -R search:search /home/search/.cache
USER search
EXPOSE 8000
CMD ["sh", "-ec", "if [ -z \"$ARTIFACTS_DIR\" ] && [ ! -f artifacts/gallery_metadata.json ] && [ ! -d demo_data ]; then python scripts/build_demo.py; fi; exec uvicorn api.app:app --host 0.0.0.0 --port 8000"]
