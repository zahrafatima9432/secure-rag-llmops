# Three stages:
#   deps    -> virtualenv with CPU-only torch + all Python deps (cached until pyproject changes)
#   models  -> bge-small-en-v1.5 + bge-reranker-base downloaded into the image
#   runtime -> slim image, non-root, no compilers, models baked in, HF offline
#
# Build:  docker build -t secure-rag .
# Lighter image without models (hash embedder / no reranker / mock or Groq):
#         docker build --build-arg WITH_MODELS=false -t secure-rag:lite .

ARG PYTHON_VERSION=3.12

# ---------------------------------------------------------------- deps
FROM python:${PYTHON_VERSION}-slim AS deps
ARG WITH_MODELS=true
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
WORKDIR /build
COPY pyproject.toml ./
# Install dependencies against a stub package, so this layer depends only on
# pyproject.toml. Code edits then reuse the cached layer instead of
# re-downloading ~2 GB of PyTorch. The real code is copied in the runtime stage.
RUN mkdir -p src/secure_rag && touch src/secure_rag/__init__.py
# The pip cache mount keeps downloaded wheels on the build machine, so even a
# pyproject change (or a download that failed halfway) doesn't start from zero.
# CPU-only torch keeps the image ~2 GB smaller than the default CUDA wheel.
RUN --mount=type=cache,target=/root/.cache/pip \
    if [ "$WITH_MODELS" = "true" ]; then \
      pip install torch --index-url https://download.pytorch.org/whl/cpu && \
      pip install ".[models]"; \
    else \
      pip install .; \
    fi \
 && pip uninstall -y secure-rag

# ---------------------------------------------------------------- models
FROM deps AS models
ARG WITH_MODELS=true
ENV HF_HOME=/opt/hf
COPY scripts/download_models.py /tmp/download_models.py
RUN mkdir -p /opt/hf && if [ "$WITH_MODELS" = "true" ]; then python /tmp/download_models.py; fi

# ---------------------------------------------------------------- runtime
FROM python:${PYTHON_VERSION}-slim AS runtime
ARG WITH_MODELS=true
LABEL org.opencontainers.image.source="https://github.com/zahrafatima9432/secure-rag-llmops" \
      org.opencontainers.image.description="Permission-aware multi-tenant RAG with RLS, audit log and LLMOps"
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/opt/hf \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false
RUN groupadd --system app && useradd --system --gid app --home /app app
COPY --from=deps /opt/venv /opt/venv
COPY --from=models --chown=app:app /opt/hf /opt/hf
WORKDIR /app
COPY --chown=app:app src ./src
COPY --chown=app:app sql ./sql
COPY --chown=app:app corpus ./corpus
COPY --chown=app:app eval ./eval
COPY --chown=app:app scripts ./scripts
USER app
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=60s --retries=5 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status == 200 else 1)"
# One worker on purpose: cache, rate limits and metrics are in-process.
CMD ["uvicorn", "secure_rag.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log"]
