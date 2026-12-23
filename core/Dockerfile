# The Twin core for ONE Owner (spec S1, ADR 0004): CPU only, non-root, no secrets baked in.
# Build context is core/:  docker build -t twin-core core/
# Everything per-Owner arrives at run time: env vars, Secret Manager secrets and the mounted
# private Owner config (see scripts/deploy_owner.sh). No Owner config or data is in the image; only the choice of search model
# (build args below) differs between Owners.
# One base image for both stages, pinned by digest (the multi-arch index of python:3.12-slim-bookworm, read from
# Docker Hub on 2026-12-19). To move it: look up the new digest of that tag, change it here, rebuild.
ARG PYTHON_IMAGE=python:3.12-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2
FROM ${PYTHON_IMAGE} AS build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /src
# torch CPU wheel first (the default wheel drags in CUDA); sentence-transformers comes with the bench extra
RUN pip install --prefix=/install torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml ./
COPY src ./src
RUN pip install --prefix=/install --extra-index-url https://download.pytorch.org/whl/cpu '.[db,serve,bench]'

FROM ${PYTHON_IMAGE}
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/home/twin/.cache/huggingface \
    SPLINTER_OWNER_CONFIG_DIR=/etc/splinter/owners
COPY --from=build /install /usr/local
RUN useradd --create-home --uid 10001 twin
USER twin
WORKDIR /home/twin
# The search model, built in: pass the Owner's `[embedding] model` and `revision` as EMBED_MODEL and EMBED_REVISION and the
# build downloads exactly that commit into HF_HOME, so a start needs no network (Cloud Run keeps downloaded files in the
# instance's memory). Only what SentenceTransformer reads is fetched. DISABLE_SAFETENSORS_CONVERSION stops transformers from
# also fetching a safetensors copy of a model that ships PyTorch weights only, which would double its size. With neither arg
# the image holds no model and downloads it at start.
ARG EMBED_MODEL
ARG EMBED_REVISION
RUN if [ -n "$EMBED_MODEL$EMBED_REVISION" ]; then \
      if [ -z "$EMBED_MODEL" ] || [ -z "$EMBED_REVISION" ]; then echo "give both EMBED_MODEL and EMBED_REVISION, or neither" >&2; exit 1; fi; \
      if ! echo "$EMBED_REVISION" | grep -Eqx '[0-9a-f]{40}'; then echo "EMBED_REVISION must be a full 40-character commit id (lowercase hex)" >&2; exit 1; fi; \
      DISABLE_SAFETENSORS_CONVERSION=true python -c 'import os; from sentence_transformers import SentenceTransformer as S; S(os.environ["EMBED_MODEL"], revision=os.environ["EMBED_REVISION"], device="cpu")' && rm -rf "$HF_HOME/xet"; \
    fi
# Offline (1) when a model is built in, so a config naming another model or commit fails at start; empty (online) otherwise.
ENV HF_HUB_OFFLINE=${EMBED_MODEL:+1}
# Cloud Run sets PORT.
EXPOSE 8080
CMD ["sh", "-c", "exec uvicorn --factory splinter.twin.serve:build_app --host 0.0.0.0 --port ${PORT:-8080}"]
