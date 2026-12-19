# The Twin core for ONE Owner (spec S1, ADR 0004): CPU only, non-root, no secrets baked in.
# Build context is core/:  docker build -t twin-core core/
# Everything per-Owner arrives at run time: env vars, Secret Manager secrets and the mounted
# private Owner config (see scripts/deploy_owner.sh). Nothing about an Owner is in the image.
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
# Cloud Run sets PORT. The embedding model downloads on first start unless a baked cache is added later.
EXPOSE 8080
CMD ["sh", "-c", "exec uvicorn --factory splinter.twin.serve:build_app --host 0.0.0.0 --port ${PORT:-8080}"]
