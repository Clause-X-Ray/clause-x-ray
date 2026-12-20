# syntax=docker/dockerfile:1
# Clause X-ray app (step 1): FastAPI + gbert on CPU, serving the built React frontend.
#
# Build and run with docker compose (see compose.yaml and docs/app.md). The model is NOT baked
# into the image: models/ is gitignored and 440 MB, so compose mounts it read-only at /models.
#
# Stage 1 builds the frontend with Node; stage 2 is the Python runtime. Only frontend/dist is
# copied over, so Node and node_modules stay out of the final image.
#
# Fast rebuilds: layers go from rarely to often changed (lock files, then dependencies, then
# source), so a code change only re-runs the last few cheap steps. npm and uv keep their
# download caches in BuildKit cache mounts, so even a dependency change does not download
# PyTorch again. For day-to-day work no rebuild is needed at all: compose.dev.yaml mounts
# src/ and frontend/dist from the host.

FROM node:26-slim AS frontend
WORKDIR /build
COPY frontend/package.json frontend/package-lock.json ./
RUN --mount=type=cache,target=/root/.npm npm ci
COPY frontend/ ./
RUN npm run build


FROM python:3.12-slim AS app
COPY --from=ghcr.io/astral-sh/uv:0.12.9 /uv /uvx /bin/

ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    VIRTUAL_ENV=/app/.venv \
    PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    # The model is read from the mounted folder only: never let transformers or the HF hub
    # try to reach the internet (part of the "nothing leaves this computer" promise).
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    # Tells `clause-xray serve` it runs in a container: listening on 0.0.0.0 is then expected
    # (compose.yaml publishes the port on 127.0.0.1 only), so it logs no network warning.
    CLAUSE_XRAY_IN_CONTAINER=1

WORKDIR /app
COPY pyproject.toml uv.lock ./

# Dependencies from the lock file, except PyTorch: on Linux the locked torch pulls the CUDA
# build (torch + triton + nvidia-*/cuda-* packages, several GB) although the app runs on CPU.
# We install everything else exactly as locked, then the same torch version from PyTorch's
# CPU-only index (~200 MB). pyproject.toml stays unchanged, so Colab and local setups are
# not affected.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv /app/.venv --python 3.12 \
 && uv export --frozen --no-default-groups --group app --group encoder \
      --no-emit-project --no-hashes --no-annotate --no-header --format requirements-txt \
      -o /tmp/req.txt \
 && grep -viE '^(torch|triton|nvidia-|cuda-)' /tmp/req.txt > /tmp/req-cpu.txt \
 && TORCH_VERSION="$(grep -E '^torch==' /tmp/req.txt | sed -E 's/^torch==([^ ;]+).*/\1/')" \
 && uv pip install -r /tmp/req-cpu.txt \
 && uv pip install "torch==${TORCH_VERSION}" --index-url https://download.pytorch.org/whl/cpu \
 && rm /tmp/req.txt /tmp/req-cpu.txt

# The package itself, editable: clause_xray.data.REPO_ROOT is derived from the source location
# (/app), and the server finds the frontend at REPO_ROOT/frontend/dist.
COPY src/ src/
RUN --mount=type=cache,target=/root/.cache/uv uv pip install --no-deps -e .
COPY --from=frontend /build/dist frontend/dist

# Run as an unprivileged user; logs/ is where clause_xray.log writes its per-run DEBUG log
# (counts and timings only, never document text).
RUN useradd --create-home app && mkdir -p logs && chown app logs
USER app

EXPOSE 8000
CMD ["clause-xray", "serve", "--host", "0.0.0.0", "--port", "8000", "--model-dir", "/models/gbert-base-seed43"]


# Hugging Face Space (docs/deploy-hf-space.md): the same app, public, in "hosted" mode.
#
# This is the LAST stage on purpose: a Docker Space builds the default target, which is the
# last stage. compose.yaml builds `target: app` explicitly, so local runs are unchanged.
#
# Unlike the local image, the model is baked in: a Space has no folder to mount. It is
# downloaded from the public model repo at build time (the only moment the network is used),
# then HF_HUB_OFFLINE=1 from the app stage applies again at run time. MODEL_REVISION can be
# pinned to a commit of the model repo through a Space variable (Spaces pass variables to the
# build as build args), so a model update is a deliberate change, not a side effect.
FROM app AS space
ARG MODEL_REPO=clause-x-ray/gbert-base-agb
ARG MODEL_REVISION=main
USER root
RUN HF_HUB_OFFLINE=0 python -c "import sys; from huggingface_hub import snapshot_download; \
snapshot_download(repo_id=sys.argv[1], revision=sys.argv[2], local_dir='/models/gbert-base-agb', \
allow_patterns=['config.json', 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json'])" \
    "$MODEL_REPO" "$MODEL_REVISION" \
 && chmod -R a+rX /models
# Spaces run the container as uid 1000, which is the `app` user created above.
USER app
ENV CLAUSE_XRAY_DEPLOYMENT=hosted
# 7860 is the port a Docker Space expects (app_port in the Space README).
EXPOSE 7860
CMD ["clause-xray", "serve", "--host", "0.0.0.0", "--port", "7860", "--model-dir", "/models/gbert-base-agb"]
