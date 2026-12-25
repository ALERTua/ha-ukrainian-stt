# syntax=docker/dockerfile:1
# Two images from one file:
#   docker build -t ukrainian-stt .                    CPU image (the default, the last stage)
#   docker build -t ukrainian-stt:cuda --target cuda . NVIDIA GPU image
ARG PYTHON_VERSION=3.14
# empty: the newest uv; a version such as 0.14.0: that uv
ARG UV_VERSION=
ARG UV_IMAGE=ghcr.io/astral-sh/uv:${UV_VERSION:+${UV_VERSION}-}python${PYTHON_VERSION}-trixie-slim
ARG APP_DIR=/app
ARG UV_CACHE_DIR=/uv-cache
ARG PUID=1000
ARG PGID=1000


# -----------------------------------------------------------------
FROM ${UV_IMAGE} AS builder

ARG APP_DIR
ARG UV_CACHE_DIR

ENV \
    UV_PYTHON_DOWNLOADS=0 \
    UV_NO_INSTALLER_METADATA=1 \
    UV_LINK_MODE=copy \
    UV_FROZEN=1 \
    UV_NO_PROGRESS=true \
    UV_NO_DEV=true \
    UV_CACHE_DIR=$UV_CACHE_DIR \
    UV_PROJECT_ENVIRONMENT=$APP_DIR/.venv

WORKDIR $APP_DIR


# -----------------------------------------------------------------
FROM builder AS deps-cpu

# Only the dependencies: the image copies this venv as its biggest layer, which a change of the code must not touch.
# A new run of this step, for example after a new uv image, must give the same bytes, so the image keeps the pushed layer.
# For that, uv writes no installer metadata, and one compileall process writes the bytecode with source hashes, not times.
# -f also rewrites the bytecode that Python itself writes at its start for the modules of the .pth files.
RUN --mount=type=cache,target=$UV_CACHE_DIR \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --no-install-project \
    && $APP_DIR/.venv/bin/python -W ignore::SyntaxWarning -m compileall -q -f --invalidation-mode unchecked-hash $APP_DIR/.venv/lib


# -----------------------------------------------------------------
FROM builder AS deps-cuda

# The same venv of the dependencies as in deps-cpu, with the cuda extra.
RUN --mount=type=cache,target=$UV_CACHE_DIR \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --no-install-project --extra cuda \
    && $APP_DIR/.venv/bin/python -W ignore::SyntaxWarning -m compileall -q -f --invalidation-mode unchecked-hash $APP_DIR/.venv/lib


# -----------------------------------------------------------------
FROM builder AS project

COPY pyproject.toml uv.lock README.md LICENSE ./
COPY LICENSES LICENSES
COPY src src

# The wheel of the project, and the locked requirements of both images for docker-entrypoint.sh, which installs them
# into $DATA_DIR/venv when UV_OVERRIDE is set.
RUN --mount=type=cache,target=$UV_CACHE_DIR \
    uv build --wheel --out-dir locked \
    && uv export --quiet --no-emit-project --no-hashes --no-header --no-annotate --output-file locked/cpu.txt \
    && uv export --quiet --extra cuda --no-emit-project --no-hashes --no-header --no-annotate --output-file locked/cuda.txt


# -----------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim-trixie AS runtime

ARG APP_DIR
ARG PUID
ARG PGID

LABEL maintainer="ALERT <alexey.rubasheff@gmail.com>"
LABEL org.opencontainers.image.description="Ukrainian speech-to-text server for Home Assistant: Wyoming and OpenAI-compatible APIs"

# HF_HOME is the folder of the older stt_ukrainian_docker image, so its data folder with the models still fits
ENV \
    PATH=$APP_DIR/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONIOENCODING=utf-8 \
    LANG=C.UTF-8 \
    HOME=/tmp \
    APP_DIR=$APP_DIR \
    DATA_DIR=/data \
    HF_HOME=/data/.cache/huggingface \
    HF_HUB_DISABLE_TELEMETRY=1 \
    GRADIO_ANALYTICS_ENABLED=False \
    HTTP_PORT=8000 \
    WYOMING_PORT=10200 \
    UV_CACHE_DIR=/data/uv_cache \
    UV_PYTHON_DOWNLOADS=never \
    UV_NO_PROGRESS=1

RUN groupadd --gid ${PGID} appuser \
    && useradd --uid ${PUID} --gid ${PGID} --no-log-init --no-create-home appuser \
    && mkdir -p /data \
    && chown ${PUID}:${PGID} /data

# uv installs the packages of UV_OVERRIDE at start
COPY --from=builder /usr/local/bin/uv /usr/local/bin/uv
COPY --chmod=755 docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh

WORKDIR $APP_DIR

EXPOSE 8000 10200

VOLUME /data

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD ["python", "-m", "ukrainian_stt.healthcheck"]

ENTRYPOINT ["docker-entrypoint.sh"]

CMD ["ukrainian-stt"]


# -----------------------------------------------------------------
FROM runtime AS cuda

ARG APP_DIR
ARG PUID
ARG PGID

ENV \
    DEVICE=cuda \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

# --link keeps the layer of the packages when the python image changes.
# pyvenv.cfg names the uv version, so it goes with the rest of the venv into a small separate layer.
COPY --link --from=deps-cuda $APP_DIR/.venv/lib $APP_DIR/.venv/lib
COPY --link --from=deps-cuda --exclude=lib $APP_DIR/.venv $APP_DIR/.venv
COPY --from=project $APP_DIR/locked $APP_DIR/locked

# The project goes into its own small layer, so a change of the code does not push the dependencies again.
RUN uv pip install --python $APP_DIR/.venv --no-deps --no-cache --offline --compile-bytecode $APP_DIR/locked/ha_ukrainian_stt-*.whl

USER ${PUID}:${PGID}


# -----------------------------------------------------------------
FROM runtime AS cpu

ARG APP_DIR
ARG PUID
ARG PGID

ENV DEVICE=cpu

# The same layers as in the cuda stage.
COPY --link --from=deps-cpu $APP_DIR/.venv/lib $APP_DIR/.venv/lib
COPY --link --from=deps-cpu --exclude=lib $APP_DIR/.venv $APP_DIR/.venv
COPY --from=project $APP_DIR/locked $APP_DIR/locked

RUN uv pip install --python $APP_DIR/.venv --no-deps --no-cache --offline --compile-bytecode $APP_DIR/locked/ha_ukrainian_stt-*.whl

USER ${PUID}:${PGID}
