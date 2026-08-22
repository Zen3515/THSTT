FROM ghcr.io/astral-sh/uv:0.9.26@sha256:9a23023be68b2ed09750ae636228e903a54a05ea56ed03a934d00fe9fbeded4b AS uv

FROM python:3.12-slim@sha256:2c941e860699f878900b0edc2403613c234d4b32eda3cc9fa7036991a2a63c4a AS builder

COPY --from=uv /uv /uvx /bin/

ARG TORCH_VARIANT=cpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# texterrors, a NeMo dependency, builds a small C++ extension. Keep the build
# toolchain out of the final runtime image.
RUN apt-get update \
    && apt-get install -y --no-install-recommends g++ \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml pyproject.cuda.toml uv.lock uv.cuda.lock ./
RUN case "$TORCH_VARIANT" in \
        cpu) ;; \
        cu128) cp pyproject.cuda.toml pyproject.toml && cp uv.cuda.lock uv.lock ;; \
        *) echo "Unsupported TORCH_VARIANT: $TORCH_VARIANT (use cpu or cu128)" >&2; exit 2 ;; \
    esac \
    && uv sync --locked --extra zeroconf --no-dev --no-install-project

COPY README.md ./
COPY src ./src
# The runtime image deliberately copies only the virtual environment, not the
# source tree. Install this project non-editably so its package is present in
# the virtual environment rather than pointing back to /app/src.
RUN uv sync --locked --extra zeroconf --no-dev --no-editable

FROM python:3.12-slim@sha256:2c941e860699f878900b0edc2403613c234d4b32eda3cc9fa7036991a2a63c4a AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH" \
    HOME=/data \
    XDG_CACHE_HOME=/data/.cache \
    MPLCONFIGDIR=/data/.cache/matplotlib \
    NEMO_CACHE_DIR=/data \
    HF_HOME=/data/huggingface \
    TMPDIR=/tmp \
    THSTT_URI=tcp://0.0.0.0:10300 \
    THSTT_BACKEND=typhoon \
    THSTT_DEVICE=auto \
    THSTT_MODEL_CACHE_DIR=/data \
    THSTT_MAX_CONCURRENT_TRANSCRIPTIONS=1 \
    THSTT_MAX_QUEUED_TRANSCRIPTIONS=0 \
    THSTT_MAX_QUEUE_SECONDS=30 \
    THSTT_MAX_CONNECTIONS=32 \
    THSTT_MAX_AUDIO_SECONDS=60 \
    THSTT_MAX_AUDIO_BYTES=16777216 \
    THSTT_MAX_EVENT_BYTES=1048576 \
    THSTT_CONNECTION_IDLE_SECONDS=30 \
    THSTT_SHUTDOWN_GRACE_SECONDS=30 \
    THSTT_DEBUG=false \
    THSTT_LOG_JSON=false

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 libsndfile1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 thstt \
    && useradd --uid 10001 --gid thstt --create-home --home-dir /data thstt \
    && chmod 1777 /tmp

WORKDIR /app
COPY --from=builder --chown=thstt:thstt /app/.venv /app/.venv

USER thstt:thstt

EXPOSE 10300
EXPOSE 9108
VOLUME ["/data"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=5m --retries=3 \
    CMD ["python", "-m", "thstt.healthcheck"]

ENTRYPOINT ["thstt"]
