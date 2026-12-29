FROM ghcr.io/astral-sh/uv:0.9.26@sha256:9a23023be68b2ed09750ae636228e903a54a05ea56ed03a934d00fe9fbeded4b AS uv

FROM python:3.12-slim@sha256:2c941e860699f878900b0edc2403613c234d4b32eda3cc9fa7036991a2a63c4a AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app
ARG TORCH_VARIANT=cpu
COPY pyproject.toml pyproject.cuda.toml uv.lock uv.cuda.lock ./

# A second copy of the CUDA environment costs another 8+ GB on the runner.
# Install in place and remove the compiler needed by texterrors in this layer.
RUN --mount=from=uv,source=/uv,target=/bin/uv \
    case "$TORCH_VARIANT" in \
        cpu) ;; \
        cu128) cp pyproject.cuda.toml pyproject.toml && cp uv.cuda.lock uv.lock ;; \
        *) echo "Unsupported TORCH_VARIANT: $TORCH_VARIANT (use cpu or cu128)" >&2; exit 2 ;; \
    esac \
    && apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 libsndfile1 libstdc++6 g++ \
    && uv sync --no-cache --link-mode hardlink --locked --extra zeroconf --no-dev \
        --no-install-project --compile-bytecode \
    && apt-get purge -y --auto-remove g++ \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 thstt \
    && useradd --uid 10001 --gid thstt --create-home --home-dir /data thstt \
    && chmod 1777 /tmp

# Keep source edits independent of the large locked dependency layer.
RUN --mount=from=uv,source=/uv,target=/bin/uv \
    --mount=type=bind,source=README.md,target=/app/README.md \
    --mount=type=bind,source=src,target=/app/src \
    uv sync --no-cache --locked --extra zeroconf --no-dev --no-editable

ENV HOME=/data \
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

USER thstt:thstt

# Check the installed package and native dependencies without downloading the
# model or requiring a GPU. Keep any import-time caches out of the image.
RUN --network=none --mount=type=bind,source=scripts/check_image.py,target=/tmp/check_image.py \
    --mount=type=tmpfs,target=/tmp/cache \
    thstt --version && HOME=/tmp/cache XDG_CACHE_HOME=/tmp/cache \
    HF_HOME=/tmp/cache NEMO_CACHE_DIR=/tmp/cache MPLCONFIGDIR=/tmp/cache/mpl \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python /tmp/check_image.py "$TORCH_VARIANT"

EXPOSE 10300
EXPOSE 9108
VOLUME ["/data"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=5m --retries=3 \
    CMD ["python", "-m", "thstt.healthcheck"]

ENTRYPOINT ["thstt"]
