"""Typed runtime settings and defaults shared by every server component."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

DEFAULT_URI = "tcp://0.0.0.0:10300"
DEFAULT_BACKEND = "typhoon"
DEFAULT_MODEL = "scb10x/typhoon-asr-realtime"
DEFAULT_DEVICE = "auto"
DEFAULT_MODEL_CACHE_DIR = Path("data")
DEFAULT_MAX_CONCURRENT_TRANSCRIPTIONS = 1
DEFAULT_MAX_AUDIO_SECONDS = 60.0
DEFAULT_MAX_AUDIO_BYTES = 16 * 1024 * 1024
DEFAULT_MAX_EVENT_BYTES = 1024 * 1024
DEFAULT_MAX_CONNECTIONS = 32
DEFAULT_MAX_QUEUED_TRANSCRIPTIONS = 0
DEFAULT_MAX_QUEUE_SECONDS = 30.0
DEFAULT_CONNECTION_IDLE_SECONDS = 30.0
DEFAULT_SHUTDOWN_GRACE_SECONDS = 30.0
DEFAULT_ZEROCONF_NAME = "thstt-asr"
DEFAULT_LOG_FORMAT = "%(levelname)s:%(name)s:%(message)s"
DEFAULT_HEALTHCHECK_HOST = "127.0.0.1"
DEFAULT_HEALTHCHECK_PORT = 10300
DEFAULT_HEALTHCHECK_TIMEOUT = 5.0


@dataclass(frozen=True)
class RequestLimits:
    """Validated per-connection limits that bound server resource use."""

    max_audio_seconds: float = DEFAULT_MAX_AUDIO_SECONDS
    max_audio_bytes: int = DEFAULT_MAX_AUDIO_BYTES
    max_event_bytes: int = DEFAULT_MAX_EVENT_BYTES
    connection_idle_seconds: float = DEFAULT_CONNECTION_IDLE_SECONDS

    def __post_init__(self) -> None:
        for name in ("max_audio_seconds", "connection_idle_seconds"):
            value = getattr(self, name)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a finite value greater than zero")

        for name in ("max_audio_bytes", "max_event_bytes"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")


@dataclass(frozen=True)
class Settings:
    """Validated server settings."""

    uri: str = DEFAULT_URI
    backend: str = DEFAULT_BACKEND
    model: str = DEFAULT_MODEL
    device: str = DEFAULT_DEVICE
    model_cache_dir: Path | None = DEFAULT_MODEL_CACHE_DIR
    max_concurrent_transcriptions: int = DEFAULT_MAX_CONCURRENT_TRANSCRIPTIONS
    max_queued_transcriptions: int = DEFAULT_MAX_QUEUED_TRANSCRIPTIONS
    max_queue_seconds: float = DEFAULT_MAX_QUEUE_SECONDS
    max_connections: int = DEFAULT_MAX_CONNECTIONS
    request_limits: RequestLimits = RequestLimits()
    shutdown_grace_seconds: float = DEFAULT_SHUTDOWN_GRACE_SECONDS
    zeroconf_name: str | None = None
    metrics_uri: str | None = None
    debug: bool = False
    log_json: bool = False
    log_format: str = DEFAULT_LOG_FORMAT

    def __post_init__(self) -> None:
        if not self.uri:
            raise ValueError("A Wyoming server URI is required")

        if not self.backend:
            raise ValueError("An ASR backend is required")

        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError(f"Unsupported device: {self.device}")

        if not self.model:
            raise ValueError("A model identifier is required")

        if self.max_concurrent_transcriptions < 1:
            raise ValueError("max_concurrent_transcriptions must be at least 1")

        if self.max_queued_transcriptions < 0:
            raise ValueError("max_queued_transcriptions cannot be negative")

        if self.max_connections < 1:
            raise ValueError("max_connections must be at least 1")

        for name in ("max_queue_seconds", "shutdown_grace_seconds"):
            value = getattr(self, name)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a finite value greater than zero")
