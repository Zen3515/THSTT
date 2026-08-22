"""Pluggable ASR backend implementations and their registry."""

from .base import (
    AsrBackend,
    BackendError,
    BackendMetadata,
    BackendOverloadedError,
    BackendQueueTimeoutError,
    TranscriptionResult,
)
from .registry import available_backends, create_backend, default_model_for_backend

__all__ = [
    "AsrBackend",
    "BackendError",
    "BackendMetadata",
    "BackendOverloadedError",
    "BackendQueueTimeoutError",
    "TranscriptionResult",
    "available_backends",
    "create_backend",
    "default_model_for_backend",
]
