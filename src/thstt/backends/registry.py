"""Explicit registry used to construct an ASR backend from runtime settings."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .base import AsrBackend
from .typhoon import TyphoonBackend


@dataclass(frozen=True)
class BackendRegistration:
    """One supported backend and the constructor used to create it."""

    default_model: str
    factory: Callable[..., AsrBackend]


_BACKENDS: dict[str, BackendRegistration] = {
    "typhoon": BackendRegistration(
        default_model="scb10x/typhoon-asr-realtime", factory=TyphoonBackend
    ),
}


def available_backends() -> tuple[str, ...]:
    """Return stable backend IDs suitable for CLI validation and documentation."""

    return tuple(sorted(_BACKENDS))


def default_model_for_backend(backend: str) -> str:
    """Return the backend-specific model selected when no model was requested."""

    return _registration(backend).default_model


def create_backend(
    backend: str,
    *,
    model_id: str,
    device: str,
    model_cache_dir: Path | None,
    max_concurrent_transcriptions: int,
    max_queued_transcriptions: int,
    max_queue_seconds: float,
) -> AsrBackend:
    """Construct a configured backend without loading its heavyweight model."""

    return _registration(backend).factory(
        model_id=model_id,
        device=device,
        model_cache_dir=model_cache_dir,
        max_concurrent_transcriptions=max_concurrent_transcriptions,
        max_queued_transcriptions=max_queued_transcriptions,
        max_queue_seconds=max_queue_seconds,
    )


def _registration(backend: str) -> BackendRegistration:
    try:
        return _BACKENDS[backend]
    except KeyError as err:
        choices = ", ".join(available_backends())
        raise ValueError(
            f"Unknown ASR backend '{backend}'. Available: {choices}"
        ) from err
