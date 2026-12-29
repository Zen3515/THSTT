"""Stable interface implemented by every THSTT ASR backend."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable


class BackendError(RuntimeError):
    """Raised when an ASR backend cannot load or transcribe audio."""


class BackendOverloadedError(BackendError):
    """Raised when a backend's bounded inference queue is full."""


class BackendQueueTimeoutError(BackendError):
    """Raised when an admitted request waits too long for inference."""


@dataclass(frozen=True)
class TranscriptionResult:
    """Completed transcript plus server-side queue and inference timing."""

    text: str
    queue_seconds: float
    inference_seconds: float


@dataclass(frozen=True)
class BackendMetadata:
    """Discovery data that a backend truthfully exposes through Wyoming."""

    backend_id: str
    program_name: str
    program_description: str
    attribution_name: str
    attribution_url: str
    model_attribution_url: str
    languages: tuple[str, ...]
    supports_transcript_streaming: bool = False
    requires_external_vad: bool = True
    prefers_auto_gain_enabled: bool = False
    prefers_noise_reduction_enabled: bool = False


@runtime_checkable
class PcmBackend(Protocol):
    """Optional fast path for backends that can consume normalized PCM."""

    async def transcribe_pcm_timed(self, pcm: bytearray) -> TranscriptionResult:
        """Transcribe signed 16-bit little-endian mono audio at 16 kHz."""


class AsrBackend(Protocol):
    """Contract used by the protocol handler, metadata, and observability."""

    model_id: str

    @property
    def metadata(self) -> BackendMetadata:
        """Return the backend's static capability and attribution metadata."""

    @property
    def resolved_device(self) -> str | None:
        """Return the selected execution device after loading, if applicable."""

    async def load(self) -> None:
        """Preload the backend before accepting Wyoming connections."""

    async def transcribe_timed(self, wav_path: Path) -> TranscriptionResult:
        """Transcribe a normalized WAV with queue and inference timing."""

    def normalize_language(self, language: str | None) -> str | None:
        """Normalize a requested language or return ``None`` if unsupported."""

    def metrics_snapshot(self) -> dict[str, bool | float | int | None]:
        """Return low-cost backend state suitable for metrics collection."""
