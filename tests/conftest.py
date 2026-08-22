"""Shared test doubles for Wyoming handler tests."""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Any

from wyoming.event import Event

from thstt.backends.base import (
    BackendError,
    BackendMetadata,
    TranscriptionResult,
)
from thstt.config import DEFAULT_MODEL


class FakeBackend:
    """Captures the WAV passed by the generic handler instead of running ASR."""

    def __init__(self, text: str = "สวัสดี") -> None:
        self.model_id = DEFAULT_MODEL
        self.resolved_device = "fake"
        self.text = text
        self.raise_error = False
        self.calls: list[dict[str, Any]] = []

    @property
    def metadata(self) -> BackendMetadata:
        return BackendMetadata(
            backend_id="fake",
            program_name="fake-asr",
            program_description="Test ASR backend",
            attribution_name="Test",
            attribution_url="https://example.invalid/test",
            model_attribution_url="https://example.invalid/test-model",
            languages=("th",),
        )

    def normalize_language(self, language: str | None) -> str | None:
        if language is None or not language.strip():
            return "th"
        normalized = language.lower().replace("_", "-")
        return "th" if normalized in {"th", "th-th"} else None

    def metrics_snapshot(self) -> dict[str, bool | float | int | None]:
        return {
            "loaded": True,
            "load_seconds": 0.0,
            "active": 0,
            "pending": 0,
            "gpu_memory_allocated_bytes": None,
        }

    async def transcribe_timed(self, wav_path: Path) -> TranscriptionResult:
        if self.raise_error:
            raise BackendError("backend unavailable")

        with wave.open(str(wav_path), "rb") as wav_file:
            self.calls.append(
                {
                    "rate": wav_file.getframerate(),
                    "width": wav_file.getsampwidth(),
                    "channels": wav_file.getnchannels(),
                    "audio": wav_file.readframes(wav_file.getnframes()),
                }
            )
        return TranscriptionResult(
            text=self.text,
            queue_seconds=0.0,
            inference_seconds=0.0,
        )


class CapturingHandlerMixin:
    """Mixin that records server output without opening a network socket."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.written: list[Event] = []
        super().__init__(*args, **kwargs)

    async def write_event(self, event: Event) -> None:
        self.written.append(event)
