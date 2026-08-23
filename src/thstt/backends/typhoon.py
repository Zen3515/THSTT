"""Typhoon/NeMo implementation of the pluggable THSTT backend contract."""

from __future__ import annotations

import asyncio
import inspect
import os
import time
from pathlib import Path
from typing import Any

from ..config import DEFAULT_MODEL
from .base import (
    BackendError,
    BackendMetadata,
    BackendOverloadedError,
    BackendQueueTimeoutError,
    TranscriptionResult,
)


class TyphoonModelError(BackendError):
    """Raised when the Typhoon/NeMo backend cannot load or transcribe."""


class TyphoonOverloadedError(BackendOverloadedError, TyphoonModelError):
    """Raised when the Typhoon inference queue has no remaining capacity."""


class TyphoonQueueTimeoutError(BackendQueueTimeoutError, TyphoonModelError):
    """Raised when an admitted Typhoon request waits too long for inference."""


_METADATA = BackendMetadata(
    backend_id="typhoon",
    program_name="THSTT",
    program_description=(
        "THSTT Thai speech recognition powered by Typhoon ASR Real-Time"
    ),
    attribution_name="SCB 10X",
    attribution_url="https://github.com/scb-10x/typhoon-asr",
    model_attribution_url="https://huggingface.co/scb10x/typhoon-asr-realtime",
    languages=("th",),
)


class TyphoonBackend:
    """Loads one Typhoon model and bounds access to its shared decoder."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        device: str = "auto",
        model_cache_dir: Path | None = None,
        max_concurrent_transcriptions: int = 1,
        max_queued_transcriptions: int = 0,
        max_queue_seconds: float = 30.0,
    ) -> None:
        if device not in {"auto", "cpu", "cuda"}:
            raise ValueError(f"Unsupported device: {device}")
        if max_concurrent_transcriptions < 1:
            raise ValueError("max_concurrent_transcriptions must be at least 1")
        if max_queued_transcriptions < 0:
            raise ValueError("max_queued_transcriptions cannot be negative")
        if max_queue_seconds <= 0:
            raise ValueError("max_queue_seconds must be greater than zero")

        self.model_id = model_id
        self.requested_device = device
        self.model_cache_dir = model_cache_dir
        self.max_concurrent_transcriptions = max_concurrent_transcriptions
        self.max_queued_transcriptions = max_queued_transcriptions
        self.max_queue_seconds = max_queue_seconds
        self._model: Any | None = None
        self._resolved_device: str | None = None
        self._load_lock = asyncio.Lock()
        self._inference_semaphore = asyncio.Semaphore(max_concurrent_transcriptions)
        self._admission_lock = asyncio.Lock()
        self._pending_transcriptions = 0
        self._active_transcriptions = 0
        self._model_load_seconds = 0.0
        self._torch: Any | None = None

    @property
    def metadata(self) -> BackendMetadata:
        return _METADATA

    @property
    def resolved_device(self) -> str | None:
        """The device selected during model preload, if any."""

        return self._resolved_device

    async def load(self) -> None:
        """Load the model once without blocking the event loop."""

        if self._model is not None:
            return

        async with self._load_lock:
            if self._model is None:
                load_started = time.monotonic()
                try:
                    self._model = await asyncio.to_thread(self._load_sync)
                finally:
                    self._model_load_seconds = time.monotonic() - load_started

    def metrics_snapshot(self) -> dict[str, bool | float | int | None]:
        """Return low-cost Typhoon state suitable for a metrics scrape."""

        gpu_memory: int | None = None
        if self._resolved_device == "cuda" and self._torch is not None:
            try:
                gpu_memory = int(self._torch.cuda.memory_allocated())
            except Exception:
                pass

        return {
            "loaded": self._model is not None,
            "load_seconds": self._model_load_seconds,
            "active": self._active_transcriptions,
            "pending": self._pending_transcriptions,
            "gpu_memory_allocated_bytes": gpu_memory,
        }

    async def transcribe_timed(self, wav_path: Path) -> TranscriptionResult:
        """Transcribe with bounded admission and operator-useful timing data."""

        await self.load()
        await self._admit_transcription()
        queued_at = time.monotonic()
        acquired = False
        try:
            try:
                await asyncio.wait_for(
                    self._inference_semaphore.acquire(), timeout=self.max_queue_seconds
                )
                acquired = True
                self._active_transcriptions += 1
            except TimeoutError as err:
                raise TyphoonQueueTimeoutError(
                    "Timed out waiting for Typhoon inference capacity"
                ) from err

            inference_started = time.monotonic()
            text = await asyncio.to_thread(self._transcribe_sync, wav_path)
            return TranscriptionResult(
                text=text,
                queue_seconds=inference_started - queued_at,
                inference_seconds=time.monotonic() - inference_started,
            )
        finally:
            if acquired:
                self._active_transcriptions -= 1
                self._inference_semaphore.release()
            await self._release_transcription()

    def normalize_language(self, language: str | None) -> str | None:
        """Typhoon accepts unspecified Thai, ``th``, and ``th-TH`` requests."""

        if language is None or not language.strip():
            return "th"

        normalized = language.lower().replace("_", "-")
        return "th" if normalized in {"th", "th-th"} else None

    async def _admit_transcription(self) -> None:
        maximum_pending = (
            self.max_concurrent_transcriptions + self.max_queued_transcriptions
        )
        async with self._admission_lock:
            if self._pending_transcriptions >= maximum_pending:
                raise TyphoonOverloadedError(
                    "Typhoon inference queue is full; retry later"
                )
            self._pending_transcriptions += 1

    async def _release_transcription(self) -> None:
        async with self._admission_lock:
            self._pending_transcriptions -= 1

    def _dependencies(self) -> tuple[Any, Any]:
        try:
            import nemo.collections.asr as nemo_asr
            import torch
        except ImportError as err:
            raise TyphoonModelError(
                "Typhoon dependencies are unavailable. Run `uv sync` before "
                "starting the server."
            ) from err

        return torch, nemo_asr.models.ASRModel

    def _load_sync(self) -> Any:
        self._configure_cache_environment()
        torch, asr_model_class = self._dependencies()
        self._torch = torch
        device = self._resolve_device(torch)
        self._resolved_device = device

        kwargs: dict[str, Any] = {"model_name": self.model_id, "map_location": device}
        self._configure_model_cache(asr_model_class, kwargs)

        try:
            model = asr_model_class.from_pretrained(**kwargs)
        except Exception as err:
            raise TyphoonModelError(
                f"Unable to load Typhoon model '{self.model_id}' on {device}: {err}"
            ) from err

        if model is None:
            raise TyphoonModelError(
                f"Typhoon model '{self.model_id}' did not return a model instance"
            )

        return model

    def _resolve_device(self, torch: Any) -> str:
        cuda_available = bool(torch.cuda.is_available())
        if self.requested_device == "auto":
            return "cuda" if cuda_available else "cpu"
        if self.requested_device == "cuda" and not cuda_available:
            raise TyphoonModelError(
                "CUDA was requested but torch.cuda.is_available() is false"
            )
        return self.requested_device

    def _configure_model_cache(
        self, asr_model_class: Any, kwargs: dict[str, Any]
    ) -> None:
        cache_dir = self._configure_cache_environment()
        if cache_dir is None:
            return

        parameters = inspect.signature(asr_model_class.from_pretrained).parameters
        if "cache_dir" in parameters:
            kwargs["cache_dir"] = str(cache_dir)

    def _configure_cache_environment(self) -> Path | None:
        if self.model_cache_dir is None:
            return None

        cache_dir = self.model_cache_dir.expanduser().resolve()
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("NEMO_CACHE_DIR", str(cache_dir))
        os.environ.setdefault("HF_HOME", str(cache_dir / "huggingface"))
        return cache_dir

    def _transcribe_sync(self, wav_path: Path) -> str:
        if self._model is None:
            raise TyphoonModelError("Typhoon model was not loaded")

        try:
            result = self._model.transcribe(audio=[str(wav_path)])
        except Exception as err:
            raise TyphoonModelError(f"Typhoon transcription failed: {err}") from err

        return _transcript_text(result)


def _transcript_text(result: Any) -> str:
    """Normalize NeMo's string and hypothesis result shapes to plain text."""

    if result is None:
        return ""
    value = result
    if isinstance(result, (list, tuple)):
        if not result:
            return ""
        value = result[0]
    if isinstance(value, (list, tuple)):
        if not value:
            return ""
        value = value[0]
    if hasattr(value, "text"):
        value = value.text
    return "" if value is None else str(value).strip()
