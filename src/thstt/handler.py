"""Wyoming event handler for one pluggable ASR backend request."""

from __future__ import annotations

import asyncio
import logging
import tempfile
import time
import uuid
import wave
from pathlib import Path
from typing import Any

from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioChunkConverter, AudioStart, AudioStop
from wyoming.event import Event
from wyoming.info import Describe, Info
from wyoming.server import AsyncEventHandler

from .backends.base import (
    AsrBackend,
    BackendError,
    BackendOverloadedError,
    BackendQueueTimeoutError,
    TranscriptionResult,
)
from .config import RequestLimits
from .metrics import Metrics
from .protocol import WyomingProtocolError, read_event_limited

_LOGGER = logging.getLogger(__name__)
_TARGET_RATE = 16_000
_TARGET_WIDTH = 2
_TARGET_CHANNELS = 1


class ConnectionLimiter:
    """Bounds open client connections without blocking the accept loop."""

    def __init__(self, maximum: int) -> None:
        if maximum < 1:
            raise ValueError("maximum connections must be at least 1")
        self.maximum = maximum
        self._active = 0
        self._lock = asyncio.Lock()

    async def try_acquire(self) -> bool:
        async with self._lock:
            if self._active >= self.maximum:
                return False
            self._active += 1
            return True

    async def release(self) -> None:
        async with self._lock:
            self._active -= 1


class AsrEventHandler(AsyncEventHandler):
    """Buffers a Wyoming audio request and returns one final transcript."""

    def __init__(
        self,
        wyoming_info: Info,
        backend: AsrBackend,
        *args: Any,
        limits: RequestLimits | None = None,
        connection_limiter: ConnectionLimiter | None = None,
        metrics: Metrics | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._info_event = wyoming_info.event()
        self._backend = backend
        self._limits = limits or RequestLimits()
        self._connection_limiter = connection_limiter
        self._metrics = metrics
        self._converter = AudioChunkConverter(
            rate=_TARGET_RATE, width=_TARGET_WIDTH, channels=_TARGET_CHANNELS
        )
        self._temporary_directory: tempfile.TemporaryDirectory[str] | None = None
        self._wav_path: Path | None = None
        self._wav_file: wave.Wave_write | None = None
        self._got_audio = False
        self._audio_samples = 0
        self._raw_audio_bytes = 0
        self._request_id: str | None = None
        self._request_started_at: float | None = None

    async def run(self) -> None:
        """Run a standard Wyoming event loop with bounded frame/idle handling."""

        admitted = False
        if self._connection_limiter is not None:
            admitted = await self._connection_limiter.try_acquire()
            if not admitted:
                if self._metrics is not None:
                    self._metrics.connection_rejected()
                _LOGGER.warning(
                    "Rejected Wyoming connection: configured connection limit reached",
                    extra={"structured": {"event": "connection_rejected"}},
                )
                await self._write_terminal_error(
                    "Server connection limit reached; retry later", "stt-busy"
                )
                self.writer.close()
                return

        if self._metrics is not None:
            self._metrics.connection_opened()

        self._is_running = True
        try:
            while self._is_running:
                try:
                    event = await asyncio.wait_for(
                        read_event_limited(
                            self.reader, max_event_bytes=self._limits.max_event_bytes
                        ),
                        timeout=self._limits.connection_idle_seconds,
                    )
                except TimeoutError:
                    await self._write_terminal_error(
                        "Timed out waiting for the next Wyoming event", "stt-timeout"
                    )
                    break
                except WyomingProtocolError as err:
                    _LOGGER.warning("Rejected Wyoming protocol frame: %s", err)
                    await self._write_terminal_error(
                        "Malformed or oversized Wyoming event", "stt-invalid-event"
                    )
                    break

                if event is None:
                    break

                try:
                    if not await self.handle_event(event):
                        break
                except (KeyError, TypeError, ValueError):
                    _LOGGER.warning("Rejected malformed Wyoming event", exc_info=True)
                    await self._fail("Malformed Wyoming event", "stt-invalid-event")
                    break
        finally:
            await self.disconnect()
            self.writer.close()
            if admitted:
                assert self._connection_limiter is not None
                await self._connection_limiter.release()
            if self._metrics is not None:
                self._metrics.connection_closed()

    async def handle_event(self, event: Event) -> bool:
        if Describe.is_type(event.type):
            await self.write_event(self._info_event)
            return True

        if Transcribe.is_type(event.type):
            return await self._handle_transcribe(Transcribe.from_event(event))

        if AudioStart.is_type(event.type):
            if self._wav_file is not None or self._temporary_directory is not None:
                return await self._fail(
                    "Received audio-start while an utterance is already active",
                    "stt-invalid-event-order",
                )
            audio_start = AudioStart.from_event(event)
            self._validate_audio_format(
                audio_start.rate, audio_start.width, audio_start.channels
            )
            self._begin_utterance()
            return True

        if AudioChunk.is_type(event.type):
            return await self._handle_audio_chunk(AudioChunk.from_event(event))

        if AudioStop.is_type(event.type):
            return await self._handle_audio_stop()

        _LOGGER.debug("Ignoring unsupported Wyoming event: %s", event.type)
        return True

    async def disconnect(self) -> None:
        if self._request_id is not None and self._metrics is not None:
            self._metrics.request_aborted()
        self._reset()

    async def _handle_transcribe(self, transcribe: Transcribe) -> bool:
        if self._temporary_directory is not None:
            return await self._fail(
                "Received transcribe after audio started", "stt-invalid-event-order"
            )

        if transcribe.name and transcribe.name != self._backend.model_id:
            return await self._fail(
                f"Unknown ASR model: {transcribe.name}", "stt-model-not-found"
            )

        if self._backend.normalize_language(transcribe.language) is None:
            return await self._fail(
                "The selected ASR backend does not support that language",
                "stt-language-not-supported",
            )

        return True

    async def _handle_audio_chunk(self, chunk: AudioChunk) -> bool:
        if self._temporary_directory is None:
            # Some Wyoming clients omit audio-start. Accept their PCM chunks as
            # the faster-whisper server does, while still producing a valid WAV.
            self._begin_utterance()

        try:
            self._validate_audio_format(chunk.rate, chunk.width, chunk.channels)
            if self._raw_audio_bytes + len(chunk.audio) > self._limits.max_audio_bytes:
                return await self._fail(
                    "Incoming audio exceeds the configured byte limit",
                    "stt-audio-too-large",
                )

            converted = self._converter.convert(chunk)
            converted_samples = len(converted.audio) // _TARGET_WIDTH
            max_samples = int(self._limits.max_audio_seconds * _TARGET_RATE)
            if self._audio_samples + converted_samples > max_samples:
                return await self._fail(
                    "Incoming audio exceeds the configured duration limit",
                    "stt-audio-too-long",
                )

            assert self._wav_file is not None
            self._wav_file.writeframes(converted.audio)
        except (ValueError, wave.Error, OSError):
            _LOGGER.exception("Unable to convert incoming Wyoming audio")
            return await self._fail(
                "Incoming audio was invalid", "stt-invalid-audio"
            )

        self._raw_audio_bytes += len(chunk.audio)
        self._got_audio = self._got_audio or bool(converted.audio)
        self._audio_samples += converted_samples
        return True

    async def _handle_audio_stop(self) -> bool:
        started_at = time.monotonic()
        try:
            if not self._got_audio:
                await self.write_event(Transcript(text="").event())
                return False

            self._close_wav()
            assert self._wav_path is not None
            transcription = await self._transcribe(self._wav_path)
            await self.write_event(Transcript(text=transcription.text).event())
            audio_seconds = self._audio_samples / _TARGET_RATE
            request_started_at = self._request_started_at or started_at
            total_seconds = time.monotonic() - request_started_at
            _LOGGER.info(
                "Completed ASR transcription in %.3fs "
                "(audio=%.3fs, queue=%.3fs, inference=%.3fs, chars=%d)",
                total_seconds,
                audio_seconds,
                transcription.queue_seconds,
                transcription.inference_seconds,
                len(transcription.text),
                extra={
                    "structured": {
                        "event": "transcription_completed",
                        "request_id": self._request_id,
                        "backend": self._backend.metadata.backend_id,
                        "device": self._backend.resolved_device,
                        "audio_seconds": round(audio_seconds, 6),
                        "queue_seconds": round(transcription.queue_seconds, 6),
                        "inference_seconds": round(
                            transcription.inference_seconds, 6
                        ),
                        "total_seconds": round(total_seconds, 6),
                        "transcript_characters": len(transcription.text),
                    }
                },
            )
            if self._metrics is not None:
                self._metrics.request_completed(
                    audio_seconds=audio_seconds,
                    queue_seconds=transcription.queue_seconds,
                    inference_seconds=transcription.inference_seconds,
                    total_seconds=total_seconds,
                )
            _LOGGER.debug("ASR transcript: %s", transcription.text)
            return False
        except BackendOverloadedError:
            return await self._fail(
                "ASR inference queue is full; retry later", "stt-busy", reset=False
            )
        except BackendQueueTimeoutError:
            return await self._fail(
                "Timed out waiting for ASR inference capacity",
                "stt-timeout",
                reset=False,
            )
        except BackendError:
            _LOGGER.exception("ASR backend failed while transcribing audio")
            return await self._fail(
                "ASR transcription failed", "stt-stream-failed", reset=False
            )
        except (OSError, wave.Error):
            _LOGGER.exception("Unable to finalize incoming Wyoming audio")
            return await self._fail(
                "Incoming audio could not be finalized",
                "stt-invalid-audio",
                reset=False,
            )
        finally:
            self._reset()

    def _begin_utterance(self) -> None:
        self._temporary_directory = tempfile.TemporaryDirectory(prefix="thstt-")
        self._wav_path = Path(self._temporary_directory.name) / "speech.wav"
        self._wav_file = wave.open(str(self._wav_path), "wb")
        self._wav_file.setframerate(_TARGET_RATE)
        self._wav_file.setsampwidth(_TARGET_WIDTH)
        self._wav_file.setnchannels(_TARGET_CHANNELS)
        self._got_audio = False
        self._audio_samples = 0
        self._raw_audio_bytes = 0
        self._request_id = uuid.uuid4().hex
        self._request_started_at = time.monotonic()
        if self._metrics is not None:
            self._metrics.request_started()

    async def _transcribe(self, wav_path: Path) -> TranscriptionResult:
        """Delegate inference through the stable backend contract."""

        return await self._backend.transcribe_timed(wav_path)

    @staticmethod
    def _validate_audio_format(rate: int, width: int, channels: int) -> None:
        """Reject invalid/unbounded PCM format declarations before conversion."""

        if not isinstance(rate, int) or not 1 <= rate <= 384_000:
            raise ValueError("Audio sample rate must be between 1 and 384000 Hz")
        if not isinstance(width, int) or width not in {1, 2, 3, 4}:
            raise ValueError("Audio sample width must be 1, 2, 3, or 4 bytes")
        if not isinstance(channels, int) or channels not in {1, 2}:
            raise ValueError("Audio channels must be mono or stereo")

    def _close_wav(self) -> None:
        if self._wav_file is not None:
            self._wav_file.close()
            self._wav_file = None

    async def _fail(self, text: str, code: str, *, reset: bool = True) -> bool:
        _LOGGER.warning(
            "ASR request failed: %s",
            code,
            extra={
                "structured": {
                    "event": "transcription_failed",
                    "request_id": self._request_id,
                    "error_code": code,
                    "audio_seconds": round(self._audio_samples / _TARGET_RATE, 6),
                }
            },
        )
        if self._metrics is not None:
            self._metrics.request_failed(code)
        await self._write_terminal_error(text, code)
        if reset:
            self._reset()
        return False

    async def _write_terminal_error(self, text: str, code: str) -> None:
        """Send a standard Wyoming error unless the peer already disconnected."""

        try:
            await self.write_event(
                Event(type="error", data={"text": text, "code": code})
            )
        except (BrokenPipeError, ConnectionError):
            pass

    def _reset(self) -> None:
        self._close_wav()
        if self._temporary_directory is not None:
            self._temporary_directory.cleanup()
            self._temporary_directory = None
        self._wav_path = None
        self._converter = AudioChunkConverter(
            rate=_TARGET_RATE, width=_TARGET_WIDTH, channels=_TARGET_CHANNELS
        )
        self._got_audio = False
        self._audio_samples = 0
        self._raw_audio_bytes = 0
        self._request_id = None
        self._request_started_at = None
