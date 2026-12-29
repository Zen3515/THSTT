#!/usr/bin/env python3
"""Test a Wyoming recognizer with a WAV file or streamed THTTS speech."""

from __future__ import annotations

import argparse
import asyncio
import wave
from collections.abc import Sequence
from pathlib import Path

from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.client import AsyncTcpClient
from wyoming.event import async_read_event, async_write_event
from wyoming.info import Describe, Info
from wyoming.tts import (
    Synthesize,
    SynthesizeChunk,
    SynthesizeStart,
    SynthesizeStop,
    SynthesizeStopped,
)


async def _send_wav(writer: asyncio.StreamWriter, path: Path) -> None:
    with wave.open(str(path), "rb") as wav_file:
        fmt = (
            wav_file.getframerate(),
            wav_file.getsampwidth(),
            wav_file.getnchannels(),
        )
        await async_write_event(AudioStart(*fmt).event(), writer)
        while audio := wav_file.readframes(1024):
            await async_write_event(AudioChunk(*fmt, audio).event(), writer)
    await async_write_event(AudioStop().event(), writer)


async def _send_tts(
    writer: asyncio.StreamWriter, host: str, port: int, text: str
) -> None:
    """Replay Assist's text stream and forward the returned PCM unchanged."""
    async with AsyncTcpClient(host, port) as client:
        for event in (
            SynthesizeStart(),
            SynthesizeChunk(text=text),
            Synthesize(text=text),  # Assist's backwards-compatible full-text copy.
            SynthesizeStop(),
        ):
            await client.write_event(event.event())

        started = stopped = got_audio = False
        while event := await client.read_event():
            if event.type == "error":
                raise RuntimeError(f"TTS error: {event.data.get('code')}")
            if SynthesizeStopped.is_type(event.type):
                if not stopped or not got_audio:
                    raise RuntimeError("TTS returned no complete audio")
                return
            if AudioStart.is_type(event.type) and not started:
                started = True
            elif AudioChunk.is_type(event.type) and started and not stopped:
                got_audio = got_audio or bool(event.payload)
            elif AudioStop.is_type(event.type) and started and not stopped:
                stopped = True
            else:
                raise RuntimeError(f"Unexpected TTS event: {event.type}")
            await async_write_event(event, writer)
        raise RuntimeError("TTS disconnected before synthesize-stopped")


async def smoke_test(
    host: str,
    port: int,
    wav_path: Path | None,
    expected_text: str | None,
    timeout_seconds: float,
    *,
    tts_text: str | None = None,
    tts_host: str = "127.0.0.1",
    tts_port: int = 10200,
) -> str:
    """Check discovery and one complete transcription over a TCP socket."""

    reader, writer = await asyncio.wait_for(
        asyncio.open_connection(host, port), timeout=timeout_seconds
    )
    try:
        await async_write_event(Describe().event(), writer)
        info_event = await asyncio.wait_for(
            async_read_event(reader), timeout=timeout_seconds
        )
        if info_event is None:
            raise RuntimeError("Server disconnected before replying to describe")

        info = Info.from_event(info_event)
        model = next(
            (
                model
                for program in info.asr
                if program.installed
                for model in program.models
                if model.installed and {"th", "th-TH"}.intersection(model.languages)
            ),
            None,
        )
        if model is None:
            raise RuntimeError("No installed Thai Wyoming ASR model")
        language = "th-TH" if "th-TH" in model.languages else "th"
        await async_write_event(
            Transcribe(name=model.name, language=language).event(), writer
        )
        if tts_text is not None:
            send = _send_tts(writer, tts_host, tts_port, tts_text)
        elif wav_path is not None:
            send = _send_wav(writer, wav_path)
        else:
            raise ValueError("A WAV file or TTS text is required")
        await asyncio.wait_for(send, timeout=timeout_seconds)

        event = await asyncio.wait_for(
            async_read_event(reader), timeout=timeout_seconds
        )
        if event is None:
            raise RuntimeError("Server disconnected before returning a transcript")
        if event.type == "error":
            raise RuntimeError(f"Server returned an error: {event.data}")
        if not Transcript.is_type(event.type):
            raise RuntimeError(f"Expected transcript event, received: {event.type}")

        transcript = Transcript.from_event(event).text
        if tts_text is not None and not transcript.strip():
            raise RuntimeError("ASR returned no text for synthesized speech")
        if expected_text is not None and transcript != expected_text:
            raise RuntimeError(
                "Unexpected transcript:\n"
                f"expected: {expected_text!r}\n"
                f"actual:   {transcript!r}"
            )
        return transcript
    finally:
        writer.close()
        await writer.wait_closed()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=10300)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--wav", type=Path)
    source.add_argument("--tts-text", help="Synthesize this phrase with THTTS.")
    parser.add_argument("--tts-host", default="127.0.0.1")
    parser.add_argument("--tts-port", type=int, default=10200)
    parser.add_argument(
        "--expect",
        help="Exact expected transcript. Omit to assert only a transcript event.",
    )
    parser.add_argument("--timeout", type=float, default=300.0)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    transcript = asyncio.run(
        smoke_test(
            args.host,
            args.port,
            args.wav,
            args.expect,
            args.timeout,
            tts_text=args.tts_text,
            tts_host=args.tts_host,
            tts_port=args.tts_port,
        )
    )
    print(f"Transcript: {transcript}")


if __name__ == "__main__":
    main()
