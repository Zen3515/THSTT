#!/usr/bin/env python3
"""Send a WAV file to a Wyoming ASR endpoint and assert its final transcript."""

from __future__ import annotations

import argparse
import asyncio
import wave
from collections.abc import Sequence
from pathlib import Path

from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.event import async_read_event, async_write_event
from wyoming.info import Describe, Info


async def smoke_test(
    host: str,
    port: int,
    wav_path: Path,
    expected_text: str | None,
    timeout_seconds: float,
) -> str:
    """Check discovery and one complete WAV transcription over a TCP socket."""

    with wave.open(str(wav_path), "rb") as wav_file:
        rate = wav_file.getframerate()
        width = wav_file.getsampwidth()
        channels = wav_file.getnchannels()
        chunks = []
        audio = wav_file.readframes(1_024)
        while audio:
            chunks.append(audio)
            audio = wav_file.readframes(1_024)

    reader, writer = await asyncio.open_connection(host, port)
    try:
        await async_write_event(Describe().event(), writer)
        info_event = await asyncio.wait_for(
            async_read_event(reader), timeout=timeout_seconds
        )
        if info_event is None:
            raise RuntimeError("Server disconnected before replying to describe")

        info = Info.from_event(info_event)
        if not info.asr or info.asr[0].name != "typhoon-asr":
            raise RuntimeError(f"Unexpected Wyoming ASR info: {info}")

        model_name = info.asr[0].models[0].name
        await async_write_event(
            Transcribe(name=model_name, language="th").event(), writer
        )
        await async_write_event(
            AudioStart(rate=rate, width=width, channels=channels).event(), writer
        )
        for audio in chunks:
            await async_write_event(
                AudioChunk(
                    rate=rate,
                    width=width,
                    channels=channels,
                    audio=audio,
                ).event(),
                writer,
            )
        await async_write_event(AudioStop().event(), writer)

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
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--wav", type=Path, required=True)
    parser.add_argument(
        "--expect",
        help="Exact expected transcript. Omit to assert only a transcript event.",
    )
    parser.add_argument("--timeout", type=float, default=300.0)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    transcript = asyncio.run(
        smoke_test(args.host, args.port, args.wav, args.expect, args.timeout)
    )
    print(f"Transcript: {transcript}")


if __name__ == "__main__":
    main()
