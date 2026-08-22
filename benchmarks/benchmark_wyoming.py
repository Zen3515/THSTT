#!/usr/bin/env python3
"""Measure warmed, sequential end-to-end Wyoming ASR performance.

The client sends the complete WAV as fast as possible over a local Wyoming TCP
connection. Reported latency therefore measures client-to-transcript latency
for batch-style input, rather than real-time microphone streaming latency.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import time
import wave
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.event import async_read_event, async_write_event
from wyoming.info import Describe, Info


@dataclass(frozen=True)
class WavInput:
    """PCM WAV metadata and chunks ready for a Wyoming request."""

    rate: int
    width: int
    channels: int
    chunks: list[bytes]
    duration_seconds: float


def load_wav(path: Path) -> WavInput:
    """Read a WAV once so each measured request has identical input."""

    with wave.open(str(path), "rb") as wav_file:
        rate = wav_file.getframerate()
        width = wav_file.getsampwidth()
        channels = wav_file.getnchannels()
        frames = wav_file.getnframes()
        chunks: list[bytes] = []
        audio = wav_file.readframes(1_024)
        while audio:
            chunks.append(audio)
            audio = wav_file.readframes(1_024)

    return WavInput(
        rate=rate,
        width=width,
        channels=channels,
        chunks=chunks,
        duration_seconds=frames / rate,
    )


async def get_model_name(host: str, port: int, timeout: float) -> str:
    """Discover the advertised Typhoon model before the timed requests."""

    reader, writer = await asyncio.open_connection(host, port)
    try:
        await async_write_event(Describe().event(), writer)
        event = await asyncio.wait_for(async_read_event(reader), timeout=timeout)
        if event is None:
            raise RuntimeError("Server disconnected before replying to describe")

        info = Info.from_event(event)
        if not info.asr or not info.asr[0].models:
            raise RuntimeError(f"Server did not advertise an ASR model: {info}")
        return info.asr[0].models[0].name
    finally:
        writer.close()
        await writer.wait_closed()


async def transcribe_once(
    host: str,
    port: int,
    model_name: str,
    wav_input: WavInput,
    timeout: float,
) -> tuple[str, float]:
    """Send one utterance and return its transcript plus end-to-end latency."""

    started_at = time.perf_counter()
    reader, writer = await asyncio.open_connection(host, port)
    try:
        await async_write_event(
            Transcribe(name=model_name, language="th").event(), writer
        )
        await async_write_event(
            AudioStart(
                rate=wav_input.rate,
                width=wav_input.width,
                channels=wav_input.channels,
            ).event(),
            writer,
        )
        for audio in wav_input.chunks:
            await async_write_event(
                AudioChunk(
                    rate=wav_input.rate,
                    width=wav_input.width,
                    channels=wav_input.channels,
                    audio=audio,
                ).event(),
                writer,
            )
        await async_write_event(AudioStop().event(), writer)

        event = await asyncio.wait_for(async_read_event(reader), timeout=timeout)
        if event is None:
            raise RuntimeError("Server disconnected before returning a transcript")
        if event.type == "error":
            raise RuntimeError(f"Server returned an error: {event.data}")
        if not Transcript.is_type(event.type):
            raise RuntimeError(f"Expected transcript event, received: {event.type}")

        return Transcript.from_event(event).text, time.perf_counter() - started_at
    finally:
        writer.close()
        await writer.wait_closed()


def percentile(values: Sequence[float], percent: float) -> float:
    """Return a linearly interpolated percentile for a non-empty sample."""

    ordered = sorted(values)
    index = (len(ordered) - 1) * percent
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


async def benchmark(args: argparse.Namespace) -> dict[str, object]:
    """Warm up and measure repeated requests against one Wyoming endpoint."""

    wav_input = load_wav(args.wav)
    model_name = await get_model_name(args.host, args.port, args.timeout)

    for _ in range(args.warmup):
        transcript, _ = await transcribe_once(
            args.host, args.port, model_name, wav_input, args.timeout
        )
        if args.expect is not None and transcript != args.expect:
            raise RuntimeError(
                f"Warm-up transcript differed: expected {args.expect!r}, "
                f"got {transcript!r}"
            )

    latencies: list[float] = []
    transcript = ""
    for _ in range(args.runs):
        transcript, latency = await transcribe_once(
            args.host, args.port, model_name, wav_input, args.timeout
        )
        if args.expect is not None and transcript != args.expect:
            raise RuntimeError(
                f"Transcript differed: expected {args.expect!r}, got {transcript!r}"
            )
        latencies.append(latency)

    mean_latency = statistics.fmean(latencies)
    return {
        "endpoint": f"{args.host}:{args.port}",
        "model": model_name,
        "runs": args.runs,
        "warmup_runs": args.warmup,
        "audio_duration_seconds": round(wav_input.duration_seconds, 6),
        "latency_seconds": {
            "min": round(min(latencies), 6),
            "mean": round(mean_latency, 6),
            "p50": round(statistics.median(latencies), 6),
            "p95": round(percentile(latencies, 0.95), 6),
            "max": round(max(latencies), 6),
        },
        "throughput": {
            "requests_per_second": round(1 / mean_latency, 6),
            "audio_seconds_per_second": round(
                wav_input.duration_seconds / mean_latency, 6
            ),
            "real_time_factor": round(mean_latency / wav_input.duration_seconds, 6),
        },
        "transcript": transcript,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--wav", required=True, type=Path)
    parser.add_argument("--runs", default=10, type=int)
    parser.add_argument("--warmup", default=1, type=int)
    parser.add_argument("--timeout", default=300.0, type=float)
    parser.add_argument("--expect", help="Fail unless every transcript matches.")
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    if args.warmup < 0:
        parser.error("--warmup cannot be negative")
    return args


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    print(json.dumps(asyncio.run(benchmark(args)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
