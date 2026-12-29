"""Small, dependency-free Prometheus metrics endpoint for operators.

The Wyoming wire protocol remains ASR-only. Metrics are deliberately exposed
on an optional separate HTTP listener so standard Wyoming clients never need
to know about THSTT-specific events.
"""

from __future__ import annotations

import asyncio
import json
from collections import Counter
from collections.abc import Iterable
from contextlib import suppress
from typing import Any
from urllib.parse import urlparse

_LATENCY_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)


class _Histogram:
    """Prometheus-compatible cumulative histogram accounting."""

    def __init__(self, buckets: Iterable[float] = _LATENCY_BUCKETS) -> None:
        self.buckets = tuple(buckets)
        self.bucket_counts = [0] * len(self.buckets)
        self.count = 0
        self.total = 0.0

    def observe(self, value: float) -> None:
        value = max(0.0, value)
        self.count += 1
        self.total += value
        for index, upper_bound in enumerate(self.buckets):
            if value <= upper_bound:
                self.bucket_counts[index] += 1


class Metrics:
    """In-process service counters, gauges, and request timing summaries."""

    def __init__(self) -> None:
        self.connections_active = 0
        self.connections_rejected = 0
        self.requests_started = 0
        self.requests_completed = 0
        self.requests_aborted = 0
        self.request_failures: Counter[str] = Counter()
        self.audio_seconds = 0.0
        self.request_latency = _Histogram()
        self.queue_latency = _Histogram()
        self.inference_latency = _Histogram()

    def connection_opened(self) -> None:
        self.connections_active += 1

    def connection_closed(self) -> None:
        self.connections_active = max(0, self.connections_active - 1)

    def connection_rejected(self) -> None:
        self.connections_rejected += 1

    def request_started(self) -> None:
        self.requests_started += 1

    def request_completed(
        self,
        *,
        audio_seconds: float,
        queue_seconds: float,
        inference_seconds: float,
        total_seconds: float,
    ) -> None:
        self.requests_completed += 1
        self.audio_seconds += max(0.0, audio_seconds)
        self.queue_latency.observe(queue_seconds)
        self.inference_latency.observe(inference_seconds)
        self.request_latency.observe(total_seconds)

    def request_failed(self, code: str) -> None:
        self.request_failures[code] += 1

    def request_aborted(self) -> None:
        self.requests_aborted += 1

    def render(self, model: Any) -> str:
        """Render the current state using Prometheus' text exposition format."""

        model_metrics = model.metrics_snapshot()
        lines = [
            "# HELP thstt_connections_active Current admitted Wyoming connections.",
            "# TYPE thstt_connections_active gauge",
            f"thstt_connections_active {self.connections_active}",
            "# HELP thstt_connections_rejected_total "
            "Connections rejected by the configured limit.",
            "# TYPE thstt_connections_rejected_total counter",
            f"thstt_connections_rejected_total {self.connections_rejected}",
            "# HELP thstt_transcriptions_started_total "
            "Utterances that began receiving audio.",
            "# TYPE thstt_transcriptions_started_total counter",
            f"thstt_transcriptions_started_total {self.requests_started}",
            "# HELP thstt_transcriptions_completed_total Final transcripts emitted.",
            "# TYPE thstt_transcriptions_completed_total counter",
            f"thstt_transcriptions_completed_total {self.requests_completed}",
            "# HELP thstt_transcriptions_aborted_total "
            "Requests disconnected before a terminal result.",
            "# TYPE thstt_transcriptions_aborted_total counter",
            f"thstt_transcriptions_aborted_total {self.requests_aborted}",
            "# HELP thstt_audio_seconds_total "
            "Normalized audio accepted for transcription.",
            "# TYPE thstt_audio_seconds_total counter",
            f"thstt_audio_seconds_total {self.audio_seconds:.6f}",
            "# HELP thstt_model_loaded "
            "Whether the selected ASR backend loaded (1=yes).",
            "# TYPE thstt_model_loaded gauge",
            f"thstt_model_loaded {int(model_metrics['loaded'])}",
            "# HELP thstt_model_load_seconds "
            "Time used by the latest model load attempt.",
            "# TYPE thstt_model_load_seconds gauge",
            f"thstt_model_load_seconds {model_metrics['load_seconds']:.6f}",
            "# HELP thstt_inference_active Inferences currently executing.",
            "# TYPE thstt_inference_active gauge",
            f"thstt_inference_active {model_metrics['active']}",
            "# HELP thstt_inference_pending Active plus queued transcription requests.",
            "# TYPE thstt_inference_pending gauge",
            f"thstt_inference_pending {model_metrics['pending']}",
            "# HELP thstt_process_resident_memory_bytes "
            "Process resident memory on Linux.",
            "# TYPE thstt_process_resident_memory_bytes gauge",
            f"thstt_process_resident_memory_bytes {_resident_memory_bytes()}",
        ]

        gpu_memory = model_metrics.get("gpu_memory_allocated_bytes")
        if gpu_memory is not None:
            lines.extend(
                [
                    "# HELP thstt_gpu_memory_allocated_bytes "
                    "PyTorch CUDA memory allocated by this process.",
                    "# TYPE thstt_gpu_memory_allocated_bytes gauge",
                    f"thstt_gpu_memory_allocated_bytes {gpu_memory}",
                ]
            )

        if self.request_failures:
            lines.extend(
                [
                    "# HELP thstt_transcription_failures_total "
                    "Terminal transcription failures by Wyoming error code.",
                    "# TYPE thstt_transcription_failures_total counter",
                ]
            )
        for code, count in sorted(self.request_failures.items()):
            lines.append(
                f"thstt_transcription_failures_total{{code={json.dumps(code)}}} {count}"
            )

        _render_histogram(lines, "thstt_request_duration_seconds", self.request_latency)
        _render_histogram(lines, "thstt_queue_duration_seconds", self.queue_latency)
        _render_histogram(
            lines, "thstt_inference_duration_seconds", self.inference_latency
        )
        return "\n".join(lines) + "\n"


def _render_histogram(lines: list[str], name: str, histogram: _Histogram) -> None:
    lines.extend(
        [
            f"# HELP {name} Request timing measured by the server.",
            f"# TYPE {name} histogram",
        ]
    )
    for upper_bound, count in zip(histogram.buckets, histogram.bucket_counts):
        lines.append(f'{name}_bucket{{le="{upper_bound:g}"}} {count}')
    lines.extend(
        [
            f'{name}_bucket{{le="+Inf"}} {histogram.count}',
            f"{name}_sum {histogram.total:.6f}",
            f"{name}_count {histogram.count}",
        ]
    )


def _resident_memory_bytes() -> int:
    """Read current Linux RSS without adding another runtime dependency."""

    try:
        with open("/proc/self/status", encoding="utf-8") as status:
            for line in status:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return 0


def parse_metrics_uri(uri: str) -> tuple[str, int]:
    """Validate a TCP listener URI for the optional metrics endpoint."""

    parsed = urlparse(uri)
    if parsed.scheme != "tcp" or parsed.hostname is None or parsed.port is None:
        raise ValueError("--metrics-uri must be a tcp://HOST:PORT URI")
    return parsed.hostname, parsed.port


async def start_metrics_server(
    uri: str, metrics: Metrics, model: Any
) -> asyncio.Server:
    """Start a deliberately minimal HTTP server for a local metrics scraper."""

    host, port = parse_metrics_uri(uri)

    async def handle(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            # A single TCP read may only contain a prefix of the request.
            request = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=5)
            if request.startswith(b"GET /metrics "):
                body = metrics.render(model).encode()
                writer.write(
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Type: text/plain; version=0.0.4; charset=utf-8\r\n"
                    + f"Content-Length: {len(body)}\r\n".encode()
                    + b"Connection: close\r\n\r\n"
                    + body
                )
            else:
                writer.write(
                    b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n"
                    b"Connection: close\r\n\r\n"
                )
            await asyncio.wait_for(writer.drain(), timeout=5)
        except (
            ConnectionError,
            asyncio.TimeoutError,
            asyncio.IncompleteReadError,
            asyncio.LimitOverrunError,
        ):
            pass
        finally:
            writer.close()
            with suppress(ConnectionError):
                await writer.wait_closed()

    return await asyncio.start_server(handle, host=host, port=port, limit=4096)
