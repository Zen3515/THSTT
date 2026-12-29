"""Metrics rendering and endpoint tests without a real Typhoon model."""

from __future__ import annotations

import asyncio

import pytest

from thstt.metrics import Metrics, parse_metrics_uri, start_metrics_server


class FakeModel:
    def metrics_snapshot(self):
        return {
            "loaded": True,
            "load_seconds": 1.25,
            "active": 1,
            "pending": 2,
            "gpu_memory_allocated_bytes": 123,
        }


def test_render_includes_request_and_model_metrics():
    metrics = Metrics()
    metrics.connection_opened()
    metrics.request_started()
    metrics.request_completed(
        audio_seconds=1.5,
        queue_seconds=0.01,
        inference_seconds=0.02,
        total_seconds=0.03,
    )
    metrics.request_failed("stt-busy")

    output = metrics.render(FakeModel())

    assert "thstt_connections_active 1" in output
    assert "thstt_transcriptions_completed_total 1" in output
    assert 'thstt_transcription_failures_total{code="stt-busy"} 1' in output
    assert "thstt_gpu_memory_allocated_bytes 123" in output
    assert 'thstt_request_duration_seconds_bucket{le="0.05"} 1' in output


@pytest.mark.parametrize(
    ("uri", "expected"),
    [
        ("tcp://127.0.0.1:9108", ("127.0.0.1", 9108)),
        ("tcp://localhost:1234", ("localhost", 1234)),
    ],
)
def test_parse_metrics_uri(uri, expected):
    assert parse_metrics_uri(uri) == expected


@pytest.mark.parametrize("uri", ["http://127.0.0.1:9108", "tcp://host"])
def test_parse_metrics_uri_rejects_invalid_listener(uri):
    with pytest.raises(ValueError, match="metrics-uri"):
        parse_metrics_uri(uri)


async def test_metrics_endpoint_serves_prometheus_text():
    metrics = Metrics()
    server = await start_metrics_server("tcp://127.0.0.1:0", metrics, FakeModel())
    try:
        port = server.sockets[0].getsockname()[1]
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        try:
            writer.write(b"GET /met")
            await writer.drain()
            await asyncio.sleep(0.02)
            writer.write(b"rics HTTP/1.1\r\nHost: localhost\r\n\r\n")
            await writer.drain()
            response = await reader.read()
        finally:
            writer.close()
            await writer.wait_closed()
    finally:
        server.close()
        await server.wait_closed()

    assert response.startswith(b"HTTP/1.1 200 OK")
    assert b"thstt_model_loaded 1" in response
