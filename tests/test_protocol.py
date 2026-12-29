"""Serialized TCP Wyoming smoke test."""

from __future__ import annotations

import asyncio
import json
import wave
from functools import partial
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from wyoming.asr import Transcript
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.event import async_read_event, async_write_event
from wyoming.info import Describe, Info
from wyoming.server import AsyncServer
from wyoming.tts import SynthesizeStopped

from thstt.__main__ import _graceful_stop
from thstt.config import RequestLimits
from thstt.handler import AsrEventHandler, ConnectionLimiter
from thstt.info import make_info
from thstt.metrics import Metrics

from .conftest import FakeBackend


async def test_shutdown_deadline_includes_idle_tcp_clients():
    server = AsyncServer.from_uri("tcp://127.0.0.1:0")
    model = FakeBackend()
    await server.start(partial(AsrEventHandler, make_info(model), model))
    port = server._server.sockets[0].getsockname()[1]
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        await async_write_event(Describe().event(), writer)
        assert Info.is_type((await async_read_event(reader)).type)
        await asyncio.wait_for(_graceful_stop(server, 0.02), timeout=1)
        assert not server._handlers
        assert await asyncio.wait_for(reader.read(), timeout=1) == b""
    finally:
        writer.close()
        await writer.wait_closed()
        await server.stop()


async def test_stalled_write_releases_connection_and_aborts_transport():
    reader = asyncio.StreamReader()
    reader.feed_data(b'{"type":"describe"}\n')
    writer = Mock()
    writer.drain = asyncio.Event().wait
    limiter = ConnectionLimiter(1)
    model = FakeBackend()
    handler = AsrEventHandler(
        make_info(model),
        model,
        reader,
        writer,
        limits=RequestLimits(connection_idle_seconds=0.02),
        connection_limiter=limiter,
    )
    await asyncio.wait_for(handler.run(), timeout=1)
    writer.transport.abort.assert_called_once()
    assert await limiter.try_acquire()


@pytest.mark.parametrize("section", ["header", "data", "oversized"])
async def test_bad_frames_end_an_active_request_with_a_protocol_error(section):
    reader = asyncio.StreamReader()
    writer = Mock(drain=AsyncMock())
    metrics = Metrics()
    model = FakeBackend()
    reader.feed_data(
        b'{"type":"audio-start","data":{"rate":16000,"width":2,"channels":1}}\n'
    )
    # Malformed even on Python builds that allow unusually deep JSON.
    nesting = b'{"x":' + b"[" * 24000 + b"}"
    if section == "header":
        reader.feed_data(nesting + b"\n")
    elif section == "data":
        header = {"type": "test", "data_length": len(nesting)}
        reader.feed_data(json.dumps(header).encode() + b"\n" + nesting)
    else:
        reader.feed_data(b'{"type":"test","x":"' + b"x" * 32768 + b'"}\n')
    reader.feed_eof()
    await AsrEventHandler(
        make_info(model),
        model,
        reader,
        writer,
        limits=RequestLimits(max_event_bytes=32768),
        metrics=metrics,
    ).run()
    assert b"stt-invalid-event" in b"".join(
        c.args[0] for c in writer.write.call_args_list
    )
    assert metrics.request_failures == {"stt-invalid-event": 1}
    assert not metrics.requests_aborted


async def test_smoke_checks_installed_thai_model_with_wav_and_tts(
    tmp_path, monkeypatch
):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from wyoming_smoke import smoke_test

    received = []
    pcm = b"\x01\x00" * 240

    async def speak(reader, writer):
        try:
            for _ in range(4):
                event = await asyncio.wait_for(async_read_event(reader), 2)
                received.append(event.type)
            for event in (
                AudioStart(24000, 2, 1),
                AudioChunk(24000, 2, 1, pcm[:173]),
                AudioChunk(24000, 2, 1, pcm[173:]),
                AudioStop(),
                SynthesizeStopped(),
            ):
                await async_write_event(event.event(), writer)
        finally:
            writer.close()
            await writer.wait_closed()

    path = tmp_path / "speech.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 24000, 0, "NONE", ""))
        wav.writeframes(pcm)

    host = "127.0.0.1"
    asr = AsyncServer.from_uri(f"tcp://{host}:0")
    model = FakeBackend("เปิดไฟ")
    await asr.start(partial(AsrEventHandler, make_info(model), model))
    try:
        port = asr._server.sockets[0].getsockname()[1]
        assert await smoke_test(host, port, path, model.text, 2) == model.text
        async with await asyncio.start_server(speak, host, 0) as tts:
            assert (
                await smoke_test(
                    host,
                    port,
                    None,
                    model.text,
                    2,
                    tts_text=model.text,
                    tts_port=tts.sockets[0].getsockname()[1],
                )
                == model.text
            )
        assert received == [
            "synthesize-start",
            "synthesize-chunk",
            "synthesize",
            "synthesize-stop",
        ]
        assert model.calls[0] == model.calls[1]
        assert model.calls[1]["audio"] == b"\x01\x00" * 160
    finally:
        await asr.stop()


async def test_tcp_server_round_trip():
    server = AsyncServer.from_uri("tcp://127.0.0.1:0")
    model = FakeBackend("ทดสอบ")
    await server.start(partial(AsrEventHandler, make_info(model), model))
    try:
        tcp_server = server._server
        assert tcp_server is not None
        port = tcp_server.sockets[0].getsockname()[1]
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        try:
            await async_write_event(Describe().event(), writer)
            event = await async_read_event(reader)
            assert event is not None
            assert Info.from_event(event).asr[0].name == "fake-asr"

            await async_write_event(
                AudioStart(rate=16_000, width=2, channels=1).event(), writer
            )
            await async_write_event(
                AudioChunk(
                    rate=16_000, width=2, channels=1, audio=b"\x01\x00" * 16
                ).event(),
                writer,
            )
            await async_write_event(AudioStop().event(), writer)
            event = await async_read_event(reader)
            assert event is not None
            assert Transcript.from_event(event).text == "ทดสอบ"
        finally:
            writer.close()
            await writer.wait_closed()
    finally:
        await server.stop()


async def test_tcp_server_rejects_an_oversized_declared_payload():
    server = AsyncServer.from_uri("tcp://127.0.0.1:0")
    model = FakeBackend()
    await server.start(
        partial(
            AsrEventHandler,
            make_info(model),
            model,
            limits=RequestLimits(max_event_bytes=16),
        )
    )
    try:
        tcp_server = server._server
        assert tcp_server is not None
        port = tcp_server.sockets[0].getsockname()[1]
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        try:
            writer.write(
                json.dumps({"type": "audio-chunk", "payload_length": 17}).encode()
                + b"\n"
            )
            await writer.drain()
            event = await async_read_event(reader)
            assert event is not None
            assert event.type == "error"
            assert event.data["code"] == "stt-invalid-event"
        finally:
            writer.close()
            await writer.wait_closed()
    finally:
        await server.stop()


async def test_tcp_server_rejects_connections_over_the_limit():
    server = AsyncServer.from_uri("tcp://127.0.0.1:0")
    model = FakeBackend()
    await server.start(
        partial(
            AsrEventHandler,
            make_info(model),
            model,
            connection_limiter=ConnectionLimiter(1),
        )
    )
    try:
        tcp_server = server._server
        assert tcp_server is not None
        port = tcp_server.sockets[0].getsockname()[1]
        _first_reader, first_writer = await asyncio.open_connection("127.0.0.1", port)
        await async_write_event(Describe().event(), first_writer)
        first_event = await async_read_event(_first_reader)
        assert first_event is not None
        second_reader, second_writer = await asyncio.open_connection("127.0.0.1", port)
        try:
            event = await async_read_event(second_reader)
            assert event is not None
            assert event.type == "error"
            assert event.data["code"] == "stt-busy"
        finally:
            first_writer.close()
            second_writer.close()
            await first_writer.wait_closed()
            await second_writer.wait_closed()
    finally:
        await server.stop()
