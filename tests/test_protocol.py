"""Serialized TCP Wyoming smoke test."""

from __future__ import annotations

import asyncio
import json
from functools import partial

from wyoming.asr import Transcript
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.event import async_read_event, async_write_event
from wyoming.info import Describe, Info
from wyoming.server import AsyncServer

from thstt.config import RequestLimits
from thstt.handler import AsrEventHandler, ConnectionLimiter
from thstt.info import make_info

from .conftest import FakeBackend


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
                    rate=16_000, width=2, channels=1, audio=b"\x00\x00" * 16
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
        second_reader, second_writer = await asyncio.open_connection(
            "127.0.0.1", port
        )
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
