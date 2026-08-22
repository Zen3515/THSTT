"""Wyoming event-state tests with a fake ASR backend."""

from __future__ import annotations

from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.info import Describe, Info

from thstt.config import RequestLimits
from thstt.handler import AsrEventHandler
from thstt.info import make_info

from .conftest import CapturingHandlerMixin, FakeBackend


class Handler(CapturingHandlerMixin, AsrEventHandler):
    pass


def make_handler(model=None, *, limits=None):
    model = model or FakeBackend()
    return Handler(
        make_info(model),
        model,
        None,
        None,
        limits=limits,
    )


async def test_describe_advertises_thai_typhoon_model():
    handler = make_handler()

    assert await handler.handle_event(Describe().event())
    info = Info.from_event(handler.written[-1])
    assert info.asr[0].name == "fake-asr"
    assert info.asr[0].models[0].languages == ["th"]


async def test_audio_is_normalized_and_transcribed():
    model = FakeBackend("ข้อความภาษาไทย")
    handler = make_handler(model)

    assert await handler.handle_event(Transcribe(language="th-TH").event())
    assert await handler.handle_event(
        AudioStart(rate=48_000, width=2, channels=2).event()
    )
    assert await handler.handle_event(
        AudioChunk(
            rate=48_000,
            width=2,
            channels=2,
            audio=b"\x00\x00\x00\x00" * 480,
        ).event()
    )
    assert not await handler.handle_event(AudioStop().event())

    assert Transcript.is_type(handler.written[-1].type)
    assert Transcript.from_event(handler.written[-1]).text == "ข้อความภาษาไทย"
    assert model.calls[0]["rate"] == 16_000
    assert model.calls[0]["width"] == 2
    assert model.calls[0]["channels"] == 1


async def test_audio_chunk_without_audio_start_is_accepted():
    model = FakeBackend()
    handler = make_handler(model)

    assert await handler.handle_event(
        AudioChunk(rate=16_000, width=2, channels=1, audio=b"\x00\x00" * 16).event()
    )
    assert not await handler.handle_event(AudioStop().event())
    assert len(model.calls) == 1


async def test_empty_audio_returns_an_empty_transcript():
    handler = make_handler()

    assert not await handler.handle_event(AudioStop().event())
    assert Transcript.from_event(handler.written[-1]).text == ""


async def test_non_thai_language_returns_a_protocol_error():
    handler = make_handler()

    assert not await handler.handle_event(Transcribe(language="en").event())
    error = handler.written[-1]
    assert error.type == "error"
    assert error.data["code"] == "stt-language-not-supported"


async def test_unknown_model_returns_a_protocol_error():
    handler = make_handler()

    assert not await handler.handle_event(Transcribe(name="other-model").event())
    error = handler.written[-1]
    assert error.type == "error"
    assert error.data["code"] == "stt-model-not-found"


async def test_model_failure_returns_a_protocol_error_and_cleans_up():
    model = FakeBackend()
    model.raise_error = True
    handler = make_handler(model)

    assert await handler.handle_event(
        AudioStart(rate=16_000, width=2, channels=1).event()
    )
    assert await handler.handle_event(
        AudioChunk(rate=16_000, width=2, channels=1, audio=b"\x00\x00").event()
    )
    assert not await handler.handle_event(AudioStop().event())
    assert handler.written[-1].data["code"] == "stt-stream-failed"
    assert handler._temporary_directory is None


async def test_audio_byte_limit_returns_a_protocol_error_and_cleans_up():
    handler = make_handler(limits=RequestLimits(max_audio_bytes=3))

    assert not await handler.handle_event(
        AudioChunk(rate=16_000, width=2, channels=1, audio=b"\x00" * 4).event()
    )
    assert handler.written[-1].data["code"] == "stt-audio-too-large"
    assert handler._temporary_directory is None


async def test_audio_duration_limit_returns_a_protocol_error_and_cleans_up():
    handler = make_handler(limits=RequestLimits(max_audio_seconds=0.001))

    assert not await handler.handle_event(
        AudioChunk(rate=16_000, width=2, channels=1, audio=b"\x00\x00" * 17).event()
    )
    assert handler.written[-1].data["code"] == "stt-audio-too-long"
    assert handler._temporary_directory is None
