"""Wyoming event-state tests with a fake ASR backend."""

from __future__ import annotations

import struct

import pytest
from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.event import Event
from wyoming.info import Describe, Info

from thstt.backends.base import TranscriptionResult
from thstt.config import RequestLimits
from thstt.handler import AsrEventHandler
from thstt.info import make_info
from thstt.metrics import Metrics

from .conftest import CapturingHandlerMixin, FakeBackend


class Handler(CapturingHandlerMixin, AsrEventHandler):
    pass


def make_handler(model=None, *, limits=None, metrics=None):
    model = model or FakeBackend()
    return Handler(
        make_info(model),
        model,
        None,
        None,
        limits=limits,
        metrics=metrics,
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
            audio=struct.pack("<hh", 22000, 22000) * 480,
        ).event()
    )
    assert not await handler.handle_event(AudioStop().event())

    assert Transcript.is_type(handler.written[-1].type)
    assert Transcript.from_event(handler.written[-1]).text == "ข้อความภาษาไทย"
    assert Transcript.from_event(handler.written[-1]).language == "th"
    assert model.calls[0]["rate"] == 16_000
    assert model.calls[0]["width"] == 2
    assert model.calls[0]["channels"] == 1
    assert model.calls[0]["audio"] == struct.pack("<h", 22000) * 160


async def test_audio_chunk_without_audio_start_is_accepted():
    model = FakeBackend()
    handler = make_handler(model)

    assert await handler.handle_event(
        AudioChunk(rate=16_000, width=2, channels=1, audio=b"\x01\x00" * 16).event()
    )
    assert not await handler.handle_event(AudioStop().event())
    assert len(model.calls) == 1


async def test_empty_audio_returns_an_empty_transcript():
    handler = make_handler()

    assert not await handler.handle_event(AudioStop().event())
    assert Transcript.from_event(handler.written[-1]).text == ""


async def test_silence_bypasses_decoder_and_quiet_speech_keeps_its_pauses(caplog):
    caplog.set_level("DEBUG", logger="thstt.handler")
    model = FakeBackend("private command")
    metrics = Metrics()
    handler = make_handler(model, metrics=metrics)
    silence = bytes(32000)
    for audio in (silence, silence + b"\x01\x00" + silence):
        assert await handler.handle_event(AudioChunk(16000, 2, 1, audio).event())
        assert not await handler.handle_event(AudioStop().event())
    assert [event.data["text"] for event in handler.written] == ["", "private command"]
    assert [call["audio"] for call in model.calls] == [silence + b"\x01\x00" + silence]
    assert metrics.requests_started == metrics.requests_completed == 2
    assert "stop_to_transcript=" in caplog.text
    assert "private command" not in caplog.text


@pytest.mark.parametrize("width", [1, 2, 3, 4])
@pytest.mark.parametrize("channels", [1, 2])
async def test_unaligned_packets_match_a_single_pcm_buffer(width, channels):
    pcm = bytes(range(1, 241)) * channels * width

    async def normalized(packet_size):
        model = FakeBackend()
        handler = make_handler(model)
        for start in range(0, len(pcm), packet_size):
            chunk = AudioChunk(24000, width, channels, pcm[start : start + packet_size])
            assert await handler.handle_event(chunk.event())
        assert not await handler.handle_event(AudioStop().event())
        return model.calls[0]["audio"]

    expected = await normalized(len(pcm))
    assert len(expected) == 160 * 2
    assert await normalized(17) == expected


async def test_pcm_backend_receives_complete_audio_without_wav(monkeypatch):
    class DirectBackend(FakeBackend):
        async def transcribe_pcm_timed(self, pcm):
            self.received = pcm
            return TranscriptionResult(self.text, 0.0, 0.0)

    monkeypatch.setattr("thstt.handler.tempfile.TemporaryDirectory", None)
    model = DirectBackend()
    handler = make_handler(model)
    for packet in (b"\x01", b"\x02\x03", b"\x04"):
        assert await handler.handle_event(AudioChunk(16000, 2, 1, packet).event())
    assert not await handler.handle_event(AudioStop().event())
    assert model.received == b"\x01\x02\x03\x04"
    assert not model.calls
    assert not handler._pcm


async def test_incomplete_frame_at_stop_is_reported_instead_of_lost():
    model = FakeBackend()
    handler = make_handler(model)
    assert await handler.handle_event(AudioChunk(16000, 2, 1, b"abc").event())
    assert not await handler.handle_event(AudioStop().event())
    assert handler.written[-1].data["code"] == "stt-invalid-audio"
    assert not model.calls
    assert not handler._pcm and not handler._partial_frame


async def test_audio_format_cannot_change_mid_request():
    handler = make_handler()
    assert await handler.handle_event(AudioStart(24000, 2, 1).event())
    assert not await handler.handle_event(AudioChunk(16000, 2, 1, b"ab").event())
    assert handler.written[-1].data["code"] == "stt-invalid-audio"
    assert not await handler.handle_event(AudioStart(True, 2, 1).event())
    assert handler.written[-1].data["code"] == "stt-invalid-audio"


async def test_invalid_language_type_returns_protocol_error():
    handler = make_handler()
    event = Event(type="transcribe", data={"language": 24})
    assert not await handler.handle_event(event)
    assert handler.written[-1].data["code"] == "stt-invalid-event"


async def test_duration_limit_precedes_resampling(monkeypatch):
    handler = make_handler(limits=RequestLimits(max_audio_seconds=1))
    monkeypatch.setattr(handler._converter, "convert", None)
    assert not await handler.handle_event(AudioChunk(1, 2, 1, bytes(6)).event())
    assert handler.written[-1].data["code"] == "stt-audio-too-long"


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
        AudioChunk(rate=16_000, width=2, channels=1, audio=b"\x01\x00").event()
    )
    assert not await handler.handle_event(AudioStop().event())
    assert handler.written[-1].data["code"] == "stt-stream-failed"
    assert not handler._pcm


async def test_audio_byte_limit_returns_a_protocol_error_and_cleans_up():
    handler = make_handler(limits=RequestLimits(max_audio_bytes=3))

    assert not await handler.handle_event(
        AudioChunk(rate=16_000, width=2, channels=1, audio=b"\x00" * 4).event()
    )
    assert handler.written[-1].data["code"] == "stt-audio-too-large"
    assert not handler._pcm


async def test_audio_duration_limit_returns_a_protocol_error_and_cleans_up():
    handler = make_handler(limits=RequestLimits(max_audio_seconds=0.001))

    assert not await handler.handle_event(
        AudioChunk(rate=16_000, width=2, channels=1, audio=b"\x00\x00" * 17).event()
    )
    assert handler.written[-1].data["code"] == "stt-audio-too-long"
    assert not handler._pcm
