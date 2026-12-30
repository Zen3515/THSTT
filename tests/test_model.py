"""Tests for the Typhoon/NeMo backend without downloading a model."""

from __future__ import annotations

import asyncio
import os
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from thstt.backends.typhoon import (
    TyphoonBackend,
    TyphoonModelError,
    TyphoonOverloadedError,
    TyphoonQueueTimeoutError,
    _transcript_text,
)


class FakeTorch:
    def __init__(self, cuda_available: bool) -> None:
        self.cuda = SimpleNamespace(is_available=lambda: cuda_available)


class FakeModel:
    def __init__(self, result=None) -> None:
        self.result = [" สวัสดี "] if result is None else result
        self.calls: list[list[str]] = []

    def transcribe(self, *, audio):
        self.calls.append(audio)
        return self.result


class FakeAsrModel:
    calls = []
    model = FakeModel()

    @classmethod
    def from_pretrained(cls, model_name, map_location, cache_dir=None):
        cls.calls.append(
            {
                "model_name": model_name,
                "map_location": map_location,
                "cache_dir": cache_dir,
            }
        )
        return cls.model


def backend_with_dependencies(tmp_path: Path, *, device: str = "auto"):
    adapter = TyphoonBackend(device=device, model_cache_dir=tmp_path)
    adapter._dependencies = lambda: (FakeTorch(False), FakeAsrModel)
    return adapter


async def test_loads_once_on_auto_cpu(tmp_path):
    FakeAsrModel.calls = []
    adapter = backend_with_dependencies(tmp_path)

    await adapter.load()
    await adapter.load()

    assert adapter.resolved_device == "cpu"
    assert FakeAsrModel.calls == [
        {
            "model_name": "scb10x/typhoon-asr-realtime",
            "map_location": "cpu",
            "cache_dir": str(tmp_path.resolve()),
        }
    ]


async def test_transcribe_normalizes_text(tmp_path):
    adapter = backend_with_dependencies(tmp_path)
    wav_path = tmp_path / "audio.wav"
    wav_path.write_bytes(b"placeholder")

    assert (await adapter.transcribe_timed(wav_path)).text == "สวัสดี"
    assert FakeAsrModel.model.calls[-1] == [str(wav_path)]


@pytest.mark.parametrize("samples", [0, 1, 256])
async def test_too_short_for_typhoon_returns_empty_without_loading(samples):
    backend = TyphoonBackend()
    result = await backend.transcribe_pcm_timed(bytearray(b"\x01\x00" * samples))
    assert result.text == ""
    assert not backend.metrics_snapshot()["loaded"]


async def test_pcm_decode_preserves_signed_samples_without_persisting_audio():
    import struct

    torch = pytest.importorskip("torch")
    captured = []

    class Decoder:
        def transcribe(self, *, audio, verbose):
            assert verbose is False
            captured.append(audio[0])
            return [" ทดสอบ "]

    backend = TyphoonBackend()
    backend._model = Decoder()
    backend._torch = torch
    values = [-32768, -1, 0, 1, 32767] + [0] * 252
    audio = bytearray(struct.pack("<257h", *values))
    result = await backend.transcribe_pcm_timed(audio)
    assert result.text == "ทดสอบ"
    assert captured[0].dtype == torch.float32
    assert captured[0].tolist() == [sample / 32768 for sample in values]
    assert backend.metrics_snapshot()["active"] == 0


async def test_cuda_requires_an_available_device(tmp_path):
    adapter = TyphoonBackend(device="cuda")
    adapter._dependencies = lambda: (FakeTorch(False), FakeAsrModel)

    with pytest.raises(TyphoonModelError, match="CUDA was requested"):
        await adapter.load()


@pytest.mark.parametrize("file_fails", [False, True])
async def test_direct_pcm_restores_eval_after_file_transcription(tmp_path, file_fails):
    torch = pytest.importorskip("torch")
    features = SimpleNamespace(dither=1e-5, pad_to=16)
    decoded = []

    def decode(encoded, lengths, *, return_hypotheses):
        assert return_hypotheses is False
        decoded.append((encoded.shape, lengths.tolist()))
        return [" สวัสดี "]

    class Model:
        device = "cpu"
        training = True
        preprocessor = SimpleNamespace(featurizer=features)
        decoding = SimpleNamespace(rnnt_decoder_predictions_tensor=decode)

        def eval(self):
            self.training = False

        def forward(self, *, input_signal, input_signal_length):
            assert torch.is_inference_mode_enabled()
            assert not self.training and features.dither == features.pad_to == 0
            assert input_signal[0, 0].item() == -1
            assert input_signal_length.dtype == torch.long
            return input_signal, input_signal_length

        def transcribe(self, *, audio):
            self.training = True
            features.dither, features.pad_to = 1e-5, 16
            if file_fails:
                raise ValueError("failed")
            return ["file"]

    class AsrModel(FakeAsrModel):
        model = Model()

    backend = TyphoonBackend(device="cpu")
    backend._dependencies = lambda: (torch, AsrModel)
    pcm = bytearray(b"\x00\x80" * 801)
    assert (await backend.transcribe_pcm_timed(pcm)).text == "สวัสดี"
    path = tmp_path / "test.wav"
    if file_fails:
        with pytest.raises(TyphoonModelError):
            await backend.transcribe_timed(path)
    else:
        assert (await backend.transcribe_timed(path)).text == "file"
    assert (await backend.transcribe_pcm_timed(pcm)).text == "สวัสดี"
    assert decoded == [((1, 801), [801])] * 2


@pytest.mark.parametrize(
    "options", [{"model_id": "custom"}, {"max_concurrent_transcriptions": 2}]
)
async def test_keep_generic_decoder_for_custom_and_concurrent_models(options):
    class AsrModel(FakeAsrModel):
        model = SimpleNamespace(
            preprocessor=SimpleNamespace(featurizer=SimpleNamespace()),
            decoding=SimpleNamespace(rnnt_decoder_predictions_tensor=lambda: None),
        )

    backend = TyphoonBackend(device="cpu", **options)
    backend._dependencies = lambda: (FakeTorch(False), AsrModel)
    await backend.load()
    assert not backend._direct_pcm


async def test_cuda_model_warms_up_once_before_becoming_ready(tmp_path):
    warmups = []

    class Model:
        def transcribe(self, *, audio, verbose):
            warmups.append((audio, verbose))
            return [""]

    class AsrModel(FakeAsrModel):
        model = Model()

    torch = FakeTorch(True)
    torch.zeros = lambda count: ("silence", count)
    backend = TyphoonBackend(model_cache_dir=tmp_path, device="cuda")
    backend._dependencies = lambda: (torch, AsrModel)
    await backend.load()
    await backend.load()
    assert warmups == [([("silence", 16000)], False)]
    assert backend.metrics_snapshot()["pending"] == 0


async def test_rejects_transcriptions_when_no_queue_capacity_remains(tmp_path):
    started = threading.Event()
    release = threading.Event()

    class BlockingModel(FakeModel):
        def transcribe(self, *, audio):
            started.set()
            assert release.wait(timeout=2)
            return ["done"]

    class BlockingAsrModel(FakeAsrModel):
        model = BlockingModel()

    adapter = TyphoonBackend(
        model_cache_dir=tmp_path,
        max_concurrent_transcriptions=1,
        max_queued_transcriptions=0,
    )
    adapter._dependencies = lambda: (FakeTorch(False), BlockingAsrModel)
    wav_path = tmp_path / "audio.wav"
    wav_path.write_bytes(b"placeholder")

    first = asyncio.create_task(adapter.transcribe_timed(wav_path))
    while not started.is_set():
        await asyncio.sleep(0)

    with pytest.raises(TyphoonOverloadedError, match="queue is full"):
        await adapter.transcribe_timed(wav_path)

    release.set()
    assert (await first).text == "done"


async def test_cancelled_request_keeps_decoder_slot_until_thread_finishes(tmp_path):
    backend = backend_with_dependencies(tmp_path)
    entered = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()

    def decode(audio):
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(timeout=3)
        return "done"

    backend._transcribe_sync = decode
    task = asyncio.create_task(backend.transcribe_pcm_timed(bytearray(640)))
    try:
        await asyncio.wait_for(entered.wait(), timeout=2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert backend.metrics_snapshot()["active"] == 1
        with pytest.raises(TyphoonOverloadedError):
            await backend.transcribe_pcm_timed(bytearray(640))
    finally:
        release.set()

    async def drained():
        while backend.metrics_snapshot()["pending"]:
            await asyncio.sleep(0)

    await asyncio.wait_for(drained(), timeout=2)
    assert backend.metrics_snapshot()["active"] == 0
    assert (await backend.transcribe_pcm_timed(bytearray(640))).text == "done"


async def test_queue_timeout_returns_admission_to_next_request(tmp_path):
    backend = backend_with_dependencies(tmp_path)
    backend.max_queue_seconds = 0.02
    await backend._inference_semaphore.acquire()
    try:
        with pytest.raises(TyphoonQueueTimeoutError):
            await backend.transcribe_timed(tmp_path / "test.wav")
        assert backend.metrics_snapshot()["pending"] == 0
    finally:
        backend._inference_semaphore.release()
    assert (await backend.transcribe_timed(tmp_path / "test.wav")).text == "สวัสดี"


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        (None, ""),
        ([], ""),
        ([" text "], "text"),
        ([SimpleNamespace(text=" hypothesis ")], "hypothesis"),
        ([[SimpleNamespace(text=" nested ")]], "nested"),
        (["\ufeff เปิดไฟห้อง\u200bน้\u0e4dา "], "เปิดไฟห้องน้ำ"),
        (["ปิดไฟห้องน\u0e4d้า"], "ปิดไฟห้องน้ำ"),
        (["ลำโพง TV ๑๒.๕"], "ลำโพง TV ๑๒.๕"),
    ],
)
def test_transcript_text_handles_nemo_shapes(result, expected):
    assert _transcript_text(result) == expected


def test_cache_env_is_used_when_nemo_has_no_cache_parameter(tmp_path, monkeypatch):
    class NoCacheAsrModel:
        @classmethod
        def from_pretrained(cls, model_name, map_location):
            return FakeModel()

    monkeypatch.delenv("NEMO_CACHE_DIR", raising=False)
    monkeypatch.delenv("HF_HOME", raising=False)
    kwargs = {"model_name": "test", "map_location": "cpu"}
    adapter = TyphoonBackend(model_cache_dir=tmp_path)
    adapter._configure_model_cache(NoCacheAsrModel, kwargs)

    assert "cache_dir" not in kwargs
    assert os.environ["NEMO_CACHE_DIR"] == str(tmp_path.resolve())
    assert os.environ["HF_HOME"] == str(tmp_path.resolve() / "huggingface")
