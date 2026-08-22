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


async def test_cuda_requires_an_available_device(tmp_path):
    adapter = TyphoonBackend(device="cuda")
    adapter._dependencies = lambda: (FakeTorch(False), FakeAsrModel)

    with pytest.raises(TyphoonModelError, match="CUDA was requested"):
        await adapter.load()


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


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        (None, ""),
        ([], ""),
        ([" text "], "text"),
        ([SimpleNamespace(text=" hypothesis ")], "hypothesis"),
        ([[SimpleNamespace(text=" nested ")]], "nested"),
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
