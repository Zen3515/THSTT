"""Backend registry tests independent of heavyweight model downloads."""

import pytest

from thstt.backends import available_backends, default_model_for_backend
from thstt.backends.registry import create_backend
from thstt.backends.typhoon import TyphoonBackend
from thstt.config import DEFAULT_MODEL


def test_typhoon_is_registered_as_a_backend_mode():
    assert available_backends() == ("typhoon",)
    assert default_model_for_backend("typhoon") == DEFAULT_MODEL

    backend = create_backend(
        "typhoon",
        model_id="test-model",
        device="cpu",
        model_cache_dir=None,
        max_concurrent_transcriptions=1,
        max_queued_transcriptions=0,
        max_queue_seconds=30,
    )

    assert isinstance(backend, TyphoonBackend)
    assert backend.model_id == "test-model"
    assert backend.metadata.backend_id == "typhoon"
    assert backend.metadata.program_name == "THSTT"
    assert backend.metadata.languages == ("th", "th-TH")
    assert "Typhoon ASR" in backend.metadata.program_description
    assert backend.normalize_language("th-TH") == "th"
    assert backend.normalize_language(" TH_th ") == "th"
    assert backend.normalize_language("en") is None


def test_unknown_backend_has_an_actionable_error():
    with pytest.raises(ValueError, match="Available: typhoon"):
        default_model_for_backend("missing")
