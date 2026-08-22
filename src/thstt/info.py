"""Wyoming discovery metadata derived from the selected ASR backend."""

from __future__ import annotations

from wyoming.info import AsrModel, AsrProgram, Attribution, Info

from . import __version__
from .backends.base import AsrBackend


def make_info(backend: AsrBackend) -> Info:
    """Build a truthful `describe` response for the configured backend."""

    metadata = backend.metadata

    return Info(
        asr=[
            AsrProgram(
                name=metadata.program_name,
                description=metadata.program_description,
                attribution=Attribution(
                    name=metadata.attribution_name,
                    url=metadata.attribution_url,
                ),
                installed=True,
                version=__version__,
                supports_transcript_streaming=metadata.supports_transcript_streaming,
                requires_external_vad=metadata.requires_external_vad,
                prefers_auto_gain_enabled=metadata.prefers_auto_gain_enabled,
                prefers_noise_reduction_enabled=metadata.prefers_noise_reduction_enabled,
                models=[
                    AsrModel(
                        name=backend.model_id,
                        description=backend.model_id,
                        attribution=Attribution(
                            name=metadata.attribution_name,
                            url=metadata.model_attribution_url,
                        ),
                        installed=True,
                        languages=list(metadata.languages),
                        version=__version__,
                    )
                ],
            )
        ]
    )
