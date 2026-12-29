"""Bounded Wyoming event framing used by the production event handler."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from wyoming.event import Event


class WyomingProtocolError(ValueError):
    """A client sent a malformed or oversized Wyoming event frame."""


async def read_event_limited(
    reader: asyncio.StreamReader, *, max_event_bytes: int
) -> Event | None:
    """Read one standard Wyoming event while enforcing frame-size limits.

    Wyoming events contain a newline-delimited JSON header followed by optional
    JSON data and binary payload sections. The upstream helper reads declared
    lengths without a caller-provided limit; this copy preserves the wire format
    while rejecting excessive declarations before allocation.
    """

    try:
        header = await reader.readline()
        if not header:
            return None
        if len(header) - 1 > max_event_bytes or not header.endswith(b"\n"):
            raise WyomingProtocolError("Missing newline or oversized Wyoming header")
        event_dict = json.loads(header)
    except (ValueError, RecursionError) as err:
        raise WyomingProtocolError("Malformed Wyoming event header") from err

    if not isinstance(event_dict, dict) or not isinstance(event_dict.get("type"), str):
        raise WyomingProtocolError("Wyoming event header requires a string type")

    data = event_dict.get("data", {})
    if not isinstance(data, dict):
        raise WyomingProtocolError("Wyoming event data must be an object")

    data_length = _declared_length(event_dict, "data_length", max_event_bytes)
    payload_length = _declared_length(event_dict, "payload_length", max_event_bytes)

    try:
        if data_length:
            data_bytes = await reader.readexactly(data_length)
            extra_data = json.loads(data_bytes)
            if not isinstance(extra_data, dict):
                raise WyomingProtocolError("Wyoming event data must be an object")
            data.update(extra_data)

        payload = await reader.readexactly(payload_length) if payload_length else None
    except asyncio.IncompleteReadError:
        return None
    except (ValueError, RecursionError) as err:
        raise WyomingProtocolError("Malformed Wyoming event data") from err

    return Event(type=event_dict["type"], data=data, payload=payload)


def _declared_length(event_dict: dict[str, Any], key: str, maximum: int) -> int:
    value = event_dict.get(key, 0)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise WyomingProtocolError(f"Wyoming {key} must be a non-negative integer")
    if value > maximum:
        raise WyomingProtocolError(f"Wyoming {key} exceeds the configured limit")
    return value
