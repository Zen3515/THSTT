"""Container health check that uses only the standard Wyoming `describe` event."""

from __future__ import annotations

import asyncio

from wyoming.event import async_read_event, async_write_event
from wyoming.info import Describe, Info

from .cli import parse_healthcheck_settings


async def check(host: str, port: int, timeout: float) -> None:
    """Raise when the local Wyoming service is not ready to serve ASR."""

    reader, writer = await asyncio.wait_for(
        asyncio.open_connection(host, port), timeout=timeout
    )
    try:
        await async_write_event(Describe().event(), writer)
        event = await asyncio.wait_for(async_read_event(reader), timeout=timeout)
        if event is None:
            raise RuntimeError("Wyoming server disconnected before its info response")

        info = Info.from_event(event)
        if not info.asr:
            raise RuntimeError("Wyoming server did not advertise an ASR program")
    finally:
        writer.close()
        await writer.wait_closed()


def main(argv: list[str] | None = None) -> None:
    settings = parse_healthcheck_settings(argv)
    asyncio.run(check(settings.host, settings.port, settings.timeout))


if __name__ == "__main__":
    main()
