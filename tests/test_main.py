"""Lifecycle tests that do not require loading an ASR model."""

from __future__ import annotations

import sys
from types import ModuleType

import pytest

import thstt.__main__ as server_main


@pytest.mark.asyncio
async def test_zeroconf_uses_auto_detected_address_for_wildcard_listener(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Do not advertise the unusable 0.0.0.0 listener address over mDNS."""

    created: list[tuple[str, int, str | None]] = []
    registered: list[bool] = []

    class FakeTcpServer:
        host = "0.0.0.0"
        port = 10300

    class FakeZeroconf:
        def __init__(self, *, name: str, port: int, host: str | None) -> None:
            created.append((name, port, host))

        async def register_server(self) -> None:
            registered.append(True)

    fake_module = ModuleType("wyoming.zeroconf")
    fake_module.HomeAssistantZeroconf = FakeZeroconf
    monkeypatch.setitem(sys.modules, "wyoming.zeroconf", fake_module)
    monkeypatch.setattr(server_main, "AsyncTcpServer", FakeTcpServer)

    await server_main._register_zeroconf(FakeTcpServer(), "thstt-asr")

    assert created == [("thstt-asr", 10300, None)]
    assert registered == [True]
