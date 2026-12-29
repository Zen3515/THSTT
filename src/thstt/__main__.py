"""Server lifecycle entry point; CLI parsing lives exclusively in ``cli.py``."""

from __future__ import annotations

import asyncio
import logging
import signal
from collections.abc import Sequence
from functools import partial
from typing import Any

from wyoming.server import AsyncServer, AsyncStdioServer, AsyncTcpServer

from .backends import BackendError, create_backend
from .cli import configure_logging, parse_settings
from .handler import AsrEventHandler, ConnectionLimiter
from .info import make_info
from .metrics import Metrics, start_metrics_server

_LOGGER = logging.getLogger(__name__)


async def main(argv: Sequence[str] | None = None) -> None:
    """Preload the selected backend and serve Wyoming clients until cancelled."""

    settings = parse_settings(argv)
    configure_logging(settings)
    backend = create_backend(
        settings.backend,
        model_id=settings.model,
        device=settings.device,
        model_cache_dir=settings.model_cache_dir,
        max_concurrent_transcriptions=settings.max_concurrent_transcriptions,
        max_queued_transcriptions=settings.max_queued_transcriptions,
        max_queue_seconds=settings.max_queue_seconds,
    )
    _LOGGER.info(
        "Loading ASR backend '%s' with model '%s'", settings.backend, settings.model
    )
    await backend.load()
    _LOGGER.info(
        "ASR backend '%s' ready on %s", settings.backend, backend.resolved_device
    )

    server = AsyncServer.from_uri(settings.uri)
    if settings.zeroconf_name:
        await _register_zeroconf(server, settings.zeroconf_name)

    metrics = Metrics()
    metrics_server: asyncio.Server | None = None
    if settings.metrics_uri:
        metrics_server = await start_metrics_server(
            settings.metrics_uri, metrics, backend
        )
        _LOGGER.info("Serving Prometheus metrics on %s", settings.metrics_uri)

    handler_factory = partial(
        AsrEventHandler,
        make_info(backend),
        backend,
        limits=settings.request_limits,
        connection_limiter=ConnectionLimiter(settings.max_connections),
        metrics=metrics,
    )
    _LOGGER.info("Serving Wyoming ASR on %s", settings.uri)
    await _serve_until_shutdown(
        server,
        handler_factory,
        settings.shutdown_grace_seconds,
        metrics_server=metrics_server,
    )


async def _serve_until_shutdown(
    server: AsyncServer,
    handler_factory: Any,
    shutdown_grace_seconds: float,
    *,
    metrics_server: asyncio.Server | None = None,
) -> None:
    """Serve TCP/Unix listeners until signal, allowing active work to finish."""

    if isinstance(server, AsyncStdioServer):
        await server.run(handler_factory)
        return

    await server.start(handler_factory)
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    registered_signals: list[signal.Signals] = []
    for signum in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(signum, stop_event.set)
            registered_signals.append(signum)
        except (NotImplementedError, RuntimeError):
            pass

    try:
        await stop_event.wait()
        _LOGGER.info("Shutdown signal received; closing Wyoming listener")
    finally:
        for signum in registered_signals:
            loop.remove_signal_handler(signum)
        await _graceful_stop(
            server, shutdown_grace_seconds, metrics_server=metrics_server
        )


async def _graceful_stop(
    server: AsyncServer,
    grace_seconds: float,
    *,
    metrics_server: asyncio.Server | None = None,
) -> None:
    """Stop accepting work, then allow active handlers a bounded grace period."""

    listener = getattr(server, "_server", None)
    if listener is not None:
        listener.close()
    if metrics_server is not None:
        metrics_server.close()

    async def drain() -> None:
        # Python 3.12 waits for accepted connections too. Include both
        # listeners in the same deadline as the Wyoming tasks.
        for service in (listener, metrics_server):
            if service is not None:
                await service.wait_closed()
        await asyncio.gather(*server._handlers, return_exceptions=True)

    try:
        await asyncio.wait_for(drain(), timeout=grace_seconds)
    except asyncio.TimeoutError:
        _LOGGER.warning("Shutdown grace period elapsed; cancelling active handlers")
        handlers = list(server._handlers)
        for handler in handlers:
            handler.cancel()
        await asyncio.gather(*handlers, return_exceptions=True)


async def _register_zeroconf(server: AsyncServer, name: str) -> None:
    if not isinstance(server, AsyncTcpServer):
        raise ValueError("--zeroconf requires a tcp:// URI")

    try:
        from wyoming.zeroconf import HomeAssistantZeroconf
    except ImportError as err:
        raise RuntimeError(
            "--zeroconf requires the optional extra: `uv sync --extra zeroconf`"
        ) from err

    # A wildcard listener is not a routable mDNS service address. Let Wyoming
    # select the host's LAN address in that common deployment configuration.
    advertise_host = None if server.host in {"0.0.0.0", "::"} else server.host
    zeroconf = HomeAssistantZeroconf(name=name, port=server.port, host=advertise_host)
    await zeroconf.register_server()
    _LOGGER.info("Home Assistant zeroconf discovery enabled as %s", name)


def run() -> None:
    """Synchronous console-script wrapper."""

    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
    except (BackendError, ValueError) as err:
        raise SystemExit(f"Unable to start ASR server: {err}") from err


if __name__ == "__main__":
    run()
