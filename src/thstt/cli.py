"""The single source of truth for THSTT flags, environment, and defaults.

For every runtime setting the precedence is: an explicit CLI value, then the
matching ``THSTT_*`` environment variable, then the documented Python default.
"""

from __future__ import annotations

import argparse
import logging
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar
from urllib.parse import urlparse

from . import __version__
from .backends import available_backends, default_model_for_backend
from .config import (
    DEFAULT_BACKEND,
    DEFAULT_CONNECTION_IDLE_SECONDS,
    DEFAULT_DEVICE,
    DEFAULT_HEALTHCHECK_HOST,
    DEFAULT_HEALTHCHECK_PORT,
    DEFAULT_HEALTHCHECK_TIMEOUT,
    DEFAULT_LOG_FORMAT,
    DEFAULT_MAX_AUDIO_BYTES,
    DEFAULT_MAX_AUDIO_SECONDS,
    DEFAULT_MAX_CONCURRENT_TRANSCRIPTIONS,
    DEFAULT_MAX_CONNECTIONS,
    DEFAULT_MAX_EVENT_BYTES,
    DEFAULT_MAX_QUEUE_SECONDS,
    DEFAULT_MAX_QUEUED_TRANSCRIPTIONS,
    DEFAULT_MODEL_CACHE_DIR,
    DEFAULT_SHUTDOWN_GRACE_SECONDS,
    DEFAULT_URI,
    DEFAULT_ZEROCONF_NAME,
    RequestLimits,
    Settings,
)
from .metrics import parse_metrics_uri

_T = TypeVar("_T")


@dataclass(frozen=True)
class HealthcheckSettings:
    """Resolved settings for the standalone container health-check command."""

    host: str = DEFAULT_HEALTHCHECK_HOST
    port: int = DEFAULT_HEALTHCHECK_PORT
    timeout: float = DEFAULT_HEALTHCHECK_TIMEOUT


def _positive_integer(value: str) -> int:
    integer = int(value)
    if integer < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return integer


def _nonnegative_integer(value: str) -> int:
    integer = int(value)
    if integer < 0:
        raise argparse.ArgumentTypeError("cannot be negative")
    return integer


def _positive_float(value: str) -> float:
    number = float(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return number


def _boolean(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError(
        "must be one of true/false, yes/no, on/off, or 1/0"
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the complete public CLI without resolving any environment values."""

    parser = argparse.ArgumentParser(
        description="Extensible Wyoming protocol server for ASR backends"
    )
    parser.add_argument(
        "--uri",
        default=argparse.SUPPRESS,
        help="Wyoming URI (THSTT_URI; default: tcp://0.0.0.0:10300)",
    )
    parser.add_argument(
        "--backend",
        choices=available_backends(),
        default=argparse.SUPPRESS,
        help="ASR backend (THSTT_BACKEND; default: typhoon)",
    )
    parser.add_argument(
        "--model",
        default=argparse.SUPPRESS,
        help="Backend model ID (THSTT_MODEL; backend-specific default)",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default=argparse.SUPPRESS,
        help="Inference device (THSTT_DEVICE; default: auto)",
    )
    parser.add_argument(
        "--model-cache-dir",
        type=Path,
        default=argparse.SUPPRESS,
        help="Model cache directory (THSTT_MODEL_CACHE_DIR; default: data)",
    )
    parser.add_argument(
        "--max-concurrent-transcriptions",
        type=_positive_integer,
        default=argparse.SUPPRESS,
        help="Active inference limit (THSTT_MAX_CONCURRENT_TRANSCRIPTIONS; default: 1)",
    )
    parser.add_argument(
        "--max-queued-transcriptions",
        type=_nonnegative_integer,
        default=argparse.SUPPRESS,
        help="Waiting inference limit (THSTT_MAX_QUEUED_TRANSCRIPTIONS; default: 0)",
    )
    parser.add_argument(
        "--max-queue-seconds",
        type=_positive_float,
        default=argparse.SUPPRESS,
        help="Queue timeout (THSTT_MAX_QUEUE_SECONDS; default: 30)",
    )
    parser.add_argument(
        "--max-connections",
        type=_positive_integer,
        default=argparse.SUPPRESS,
        help="Connection limit (THSTT_MAX_CONNECTIONS; default: 32)",
    )
    parser.add_argument(
        "--max-audio-seconds",
        type=_positive_float,
        default=argparse.SUPPRESS,
        help="Normalized duration limit (THSTT_MAX_AUDIO_SECONDS; default: 60)",
    )
    parser.add_argument(
        "--max-audio-bytes",
        type=_positive_integer,
        default=argparse.SUPPRESS,
        help="PCM byte limit (THSTT_MAX_AUDIO_BYTES; default: 16777216)",
    )
    parser.add_argument(
        "--max-event-bytes",
        type=_positive_integer,
        default=argparse.SUPPRESS,
        help="Wyoming frame limit (THSTT_MAX_EVENT_BYTES; default: 1048576)",
    )
    parser.add_argument(
        "--connection-idle-seconds",
        type=_positive_float,
        default=argparse.SUPPRESS,
        help="Idle timeout (THSTT_CONNECTION_IDLE_SECONDS; default: 30)",
    )
    parser.add_argument(
        "--shutdown-grace-seconds",
        type=_positive_float,
        default=argparse.SUPPRESS,
        help="Shutdown grace period (THSTT_SHUTDOWN_GRACE_SECONDS; default: 30)",
    )
    parser.add_argument(
        "--zeroconf",
        dest="zeroconf_name",
        nargs="?",
        const=DEFAULT_ZEROCONF_NAME,
        metavar="NAME",
        default=argparse.SUPPRESS,
        help="Advertise over Home Assistant zeroconf (THSTT_ZEROCONF)",
    )
    parser.add_argument(
        "--no-zeroconf",
        dest="zeroconf_name",
        action="store_const",
        const=None,
        default=argparse.SUPPRESS,
        help="Disable zeroconf even when THSTT_ZEROCONF is set",
    )
    parser.add_argument(
        "--metrics-uri",
        default=argparse.SUPPRESS,
        help="Prometheus TCP URI (THSTT_METRICS_URI; default: disabled)",
    )
    parser.add_argument(
        "--no-metrics",
        dest="metrics_uri",
        action="store_const",
        const=None,
        default=argparse.SUPPRESS,
        help="Disable metrics even when THSTT_METRICS_URI is set",
    )
    parser.add_argument(
        "--debug",
        action=argparse.BooleanOptionalAction,
        default=argparse.SUPPRESS,
        help="Enable diagnostics (THSTT_DEBUG; default: false)",
    )
    parser.add_argument(
        "--log-json",
        action=argparse.BooleanOptionalAction,
        default=argparse.SUPPRESS,
        help="Emit JSON logs (THSTT_LOG_JSON; default: false)",
    )
    parser.add_argument(
        "--log-format",
        default=argparse.SUPPRESS,
        help="Text log format (THSTT_LOG_FORMAT)",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=__version__,
        help="Print version and exit",
    )
    return parser


def parse_settings(
    argv: Sequence[str] | None = None, *, environ: Mapping[str, str] | None = None
) -> Settings:
    """Resolve CLI > environment > default and return validated settings."""

    parser = build_parser()
    args = parser.parse_args(argv)
    env = os.environ if environ is None else environ

    backend = _resolve(parser, args, env, "backend", "THSTT_BACKEND", DEFAULT_BACKEND)
    if backend not in available_backends():
        parser.error(f"THSTT_BACKEND must be one of: {', '.join(available_backends())}")

    model = _resolve(
        parser,
        args,
        env,
        "model",
        "THSTT_MODEL",
        default_model_for_backend(backend),
    )
    device = _resolve(parser, args, env, "device", "THSTT_DEVICE", DEFAULT_DEVICE)
    if device not in {"auto", "cpu", "cuda"}:
        parser.error("THSTT_DEVICE must be one of: auto, cpu, cuda")

    metrics_uri = _resolve(parser, args, env, "metrics_uri", "THSTT_METRICS_URI", None)
    if metrics_uri is not None:
        _validate_metrics_uri(parser, metrics_uri)

    try:
        return Settings(
            uri=_resolve(parser, args, env, "uri", "THSTT_URI", DEFAULT_URI),
            backend=backend,
            model=model,
            device=device,
            model_cache_dir=_resolve(
                parser,
                args,
                env,
                "model_cache_dir",
                "THSTT_MODEL_CACHE_DIR",
                DEFAULT_MODEL_CACHE_DIR,
                Path,
            ),
            max_concurrent_transcriptions=_resolve(
                parser,
                args,
                env,
                "max_concurrent_transcriptions",
                "THSTT_MAX_CONCURRENT_TRANSCRIPTIONS",
                DEFAULT_MAX_CONCURRENT_TRANSCRIPTIONS,
                _positive_integer,
            ),
            max_queued_transcriptions=_resolve(
                parser,
                args,
                env,
                "max_queued_transcriptions",
                "THSTT_MAX_QUEUED_TRANSCRIPTIONS",
                DEFAULT_MAX_QUEUED_TRANSCRIPTIONS,
                _nonnegative_integer,
            ),
            max_queue_seconds=_resolve(
                parser,
                args,
                env,
                "max_queue_seconds",
                "THSTT_MAX_QUEUE_SECONDS",
                DEFAULT_MAX_QUEUE_SECONDS,
                _positive_float,
            ),
            max_connections=_resolve(
                parser,
                args,
                env,
                "max_connections",
                "THSTT_MAX_CONNECTIONS",
                DEFAULT_MAX_CONNECTIONS,
                _positive_integer,
            ),
            request_limits=RequestLimits(
                max_audio_seconds=_resolve(
                    parser,
                    args,
                    env,
                    "max_audio_seconds",
                    "THSTT_MAX_AUDIO_SECONDS",
                    DEFAULT_MAX_AUDIO_SECONDS,
                    _positive_float,
                ),
                max_audio_bytes=_resolve(
                    parser,
                    args,
                    env,
                    "max_audio_bytes",
                    "THSTT_MAX_AUDIO_BYTES",
                    DEFAULT_MAX_AUDIO_BYTES,
                    _positive_integer,
                ),
                max_event_bytes=_resolve(
                    parser,
                    args,
                    env,
                    "max_event_bytes",
                    "THSTT_MAX_EVENT_BYTES",
                    DEFAULT_MAX_EVENT_BYTES,
                    _positive_integer,
                ),
                connection_idle_seconds=_resolve(
                    parser,
                    args,
                    env,
                    "connection_idle_seconds",
                    "THSTT_CONNECTION_IDLE_SECONDS",
                    DEFAULT_CONNECTION_IDLE_SECONDS,
                    _positive_float,
                ),
            ),
            shutdown_grace_seconds=_resolve(
                parser,
                args,
                env,
                "shutdown_grace_seconds",
                "THSTT_SHUTDOWN_GRACE_SECONDS",
                DEFAULT_SHUTDOWN_GRACE_SECONDS,
                _positive_float,
            ),
            zeroconf_name=_resolve_zeroconf(parser, args, env),
            metrics_uri=metrics_uri,
            debug=_resolve(parser, args, env, "debug", "THSTT_DEBUG", False, _boolean),
            log_json=_resolve(
                parser, args, env, "log_json", "THSTT_LOG_JSON", False, _boolean
            ),
            log_format=_resolve(
                parser,
                args,
                env,
                "log_format",
                "THSTT_LOG_FORMAT",
                DEFAULT_LOG_FORMAT,
            ),
        )
    except ValueError as err:
        parser.error(str(err))


def configure_logging(settings: Settings) -> None:
    """Configure logs from already-resolved settings without parsing arguments."""

    logging.basicConfig(level=logging.DEBUG if settings.debug else logging.INFO)
    formatter: logging.Formatter
    if settings.log_json:
        formatter = JsonFormatter()
    else:
        formatter = logging.Formatter(settings.log_format)
    for handler in logging.getLogger().handlers:
        handler.setFormatter(formatter)


def parse_healthcheck_settings(
    argv: Sequence[str] | None = None, *, environ: Mapping[str, str] | None = None
) -> HealthcheckSettings:
    """Resolve health-check CLI > environment > default from this same module."""

    parser = argparse.ArgumentParser(
        description="Check a local Wyoming ASR service with a describe event"
    )
    parser.add_argument("--host", default=argparse.SUPPRESS)
    parser.add_argument("--port", type=_positive_integer, default=argparse.SUPPRESS)
    parser.add_argument("--timeout", type=_positive_float, default=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    env = os.environ if environ is None else environ
    host = DEFAULT_HEALTHCHECK_HOST
    port = DEFAULT_HEALTHCHECK_PORT
    # Docker invokes the probe as a separate process with the server's
    # environment. A wildcard bind address needs a local connect address.
    try:
        listener = urlparse(env.get("THSTT_URI", DEFAULT_URI))
        if listener.scheme == "tcp" and listener.hostname and listener.port:
            host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(
                listener.hostname, listener.hostname
            )
            port = listener.port
    except ValueError as err:
        parser.error(f"Invalid THSTT_URI: {err}")

    return HealthcheckSettings(
        host=_resolve(
            parser,
            args,
            env,
            "host",
            "THSTT_HEALTHCHECK_HOST",
            host,
        ),
        port=_resolve(
            parser,
            args,
            env,
            "port",
            "THSTT_HEALTHCHECK_PORT",
            port,
            _positive_integer,
        ),
        timeout=_resolve(
            parser,
            args,
            env,
            "timeout",
            "THSTT_HEALTHCHECK_TIMEOUT",
            DEFAULT_HEALTHCHECK_TIMEOUT,
            _positive_float,
        ),
    )


def _resolve(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    environ: Mapping[str, str],
    destination: str,
    environment_name: str,
    default: _T,
    convert: Callable[[str], _T] | None = None,
) -> _T:
    if hasattr(args, destination):
        return getattr(args, destination)

    raw = environ.get(environment_name)
    if raw is None or raw == "":
        return default

    converter: Callable[[str], Any] = str if convert is None else convert
    try:
        return converter(raw)
    except (TypeError, ValueError, argparse.ArgumentTypeError) as err:
        parser.error(f"{environment_name}: {err}")
        raise AssertionError("argparse.error always exits") from err


def _resolve_zeroconf(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    environ: Mapping[str, str],
) -> str | None:
    if hasattr(args, "zeroconf_name"):
        return args.zeroconf_name

    raw = environ.get("THSTT_ZEROCONF")
    if raw is None or raw == "":
        return None
    try:
        return DEFAULT_ZEROCONF_NAME if _boolean(raw) else None
    except argparse.ArgumentTypeError:
        return raw


def _validate_metrics_uri(parser: argparse.ArgumentParser, uri: str) -> None:
    try:
        parse_metrics_uri(uri)
    except ValueError as err:
        parser.error(str(err))


class JsonFormatter(logging.Formatter):
    """Emit privacy-safe structured logs when operators request JSON output."""

    def format(self, record: logging.LogRecord) -> str:
        import json

        payload: dict[str, Any] = {
            "timestamp": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        structured = getattr(record, "structured", None)
        if isinstance(structured, dict):
            payload.update(structured)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)
