"""Settings validation and CLI > environment > default precedence tests."""

import pytest

from thstt.cli import parse_healthcheck_settings, parse_settings
from thstt.config import (
    DEFAULT_BACKEND,
    DEFAULT_DEVICE,
    DEFAULT_HEALTHCHECK_HOST,
    DEFAULT_HEALTHCHECK_PORT,
    DEFAULT_HEALTHCHECK_TIMEOUT,
    DEFAULT_MODEL,
    DEFAULT_URI,
    RequestLimits,
    Settings,
)


def test_settings_reject_invalid_concurrency():
    with pytest.raises(ValueError, match="at least 1"):
        Settings(max_concurrent_transcriptions=0)


def test_settings_rejects_invalid_queue_and_connection_limits():
    with pytest.raises(ValueError, match="cannot be negative"):
        Settings(max_queued_transcriptions=-1)

    with pytest.raises(ValueError, match="at least 1"):
        Settings(max_connections=0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_audio_seconds": 0},
        {"max_audio_bytes": 0},
        {"max_event_bytes": 0},
        {"connection_idle_seconds": 0},
    ],
)
def test_request_limits_reject_invalid_values(kwargs):
    with pytest.raises(ValueError):
        RequestLimits(**kwargs)


def test_defaults_apply_when_cli_and_environment_are_absent():
    settings = parse_settings([], environ={})

    assert settings.uri == DEFAULT_URI
    assert settings.backend == DEFAULT_BACKEND
    assert settings.model == DEFAULT_MODEL
    assert settings.device == DEFAULT_DEVICE
    assert settings.metrics_uri is None
    assert settings.zeroconf_name is None
    assert not settings.debug
    assert not settings.log_json


def test_every_runtime_option_reads_the_matching_environment_variable():
    environment = {
        "THSTT_URI": "tcp://127.0.0.1:15000",
        "THSTT_BACKEND": "typhoon",
        "THSTT_MODEL": "environment-model",
        "THSTT_DEVICE": "cpu",
        "THSTT_MODEL_CACHE_DIR": "/environment/cache",
        "THSTT_MAX_CONCURRENT_TRANSCRIPTIONS": "2",
        "THSTT_MAX_QUEUED_TRANSCRIPTIONS": "3",
        "THSTT_MAX_QUEUE_SECONDS": "4.5",
        "THSTT_MAX_CONNECTIONS": "5",
        "THSTT_MAX_AUDIO_SECONDS": "6.5",
        "THSTT_MAX_AUDIO_BYTES": "7",
        "THSTT_MAX_EVENT_BYTES": "8",
        "THSTT_CONNECTION_IDLE_SECONDS": "9.5",
        "THSTT_SHUTDOWN_GRACE_SECONDS": "10.5",
        "THSTT_ZEROCONF": "environment-asr",
        "THSTT_METRICS_URI": "tcp://127.0.0.1:19108",
        "THSTT_DEBUG": "true",
        "THSTT_LOG_JSON": "yes",
        "THSTT_LOG_FORMAT": "ENV:%(message)s",
    }

    settings = parse_settings([], environ=environment)

    assert settings.uri == "tcp://127.0.0.1:15000"
    assert settings.model == "environment-model"
    assert settings.device == "cpu"
    assert str(settings.model_cache_dir) == "/environment/cache"
    assert settings.max_concurrent_transcriptions == 2
    assert settings.max_queued_transcriptions == 3
    assert settings.max_queue_seconds == 4.5
    assert settings.max_connections == 5
    assert settings.request_limits == RequestLimits(6.5, 7, 8, 9.5)
    assert settings.shutdown_grace_seconds == 10.5
    assert settings.zeroconf_name == "environment-asr"
    assert settings.metrics_uri == "tcp://127.0.0.1:19108"
    assert settings.debug and settings.log_json
    assert settings.log_format == "ENV:%(message)s"


def test_explicit_cli_values_override_every_environment_value():
    environment = {
        "THSTT_URI": "tcp://environment:1",
        "THSTT_BACKEND": "typhoon",
        "THSTT_MODEL": "environment-model",
        "THSTT_DEVICE": "cpu",
        "THSTT_MODEL_CACHE_DIR": "/environment/cache",
        "THSTT_MAX_CONCURRENT_TRANSCRIPTIONS": "2",
        "THSTT_MAX_QUEUED_TRANSCRIPTIONS": "3",
        "THSTT_MAX_QUEUE_SECONDS": "4",
        "THSTT_MAX_CONNECTIONS": "5",
        "THSTT_MAX_AUDIO_SECONDS": "6",
        "THSTT_MAX_AUDIO_BYTES": "7",
        "THSTT_MAX_EVENT_BYTES": "8",
        "THSTT_CONNECTION_IDLE_SECONDS": "9",
        "THSTT_SHUTDOWN_GRACE_SECONDS": "10",
        "THSTT_ZEROCONF": "environment-asr",
        "THSTT_METRICS_URI": "tcp://127.0.0.1:19108",
        "THSTT_DEBUG": "true",
        "THSTT_LOG_JSON": "true",
        "THSTT_LOG_FORMAT": "environment",
    }
    arguments = [
        "--uri",
        "tcp://127.0.0.1:16000",
        "--backend",
        "typhoon",
        "--model",
        "cli-model",
        "--device",
        "cuda",
        "--model-cache-dir",
        "/cli/cache",
        "--max-concurrent-transcriptions",
        "11",
        "--max-queued-transcriptions",
        "12",
        "--max-queue-seconds",
        "13",
        "--max-connections",
        "14",
        "--max-audio-seconds",
        "15",
        "--max-audio-bytes",
        "16",
        "--max-event-bytes",
        "17",
        "--connection-idle-seconds",
        "18",
        "--shutdown-grace-seconds",
        "19",
        "--zeroconf",
        "cli-asr",
        "--metrics-uri",
        "tcp://127.0.0.1:19109",
        "--no-debug",
        "--no-log-json",
        "--log-format",
        "CLI:%(message)s",
    ]

    settings = parse_settings(arguments, environ=environment)

    assert settings.uri == "tcp://127.0.0.1:16000"
    assert settings.model == "cli-model"
    assert settings.device == "cuda"
    assert str(settings.model_cache_dir) == "/cli/cache"
    assert settings.max_concurrent_transcriptions == 11
    assert settings.max_queued_transcriptions == 12
    assert settings.max_queue_seconds == 13
    assert settings.max_connections == 14
    assert settings.request_limits == RequestLimits(15, 16, 17, 18)
    assert settings.shutdown_grace_seconds == 19
    assert settings.zeroconf_name == "cli-asr"
    assert settings.metrics_uri == "tcp://127.0.0.1:19109"
    assert not settings.debug and not settings.log_json
    assert settings.log_format == "CLI:%(message)s"


def test_cli_can_disable_environment_based_optional_services():
    settings = parse_settings(
        ["--no-zeroconf", "--no-metrics"],
        environ={
            "THSTT_ZEROCONF": "enabled",
            "THSTT_METRICS_URI": "tcp://127.0.0.1:9108",
        },
    )

    assert settings.zeroconf_name is None
    assert settings.metrics_uri is None


@pytest.mark.parametrize(
    ("bind", "target"),
    [("0.0.0.0", "127.0.0.1"), ("[::]", "::1"), ("127.0.0.2", "127.0.0.2")],
)
def test_healthcheck_follows_tcp_listener_unless_overridden(bind, target):
    env = {"THSTT_URI": f"tcp://{bind}:12030"}
    probe = parse_healthcheck_settings([], environ=env)
    assert (probe.host, probe.port) == (target, 12030)

    env["THSTT_HEALTHCHECK_HOST"] = "probe.local"
    probe = parse_healthcheck_settings(["--port", "12345"], environ=env)
    assert (probe.host, probe.port) == ("probe.local", 12345)


def test_healthcheck_settings_use_the_same_cli_environment_default_precedence():
    defaults = parse_healthcheck_settings([], environ={})
    assert defaults.host == DEFAULT_HEALTHCHECK_HOST
    assert defaults.port == DEFAULT_HEALTHCHECK_PORT
    assert defaults.timeout == DEFAULT_HEALTHCHECK_TIMEOUT

    settings = parse_healthcheck_settings(
        ["--port", "12000"],
        environ={
            "THSTT_HEALTHCHECK_HOST": "health.internal",
            "THSTT_HEALTHCHECK_PORT": "11000",
            "THSTT_HEALTHCHECK_TIMEOUT": "7.5",
        },
    )
    assert settings.host == "health.internal"
    assert settings.port == 12000
    assert settings.timeout == 7.5


@pytest.mark.parametrize(
    "environment",
    [
        {"THSTT_BACKEND": "unknown"},
        {"THSTT_DEVICE": "invalid"},
        {"THSTT_MAX_CONNECTIONS": "0"},
        {"THSTT_METRICS_URI": "http://not-tcp:9108"},
    ],
)
def test_invalid_environment_values_fail_during_central_parsing(environment):
    with pytest.raises(SystemExit):
        parse_settings([], environ=environment)
